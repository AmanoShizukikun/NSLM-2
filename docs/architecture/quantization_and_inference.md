# 第 10 章　量化與推論方案、RK3399 記憶體與速度預算（第二版：ONNX Runtime）

> 第二版修訂：依你的決定，RK3399 改用 **ONNX**，不用 GGUF／llama.cpp。第一版的 llama.cpp 分析只保留為對照（10.9）。

> **板上實測（2026-11-08，2 顆 A72，隨機權重；詳見 `docs/experiments/rk3399_board.md`）推翻了本章兩個假設：**
> 1. **int8 比 4-bit 快**。decode 方面，NS-S 是 17.0 對 10.5 tok/s，NS-M plain 是 13.2 對 6.4 tok/s。ARMv8.0 上的 MatMulNBits 只有 CompFp32 路徑，所以主線格式改為 **int8 dense＋量化查表**，10.2／10.7 以 4-bit 為前提的預算要重算。
> 2. **峰值記憶體不是權重造成的**，而是一次 prefill 512 token 的暫存緩衝，加上 glibc 不歸還記憶體（ns-s-q4：載入 126 MB → prefill 後 711 MB）。修正方向：
>    - prefill 分段執行。
>    - prefill 只輸出最後一個位置的 logits。
>    - 改用 GQA 共享 KV 緩衝（10.4）。
>    - 最後再調整配置器。
>
> 其他結果：
> - NS 元件讓 decode 慢 12–16%，超過 5% 的條件，必須在 G2 中逐元件證明值得。
> - 1,024 上下文時 decode 只剩一半左右，concat KV 是主因。
> - 6 執行緒全核滿載時，板子自行重開機，疑似電源問題。部署維持 2 執行緒。

> **匯出與執行端 v2（2026-11-08 晚上，已實作並在板上量測）**
>
> - **GQA 不再複製 K/V**：手寫 attention 改成 `grouped_attention`，把同一組的 query head 疊在一起，和共用的 K/V 相乘。舊版每一步要把整份快取複製成 H/Hkv 份。
> - **共享 KV 緩衝**：匯出選項 `kv="shared"`。
>   - attention 用 ORT 的 `com.microsoft::GroupQueryAttention`，KV 是固定長度的緩衝，長度由執行端決定，預設 2,048。
>   - 執行端用 IOBinding 把同一塊緩衝同時綁成輸入與輸出。ORT 的 CPU 實作以指標相同判斷共享，新 token 的 K/V 就地寫入，不再重新配置或複製。測試確認了是就地寫入。
>   - `kv="concat"` 保留，只用標準運算。
> - **分段 prefill**：prompt 每段 64 token 餵進同一張圖。GroupQueryAttention 支援「已有快取＋多個新 token」。
> - **prefill 只算最後一個位置的 logits**：匯出圖本來就是這樣（`hidden[:, -1:]` 才進 LM head）。舊版峰值記憶體的主因是一次 prefill 512 token 的暫存。
> - **統一的推論引擎**：`src/nslm/runtime/`。PyTorch 與 ORT 共用同一個介面；`inference.py` 與 `scripts/deploy/export_onnx.py` 都用它。
> - **int8 的品質損失可忽略**：A0（G2 step 2000）在同一段 384 token 的繁中文字上，fp32 PyTorch 的困惑度是 97.71，int8 ONNX（shared KV）是 98.07，只差 0.37%。
>
> **板上實測**（2 顆 A72，int8，隨機權重；每組跑兩輪、順序相反，取較好的一輪；原始資料在 `docs/experiments/rk3399_components.md`）：
>
> A72 暫時限在 1.8 GHz（2.0 GHz 下板子在長時間負載時會硬重開）。
>
> | | 舊匯出（concat＋複製 K/V） | 新匯出（shared KV＋分段 prefill） |
> |---|---|---|
> | A0 decode，上下文 128 | 19.28 tok/s | **25.55 tok/s** |
> | A0 decode，上下文 1,024 | 8.74 tok/s | **19.75 tok/s** |
> | A6 decode，上下文 1,024 | 8.06 tok/s | **16.44 tok/s** |
> | A6 峰值 RSS（prompt 512 token） | 859 MB（一次餵完） | **404 MB**（每段 64） |
>
> 逐元件 decode 成本（相對 A0，上下文 128／1,024）：
> - head-wise 閘門 −2.2%／−2.8%
> - value residual −0.5%／−0.5%
> - partial RoPE／NoPE +3.6%／+2.1%
> - **Canon −16.2%／−13.8%**
> - Engram −3.3%／−2.7%，但模型檔多 129 MB、峰值 RSS 多 126 MB
> - 全部元件 −19.1%／−16.8%
>
> Canon 是唯一超過 G2 速度門檻（5%）的元件，下一步要改寫它在匯出圖裡的單步版本再重量。

## 10.1 改用 ONNX 的利弊（坦白評估）

| 面向 | ONNX Runtime | 依據 |
|---|---|---|
| 自訂架構 | **可直接部署**：NS 架構的所有元件都由標準 ONNX 運算組成 | 已實測匯出並與 PyTorch 一致（2e-7） |
| 記憶體 | session 本身很省：x86 上 4-bit 的 89M／123M 模型常駐只有 68／78 MiB；外部權重檔以 mmap 載入，沒用到的查表列不佔常駐記憶體 | `docs/experiments/ns_onnx_bench.md` |
| ARMv8.0 kernel | **4-bit `MatMulNBits` 只有 fp32 計算路徑**（int8 計算路徑需要 dotprod）；int8 QGEMM 只有基本 NEON kernel（UDOT／UMMLA 版本都要 dotprod／i8mm） | ORT 原始碼 `qnbitgemm_kernel_neon.cpp`、`platform.cpp`【事實】 |
| KV cache | 直接匯出是「concat 式」：每步複製整個 KV；context 長時多讀寫的量會和權重一樣大 → **必須改成預配置緩衝**（10.4） | 計算 |
| 生成迴圈 | ORT 不含取樣、tokenizer、對話快取，要自己寫（Python 先行，最後 C++） | — |
| 是否比 llama.cpp 省 | **未證實**。session 開銷小是優點，但 ARMv8.0 上 4-bit 只能走 fp32 計算 | G2 可選擇用對照組模型兩邊各量一次 |

**結論**：ONNX 適合「自訂架構＋極省記憶體」的目標，但速度要靠 G2 實測決定格式（4-bit vs int8），並先解決 KV 緩衝問題。

## 10.2 量化格式

| 對象 | 候選格式 | ARMv8.0 上的計算 | 決定方式 |
|---|---|---|---|
| dense MatMul（attention、MLP） | ① `MatMulNBits` 4-bit、block 32、對稱、accuracy_level 0／1 ② int8 動態量化（`MatMulInteger`） ③ fp32（NS-M 約 700 MB，**不可行**） | ① 每次 dequant 成 fp32 再乘加 ② NEON int8 kernel，activation 每步動態量化 | G2 在板上比速度；品質用第 10.3 節門檻 |
| LM head（tied） | `MatMulNBits` 4-bit | 同上 | ONNX 匯出時是獨立一份權重（約 14 MiB），可接受 |
| token embedding、NS 記憶表 | `GatherBlockQuantized` 4-bit | 查表只讀少數列 | 已在 x86 驗證可量化並執行 |
| KV cache | fp32（預設）；fp16 儲存＋Cast 為選項 | ARMv8.0 無 fp16 算術，只能存成 fp16、算時轉 fp32 | 2k context 下 fp32 也只有 48–96 MiB |
| Canon／Engram 狀態 | fp32、int64 | 幾 KB | 不量化 |

**x86 相對測試**（2 執行緒，僅供比較；不是 RK3399 成績，`docs/experiments/ns_onnx_bench.md`）：

| 變體 | 格式 | 檔案 | session 常駐 | 峰值 | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|
| 對照組（89M） | fp32 | 405 MiB | 432 MiB | 440 MiB | 1,506 | 86 |
| 對照組 | 4-bit | 64 MiB | 68 MiB | 95 MiB | 1,378 | 64 |
| 對照組 | int8 | 150 MiB | 117 MiB | 133 MiB | 3,259 | 211 |
| NS 完整（123M） | fp32 | 535 MiB | 572 MiB | 581 MiB | 1,344 | 79 |
| NS 完整 | 4-bit | 85 MiB | 78 MiB | 114 MiB | 1,205 | 59 |
| NS 完整 | int8 | 280 MiB | 129 MiB | 150 MiB | 2,415 | 165 |

觀察：
- NS 元件在 fp32 與 4-bit 下讓 decode 慢 8–9%，在 int8 下慢 22%（查表與小運算仍是 fp32、單步開銷較高）→ 可用融合運算（例如 Canon 改成單一 depthwise Conv）壓低，G1 處理。
- 在 x86 上 int8 最快，因為 x86 有 VNNI 類 int8 指令；**A72 沒有 dotprod，int8 優勢可能大幅縮小**，4-bit 則省頻寬。在 RK3399 上誰快，只能實測。
- NS 的 int8 檔案 280 MiB，但常駐只有 129 MiB：記憶表沒被查到的頁面沒有載入。

## 10.3 校準、QAT 與回歸

- 4-bit 用 RTN（round-to-nearest）先測；退化超過門檻再試 ORT 的 HQQ／GPTQ 選項或 QAT（訓練最後 5–10% token 用 fake-quant）。
- 校準與回歸語料：繁中陪聊 40%、角色卡與記憶 15%、think 10%、動作 10%、書面 15%、日英各 5%。
- 門檻：4-bit 相對 bf16 的 Δbpb ≤ 3%、動作正確率掉幅 ≤ 2 個百分點、盲評勝＋和 ≥ 45%；int8 Δbpb ≤ 1%。

## 10.4 KV cache：必須改成預配置緩衝

目前的匯出（`onnx_export.py`）每步輸入 past、輸出 cat(past, new)，ORT 每步都要配置並複製整個 KV。以 NS-M、fp32、已快取 1,024 token 為例：注意力讀 KV 約 50 MB，concat 再讀寫約 100 MB，**合計約 150 MB，和 4-bit 權重（約 114 MB）一樣大**。

| 方案 | 做法 | 優缺點 | 決定 |
|---|---|---|---|
| A：`com.microsoft.GroupQueryAttention`＋`past_present_share_buffer` | 預先配置 max_len 的 KV 緩衝，以 IOBinding 綁定同一塊記憶體；QK-Norm、partial RoPE、value residual 在 op 之前做（`do_rotary=0`），閘門在 op 之後 | ORT 官方生成套件在 CPU 上使用的做法；NS 元件都在 op 外面，相容 | **G1 首選** |
| B：固定緩衝＋ScatterND 寫入 | 純標準運算 | ORT 是否就地更新沒有保證，可能每步複製 | 備案 |
| C：維持 concat | 最簡單 | context 長時速度掉一半以上 | 只用於 G1 打通 |

Canon 與 Engram 的狀態只有幾 KB，維持 concat 即可。

## 10.5 RK3399 執行環境

```bash
# 固定 CPU 與記憶體控制器頻率（路徑依 kernel 而異；DMC 調頻會讓頻寬差到兩倍）
echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
echo performance | sudo tee /sys/class/devfreq/dmc/governor
```
```bash
# G1／G2：Python 版，綁 A72（RK3399 的 cpu4、cpu5）
taskset -c 4,5 python3 ns_onnx_bench.py --measure ns-m-q4/model.onnx --threads 2 --prefill 512 --decode 128
```

| 項目 | 設定 |
|---|---|
| ORT 版本 | 先試 aarch64 的 PyPI wheel（需 glibc ≥ 2.28；Tinker OS 版本【待實測】）；不行就交叉編譯 |
| 執行緒 | `intra_op_num_threads=2`、`inter_op_num_threads=1`；比較 6 執行緒（A53 可能拖慢同步） |
| 忙等 | `session.intra_op.allow_spinning=0`，避免閒置時空轉吃 CPU |
| arena | `enable_cpu_mem_arena=False` 或 `arena_extend_strategy=kSameAsRequested`，避免記憶體以 2 的冪次成長 |
| prepacking | ORT 會為 MatMulNBits／QGEMM 預先重排權重，載入時可能短暫多一份；若峰值超標，比較 `session.disable_prepacking=1` 的速度代價 |
| mmap | 外部權重檔以 mmap 載入（x86 已觀察到）；記憶體吃緊時頁面會被回收，查表或權重再從 eMMC 讀回造成停頓 → C++ runner 用 `mlockall` 或啟動時預先讀過一次 |
| 最終形態 | C++ runner＋ORT minimal build（ORT 格式模型、只編入用到的運算）：沒有 Python 直譯器開銷，二進位更小 |
| tokenizer | G1 用 HF `tokenizers` 的 aarch64 wheel；C++ 版用 tokenizers-cpp 或 onnxruntime-extensions 的 BPE【待驗證】 |
| 取樣與通道 | `src/nslm/protocol/parser.py` 的 `banned_ids()`／`forced_id()`；C++ 版約 200 行移植 |

## 10.6 記憶體指標

| 指標 | 意義 |
|---|---|
| VmSize | 虛擬位址空間（含整個 mmap 檔），**不能**當實際用量 |
| RSS | 常駐記憶體 = RssAnon＋RssFile；mmap 的權重算在 RssFile |
| PSS | 共享頁平分後的用量 |
| 峰值 | `/usr/bin/time -v` 或每 100 ms 取樣 `/proc/<pid>/smaps_rollup` |

swap／zram 只作備援，不能靠換頁宣稱流暢。

## 10.7 RK3399 逐項預算（4-bit dense＋4-bit 查表、fp32 KV、ctx 2048、預配置 KV；【估算】）

| 項目 | NS-S | **NS-M（主線）** | 對照組 M180 |
|---|---|---|---|
| dense 權重（含 LM head 複本） | 57 MiB | 109 MiB | 108 MiB |
| NS 記憶表 | 18 | 36 | — |
| KV fp32（2048） | 48 | 96 | 96 |
| ORT runtime、arena、計算暫存、詞表 | 約 40【待實測】 | 約 40 | 約 40 |
| **合計** | **約 163** | **約 281** | **約 244** |
| ≤ 512／640／768 MiB | ✅／✅／✅ | ✅／✅／✅ | ✅／✅／✅ |
| 每 token 讀取量（已快取 1,024） | 約 85 MB | 約 164 MB | 約 164 MB |
| decode 預估 | 約 25 tok/s（約 49 中文字/s） | **約 12 tok/s（約 24 字/s）** | 約 13 tok/s |
| prefill（8–22 GFLOPS） | 44–122 tok/s | 23–62 tok/s | 23–62 tok/s |
| 600 token 冷啟動 | 5–14 s | 10–26 s | 10–26 s |
| 每輪增量（約 60 token） | 0.5–1.4 s | 1.0–2.6 s | 1.0–2.6 s |

NS-M 相對對照組多約 37 MiB（記憶表），decode 估計慢約 8%（x86 實測的元件開銷）。四項門檻見第 11.5 節；**NS-M 的增量 TTFT 悲觀值 2.6 s 超過 2 s 門檻**，G2 若實測不過，主線退到 NS-S（或 NS-M 減層）。

## 10.8 桌機路線

| 後端 | 方式 |
|---|---|
| transformers | 自訂架構 → 發布到 Hub 時附 `configuration_ns.py`、`modeling_ns.py`，使用者需 `trust_remote_code=True`（第 5.7 節風險）；本機已用 `AutoConfig.register` 註冊 |
| ONNX Runtime（CUDA／DirectML EP） | 同一份 ONNX 圖，桌機也能用 |
| vLLM | 自訂架構需寫 vLLM 模型外掛【待查證目前 API】 |
| llama.cpp | 自訂架構需改 C++ 與 converter，不建議 |

## 10.9 G1／G2 的板上驗證與停損

1. 用 `scripts/eval/ns_onnx_bench.py` 產生隨機權重的 NS-S、NS-M、對照組（速度與權重數值無關，訓練前就能量）。
2. 在 RK3399 量：常駐與峰值 RSS、prefill（64／512 token）、decode（已快取 128／1,024 token）、2 vs 6 執行緒、4-bit vs int8、concat vs 預配置 KV、各 NS 元件開關。
3. 停損：
   - NS-M（預配置 KV）decode < 8 tok/s 或增量 TTFT p50 > 2 s → 主線改 NS-S 或 NS-M 減層。
   - 任一 NS 元件讓 decode 慢 > 5% 且 bpb 收益 < 0.5% → 移除。
   - ORT 在板上無法安裝或執行 → 先交叉編譯 ORT；仍不行才回頭評估 llama.cpp（只能用對照組架構）。
4. 選配：同一個對照組模型轉 GGUF 用 llama.cpp 量一次，作為「ONNX 是否更省」的實證。
