# 局部:全域注意力的 ONNX 匯出與執行端（2026-11-21）

NSLM-2-90M v3（`configs/model/nslm-2-90m-v3.yaml`，Base2 用）是局部:全域 3:1：24 層裡第 4、8、…、24 層（6 層）看全部上文，
其餘 18 層只看最近 128 個 token。這份記錄 ONNX 匯出與執行端怎麼做、正確性怎麼驗證，以及 90M 形狀（隨機權重）在桌機 CPU
上和沒有視窗的 v2 比較的解碼速度與 KV 記憶體。**開發板（RK3399）還沒實測。**

## 1. 做法

- **局部層的 KV 只留視窗**：狀態形狀固定 `[1, Hkv, W−1, hd]`（v3：`[1, 2, 127, 64]`）。每一步把新的 K/V 接在後面
  （W−1+T 個）算 attention，再留下最後 W−1 個當新狀態（位移緩衝；`onnx_export._local_attention`）。
  一開始還沒填滿的位置用位置遮罩擋掉（`_local_mask`：位置 < 0、距離 ≥ W、因果），所以局部狀態不用清空。
- **全域層照舊**：concat 是串接，shared 是 `GroupQueryAttention` 就地寫入 M 長的緩衝。
- **三張圖都支援**：`kv="concat"`、`kv="shared"`（model.onnx，prefill 一次多個 token 也對），以及單 token 的
  `decode.onnx`（`NSDecodeStep`）。有局部層的 concat 圖多一個 `total_len` 輸入（語意和 shared 相同），
  因為局部層的 KV 長度不再等於上下文長度。
- **decode 圖的 RoPE**：局部層用 `com.microsoft::RotaryEmbedding`（q、k 各一個節點）。照模型原本的寫法
  （切片、rotate_half、串接），每層要 18 個節點。全域層仍交給 GQA 旋轉。ORT 1.31 實測，4D 輸入、
  partial rotary 都和 `apply_partial_rope` 一致（誤差約 1e-7）。
- **`ns_export.json`**：每個狀態的 `shape` 有 -1／-2 的，是會長大的全域 KV；沒有負數的是固定大小（局部 KV、
  Canon、Engram）。局部 KV 另外有 `window`；最上層多了 `layer_windows`（每層的視窗，0＝全域）和 `inputs`。
  `format` 仍是 `ns-onnx/1`，沒有視窗的模型只多這幾個欄位，其餘不變。
- **執行端**（`src/nslm/runtime/engine.py`）：
  - `OrtEngine` 照形狀分辨：只有全域 KV 配 M 長的緩衝並就地更新；局部 KV 和 Canon／Engram 一起當小狀態
    （兩組緩衝輪流）。concat 圖有 `total_len` 就餵。
  - 局部 KV 丟掉了視窗以外的位置，所以這種匯出 **不能任意截斷**（`can_truncate=False`），session 會改用
    前綴快照還原（原本給 Canon／Engram 模型用的路徑）。快照還原是精確的。
  - `measure.py`（開發板量測）也照形狀分辨，concat 圖會餵 `total_len`。
- **PyTorch 執行端**：`TorchEngine` 的局部層 KV 仍整段保留（`NSOnnxStep(window_kv=False)`，注意力由 NSAttention
  套帶狀遮罩），所以仍可以截斷。
- **修正 `GraphTorchEngine`**（CUDA，WebUI 的預設引擎；v3 沒有 Canon／Engram，所以會被選到）：原本局部層的結果
  是錯的。NSAttention 的帶狀遮罩假設 query 在 KV 的最後 T 個位置，但這個引擎的 KV 是整塊 max_len 的緩衝；
  小模型實測誤差 0.10，修正後 < 1e-3。現在局部層由引擎自己套「距離 < W」的遮罩（`attn_impl`）。
- `modeling_ns.py` 沒有改（伺服器的訓練在用）。

## 2. 正確性

- 小模型（4 層、`attn_window=4`、`global_every=2`；有和沒有 Canon／Engram；也測了全部都是局部層、沒有全域層的情況）：
  prefill 比視窗長，接著分段 prefill（段長比視窗長），再逐 token 解碼到視窗的 3 倍以上。concat 和 shared 的
  ORT logits 和 PyTorch 整段算的誤差都 < 1e-4（`tests/test_onnx_export.py`）。
- decode 圖（fp32／int8、GQA 旋轉與查表旋轉）：每一步的 logits 和所有狀態都等於 model.onnx（fp32 < 1e-5、
  int8 < 1e-3）；OrtEngine 用 decode 圖對 PyTorch < 1e-4。局部 KV 的大小固定 W−1，快照還原後接著餵結果相同
  （`tests/test_decode_graph.py`）。
- 執行端：OrtEngine（concat／shared）、TorchEngine、GraphTorchEngine（CUDA）都對 PyTorch 整段算；兩個 PyTorch 引擎
  截斷後重餵也對（`tests/test_runtime.py`）。
- **90M v3 形狀**（隨機權重，fp32 shared＋decode 圖，上下文 340 > 視窗 128）：prefill 段長 64 和 200
  （比視窗長）的最大 |Δlogit| 分別是 4.7e-6 和 4.5e-6（logit 最大值約 5）。

## 3. 90M v2 對 v3：KV 記憶體

狀態（fp32）＝會長大的 KV × 上下文長度＋固定大小的狀態 × 2（兩組輪流）。由 `ns_export.json` 算：

| 上下文 | v2（24 層全域） | v3（6 全域＋18 局部） | 減少 |
|---|---|---|---|
| 每個 token | 24 KiB | 6 KiB（另有固定 4.5 MiB） | −75% |
| 2,048 | 48 MiB | 16.5 MiB | −66% |
| 4,096 | 96 MiB | 28.5 MiB | −70% |
| 8,192 | 192 MiB | 52.5 MiB | −73% |
| 32,768 | 768 MiB | 196.5 MiB | −74% |

實測（decode 緩衝 8,192，`measure.py` 量到上下文 8,000 之後）：峰值 RSS v2 508 MiB、v3 379–382 MiB；
載入後 RSS 兩者都約 220 MiB。檔案大小相同（int8 model.onnx 151 MiB；decode.onnx 152 MiB）。

## 4. 90M v2 對 v3：解碼速度（桌機 CPU）

環境：i9-13900K、Windows、ORT 1.31.0、int8（`quantize_dynamic`）、shared KV＋decode 圖（緩衝 8,192）、隨機權重。
量法：`scripts/deploy/rk3399_bench/measure.py`（每個模型獨立子程序、prefill 每段 64、每個上下文解碼 64 步，
取每步延遲的中位數，2 輪取較好的一輪）。
匯出指令：`export_models.py --variants nslm-2-90m-v2 nslm-2-90m-v3 --formats int8 --kv shared --decode-max-len 8192`。

decode tok/s（2 執行緒）：

| 上下文 | v2 | v3 | v3／v2 |
|---|---|---|---|
| 128 | 259 | 217 | 0.84 |
| 1,024 | 173 | 193 | 1.12 |
| 4,096 | 86 | 150 | 1.75 |
| 8,000 | 51 | 113 | 2.19 |

- 另外兩組（同一天、只量 128／1,024／4,096）：spin 開、2 執行緒：v2 316／195／90，v3 261／232／167
  （0.83／1.19／1.85）；spin 開、1 執行緒：v2 269／151／60，v3 236／201／132（0.88／1.33／2.20）。
- 桌機的波動不小：同一個 v2 在兩次完整量測裡，128 分別是 286 和 259。看比例比看絕對值可靠。
- prefill（tok/s，每段 64）：64 個 token v2 2,941、v3 2,558（−13%）；512 個 token 兩者約 2,530，相同。
- **短上下文 v3 慢 12–17%**，到 1,024 就反過來快 12–33%（交叉點在 128 和 1,024 之間，中間沒有量）；
  聊天時系統提示＋角色卡＋前幾輪對話通常就有好幾百個 token。
  拆開來看（ORT profiling，上下文 128，有 profiling 本身的開銷）：v2 的 24 個 GQA 一共約 0.74 ms（每層約 31 µs）；
  v3 的 18 個局部層一共約 1.8 ms（每層約 100 µs）。最大的是 KV 位移的 Slice＋Concat（約 0.8 ms，每層 4 次 64 KB
  的複製），其次是 attention 的 FusedMatMul／Where／Softmax／MatMul（約 0.75 ms），RoPE 約 0.28 ms。
- 局部層的 RoPE 改用一個節點後，ORT 優化後的 decode 圖從 1,234 降到 942 個節點（v2 是 774；局部層每層 48 個、
  全域層 39 個）。桌機上速度沒有差別（128：221 → 217，在波動內），但開發板的 decode 主要卡在每個節點的固定開銷
  （`rk3399_components.md`），在那裡應該有用。這要等實測。

## 5. 開發板（RK3399）實測（2026-11-21 16:31–16:50）

環境：Tinker Board 2S，A72 限頻 1.8 GHz，`taskset -c 4,5`、2 執行緒、spinning 開，ORT 1.31.1，int8、shared KV＋decode 圖（緩衝 8,192），
隨機權重。兩個模型各兩輪（第二輪順序相反），每個模型開始前等 CPU 降到 55°C 以下，取較好的一輪；兩輪相差都在 2% 以內。
量測時開發板上沒有其他負載。

```bash
taskset -c 4,5 python3 measure.py --threads 2 --rounds 2 --spin --decode 64 --contexts 128 1024 4096 8000 --max-len 8192 --tag board
```

decode tok/s（每步延遲的中位數；括號是 p95 延遲）：

| 上下文 | v2（24 層全域） | v3（局部:全域 3:1） | v3／v2 |
|---|---|---|---|
| 128 | 35.8（28.5 ms） | 32.4（31.1 ms） | 0.90 |
| 1,024 | 24.6（43.5 ms） | 29.2（35.0 ms） | 1.19 |
| 4,096 | 11.9（111 ms） | 21.8（52 ms） | 1.83 |
| 8,000 | 7.2（192 ms） | 16.9（72 ms） | 2.34 |

- **記憶體**：峰值 RSS v2 526 MiB、v3 402 MiB（−24%，量到上下文 8,000）；載入後兩者都約 214 MiB，檔案大小相同。
- **prefill**（每段 64）：v2 141 tok/s、v3 150–153 tok/s（v3 快 6–8%；桌機上反而慢 13%）。
- **和桌機比**：比例幾乎一樣（桌機 0.84／1.12／1.75／2.19），開發板上 v3 在每個長度都稍微更有利。
  短上下文慢 10%，交叉點在 128 和 1,024 之間；聊天時系統提示＋角色卡通常就有好幾百 token。
- **和 archbench 比**（簡化的 concat 匯出，同一塊板子）：NSLM-2 28.9／17.9／8.6、3:1 28.5／24.8／17.5（128／1K／4K）。
  這次兩個都比較快（v2 用 GQA 就地更新、兩者都用 decode 靜態圖）；4K 的倍數 1.83 比 archbench 的 2.0 小一點，
  128 從打平變成慢 10%，和第 4 節的預期一致（局部層的 KV 位移與 attention 是小運算，每個節點有固定開銷）。
- 板子溫度最高到 78°C，沒有重開。

## 6. 真的權重：Base2 第 3,500 步在開發板上的端到端核對（2026-11-21 17:57–18:06）

用訓練中的 `NSLM-2-90M-Base2` 第 3,500 步（約 4.6 億 token，全部的 3%）確認「訓練 → 匯出 → 開發板」整條路徑的輸出正確。
- 權重：訓練中的 `models/NSLM-2-90M-Base2/ckpt-0003500`。
- 匯出：`export_onnx.py --quant int8 --kv shared --decode-max-len 4096` → 同一個資料夾的 `onnx-int8\`。
  注意：`--model` 直接給存檔點資料夾時，輸出會放在它的**上一層**（給訓練資料夾裡的 `ckpt-*` 用的設計），要用 `--out` 指定。
- 核對：開發板只需要 numpy、onnxruntime、tokenizers，執行端用 `src/nslm/runtime/engine.py` 的 `OrtEngine`。
- 文章：維基 part-00000（v1 的保留檔，Base2 打包時排除）裡的「自由軟體運動」，前 900 個 token 逐字餵。

| 比較 | 下一個 token 的 argmax 一致 | 128 之後 | \|Δlog p\| 平均／最大 | 貪婪續寫相同 |
|---|---|---|---|---|
| 桌機 int8 ONNX vs PyTorch fp32 | 97.7% | 97.5% | 0.048／0.26 | 5/6 |
| 開發板 int8 ONNX vs PyTorch fp32 | 97.9% | 97.7% | 0.049／0.26 | 6/6 |
| 開發板 vs 桌機（同一個 int8 ONNX） | 98.9% | 98.8% | 0.030／0.22 | 5/6 |

- bpb：PyTorch fp32 1.3484、桌機 int8 1.3492、開發板 int8 1.3495（int8 多 0.08%）。128 之後（局部層只看視窗）的一致率和前面一樣，
  視窗的處理在三邊相同。
- 開發板速度：載入 10.2 秒，短上下文解碼 30.5–31.4 tok/s（第 5 節的隨機權重是 32.4），逐字餵 900 token 30 秒。
- 輸出內容：貪婪解碼會重複（「氣候宜人，氣候宜人…」），PyTorch 原版也一樣，是訓練初期的 base 模型的正常現象；
  用 WebUI 的取樣設定（溫度 0.8、top-p 0.9、重複懲罰 1.1）是通順的繁中段落，但事實常錯（「地球繞太陽一圈大約需要 30 秒」），
  日文還是亂的（日文只佔資料約 1.6%）。
- 

## 7. 全部程式適配新架構（2026-11-21 18:10–18:40）

逐一看過碰到模型結構、KV、匯出格式的程式（推論、評測、WebUI、開發板伺服器、量測工具、訓練）：

| 程式 | 狀況 |
|---|---|
| `runtime/engine.py`（Ort／Torch／GraphTorch）、`onnx_export.py`、`export_onnx.py`、`measure.py`、`export_models.py` | 第 1–6 節已支援 |
| `inference.py`、`eval/runner.py`、`run_longchat.py`、`sample_base.py`、`long_context.py`、`scorer.py`、WebUI（`service.py`） | 都用 `load_engine` 或 `from_pretrained`，結構照 checkpoint 的 config.json，不用改；WebUI 的上下文照 DEFAULT_CTX 限制 |
| `chat.py`、`session.py`、`remote.py`、`nslm_server.py` | 依 `can_truncate` 改用快照還原或重送，不用改 |
| **`train/trainer.py`（SFT 的 `--init`）** | **有問題，已修**：模型照 SFT 的 YAML 建，Base2 的權重載得進去但結構變成全 attention、rope_theta 1e6，不會報錯。改成照 checkpoint 的 config.json（`inherit_architecture`），改到的欄位寫進 log |
| `memprofile.py` | 已修：餵 concat 圖的 `total_len` |
| `ns_onnx_bench.py` | 11-11 的舊量測，自己匯出固定的幾個舊變體，不會碰到新架構，沒改 |

- **測試**：全部測試通過（含 CUDA）。int8 的 KV 比對容許少數元素差一格（動態量化在不同 CPU 上的捨入可能跳一格），fp32 的比對維持嚴格。

## 8. 還沒做／之後

- **可能的加速**：局部 KV 改成環狀緩衝（ScatterElements 寫一列取代 Concat＋Slice），如果能就地更新，
  每層可以省 4 次 64 KB 的複製。要處理 prefill 時「attention 讀舊狀態」和「寫新狀態」的順序（同一塊緩衝），
  所以這次沒做。
- GPU 的 `GraphTorchEngine` 局部層的 KV 仍是整塊 max_len（只修正確性，沒有省記憶體）；PC 上記憶體不是問題。
