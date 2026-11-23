# RK3399 測速工具

用**隨機權重**的 ONNX 模型量 Tinker Board 2S 的記憶體與速度。推論速度只和形狀有關、跟權重數值無關，所以訓練前就能決定規模與保留哪些元件。

## 1. 桌機：匯出模型

在倉庫根目錄執行：

```powershell
# G2 消融組 A0–A6（int8、共享 KV 緩衝），用來量每個 NS 元件的 decode 成本
python scripts/deploy/rk3399_bench/export_models.py --out models/rk3399_bench --variants A0 A1 A2 A3 A4 A5 A6 --kv shared
# 追加：A0 的 concat KV 版本（只用標準運算），比較兩種 KV 格式
python scripts/deploy/rk3399_bench/export_models.py --out models/rk3399_bench --variants A0 --kv concat
# 規模對照（舊版量測）：ns-s、ns-s-plain、ns-m、ns-m-plain，可加 --formats q4 int8
```

每個模型一個資料夾，命名為 `<變體>-<格式>-<kv>`，裡面有 `model.onnx`(+`.data`) 與 `ns_export.json`。另外會產生 `manifest.json`，並複製 `measure.py`、`memprofile.py`、本說明。

shared KV 預設還會匯出 `decode.onnx`(+`.data`)：單 token decode 專用的靜態圖（batch 1、長度 1、KV 緩衝固定 2,048），
ORT 每步執行的節點少 2.5–4 倍。`--decode-max-len 0` 不匯出。embedding 與 Engram 表在 `ns_export.json` 的
`shared_initializers` 裡，執行端只讀一份給兩個 session 共用。

## 2. 複製到板子

```bash
scp -r models/rk3399_bench <使用者>@<開發板位址>:~/
```

板子的磁碟空間有限（14 GB，量測時剩不到 1 GB）。量完記得刪掉模型資料夾，結果檔留著。

## 3. 板子：準備環境

需要 **onnxruntime ≥ 1.20**：共享 KV 用到 CPU 版的 `GroupQueryAttention`；q4 模型用到 `GatherBlockQuantized`。板子內建 Python 太舊時，用 uv 裝一份獨立的 Python：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv -p 3.12 ~/ort-venv
. ~/ort-venv/bin/activate
uv pip install "onnxruntime>=1.20" numpy psutil
```

量測時關掉其他程式，並且只用 2 個執行緒：6 執行緒全核負載曾讓板子自行重開機。

## 4. 板子：量測

```bash
cd ~/rk3399_bench_v2
taskset -c 4,5 python3 measure.py --threads 2 --rounds 2 --tag chunk64          # 只用兩顆 A72（cpu4、cpu5）
taskset -c 4,5 python3 measure.py --threads 2 --rounds 1 --prefill-chunk 0 --tag oneshot --only A0-int8-shared   # 一次 prefill 整段，比較峰值記憶體
taskset -c 4,5 python3 measure.py --threads 2 --rounds 2 --spin --decode-graph both --tag static   # decode 靜態圖前後對照
```

- 每個模型在獨立子程序量，避免互相影響記憶體。
- KV 格式讀 `ns_export.json`：
  - `shared`：用 IOBinding 綁同一塊預配置緩衝。
  - `concat`：舊匯出沒有這個檔，也是 concat。
- prefill 預設每段 64 token（`--prefill-chunk`）。
- decode 靜態圖：有 `decode.onnx` 就用（`--decode-graph auto`）；`off` 不用；`both` 每個模型兩種都量，
  不用的那組名稱加上 `+nodecode`，在同一輪裡交錯量，前後比較不受溫度與順序影響。
- 每個模型量：
  - 載入後常駐記憶體、峰值 RSS（VmHWM）。
  - prefill 64／512 token 的速度。
  - 已快取 128／1,024 token 時的 decode 速度（每步延遲的中位數）與 p95。
- `--rounds 2`：第二輪反向順序，取較好的一輪；每個模型開始前等 CPU 降到 55°C 以下。

結果寫在 `results_<主機名>_t<執行緒>_<tag>.json` 與 `.md`，把這些檔案傳回來即可。

## 判讀

- G2 的保留條件之一：元件讓 decode 慢不超過 5%。A1–A5 各自和 A0 比，A6 是全部加起來的成本。
- NS-M decode < 8 tok/s，或 60 token 增量 prefill > 2 秒，主線就改成 NS-S。
