# models/

tokenizer 與模型。只有 `tokenizer/` 和本說明會進 git；訓練出來的權重請到 Hugging Face 下載，或自己訓練。

| 路徑 | 內容 |
|---|---|
| `tokenizer/bbpe32k-zh3/` | tokenizer：繁中優化的 32k byte-level BPE，內含 `nslm-chat/1.1` chat template |
| `<名稱>/ckpt-XXXXXXX/` | `train.py` 的輸出：`model.safetensors`、`config.json`，以及續訓用的 `trainer_state.pt` |
| `<名稱>/onnx-int8/` | `scripts/deploy/export_onnx.py` 的輸出：部署用 ONNX、`ns_export.json`、tokenizer |
| `g2/` | 架構消融實驗（`scripts/eval/g2_ablation.py`）的各組 |
| `NSLM-2-90M-Base` | 正式的預訓練模型（`python train.py` 的預設輸出） |
| `NSLM-2-90M-<MMDD>` | 正式版對話模型，名稱是發布日期（例如 `NSLM-2-90M-1206`，和 Hugging Face 上同名） |
| `<名稱>/model.safetensors`、`<名稱>/gguf/` | 從 Hugging Face 下載的模型（WebUI「設定 › 模型下載」會加上 `ns_import.json` 標記） |
| `NSLM-2-90M-<代號>` | 以目前的 `NSLM-2-90M-Base` 微調的實驗（例如 `NSLM-2-90M-r5`） |
| `NSLM-2-90M-Base-1112`／`NSLM-2-90M-1112-<代號>` | 舊的預訓練基底與它微調出來的模型（`r1` 是第一輪） |
| `NSLM-2-90M-Base-stage1`／`NSLM-2-90M-Base-step<步數>` | 目前基底的第一階段與中途 checkpoint |

- 訓練預設輸出：nslm-2 系列是 `models/NSLM-2-<參數量>-Base`（預訓練）／`models/NSLM-2-<參數量>`（SFT）；其他架構是 `models/<模型>-<組合>`。舊版 NS-LM-1.x／2.0 的權重留在舊資料夾。
- 完成的 checkpoint 資料夾裡有一個內容為 `final` 的 `KEEP` 檔。
- 代號（`r5`、`r4b2`…）一旦用過就不再重用。某個實驗升為正式版時，資料夾改成發布日期的 `NSLM-2-90M-<MMDD>`，
  並寫一個 `release.json` 記下代號與基底；前一個正式版改回自己的代號。換基底時，舊基底與它的模型一起加上基底完成日期（例如 `-1112`）。
- `inference.py --model` 可以直接給訓練輸出資料夾，會自動挑 final 或最新的 checkpoint。
