# models/

tokenizer 與模型。只有 `tokenizer/` 和本說明會進 git；訓練出來的權重請到 Hugging Face 下載，或自己訓練。

| 路徑 | 內容 |
|---|---|
| `tokenizer/bbpe32k-zh3/` | tokenizer：繁中優化的 32k byte-level BPE，內含 `nslm-chat/1.1` chat template |
| `<名稱>/ckpt-XXXXXXX/` | `train.py` 的輸出：`model.safetensors`、`config.json`，以及續訓用的 `trainer_state.pt` |
| `<名稱>/onnx-int8/` | `scripts/deploy/export_onnx.py` 的輸出：部署用 ONNX、`ns_export.json`、tokenizer |
| `g2/` | 架構消融實驗（`scripts/eval/g2_ablation.py`）的各組 |
| `NSLM-2-90M-Base`／`NSLM-2-90M` | 邊緣版的預訓練與 SFT 輸出（`python train.py` 的預設） |

- 訓練預設輸出：nslm-2 系列是 `models/NSLM-2-<參數量>-Base`（預訓練）／`models/NSLM-2-<參數量>`（SFT）；其他架構是 `models/<模型>-<組合>`。舊版 NS-LM-1.x／2.0 的權重留在舊資料夾。
- 完成的 checkpoint 資料夾裡有一個內容為 `final` 的 `KEEP` 檔。
- `inference.py --model` 可以直接給訓練輸出資料夾，會自動挑 final 或最新的 checkpoint。
