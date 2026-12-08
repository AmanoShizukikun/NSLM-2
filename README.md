# NSLM-2

[![GitHub Repo stars](https://img.shields.io/github/stars/AmanoShizukikun/NSLM-2?style=social)](https://github.com/AmanoShizukikun/NSLM-2/stargazers)
[![GitHub last commit](https://img.shields.io/github/last-commit/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/commits/main)
[![GitHub release](https://img.shields.io/github/v/release/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/releases)

\[ 中文 | [English](assets/docs/README_en.md) | [日本語](assets/docs/README_jp.md) \]

> [!TIP]
> **不用安裝，直接在瀏覽器試玩：[和長門櫻聊天](https://amanoshizukikun.github.io/apps/sakura-chat/)**
>
> 第一次會把 NSLM-2-90M-1206（fp16，約 190 MB）下載到瀏覽器，之後就在你的裝置上執行：支援 WebGPU 就用顯示卡，不支援就用 CPU。對話、記憶與提醒只存在這個瀏覽器；用到網路搜尋時才會連維基百科。

## 簡介
**NSLM-2**（Nagato Sakura Language Model 2，長門櫻語言模型第 2 代）是從零訓練的小型語言模型，以及它的訓練管線、推理端與聊天介面。模型專注在**繁體中文（台灣）的角色扮演與陪伴聊天**，也兼顧英文與日文；9 千萬參數，量化後可以在 2 GB 記憶體的開發板上即時對話。

「長門櫻計畫」的目標是打造一個萬能的女僕，NSLM-2 是她自己的語言模型：架構、tokenizer、聊天協定、資料與評測都在這個倉庫裡，單人就能掌控整條流程。

- **自有架構**：pre-norm decoder-only Transformer，每個元件都能單獨開關，用消融實驗決定去留。
- **在邊緣裝置上跑**：部署格式是 ONNX Runtime int8，RK3399 開發板（2 顆 A72）每秒約 28 token。
- **自己的 tokenizer 與聊天協定**：32k byte-level BPE（繁中優化）＋`nslm-chat/1.1`（角色卡、思考、動作、表情、記憶工具、推理強度）。
- **同一套介面，四種用法**：桌面 WebUI、開發板推理伺服器的網頁、Windows 桌面應用程式、Android 應用程式。

## 公告
- **正式版對話模型 NSLM-2-90M-1206 已公開**（2026-12-06）：[safetensors](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206)、[GGUF](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-GGUF)、[ONNX](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-ONNX)。支援角色扮演、自適應思考（推理強度 低／中／高／最高），以及「思考 → 呼叫工具 → 看結果再想 → 回覆」的工具呼叫；應用程式與 WebUI 的「模型下載」可以直接下載。
- 9 千萬參數的限制：**事實常答錯**（就算查到正確的維基百科條目也可能讀錯），不要拿來查資料；只靠模型時安全關鍵題通過 81%，公開部署請用這個倉庫的執行端（應用程式、WebUI、推理伺服器都內建防護，加上防護後 100%）。評測與限制見[模型卡](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206)。
- 預訓練模型 **NSLM-2-90M-Base**（局部:全域注意力＋Muon）也公開在 [Hugging Face](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-Base)（只做過預訓練，不是對話模型）。
- 舊版（v1 架構，NS-LM 1.x）在 [Nagato-Sakura-Language-Model](https://github.com/AmanoShizukikun/Nagato-Sakura-Language-Model)，兩邊的模型不相容。

## 近期變動
### 2.0.0 (2026 年 12 月 6 日)
![preview](assets/preview/2.0.0-dev.jpg)
### 重要變更
- 【重大】第一個公開的對話模型 NSLM-2-90M-1206，Hugging Face 分 safetensors、GGUF、ONNX 三個倉庫。
- 【重大】應用程式可以在裝置上直接推理，不用伺服器：ONNX（CPU，手機也能跑）、GGUF（Windows 用 llama.cpp，CPU、獨顯、內顯隨時切換）、PyTorch safetensors（手機用 candle，電腦先轉成 GGUF）。
- 【重大】工具呼叫（工具表 v4）：時間、計算、提醒、記憶檔、網路搜尋、知識庫；有風險的工具先問再做，另有斜線指令與 @ 來源。
### 新增功能
- 【新增】應用程式與 WebUI 的「模型下載」：內建 Hugging Face 上的模型清單，可續傳、逐檔比對 SHA-256。
- 【新增】llama.cpp 的 nslm 架構（`apps/nslm-app/llama/nslm.patch`、`scripts/build-llama.ps1`）與 GGUF 匯出（`scripts/deploy/export_gguf.py`）；WebUI 有 GGUF 時可以用內建顯示卡（Vulkan）。
- 【新增】推理伺服器的網頁也有工具流程（`/nslm/chat`）。
- 【新增】應用程式的語音與視訊通話（角色舞台）。
### 已知問題
- 事實常答錯；英文與日文明顯比中文弱。
- Android 沒有 llama.cpp，手機只能用 ONNX 與 safetensors。
- 英文與日文的說明文件比中文版簡略。

[所有發行版本](assets/docs/Changelog.md)

## 介面預覽
| 網頁（開發板推理伺服器） | Android 應用程式 |
|---|---|
| ![web](assets/samples/web_board.jpg) | <img src="assets/samples/app_android.png" width="260" /> |

## 模型架構
NSLM-2 是 **Pre-Norm Decoder-only Transformer**，針對「小模型＋邊緣裝置」做了取捨；採用與不採用的元件都有消融實驗（[g2_ablation.md](docs/experiments/g2_ablation.md)）。

| 組件 | 設計 | 說明 |
|---|---|---|
| 規模 | 24 層、寬度 512、FFN 1536 | 89.3M 參數，詞表 32,768 |
| 位置編碼 | RoPE | `rope_theta` 1e6 |
| 注意力 | **GQA**（8 頭／2 KV 頭）＋QK-Norm＋head-wise 閘門＋value residual | ONNX 用共享 KV 緩衝，decode 不重新配置快取 |
| 局部:全域注意力（NSLM-2-90M-Base） | 每 4 層 1 層全域，其餘只看最近 128 個 token | 參數量不變；開發板上 4K 上下文解碼快 1.8 倍（[local_global_onnx.md](docs/experiments/local_global_onnx.md)） |
| 詞嵌入 | Tied embedding | 輸入與輸出共用 |
| Tokenizer | 32k byte-level BPE（`bbpe32k-zh3`） | 繁中優化，內含 chat template |
| 聊天協定 | `nslm-chat/1.1` | 角色卡、思考、動作、表情、工具呼叫、推理強度 |
| 部署 | ONNX Runtime int8、GGUF（llama.cpp） | RK3399 實測見 [rk3399_board.md](docs/experiments/rk3399_board.md) |

不採用的：Canon、partial RoPE／NoPE、Engram。架構參考的論文列在 [papers_reading_list.md](docs/architecture/papers_reading_list.md)。

## 模型列表
命名方式：`<系列>-<參數量>`；預訓練模型加 `-Base`，正式版對話模型加發布日期（`-MMDD`），GGUF 與 ONNX 版再加 `-GGUF`、`-ONNX`。舊的預訓練基底與它微調出來的模型是 `-1112`。

| 模型名稱 | 模型類型 | 上下文長 | 模型規模 | 模型精度 | 狀態 |
|---|---|---|---|---|---|
| NSLM-2-90M-1206 | Chat | 65536 | 90M | FP32（safetensors）／F16、Q8_0（GGUF）／INT8、FP32（ONNX） | 正式版：[safetensors](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206)、[GGUF](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-GGUF)、[ONNX](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-ONNX) |
| NSLM-2-90M-Base | Base | 訓練視窗 32768 → 65536 | 90M | FP32（safetensors） | 已公開：[Hugging Face](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-Base) |
| NSLM-2-90M-1112 | Chat | 2048 | 90M | BF16／INT8（ONNX） | 舊版（以 Base-1112 微調），只供比較 |
| NSLM-2-90M-Base-1112 | Base | 2048 | 90M | BF16 | 舊版預訓練模型 |
| NSLM-2-300M | Chat（PC 版） | — | 300M | — | 開發中（`configs/model/nslm-2-300m.yaml`） |

舊版模型（v1 架構）：[NS-LM-1.6-50M-Base](https://huggingface.co/AmanoShizukikun/NS-LM-1.6-50M-Base)、[NS-LM-1.3-60M](https://huggingface.co/AmanoShizukikun/NS-LM-1.3-60M)。

## 快速開始
> [!NOTE]
> 只做推理的話，裝 Python、PyTorch（或只裝 ONNX Runtime）與 `requirements.txt` 的「核心」「ONNX」兩段就夠了；訓練才需要 NVIDIA 顯示卡。
### 環境設置
- **Python 3.11 以上**
  - 下載: https://www.python.org/downloads/windows/
- **PyTorch**
  - 下載: https://pytorch.org/
- NVIDIA GPU驅動程式
  - 下載: https://www.nvidia.com/zh-tw/geforce/drivers/
- NVIDIA CUDA Toolkit
  - 下載: https://developer.nvidia.com/cuda-toolkit
> [!TIP]
> 請按照當前 PyTorch 支援安裝對應的 CUDA 版本。

### 安裝倉庫
> [!IMPORTANT]
> 此為必要步驟。
```shell
git clone https://github.com/AmanoShizukikun/NSLM-2.git
cd NSLM-2
pip install -r requirements.txt
python -m pytest tests          # 確認環境正常
```

### 下載模型
```shell
hf download AmanoShizukikun/NSLM-2-90M-1206 --local-dir models/NSLM-2-90M-1206
```
也可以在 WebUI 的「設定 › 模型下載」或應用程式的「設定 › 模型下載」直接下載。

## Cli 推理
```shell
python inference.py --model models/NSLM-2-90M-1206                  # 互動聊天（或你自己訓練的模型資料夾）
python inference.py --model 你的模型資料夾路徑 --prompt "主人回來了～"    # 只回一句
python scripts/deploy/export_onnx.py --model 你的模型資料夾路徑          # 匯出 int8 ONNX → <模型>/onnx-int8
python inference.py --model 你的模型資料夾路徑/onnx-int8                 # 用 ONNX Runtime 推理
```
- `--model` 可以給 checkpoint 資料夾，或整個訓練輸出資料夾（自動挑 final 或最新的 checkpoint）。
- `--card` 讀角色卡（和 WebUI 同一種格式），另有 `--user-name`、`--system`、`--memory`、`--scene`。
- 互動模式的指令：`/reset` 清空對話、`/think` 切換思考、`/exit` 離開。

## Web 推理
### 桌面 WebUI（功能最完整）
```shell
python webui/app.py                              # 自動找 models/NSLM-2-*，開 http://127.0.0.1:7860
python webui/app.py --model 你的模型資料夾路徑     # 只載入指定的模型
python webui/app.py --host 0.0.0.0               # 讓區網其他裝置也能連
```
Windows 可以直接雙擊 `webui/start_webui.bat`。「設定 › 模型下載」可以直接從 Hugging Face 下載模型到 `models/`。版面像 Discord：左側對話列表（可收合成圖示列）、中間聊天、右側角色資料；有角色卡、自動記憶、設定集檢索、工具模式（實驗）、語音與視訊通話舞台、低效能模式。**推論端防護永遠開啟**（未成年保護、自傷求助資源）。詳細說明見 [webui/README.md](webui/README.md)。

### 推理伺服器（開發板或任何一台電腦）
```shell
python scripts/deploy/nslm_server.py --model 你的模型資料夾路徑/onnx-int8 --port 8080 --preload
```
- 純 Python 的 HTTP 伺服器＋ONNX Runtime，不需要 PyTorch；RK3399 上用 2 個執行緒。
- 開 `http://<位址>:8080/` 是精簡版的網頁介面（和桌面 WebUI 同一套樣式，沒有通話、工具、自動記憶）。
- API 相容 OpenAI 與 llama.cpp：`/v1/chat/completions`（SSE 串流）、`/v1/models`、`/completion`、`/props`、`/health`；`--api-key-file` 可以要求金鑰。
- 不載入模型看介面：`python scripts/deploy/preview_server_ui.py`（假模型，開 `http://127.0.0.1:8791`）。

## 應用程式（Windows／Android）
`apps/nslm-app` 是 Tauri 2 應用程式：核心是 Rust，介面沿用上面的網頁前端，同一份程式出 Windows 的 `.exe` 與 Android 的 `.apk`。可以在裝置上直接推理（ONNX、GGUF、safetensors），也可以連上面的推理伺服器；「設定 › 模型下載」直接從 Hugging Face 下載模型；另有語音與視訊通話。建置方法見 [apps/nslm-app/README.md](apps/nslm-app/README.md)。

## 進行模型訓練
```shell
# 1. 準備資料：把語料的位置填進 configs/data/pretrain_example.yaml，打包成 token
python scripts/data/pack_pretrain.py --config pretrain_example --workers 12   # → data/pre-train/packed/

# 2. 預訓練
python train.py                                                # → models/NSLM-2-90M-Base
python train.py --list                                         # 列出所有設定
python train.py --dry-run                                      # 只印實際使用的設定

# 3. 對話微調（SFT）：需要自己準備打包好的對話資料與對應的混合設定
python train.py --preset sft --init models/NSLM-2-90M-Base --data 你的混合設定
```
對話資料的生成與篩選管線沒有放在這個倉庫；對話樣本的格式由聊天協定 `nslm-chat/1.1` 決定（`src/nslm/protocol/`）。
> [!TIP]
> 中斷後執行同一個指令就會從最新的 checkpoint 續訓；想暫時讓出 GPU，在輸出資料夾放一個名為 `PAUSE` 的空檔案。`--set` 可以覆寫任何欄位，例如 `--set train.optimizer.lr=0.002`。

## 評測
```shell
python scripts/eval/run_eval.py --model 你的模型資料夾路徑                  # 每題抽樣 5 次（--samples）
python scripts/eval/compare.py --a 舊版/results.jsonl --b 新版/results.jsonl --names r3 r4   # 配對比較（95% 信賴區間）
```
評測原則：每題多次抽樣、看信賴區間、和前一版配對比較，只跑一次不下結論。題目格式見 [src/nslm/eval/cases/README.md](src/nslm/eval/cases/README.md)。

## 專案結構
```
NSLM-2/
├── train.py / inference.py   訓練與命令列推理的入口
├── src/nslm/                 主程式套件：modeling（架構、ONNX 匯出）、train（訓練器）、data（打包與資料集）、
│                             protocol（nslm-chat/1.1）、runtime（推理引擎、對話、記憶、防護）、tokenizer、eval
├── configs/                  設定檔：model／train／data
├── scripts/                  命令列工具：data（語料打包、tokenizer 訓練）、eval（評測）、deploy（ONNX 匯出、推理伺服器）
├── webui/                    桌面 WebUI（Flask＋純 JavaScript）
├── apps/nslm-app/            Windows／Android 應用程式（Tauri 2＋Rust）
├── tests/                    測試（pytest）
├── assets/                   資產：brand（LOGO、頭像）、preview（版本預覽圖）、samples（畫面截圖）、docs（其他語言的說明、更新記錄）
├── docs/                     架構設計（architecture/）與實驗結果（experiments/），見 docs/README.md
├── data/                     訓練資料（只在本機，不進 git）
└── models/                   tokenizer 與訓練輸出（只有 tokenizer 進 git），見 models/README.md
```

## 文件
- [架構設計](docs/README.md#架構設計)：架構與證據、tokenizer 與對話模板、量化與推理、記憶系統、工具引擎、角色卡規格。
- [實驗結果](docs/README.md#實驗結果)：架構比較（archbench）、消融實驗、tokenizer 比較、局部:全域注意力、RK3399 實機量測。
- [更新記錄](assets/docs/Changelog.md)

## 待辦事項
- [ ] **高優先度：**
  - [x] 新的預訓練模型 NSLM-2-90M-Base。
  - [x] 在 Hugging Face 公開 NSLM-2-90M-Base 的權重。
  - [x] 用新的預訓練模型與篩選過的高品質資料做對話版。
  - [x] 公開對話版的權重（NSLM-2-90M-1206）。
  - [ ] 提高事實正確性（回覆只根據工具查到的結果）。
  - [x] 開發板推理伺服器與網頁介面。
  - [x] Windows／Android 應用程式。

- [ ] **功能:**
  - 應用程式
    - [x] 裝置上直接推理（不連伺服器）。
    - [x] 模型下載頁（Hugging Face）。
    - [x] 語音通話、視訊通話（Live2D／3D 角色控制）。
    - [ ] Android 的 llama.cpp（GGUF）。
  - 文件
    - [ ] 英文、日文說明文件更新。

## 致謝
特別感謝以下項目和貢獻者：

### 項目
- [PyTorch](https://github.com/pytorch/pytorch)
- [transformers](https://github.com/huggingface/transformers)
- [tokenizers](https://github.com/huggingface/tokenizers)
- [onnxruntime](https://github.com/microsoft/onnxruntime)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Tauri](https://github.com/tauri-apps/tauri)
- [OpenCC](https://github.com/BYVoid/OpenCC)
- [Qwen](https://github.com/QwenLM/Qwen3)

### 貢獻者
<a href="https://github.com/AmanoShizukikun/NSLM-2/graphs/contributors" target="_blank">
  <img src="https://contrib.rocks/image?repo=AmanoShizukikun/NSLM-2" />
</a>

## 授權
程式碼採用 Apache-2.0（見 [LICENSE](LICENSE)）。
