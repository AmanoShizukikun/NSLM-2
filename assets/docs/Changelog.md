### 2.0.0 (2026 年 12 月 6 日)
### 重要變更
- 【重大】第一個公開的對話模型 NSLM-2-90M-1206，Hugging Face 分 safetensors、GGUF、ONNX 三個倉庫；預訓練模型 NSLM-2-90M-Base 同樣公開。
- 【重大】應用程式可以在裝置上直接推理，不用伺服器：ONNX（CPU，手機也能跑）、GGUF（Windows 用 llama.cpp，CPU、獨顯、內顯隨時切換）、PyTorch safetensors（手機用 candle，電腦先轉成 GGUF）。
- 【重大】工具呼叫（工具表 v4）：時間、計算、提醒、記憶檔、網路搜尋、知識庫；有風險的工具先問再做，另有斜線指令與 @ 來源。
### 新增功能
- 【新增】應用程式與 WebUI 的「模型下載」：內建 Hugging Face 上的模型清單（`apps/nslm-app/crates/nslm-core/data/models.json`），可續傳、逐檔比對 SHA-256。
- 【新增】llama.cpp 的 nslm 架構（`apps/nslm-app/llama/nslm.patch`、`scripts/build-llama.ps1`）與 GGUF 匯出（`scripts/deploy/export_gguf.py`）；WebUI 有 GGUF 時可以用內建顯示卡（Vulkan）。
- 【新增】推理伺服器的網頁也有工具流程（`/nslm/chat`）。
- 【新增】應用程式的語音與視訊通話（角色舞台）。
### 已知問題
- 事實常答錯；英文與日文明顯比中文弱。
- Android 沒有 llama.cpp，手機只能用 ONNX 與 safetensors。

### 2.0.0-dev (2026 年 11 月 23 日，研發中)
![preview](../preview/2.0.0-dev.jpg)

NSLM-2 就是下面 3.0.0-dev 那一條所說的 v3：2026-11-11 搬到獨立的倉庫並改名（模型 NS-Edge-S → NSLM-2-90M），版本從 2.0.0 重新算。
### 重要變更
- 【重大】倉庫獨立為 NSLM-2：`configs/`、`scripts/<data|eval|deploy>/`、`tests/` 移到根目錄；資產統一放 `assets/`（brand、preview、samples、docs），文件放 `docs/`（architecture、experiments）。
- 【重大】聊天協定升到 `nslm-chat/1.1`：角色卡、表情、工具呼叫（記憶搜尋與儲存）、成人模式開關（預設關閉）、推理強度。
- 【重大】開發板推理伺服器的網頁重寫成桌面 WebUI 的精簡版，樣式與圖檔和桌面端共用。
- 【重大】思考開關併入推理強度：關、低、中、高、最高。
### 新增功能
- 【新增】桌面 WebUI（`webui/`）：對話列表、角色卡、自動記憶、設定集檢索、工具模式（實驗）、通話舞台、低效能模式。
- 【新增】推理伺服器 `scripts/deploy/nslm_server.py`：純 Python＋ONNX Runtime，API 相容 OpenAI 與 llama.cpp，內建網頁介面。
- 【新增】NS-LM 應用程式（`apps/nslm-app`，Tauri 2＋Rust）：Windows 桌面版與 Android APK，第一階段連 NSLM 伺服器聊天。
- 【新增】推論端防護（`runtime/guard.py`）：未成年保護、自傷求助資源，永遠開啟。
- 【新增】嚴謹評測：每題多次抽樣、信賴區間、配對比較（`scripts/eval/compare.py`）。
- 【新增】Base2 架構：局部:全域 3:1 注意力（視窗 128），參數量不變，長上下文解碼更快。
- 【新增】側邊欄收合成圖示列；上下文用量圓環分段顯示（角色卡與系統指示、記憶、對話）。
- 【更新】新對話送出第一則訊息後才出現在對話列表。
### 已知問題
- 權重尚未公開；最新的對話模型（r4）只靠模型本身還達不到公開的安全門檻。
- 應用程式還不能在裝置上直接推理，語音與視訊通話只有桌面 WebUI 有。

### 3.0.0-dev（2026 年 11 月 8 日，研發中）
### 重要變更
- 【重大】v3 全面重寫：自有 NS 架構、tokenizer v3（bbpe32k-zh3）、`nslm-chat/1.0` 聊天協定。與 v1／v2 的模型不相容。
- 【重大】倉庫結構重整：程式在 `src/`（nslm 套件、configs、tests），工具在 `tools/`，文件在 `docs/`；根目錄只留 `train.py`、`inference.py`。
### 新增功能
- 【新增】`inference.py`：PyTorch 與 ONNX Runtime 共用同一個推論引擎；預設長門櫻角色卡；支援思考通道與多輪對話。
- 【新增】`train.py` 預設組合（pretrain／sft）、可隨時暫停、逐位元續訓；支援 fp16（T4）。
- 【新增】`scripts/deploy/export_onnx.py`：int8／4-bit 量化，並把 tokenizer 一起打包。
- 【新增】ONNX 共享 KV 緩衝（ORT GroupQueryAttention），decode 不再重新配置快取；prompt 分段 prefill；GQA 不再複製 K/V。
- 【新增】`scripts/deploy/rk3399_bench`：RK3399 實機量測（逐元件 decode 成本、峰值記憶體）。
### 已知問題
- v3 權重尚未訓練完成。

### 1.6.2 (2026 年 9 月 11 日)
![t2i](https://raw.githubusercontent.com/AmanoShizukikun/Nagato-Sakura-Language-Model/refs/heads/main/assets/preview/1.6.0.jpg)
### 重要變更
- N/A
### 新增功能
- 【新增】.parquet 檔案格式支援。
- 【更新】改進 PyTorch SDPA 前向傳播的運行效能。
- 【修復】BPE 清除空格的警告。
### 已知問題
- N/A

### 1.6.0 (2026 年 8 月 10 日)
![t2i](https://raw.githubusercontent.com/AmanoShizukikun/Nagato-Sakura-Language-Model/refs/heads/main/assets/preview/1.6.0.jpg)
### 重要變更
- 【重大】調整 tokenizer 新增加更多保底符號。
- 【重大】重構了模型架構現在的新模型在訓練、推理基本都有翻倍的性能提升。
### 新增功能
- 【新增】權重量化功能，支援原生INT8量化 (INT4目前尚未完成)。
- 【更新】改進 data_utils.py 的處理速度，提高資料的載入效率。
- 【更新】改進 kv_cache.py 顯著改善推理記憶體上升以及效率問題。
- 【更新】改進 train.py 的效率問題，並大幅降低訓練時的記憶體消耗。
- 【更新】改進 webui 頁面顯示效果，以及更多功能選項。
- 【更新】改進 tokenizer.py 的自由性，能更自由的選擇保底符號、字元。
- 【修復】ByteLevel token 124 與 UTF-8 後半 Continuation Byte 重疊產生亂碼的問題。
### 已知問題
- N/A

### 1.5.0 (2026 年 8 月 7 日)
### 重要變更
- N/A
### 新增功能
- 【修復】ByteLevel token 124 與 UTF-8 後半 Continuation Byte 重疊產生亂碼的問題。
### 已知問題
- N/A

### 1.4.0 (2026 年 5 月 15 日)
### 重要變更
- N/A
### 新增功能
- 【更新】改進 webui 頁面顯示效果，以及更多功能選項。
### 已知問題
- N/A

### 1.3.0 (2026 年 4 月 26 日)
### 重要變更
- 【重大】調整 tokenizer 新增加更多保底符號。
### 新增功能
- 【更新】改進 webui 頁面顯示效果，以及更多功能選項。
### 已知問題
- N/A

### 1.2.1 (2026 年 4 月 18 日)
### 重要變更
- 【重大】分詞器升級為 UTF-8 安全路徑：Byte-level BPE 訓練流程強化 `unk_token`/`byte_fallback` 與 Unicode 健檢。
### 新增功能
- 【新增】`src/tokenizer.py`：新增中英日符號與 emoji 的 round-trip 健檢，訓練後若出現 `�` 會直接失敗。
- 【新增】`train.py`：`--force_retrain_tokenizer` 現在要求搭配 `--no_resume`，避免新舊詞表混用。
- 【新增】`src/trainer.py`：checkpoint 恢復前新增 tokenizer hash、vocab、權重 shape 相容性檢查。
- 【新增】`src/data_utils.py`：pretokenize 快取簽名納入 tokenizer 設定，避免重用錯誤快取。
- 【新增】`inference.py`：載入 tokenizer 時加入 UTF-8 健檢警示。
### 已知問題
- 【錯誤】ByteLevel token 124 與 UTF-8 後半 Continuation Byte 重疊產生亂碼的問題。

### 1.2.0 (2026 年 4 月 17 日)
![t2i](https://raw.githubusercontent.com/AmanoShizukikun/Nagato-Sakura-Language-Model/refs/heads/main/assets/preview/1.2.0.jpg)
### 重要變更
- 【重大】首個公開版本。
### 新增功能
- 【新增】inference.py 新增臨時聊天模式。
- 【新增】inference.py 新增量化功能(由於參數過小不建議開啟)。
- 【修復】inference.py 額外輸入導致回復異常的錯誤。
- 【修復】train.py 輸出訊息會切斷進度條顯示的問題。
### 已知問題
- 【錯誤】ByteLevel token 124 與 UTF-8 後半 Continuation Byte 重疊產生亂碼的問題。