# NS-LM 應用程式（Windows 桌面版＋Android）

NS-LM／長門櫻聊天用的應用程式。Tauri 2：**核心是 Rust**（連線與串流、本機儲存、裝置上推理、模型下載），**介面沿用網頁前端**
（`scripts/deploy/nslm_server_ui.html`＋`webui/static/style.css`，和開發板的網頁、桌面 WebUI 同一套外觀）。
同一份程式出 Windows 的 `.exe` 與 Android 的 `.apk`。

模型可以在兩個地方跑（設定 › 連線與 API › 推理裝置）：

- **這台裝置**：不用網路也不用伺服器。Rust 把 Python 執行端（對話模板、串流解析、取樣、ONNX Runtime 引擎）移植過來，
  和 Python 版逐字比對過；模型從「設定 › 模型下載」下載或匯入。Windows 上有 GGUF 版的模型改用 llama.cpp，CPU、獨顯、內顯都能跑。
  訓練存下的 PyTorch 模型（`model.safetensors`）也能直接用：電腦上先轉成 GGUF 交給 llama.cpp，手機上用 candle 直接算。
- **伺服器**：連 NSLM 伺服器（`scripts/deploy/nslm_server.py`，開發板或任何一台跑它的電腦，例如 `http://192.168.0.10:8080`）。
  伺服器的 `/props` 回 `nslm_engine: true` 時，模型在伺服器上算（`/nslm/engine/*`），對話流程（工具、確認、記憶檔、提醒、
  自動整理）照樣在應用程式裡跑，和「這台裝置」同一條路；連一般 OpenAI 相容伺服器時只轉送 `/v1/chat/completions`，沒有工具。

推論端防護（未成年保護、自傷求助資源）：對話流程在應用程式裡跑時由 `nslm_core::guard` 負責，只轉送給一般伺服器時由伺服器負責；
每一則回覆都經過其中一個，沒有繞過的路。

## 結構

```
apps/nslm-app/
  crates/nslm-core/     Rust 核心（不依賴介面框架，有測試）
    src/server.rs         伺服器網址正規化、組端點
    src/sse.rs            Server-Sent Events 增量解析
    src/client.rs         /health、/props、/v1/models、/v1/chat/completions 串流
    src/store.rs          本機儲存（一個鍵一個檔、原子寫入、壞檔用備份救回）
    src/protocol/         nslm-chat/1.1：特殊 token、對話模板、串流解析（Python 版的移植）
    src/tokenizer.rs      分詞器（tokenizers＋onig，和 Python 同一套）
    src/sampling.rs       取樣＋NumPy 相容的亂數（同一個種子選到同樣的 token）
    src/guard.rs          推論端防護（安全底線；和 Python 版逐字比對）
    src/engine.rs、ort_engine.rs   推論引擎的介面與 ONNX Runtime 實作（共用 KV 緩衝、就地更新）
    src/gguf_engine.rs    llama.cpp 引擎（執行時載入 nslm-llama.dll；CPU、Vulkan 顯示卡）
    src/checkpoint.rs     PyTorch 模型的 config.json 與 model.safetensors（F32／F16／BF16）
    src/gguf_convert.rs   safetensors → GGUF（和 scripts/deploy/export_gguf.py 的輸出逐位元相同；轉好的放 models\.converted）
    src/candle_engine.rs  candle 引擎：直接讀 safetensors，CPU、F32（手機與沒有 llama.cpp 的電腦）
    src/remote_engine.rs  伺服器上的推理引擎（`/nslm/engine/*`；session 不見時重開並重送歷史）
    src/local.rs          裝置上的對話流程（收和伺服器同樣的請求、給同樣的結果）
    src/models.rs         模型清單、下載（可續傳、校驗 SHA-256）、刪除、匯入
    src/cpu.rs            處理器的大小核：預設的執行緒數、把推理的執行緒綁在大核上
    tests/parity.rs       和 Python 逐字比對（標準答案在 tests/fixtures/，由 scripts/gen_fixtures.py 產生）
    tests/engine.rs       對真的模型比對引擎與完整流程（要模型檔，預設不跑）
    tests/gguf.rs         llama.cpp 引擎對 fp32 ONNX 逐步比對（要模型檔與函式庫，預設不跑）
    tests/safetensors.rs  轉檔對 Python 的雜湊、candle 對 PyTorch 的 logits（tests/fixtures/tiny-safetensors*；真模型預設不跑）
    tests/models.rs       下載對測試裡的 Range 伺服器
    tests/client.rs       對假 HTTP 伺服器的整合測試＋連真伺服器的測試（預設不跑）
    tests/remote_engine.rs  對假推理伺服器測遠端引擎（重開、重送、上下文滿、斷線重試）
  src-tauri/            Tauri 外殼：把核心接成指令（store_*、api_get、chat_start／chat_cancel、local_*、models_*、save_export…）
    gen/android/          Android Studio 專案（tauri android init 產生；可以進版控）
      …/MainActivity.kt、NativeSpeech.kt   系統列邊距；通話用的系統語音合成與語音辨識
      …/NativeReminders.kt                 提醒的系統鬧鐘與通知（應用程式沒開著也會提醒）
  ui-src/host.js        介面和 Rust 之間的橋（window.NSLM_HOST）
  tests/*.test.mjs      前端模組的測試（角色舞台、通話字幕、房間裡的行為狀態機）：node --test apps/nslm-app/tests/
  scripts/sync-ui.mjs   產生 ui/：複製網頁前端、插入 host.js、打包 stage-assets/（建置時自動跑）
  scripts/stage-assets.mjs  準備角色舞台的模型檔與函式庫（放進 stage-assets/，不進版控）
  scripts/android_icons.py  從 LOGO 產生 Android 的啟動圖示（寫進 gen/android 的 res/）
  scripts/build-apk.ps1 建 APK（Windows 沒開「開發人員模式」也能建）
  scripts/build-llama.ps1  建 llama.cpp 的函式庫（llama.cpp b12986＋llama/nslm.patch）
  llama/nslm.patch      llama.cpp 的 nslm 架構與給應用程式用的 C 介面
  scripts/gen_fixtures.py   從 Python 執行端產生比對用的標準答案（改了 Python 那邊就要重跑）
  scripts/make_manifest.py  從 ONNX 匯出、PyTorch 模型或 GGUF 的資料夾產生模型清單（manifest.json）
  scripts/serve_models.py   本機的模型檔案伺服器（支援續傳；測試下載頁用）
  ui/                   產生的，不進版控、不要手改
```

**介面只有一份。** 要改畫面請改 `scripts/deploy/nslm_server_ui.html` 與 `webui/static/style.css`；那一頁的連線與儲存都經過
`HOST`（網頁版的預設實作在頁面開頭，應用程式用 `ui-src/host.js` 換掉），其餘程式兩邊完全一樣。
`tests/test_nslm_server.py` 會檢查這個接縫還在。

## 工具鏈

| 需要 | 版本（2026-11-23 用的） | 說明 |
|---|---|---|
| Rust | 1.100（stable-msvc） | `rustup target add aarch64-linux-android x86_64-linux-android`（Android 才要） |
| MSVC 建置工具 | VS 2026 的「使用 C++ 的桌面開發」 | Windows 版要 |
| WebView2 | Windows 11 內建 | 執行時要 |
| Node.js | 26 | 只用來跑 Tauri CLI（`npm install` 裝預編譯版）與 `sync-ui.mjs`，沒有打包工具 |
| JDK | Temurin 17 | Android 才要 |
| Android SDK | platform-tools、platform 36／37、build-tools、NDK 27.3 | Android 才要；平台與 build-tools 缺的 Gradle 會自己補 |
| Vulkan SDK | 1.4.363 | 建 llama.cpp 的顯示卡版才要（`build-llama.ps1`；CMake、Ninja 用 Visual Studio 附的） |

這些可以裝在任何資料夾、不必改系統 PATH：開一個 PowerShell，設好 `RUSTUP_HOME`／`CARGO_HOME`／`JAVA_HOME`／`ANDROID_HOME`／`NDK_HOME`
並把各自的 `bin` 加進這個視窗的 `PATH` 即可。編譯產物有好幾 GB，建議用 `CARGO_TARGET_DIR` 放到專案外面；
想讓電腦保持安靜可以用 `CARGO_BUILD_JOBS` 限制平行工作數。

## 建置與執行

都在 `apps/nslm-app/` 底下跑。第一次先 `npm install`。

```powershell
cargo test -p nslm-core
```

```powershell
npx tauri dev
```

```powershell
npx tauri build --no-bundle
```

- `cargo test -p nslm-core`：核心的測試（不用伺服器、不用模型）。
- `npx tauri dev`：開發用，改 Rust 會自動重編（介面改了要重開）。
- `npx tauri build --no-bundle`：發行版的 `nslm-app.exe`（在 `target\release\`）。拿掉 `--no-bundle` 會另外做 NSIS 安裝檔——
  第一次會從 GitHub 下載 NSIS（約 3 MB）。加 `--debug` 是除錯版。

Android：

```powershell
.\scripts\build-apk.ps1
```

產出 `src-tauri\gen\android\app\build\outputs\apk\universal\debug\app-universal-debug.apk`（arm64＋x86_64，約 63 MB；`-Targets aarch64` 只出手機用的）。
第一次會下載 Gradle 與相依套件（約 1 GB，位置由 `GRADLE_USER_HOME` 決定），要幾分鐘。
裝到手機或模擬器：`adb install -r <apk>`。

> Windows 上 `npx tauri android build` 要建立符號連結，沒開「開發人員模式」會失敗；`build-apk.ps1` 會自己偵測，
> 不能建連結時改成「Tauri 編譯 Rust → 複製函式庫 → Gradle」。開了開發人員模式就等同直接跑 Tauri CLI。

發行版 APK（`-Release`）需要簽章設定（keystore），還沒做。

## 在這台裝置上推理

- **模型**：應用程式資料夾的 `models\<名稱>\`，裡面是 `scripts/deploy/export_onnx.py` 的輸出（`kv: shared`）：
  `ns_export.json`、`model.onnx`＋`model.onnx.data`、`tokenizer.json`，選配 `decode.onnx`＋`.data`（單字生成比較快，多佔約 150 MB）、
  `capabilities.json`。用「設定 › 模型下載」下載或匯入；開發時環境變數 `NSLM_MODELS_DIR` 可以直接指到專案的 `models\`。
- **ONNX Runtime**（1.31，要和 `ort` 的版本對上）執行時才載入：
  - Windows：`onnxruntime.dll` 放在執行檔旁邊（或用 `NSLM_ORT_DYLIB` 指定路徑；開發時可以指到 Python 環境裡
    `site-packages\onnxruntime\capi\onnxruntime.dll`）。
  - Android：Gradle 相依 `com.microsoft.onnxruntime:onnxruntime-android` 帶的 `libonnxruntime.so`，會包進 APK。
- **GGUF（llama.cpp，Windows）**：CPU、獨顯、內顯都用同一個 GGUF 檔。模型資料夾裡有 `scripts/deploy/export_gguf.py` 的輸出
  （`<名稱>-Q8_0.gguf`，其次 `-F16`、`-BF16`、`model.gguf`）時用 llama.cpp 跑；沒有就用 ONNX（只能用 CPU）。
  兩種格式可以放在同一個 `models\<名稱>\`，選單上是同一個模型。
  - 函式庫：`scripts/build-llama.ps1` 拿 llama.cpp `b12986` 套上 `llama/nslm.patch`（`nslm` 架構與 C 介面 `nslm-llama.dll`）建出來，
    `nslm-llama.dll`、`llama.dll`、`ggml.dll`、`ggml-base.dll`、`ggml-cpu-*.dll`、`ggml-vulkan.dll` 放在執行檔旁邊（或用 `NSLM_LLAMA_DIR` 指定資料夾）。
    CPU 依處理器自動挑指令集；顯示卡走 Vulkan，NVIDIA、AMD、Intel 的獨顯與內顯都能用。建置要 Vulkan SDK（`VULKAN_SDK`），`-NoVulkan` 只出 CPU 版。
  - 模型選單的「推理裝置」列出 CPU 和每一張顯示卡，隨時切換、不用重開應用程式（切換時重新載入模型；換到顯示卡後第一則回覆會慢一兩秒）。
    選了顯示卡但模型沒有 GGUF 版會顯示原因。
  - 格式：預設 Q8_0（嵌入層兼輸出層留 F16，約 107 MiB），每一步的 top-1 和 PyTorch 一致約 98%；Q4_K_M、Q6_K 約 85%；int8 ONNX 約 77%
    （但在評測上，int8 的通過率只比 fp32 低約 1%：溫度 0.7 取樣時這些差異大多被抽樣的隨機性蓋過）。
    這麼小的模型不建議再往下量化。
  - 實測（i9-13900K 桌機，Q8_0，應用程式裡的生成速度）：CPU 約 217 tok/s、RTX 3070 約 290、UHD 770 內顯約 127；同一台用 int8 ONNX 約 194。
  - 比對測試：`tests/gguf.rs` 每一步都和 fp32 ONNX 比 logits。設好 `NSLM_LLAMA_DIR`、`NSLM_GGUF_MODEL`、`NSLM_GGUF_REFERENCE`（fp32 ONNX 資料夾）、
    `NSLM_ORT_DYLIB`、`NSLM_GGUF_DEVICES`（例如 `cpu,Vulkan0,Vulkan1`）後
    `cargo test -p nslm-core --test gguf -- --ignored --nocapture`：F32 在 CPU 上每一步都要一樣，其他格式與裝置 top-1 一致要 ≥ 90%。
  - Android 還沒有 llama.cpp 版，手機照舊用 ONNX。
- **PyTorch（safetensors）**：訓練存下的資料夾（`config.json`＋`model.safetensors`，F32／F16／BF16）加上 `tokenizer.json` 就能用，
  可以直接放進 `models\<名稱>\` 或用「從資料夾匯入」（匯入會寫一個 `ns_import.json`，之後才能從應用程式刪除）。
  同一個資料夾有 ONNX 或 GGUF 時優先用它們；`config.json` 用到 engram、canon 時不能載入。
  - 電腦（有 llama.cpp 的函式庫）：第一次載入時轉成 GGUF（`gguf_convert.rs`，和 `export_gguf.py` 的輸出逐位元相同；約 0.5–2 秒），
    放在 `models\.converted\<名稱>\`，原檔的大小或時間變了才重轉。精度在「設定 › 模型下載」選：F16（預設）、Q8_0、F32；
    換精度只重新載入用 safetensors 的模型，`.converted` 只留目前那一份。之後和 GGUF 模型一樣，CPU、獨顯、內顯都能跑。
    還需要 `nope_every`、部分 RoPE、elementwise gate 或不共用輸出層的模型（llama.cpp 的 nslm 架構不支援）改用 candle。
  - 手機與沒有 llama.cpp 的電腦：`candle_engine.rs`（candle 0.11，CPU、F32）直接讀 safetensors，不轉檔、不受精度設定影響。
    candle 的 Q8_0 運算在 ARM 上直接用 `sdot` 指令，手機與開發板的處理器沒有（會當掉），所以不用量化版。
  - 實測（i9-13900K，r7b 的 ckpt-0001220，應用程式裡的生成速度，tok/s）：llama.cpp CPU F16 約 193、Q8_0 約 283、F32 約 100；
    RTX 3070 F16／Q8_0 約 600–750；UHD 770 F16 約 159、Q8_0 約 138；candle（2 執行緒）約 71。溫度 0 時各種精度回答一字不差。
    手機（ZenFone 5Z，偵錯版 APK）candle 約 20 tok/s，同一個模型的 int8 ONNX 約 30。偵錯版也要快，所以 `Cargo.toml` 讓 candle 與 gemm
    在 dev 設定下用 opt-level 3、關掉 debug assertions（開著只有約 2 tok/s）。
  - 比對測試：`tests/safetensors.rs` 每次 `cargo test` 都跑兩個小模型（轉檔和 Python 的 GGUF 雜湊相同；candle 的 logits 和 PyTorch 差 < 2e-4，
    含分段預填、截斷、重設、部分 RoPE、nope、elementwise gate、不共用輸出層）；真模型（`-- --ignored`）比三種精度的雜湊與 25 步的前 8 名 logits。
    標準答案：`gen_fixtures.py --safetensors`（要 `gguf` 套件）。
- 運算執行緒預設 2 個（`NSLM_THREADS` 可以改）；桌面用 decode 圖，手機不用（少載入一份 embedding）。
- **和 Python 的比對**：`tests/parity.rs`（模板、分詞、解析、取樣、亂數、防護、用假引擎跑的完整流程）每次 `cargo test` 都跑；
  改了 Python 那邊的模板、解析、取樣或防護之後：

  ```powershell
  .venv/Scripts/python.exe apps/nslm-app/scripts/gen_fixtures.py
  ```

  再跑 `cargo test -p nslm-core`，不一樣就是 Rust 要跟著改。**防護的比對沒有全過，不可以發行裝置上推理。**
  對真的模型（要模型檔與 ONNX Runtime）：

  ```powershell
  $env:NSLM_ORT_DYLIB = "<onnxruntime.dll 的路徑>"; cargo test -p nslm-core --test engine -- --ignored --nocapture
  ```

### 速度與耗電

設定 › 連線與 API › 推理裝置 有兩檔：**速度優先**（預設；執行緒數自動——手機用大核、最多 4 個，桌面 2 個——加上執行緒忙等不睡眠）、
**省電**（2 個執行緒、不忙等）。手機的處理器是大小核混合，推理的執行緒會綁在大核上（`cpu.rs`）——
有一條被排到小核，整體就會被它拖慢。模型有 decode 圖（單字生成用的另一張圖，下載時可選）就會用。
應用程式開啟時會先在背景載入模型，第一則訊息不用等。環境變數 `NSLM_THREADS` 可以直接指定執行緒數（測試用）。

## 模型下載

「設定 › 模型下載」從一份清單（manifest.json）讀可以下載的模型，來源是 GitHub Releases 與 Hugging Face。
沒有填清單網址時用程式內建的 `crates/nslm-core/data/models.json`：Hugging Face 上的 NSLM-2-90M-1206（ONNX、GGUF、safetensors 三個倉庫）
與 NSLM-2-90M-Base。沒有 llama.cpp 的裝置（Android）不列 GGUF。WebUI 的「設定 › 模型下載」讀同一份清單。
清單由 `scripts/make_manifest.py` 產生（算每個檔的大小與 SHA-256；ONNX 匯出、PyTorch 模型與 GGUF 的資料夾都可以）：

```powershell
python apps/nslm-app/scripts/make_manifest.py --out manifest.json --github https://github.com/<擁有者>/<倉庫>/releases/download --huggingface https://huggingface.co/<擁有者>/<倉庫>/resolve/main --model models/<模型>/onnx-int8 --title "<顯示名稱>"
```

- 上傳時兩個來源都照 `<模型名稱>/<檔名>` 放（GitHub：一個模型一個 release，tag＝模型名稱）。
- 一個模型一個 Hugging Face 倉庫時加 `--id <模型名稱> --hf-repo <擁有者>/<倉庫>`（基底網址是 `https://huggingface.co`）。
  重新產生內建清單：`--out apps/nslm-app/crates/nslm-core/data/models.json`，`--model` 給和倉庫內容相同的資料夾。
- 清單的網址填在 設定 › 模型下載 › 來源（空白＝內建清單）；兩個來源的基底網址也可以在那裡改（例如鏡像站）。
- PyTorch 與 GGUF 模型下載完會加上 `ns_import.json`（記錄格式），之後能在這頁刪除與校驗。
- GGUF 的資料夾要有 `config.json`、`tokenizer.json` 和 `.gguf`；有好幾個 `.gguf` 時清單只列應用程式會載入的那個（Q8_0 優先）。
- 下載可續傳；每個檔比對 SHA-256，全部通過才算裝好；不符的檔不會留下來。
- 本機測試：`python apps/nslm-app/scripts/serve_models.py --root <資料夾>`（支援續傳、可限速）。

## 語音與視訊通話、角色舞台

標題列的電話／攝影機按鈕開通話（只有應用程式顯示）。語音通話用頭像，視訊通話用「設定 › 語音與視訊」選的舞台。
通話中下面那排的「調整」是快速選單（換舞台、模型、推理強度、朗讀），完整的設定從舞台右上的齒輪進。
回覆是一句一句邊生成邊念；她正在想或正在說的時候，點「打斷」、點舞台、按麥克風或直接送新訊息都能插話。
麥克風開著時也可以**用聲音打斷**：說「停」「停止」「等一下」「stop」這類短句（整句只有這幾個字才算，免得她自己的聲音誤觸）；設定裡可以關。

- **語音都在裝置上**，不經過伺服器。朗讀：Android 用系統的語音合成，Windows 用 WebView2 內建的語音。
  語音辨識：Android 用系統的語音辨識（按麥克風時才要求麥克風權限；系統的服務可能把聲音送到它的雲端，看手機設定）；
  **Windows 的語音辨識還沒接上**（通話時先用打字）。
  Android 上是系統的辨識服務自己開麥克風、一輪一輪聽：一輪「沒聽到聲音」結束後 60 ms 內再開下一輪，舞台一直留在「聆聽」，按鈕不動（系統的麥克風圖示與提示音會隨每一輪開關）。
  試過但這支手機（Android 13、Google 的辨識服務）不能用的兩種「整段通話只開一次麥克風」：自己收音、從管線把聲音餵給辨識（`EXTRA_AUDIO_SOURCE`：合成的中英文句子全部 0 字）；分段工作階段（`EXTRA_SEGMENTED_SESSION`：給完一句就結束整段）。`NativeSpeech.kt` 的連續收音（MicSession）與實驗介面留著，`micSupported()` 回 false。
- 介面：頁面裡的 `SPEECH.tts`／`SPEECH.stt`，應用程式可以用 `HOST.speech` 換掉（Android 的實作在 `NativeSpeech.kt`＋`ui-src/host.js`）。
  要加別的語音引擎（例如裝置上的 Whisper）只要補 `HOST.speech`，頁面不用改。
- **角色舞台**（`webui/static/stage.js`，`NSLMStage`）：通話畫面只下抽象指令——狀態、12 個表情、嘴型、視線、6 個動作——
  由舞台換成頭像的動畫、Live2D 的參數或 3D 模型的骨架與形狀鍵。
  - **Live2D**（`webui/static/stage-live2d.js`）：小的 Cubism 執行期——官方 Cubism Core 算變形，這裡做參數、物理（頭髮、耳朵、尾巴）與 WebGL 繪製。
  - **3D**（`webui/static/stage-3d.js`＋`webui/static/stage3d/`）：three.js＋glTF；姿勢用程式擺，表情與嘴型是形狀鍵。兩種場景：
    - **房間**：她站在房間裡、鏡頭前面等你說話——這是常態。放著一段時間沒有動靜（預設 3 分鐘，設定裡可以改或關掉）她才自己去做事：
      用筆電、寫筆記、看書、整理衣櫃、伸展，半夜會去睡。每件事都有頭有尾：坐下前先把椅子拉出來、整理衣櫃先開門、
      看書先到書櫃拿書再到書桌拉開椅子坐下、睡覺先坐到床沿再躺下蓋被子。你一打字或開口，她會照相反的順序收好（站起來、把椅子推回去、關門、把書放回去），走回鏡頭前；
      **站好之前不回話**（朗讀與嘴型會等她）。只是麥克風開著但沒有人說話不算有動靜。點她＝摸摸頭（她不在鏡頭前時＝叫她回來），點家具＝請她去做那件事。
      房間是封閉的（模型沒有的那兩面牆與天花板由程式補上），鏡頭在房間裡面：以她待命的位置為中心，拖曳可以左右、上下轉一點，
      滾輪或雙指縮放，怎麼轉都不會看到房間外面；她走開時鏡頭留在原地、轉過去看她，視角會放寬。往上拖可以從低角度往上看她的臉：
      鏡頭最低到大約她膝蓋的高度（離地 0.5 公尺）；她離鏡頭 1.2 公尺以內時最低的高度慢慢抬到胸口（0.6 公尺以內平視），
      鏡頭越低離她越遠（0.85～1.4 公尺），從下往上看也拍得到整個上半身。光線跟著現在的時間，
      窗外的景（模型裡不受光的 `ENV_Window_View_*` 幾層圖）也跟著變色：白天原色、黃昏偏暖、夜裡深藍；後面還有一片大的底板，從房間另一頭往下斜看窗戶也不會看到黑的。
      一天裡的光照幾張時段參考圖調（`room.js` 的 `DAY` 表，小時之間平順地插值）：白天明亮、傍晚玫瑰橘而窗戶發暖光、黃昏薰衣草色、
      夜裡藍紫但看得清楚。房間模型裡名稱以 `fx_` 開頭的物件是透進來的光：落在床與地板上的窗格光斑、空氣裡的光束
      （白天、傍晚、黃昏各一組，跟著太陽的高度）、傍晚窗前的柔光、檯燈照在桌面與牆上的光圈、筆電照在鍵盤上的光。
      它們不受光、不寫深度、往鏡頭挪一點（不和底下的表面打架）、不畫輪廓線、點不到，透明度照小時淡入淡出（`FX_HOURS`），0 時整件隱藏；
      光斑在白天與黃昏用「表面 ×（1＋光）」疊上去（亮的被子不會衝白、布紋還在），傍晚的直接蓋上去，光束與光暈用加的。
      白天與傍晚的光束裡有幾十顆慢慢飄的灰塵（一次繪製）；傍晚與黃昏畫面四角用 CSS 漸層壓暗一點（不多一個渲染 pass）。
      天花板燈不自動開（開了整間變暖白，蓋掉黃昏與夜裡的顏色）；天黑後她醒著時檯燈開著，是夜裡房間的暖色亮點。
    - **純背景**：只有角色，胸上的取景。兩種場景待命時的站姿相同：女僕的雙手疊放（手臂呈 V 字、指尖朝下），依狀態換手勢。
      手臂的角度是對著衣服量出來的：前臂每一點都在圍裙與裙子的外面，不會穿進去。模型有輔助骨時（肩、肘、腕、髖、膝各一根 `*_mid_*`，在子骨的頭、靜止時和子骨同向），每一格在姿勢、片段、腳、視線、頭髮都算完之後，輔助骨轉子骨轉角的一半（`rig.js` 的 driveHelpers），關節那一圈皮膚不會停在父骨、袖口不會扭。頭髮會順著重力垂下（低頭、坐下時不會整片翹起來），
      坐在椅子上時長髮繞過椅背（從她和椅背之間垂下，靠邊的髮束也留在她這一側），不會穿過去；椅子拉出來時會轉正對著桌子
      （椅座在她正下方、椅背在她正後方），推回去時轉回原本的角度。坐著（椅子、床沿）時兩腳用兩節骨的反向解踩在地上：
      腳跟的高度和站著時一樣、鞋底平貼地面，椅子或床多高都一樣。
    - **頭上的符號**（漫符；圖案與動法在 `stage.js`，3D 的掛法在 `stage3d/emotes.js`）：對話氣泡裡的「?」「!」「…」、汗滴、怒筋、愛心、音符、
      睡覺的 Zzz、閃亮。換表情時冒對應的（開心→音符、喜歡→愛心、生氣→怒筋、擔心與害羞→汗滴、驚訝→!、想睡→Zzz、調皮→閃亮、難過→…；
      太頻繁就不冒），想事情超過半秒冒「…」；頁面叫的：有聽到聲音卻沒聽懂→?、隔了一陣子才又開口→!、提醒時間到→!、她反問（「咦？」）→?；
      3D 房間另外有睡著（Zzz）、回頭看你（!）、被摸頭（愛心）。有彈出、晃動、飄起與淡出；線條和輪廓線同一種深酒紅。
      3D 掛在頭的斜上方、一直面向鏡頭、跟著頭動，超出畫面時推回畫面裡，在輪廓線之後畫（不被描線、不被家具擋）；Live2D 與頭像疊一層 DOM。
      頁面也可以自己叫：`stage.emote("question")`。
    - **筆電的螢幕**（`stage3d/screen.js`）：她用筆電時是工作中的畫面（文件一行一行打字、網頁慢慢捲、讀書筆記，約 12 秒換一頁），
      其他時候是鎖定畫面（桌布與時間），睡著時關掉。畫面可以放在房間模型裡（隱藏的 `SCREEN_<名稱>` 平面，材質的貼圖就是畫面；比螢幕高的會捲動），
      沒有就用程式畫的。螢幕面是 `SM_Laptop_Display`。
    - **說話與待機的手勢**（`stage3d/gestures.js`）：二十幾個手勢（舉手、攤手、雙手合握、手放胸前、想事情、托腮、點頭、歪頭、看旁邊、
      重心換腳、整理裙子、撥頭髮…）依情緒分組，說話時按句子的長短排出一串、彼此之間平順地過渡，同一個手勢不會連著用；
      不說話時偶爾做一個小動作。每個手勢的手臂位置都對著衣服量過，不穿進去。
    - **動作片段**（glTF 動畫，放在 `stage-assets/3d/<角色>/clips/`，`clips.json` 列出；`scripts/stage-assets.mjs --clips <資料夾>` 複製）：
      走路、伸展、說話的手勢與點頭、待機時換重心與看旁邊（另有和家具互動的：從書櫃拿書、整理衣櫃、書桌坐下站起、上下床，見下面）。片段疊在程式擺的姿勢上，
      每一段只動它管的骨頭（換重心只動腰以下，看旁邊只動頭頸，說話的手勢頭頸只帶三成），手臂照樣用身體座標的姿勢解，
      所以雙手的間距、手和圍裙的距離與沒有片段時一樣。待命時還是雙手疊放，每 18–38 秒穿插一段待機片段；說話時隨機輪流說話的片段
      （不連著同一段），進出各淡入淡出約 0.45 秒。會重複的片段在接縫處交叉淡化；片段動到腿時腳用反向解踩回地面。
      和家具互動的片段程式都接好了，但**預設不用**（角色的模型與骨架在重做，這些片段之後會照新的骨架重做）；
      不用時她照樣做同樣的事、同樣的順序（櫃門在她伸手時打開、椅子先拉開才坐），用程式的姿勢：
      - `buildActivities(room, { interactionClips: true })`：拿書（take_book）、整理衣櫃（tidy_wardrobe：伸手的同時櫃門打開）、
        書桌坐下與站起（sit_stand 的前段與後段；手臂以外照片段，高度照坐姿，姿勢在整段移動裡漸變，骨盆不會衝過頭、腳不離地）。
      - `buildActivities(room, { bedClips: true })`：上下床（lie_down、get_up：片段自己把她帶上床，骨盆的水平位移也照片段；
        躺好時停在最後一格；躺到一半被叫，起床從對稱的時間接著起來；裙子可以跟著大腿抬起）。
    - 外觀可調（設定 › 語音與視訊 › 3D 的外觀）：卡通兩階光影或無光影、陰影深淺、邊緣光、**輪廓線**（外輪廓＋頭髮／只有外輪廓／關；粗細〔預設 5%〕、顏色）、
      畫質（自動／完整／精簡）。輪廓線是細而乾淨的線，畫在一個形體停在另一個前面的地方：人物的外緣、下巴、手臂和身體之間、手指與袖口、
      頭髮蓋在臉和衣服上的邊緣，以及房間的家具——每件家具的輪廓、抽屜、書、牆上的紙都有完整的線（家具各有編號，交界處一定有線，
      不會斷成虛線）；衣服的褶子、臉上的五官這種只是表面彎曲的地方不畫（在貼圖裡）。線的顏色是底下的顏色加深，不是一種黑。
      做法是把整個場景另外畫成一張遮罩（朝向、深度、分區與家具編號），再沿著邊界畫線。畫面不大時遮罩畫成畫面的兩倍細
      （剛好兩倍：非整數倍時細線縮回畫面會一明一暗，看起來像虛線），斜線才不會一階一階。比兩條線寬還窄的東西
      （遠處窗軌的細條、牆上紙的上緣）不畫線，也不讓旁邊的家具沿著它畫：這種細條在畫面上一個像素有、一個像素沒有，
      線會斷成虛線或扭成麻花。門板、抽屜面上幾公釐高的線板（名稱以 `_Moulding` 結尾）不畫進遮罩：線畫在門的外緣，
      不繞每一條線板（那麼低的高低差剛好卡在「在後面」的門檻上，線會一段有一段沒有）。邊角有一兩個像素寬的倒角時（門的邊），
      轉角是分兩半轉的：左右相鄰的兩點剛好跨過倒角才看得到整個轉角，線會斷斷續續；所以相鄰兩點已經轉了一些時，
      也拿一邊近、一邊遠一倍的兩點來比（遮罩只有畫面一倍細的手機最明顯）。遮罩是用一台自己的相機畫的：真正的鏡頭轉或移
      超過遮罩的 0.4 個像素才跟上。房間的鏡頭跟著她的頭，她待命時頭微微晃，鏡頭每一格動百分之幾個像素，細的東西（相框、
      牆上的照片）的邊一跨過取樣點，線就一下有一下沒有——閃爍；用不動的相機畫，線就不動（和畫面最多差 0.4 個遮罩像素，看不出來）。
      薄片（自己的最薄一邊不到 2.5 mm：相框裡的襯紙和照片、紙、螢幕）在遮罩裡沿視線往眼睛挪 0.5 mm：畫面上的位置不變，只是比較近——
      疊在別的東西上、表面又在同一個平面時（相框的襯紙正面就是框的正面），兩者會一個像素你贏一個像素我贏（深度打架），線就滿框亂閃。
      半透明與剪裁（alphaTest：畫在卡片上的花瓣、葉子）的材質不畫進遮罩：遮罩沒有貼圖可以剪，會把每張卡片畫成整個長方形再繞一圈線。
      精簡畫質給顯示晶片比較舊的手機：不畫輪廓線、解析度低一點、房間的光照簡化；格數太低時會自動再降解析度。
    - `stage3d/`：`rig.js` 骨架與姿勢解法、外觀、頭髮 · `outline.js` 輪廓線 · `poses.js` 姿勢 · `gestures.js` 說話與待機的手勢 ·
      `room.js` 房間（家具與它們的狀態、路徑、牆與天花板、日夜光）· `director.js` 行為狀態機（待命／自己做事／回來）·
      `activities.js` 她會做的事（每一件怎麼開始、怎麼收尾）。要加一件事：在 `room.js` 給它一個站位，在 `activities.js` 寫步驟。
  - **通話字幕**（`webui/static/caption.js`）：字幕只有一行，你說的話、她的回覆、她自己的自言自語三邊都想用。這個模組決定誰可以顯示——
    你說的話＞回覆＞自言自語；對話進行中（生成、朗讀、正在聽、輸入框有字）不顯示自言自語，結束後還會安靜幾秒；每一行至少顯示 1.2 秒才換。
  - 兩個渲染器選到那個舞台時才載入；也可以用 `NSLMStage.registerRuntime("live2d" | "3d", runtime)` 換成別的（介面寫在 `stage.js` 開頭）。
  - 角色沒有那種模型、或載入失敗時，舞台自動改用頭像並說明原因。低效能模式照樣載入，只是解析度與格數比較低。

### 模型檔

**模型檔、Cubism Core、three.js 不在這個倉庫裡**（各有自己的授權）。建置前把它們放進 `apps/nslm-app/stage-assets/`（不進版控），
`sync-ui.mjs` 會打包成應用程式裡的 `/stage/`；沒有這個資料夾也能建置，只是通話時用頭像。

```powershell
node scripts/stage-assets.mjs --site <放模型與函式庫的資料夾>
```

要的檔案與路徑寫在那支腳本開頭；它會產生 `stage-assets/manifest.json`，說哪個角色（角色卡的 id）有哪些模型：

```json
{ "format": "nslm-stage/1",
  "characters": { "nagato": {
    "live2d": { "core": "live2d/live2dcubismcore.min.js", "moc": "live2d/nagato/model.moc3", "physics": "live2d/nagato/physics3.json", "texture": "live2d/nagato/texture.webp" },
    "3d": { "loader": "vendor/three/addons/loaders/GLTFLoader.js", "model": "3d/nagato/model.glb",
            "room": "3d/room/model.glb", "controls": "vendor/three/addons/controls/OrbitControls.js",
            "environment": "vendor/three/addons/environments/RoomEnvironment.js", "utils": "vendor/three/addons/utils/BufferGeometryUtils.js" } } } }
```

用自己改過的模型：`--room <glb>`、`--character <glb>` 會用那個檔取代資料夾裡的房間或角色。
房間的家具（衣櫃裡的衣服、看的書、蓋上的棉被）是在 Blender 裡做的：在 .blend 裡改好以後用
`blender -b <房間.blend> --python apps/nslm-app/scripts/export-room.py -- <輸出.glb>` 匯出（棉被拉上來的形狀是形狀鍵 `Cover`，
`SM_Bed_Blanket_Main`／`Fold`／`Throw` 三條都有；看書時手上那本打開的書是 `PROP_Read_Book_Open`；窗外的景是 `ENV_Window_View_*`；
衣櫃門的原點在鉸鏈上時就用它當軸心），再用 `--room` 放進來。地板與牆的環境遮蔽貼圖用第二組 UV：合併靜態網格時每個網格都有才保留，不齊就那一組不貼。
頂點色（窗外的景用它上色）也一樣：每個網格都有才保留；材質要用頂點色而那一組不齊時，那一組不合併。

換成別的模型：照這個格式放檔案、改路徑。Live2D 用 Cubism 的標準參數（`ParamAngleX`、`ParamEyeLOpen`、`ParamMouthOpenY`…）；
3D 的骨頭照常見的人形骨架命名（`head`、`neck_01`、`upperarm_l`…），形狀鍵支援 VRM 的表情名稱與 `V40_*` 兩套，對不上的自動略過。
three.js 固定放在 `/stage/vendor/three/`（`stage3d/` 的模組直接從那裡匯入）；`room` 是選填的房間模型（家具與站位的命名見 `stage3d/room.js`），沒有就只有純背景。
發佈含 Live2D 模型的應用程式前，請確認符合 Live2D 的授權條款（Cubism Core 是 Live2D Inc. 的可轉散發檔）。

## 提醒與排程

設定 › 提醒與排程 可以看、新增、修改、取消提醒（一次、每天、平日、每週）。

- **到時間**：應用程式開著時每 15 秒檢查一次——通話中她會回到鏡頭前開口說，對話裡也會留一則（見下面的事件訊息）；視窗不在前面時工作列的圖示會閃。
  **Android** 另外交給系統鬧鐘：應用程式沒開著、重開機之後也會跳通知（`NativeReminders.kt`）。Android 13 起要允許通知，在設定頁按「允許通知」時系統才會問；
  Android 14 起準時的鬧鐘要另外允許，沒有的話提醒可能晚幾分鐘。**Windows** 只在應用程式開著時提醒；關著的期間到的，下次開啟時補告訴你。
- **核心**（`crates/nslm-core/src/reminders.rs`）：資料、下一次什麼時候響、三個工具的行為（`remind_add`／`remind_list`／`remind_cancel`）。
  Python 執行端有逐字相同的一份（`src/nslm/runtime/reminders.py`，已登錄進工具表），`tests/parity.rs` 用 Python 產生的資料比對
  （時間格式、觸發時間、一串操作的每一步回傳與存檔）。
- **在聊天裡設提醒是模型的事**：由模型呼叫 `remind_add`，應用程式不從句子裡猜——沒有關鍵字、沒有規則式的解析。
  `when` 只收 `YYYY-MM-DD HH:MM`：「明天早上八點半」換成 2026-11-25 08:30 是模型在思考裡一步一步算的（工具模式每一輪的開頭有「現在時間」）。
  取消只收編號（先 `remind_list` 查，改時間是 list → cancel → add）。模型學會這三個工具之前，聊天裡說「提醒我…」不會設任何東西，請到設定頁新增。
- **到時間、而且模型學過提醒工具**（在這台裝置上推理、設定的「讓角色使用工具」開著、模型的 `capabilities.json` 的 `tools` 有 `remind_add`）：
  應用程式送一則事件訊息「提醒時間到了：11/25（三）09:00 開週會」給模型，由她用自己的話提醒你；其他情況念固定的一句。

### 裝置上的工具呼叫

在這台裝置上推理時，模型可以呼叫工具（`crates/nslm-core/src/{grammar,turn,tools}.rs`），和 Python 的執行端同一套規則：

- **哪些工具、哪一版**：模型資料夾的 `capabilities.json`——`"tools": [...]`（照順序放進工具表，文字和訓練資料一字不差；沒寫的舊模型只有記憶兩個）、
  `"tool_protocol": 2`（工具協定 v2；沒寫是 1）、`"tool_think": true`（工具模式每一輪都先思考）。介面沒有送提醒清單時，提醒的工具不放進去。
- **v2 的呼叫是標準 JSON**（和 OpenAI／Hermes／Qwen 的 tool call 同一種結構），寫法固定：不換行、不加空白、`name` 在前、參數照宣告順序、選填可以省略：

  ```
  <|tool_call|>{"name":"remind_add","arguments":{"text":"開會","when":"2026-11-25 08:30"}}<|tool_result|>已設定 r3：11/25（三）08:30 開會<|tool_end|>
  ```

  字串（含列舉、編號、時間）寫成 JSON 字串，而且不含 `"`、`\`、換行與控制字元（所以不需要跳脫）；整數與 true／false 是字面值；
  時間的型別 `datetime` 每一格只允許數字或固定的分隔符。五個工具：`mem_search(query)`、`mem_save(text, tags?)`、
  `remind_add(text, when, repeat?)`、`remind_list()`、`remind_cancel(id)`。一輪最多 3 個呼叫，結果最多 96 個詞。
  v1（r4 以前的模型）：DSL 寫法 `mem_search(q="生日",k=2)`、只有記憶兩個、一輪最多 2 個呼叫、結果最多 64 個詞。
- **怎麼保證合法**：生成時用文法限制解碼——呼叫的格式編成以位元組為單位的有限狀態機，每一步只留下合法的詞，
  模型寫不出不存在的工具、參數或不合格式的時間；呼叫寫完就執行，把結果接回去，模型接著寫。
- **現在時間**：模型有提醒工具的工具模式，每一輪在使用者那句（或事件）前面放現在時間的情境，只屬於這一輪。v2 是標準寫法
  「現在：2026-11-24（二）15:00」（和思考步驟的第一行一字不差，模型照抄就好）；v1 是原本那句「現在是 2026 年 11 月 24 日（星期二）下午 3:00」。
- **記憶**：`mem_search` 在介面送來的記憶裡找（字元 bigram，和 Python 的 `MemoryStore` 相同的分數與格式），`mem_save` 新記住的事交回介面保存。
- **提醒**：`remind_add`／`remind_list`／`remind_cancel` 改的是介面送來的清單，改過的清單交回介面保存。工具的回答：
  `已設定 r3：11/25（三）08:30 開會（每天）`、清單一行一筆最多 5 筆（多的寫「（還有 N 個）」）、`已取消 r3：開會`；
  錯誤直接說哪裡錯和正確的樣子（`錯誤：when 要寫成 YYYY-MM-DD HH:MM，例如 2026-11-25 08:30`、`錯誤：沒有 r9 這個提醒，先用 remind_list 查編號`）。
- 串流裡多一種事件 `{"nslm_tool": {...}}`（呼叫、結果、要保存的變更），介面據此更新記憶與提醒、在對話裡留一行說明。
- `tests/parity.rs` 的 `tool_calling_matches_python` 用 Python 的參考實作比對：v2（JSON）與 v1（DSL）自動機每一步允許的詞（遮罩的雜湊）與補完、
  29 個完整的對話流程（含 list → cancel → add 三個呼叫、先思考再呼叫、舊模型）；`reminders_match_python` 比對 remind_add 對 600 多種輸入的回答與 48 串操作。
- 時間都是這台裝置的當地時間、到分鐘；清單存在應用程式的本機儲存（`nslmapp.reminders.v1`）。

## 測試

```powershell
cargo test --workspace
```

```powershell
node --test apps/nslm-app/tests/
```

連真的伺服器聊一輪（預設不跑；先開 `python scripts/deploy/preview_server_ui.py`，或填開發板的網址）：

```powershell
$env:NSLM_TEST_SERVER = "http://127.0.0.1:8791"; cargo test -p nslm-core --test client -- --ignored --nocapture
```

介面那一頁的測試在專案根目錄：`.venv/Scripts/python.exe -m pytest -q tests/test_nslm_server.py`；提醒（Python 那一份）：`tests/test_reminders.py`。
改了 `src/nslm/runtime/reminders.py` 要重新產生比對資料（`.venv/Scripts/python.exe apps/nslm-app/scripts/gen_fixtures.py --reminders`）再跑 `cargo test -p nslm-core`；
改了工具的規格、文法或回合的規則（`src/nslm/runtime/` 的工具與限制解碼）用 `--tools`。

## 資料放哪裡

- 對話、設定、自訂角色卡、記憶、伺服器網址與 API key：應用程式自己的資料夾底下的 `store\`
  （Windows：`%APPDATA%\app.nslm.chat\store`；Android：應用程式的私有儲存空間）。一個鍵一個 `k_*.json`，旁邊的 `.bak` 是上一版。
  設定 › 關於與狀態 看得到實際路徑。
- 這些是使用者的私人對話：不上傳；伺服器只在生成時收到這一輪要用的內容。
- API key 目前是明文存在上面的資料夾（和網頁版放 localStorage 同等級），還沒接系統的憑證庫。
- 環境變數 `NSLM_APP_DATA` 可以把資料夾指到別處（測試用，或想放在隨身碟）。

## 介面和 Rust 的接縫（`window.NSLM_HOST`）

| 成員 | 用途 |
|---|---|
| `ready` | Promise：本機儲存讀完才開始畫面 |
| `storage.getItem／setItem／removeItem` | 同步介面；背後照順序寫到 `Store` |
| `get(path, key)` → `{ ok, status, json }` | `/health`、`/props`、`/v1/models` |
| `chat(body, key, signal)` | async generator，吐伺服器串流事件（JSON）；錯誤用 throw，停止是 `AbortError` |
| `server()`／`setServer(text)` | 伺服器網址（Rust 正規化；不能用就 throw 原因） |
| `saveFile(name, text)` | 匯出檔寫到下載資料夾 |

在這台裝置上推理時（`local()` 為真），`get()`／`chat()` 走 Rust 的 `local_get`／`local_chat_start`，回的資料和伺服器同樣形狀，介面其餘部分不用分。
另外有 `models.*`（清單、下載進度、取消、刪除、校驗、匯入）、`setEngine(mode)`、`device(id)`（列出 CPU 與顯示卡、切換推理裝置，`id` 是 `cpu` 或 `gpu:<編號>`）、
`reminders(op, store, args, now)`（提醒與排程）、`attention()`（請使用者注意這個視窗），
以及手機才有的 `speech`（系統的語音合成與語音辨識）與 `remindersNative`（系統鬧鐘與通知）。
