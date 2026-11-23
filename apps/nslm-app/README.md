# NS-LM 應用程式（Windows 桌面版＋Android）

NS-LM／長門櫻聊天用的應用程式。Tauri 2：**核心是 Rust**（連線、SSE 串流解析、本機儲存），**介面沿用網頁前端**
（`scripts/deploy/nslm_server_ui.html`＋`webui/static/style.css`，和開發板的網頁、桌面 WebUI 同一套外觀）。
同一份程式出 Windows 的 `.exe` 與 Android 的 `.apk`。

目前是**第一階段：用戶端**——連 NSLM 伺服器（`scripts/deploy/nslm_server.py`，開發板或任何一台跑它的電腦，例如 `http://192.168.0.10:8080`），
模型在伺服器上跑，推論端防護（未成年保護、自傷求助資源）也在伺服器。第二階段（裝置上直接推理）開發中。

## 結構

```
apps/nslm-app/
  crates/nslm-core/     Rust 核心（不依賴介面框架，有測試）
    src/server.rs         伺服器網址正規化、組端點
    src/sse.rs            Server-Sent Events 增量解析
    src/client.rs         /health、/props、/v1/models、/v1/chat/completions 串流
    src/store.rs          本機儲存（一個鍵一個檔、原子寫入、壞檔用備份救回）
    tests/client.rs       對假 HTTP 伺服器的整合測試＋連真伺服器的測試（預設不跑）
  src-tauri/            Tauri 外殼：把核心接成指令（store_*、api_get、chat_start／chat_cancel、save_export…）
    gen/android/          Android Studio 專案（tauri android init 產生；可以進版控）
  ui-src/host.js        介面和 Rust 之間的橋（window.NSLM_HOST）
  scripts/sync-ui.mjs   產生 ui/：複製網頁前端、插入 host.js（建置時自動跑）
  scripts/build-apk.ps1 建 APK（Windows 沒開「開發人員模式」也能建）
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

## 測試

```powershell
cargo test --workspace
```

連真的伺服器聊一輪（預設不跑；先開 `python scripts/deploy/preview_server_ui.py`，或填開發板的網址）：

```powershell
$env:NSLM_TEST_SERVER = "http://127.0.0.1:8791"; cargo test -p nslm-core --test client -- --ignored --nocapture
```

介面那一頁的測試在專案根目錄：`.venv/Scripts/python.exe -m pytest -q tests/test_nslm_server.py`。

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

第二階段在裝置上推理時，Rust 自己產生和伺服器同樣形狀的事件，`chat()` 以上都不用改。
