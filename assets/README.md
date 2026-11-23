# assets/

專案的資產統一放這裡（和其他長門櫻專案相同的配置）。

| 資料夾 | 內容 |
|---|---|
| `brand/` | LOGO 與頭像的原檔：`logo.png`（128px）、`logo-256.png`、`avatar.png`。要換圖先換這裡，再複製到用的地方（見下方） |
| `preview/` | 每個版本的預覽圖，檔名是版本號（`2.0.0-dev.jpg`），README 的「近期變動」與更新記錄使用 |
| `samples/` | 畫面截圖與範例：`web_board.jpg`（推理伺服器網頁）、`app_android.png`、`app_windows.png` |
| `docs/` | 其他語言的說明（`README_en.md`、`README_jp.md`）與更新記錄（`Changelog.md`） |

用到 `brand/` 的地方（執行時要讀的副本）：
- `webui/static/`：桌面 WebUI 與推理伺服器網頁（`nslm_server.py` 的 `/static/`）；開發板上是 `~/nslm-serve/static/`
- `apps/nslm-app/src-tauri/icons/`：應用程式圖示（`npx tauri icon` 從大圖產生；目前是從 256px 放大的，之後要換更大的原圖）

架構設計與實驗結果不是資產，在 `docs/`。
