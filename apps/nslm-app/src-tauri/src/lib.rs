//! NS-LM 應用程式的外殼（Tauri 2）：把 `nslm-core` 接給網頁介面（`ui/host.js` 的 `window.NSLM_HOST`）。
//!
//! 指令：
//! - `store_load`／`store_set`／`store_remove`：本機儲存（對話、設定、角色卡、記憶、伺服器網址與 API key）
//! - `normalize_server`：使用者填的伺服器網址 → 正規化（不能用就回原因）
//! - `api_get`：`/health`、`/props`、`/v1/models`
//! - `chat_start`／`chat_cancel`：`/v1/chat/completions` 串流，事件走 Channel
//! - `save_export`：匯出檔寫到下載資料夾
//! - `app_info`：版本、平台、資料夾

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use futures_util::future::{select, Either};
use nslm_core::{Client, ServerUrl, Store};
use serde::Serialize;
use serde_json::{json, Value};
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};
use tokio::sync::oneshot;

mod local;

/// 使用者按停止時 `chat_start` 回的錯誤字串（`host.js` 認這個字串，轉成 AbortError）
pub(crate) const ABORTED: &str = "__aborted__";

struct AppState {
    client: Client,
    /// 寫入一個一個來（介面那邊同一個鍵也照順序送）
    store: Mutex<Store>,
    /// 進行中的串流：id → 取消用的 sender
    chats: Mutex<HashMap<String, oneshot::Sender<()>>>,
    /// 在這台裝置上推理（模型、對話快取）
    local: Arc<local::LocalState>,
    /// ONNX Runtime 的動態函式庫
    ort_dylib: PathBuf,
}

#[derive(Serialize)]
struct StoreDump {
    values: BTreeMap<String, String>,
    recovered: Vec<String>,
}

#[tauri::command(async)]
fn store_load(state: State<'_, AppState>) -> Result<StoreDump, String> {
    let loaded = state.store.lock().unwrap().load_all().map_err(|e| e.to_string())?;
    Ok(StoreDump { values: loaded.values, recovered: loaded.recovered })
}

#[tauri::command(async)]
fn store_set(state: State<'_, AppState>, key: String, value: String) -> Result<(), String> {
    state.store.lock().unwrap().set(&key, &value).map_err(|e| e.to_string())
}

#[tauri::command(async)]
fn store_remove(state: State<'_, AppState>, key: String) -> Result<(), String> {
    state.store.lock().unwrap().remove(&key).map_err(|e| e.to_string())
}

#[tauri::command]
fn normalize_server(url: String) -> Result<String, String> {
    ServerUrl::parse(&url).map(|s| s.as_str().to_string()).map_err(|e| e.to_string())
}

#[derive(Serialize)]
struct ApiResponse {
    status: u16,
    body: Value,
}

#[tauri::command]
async fn api_get(state: State<'_, AppState>, server: String, key: Option<String>, path: String) -> Result<ApiResponse, String> {
    let server = ServerUrl::parse(&server).map_err(|e| e.to_string())?;
    let r = state.client.get_json(&server, key.as_deref(), &path).await.map_err(|e| e.to_string())?;
    Ok(ApiResponse { status: r.status, body: r.body })
}

#[derive(Serialize)]
struct ChatDone {
    chunks: usize,
    done: bool,
    finish_reason: Option<String>,
}

/// 串流一則回覆。事件（和伺服器送的 JSON 同樣形狀）一個一個從 `on_event` 送出去；不管成功、失敗、被取消，
/// 最後一定再送一個 `{"__end": true}`，介面收到它才知道前面的事件都到齊了（指令的回傳和 Channel 的訊息不保證誰先到）。
#[tauri::command]
async fn chat_start(
    state: State<'_, AppState>,
    id: String,
    server: String,
    key: Option<String>,
    body: Value,
    on_event: Channel<Value>,
) -> Result<ChatDone, String> {
    let result = run_chat(&state, &id, &server, key.as_deref(), &body, &on_event).await;
    state.chats.lock().unwrap().remove(&id);
    let _ = on_event.send(json!({ "__end": true }));
    result
}

async fn run_chat(state: &AppState, id: &str, server: &str, key: Option<&str>, body: &Value, on_event: &Channel<Value>) -> Result<ChatDone, String> {
    let server = ServerUrl::parse(server).map_err(|e| e.to_string())?;
    let (cancel_tx, cancel_rx) = oneshot::channel::<()>();
    state.chats.lock().unwrap().insert(id.to_string(), cancel_tx);
    let stream = std::pin::pin!(state.client.chat_stream(&server, key, body, |chunk| {
        let _ = on_event.send(chunk);
    }));
    // 取消：sender 送出訊號（或被丟掉）→ 丟掉串流的 future → 連線關閉，伺服器停止生成
    match select(stream, cancel_rx).await {
        Either::Left((r, _)) => r
            .map(|s| ChatDone { chunks: s.chunks, done: s.done, finish_reason: s.finish_reason })
            .map_err(|e| e.to_string()),
        Either::Right(_) => Err(ABORTED.to_string()),
    }
}

#[tauri::command]
fn chat_cancel(state: State<'_, AppState>, id: String) {
    if let Some(tx) = state.chats.lock().unwrap().remove(&id) {
        let _ = tx.send(());
    }
    state.local.cancel(&id); // 在這台裝置上生成的那一種
}

/// 這台裝置上的 `/health`、`/v1/models`、`/props`（和伺服器回的欄位相同）
#[tauri::command(async)]
fn local_get(state: State<'_, AppState>, path: String) -> ApiResponse {
    let (status, body) = state.local.get(&path);
    ApiResponse { status, body }
}

/// 在這台裝置上串流一則回覆。事件的形狀和 `chat_start`（連伺服器）相同，最後同樣送一個 `{"__end": true}`。
/// 每一則回覆都經過推論端防護（`nslm_core::local::LocalChat::complete`）。
#[tauri::command]
async fn local_chat_start(state: State<'_, AppState>, id: String, body: Value, on_event: Channel<Value>) -> Result<Value, String> {
    let (local, dylib) = (state.local.clone(), state.ort_dylib.clone());
    let events = on_event.clone();
    // 生成是長時間的計算：放到背景執行緒，不佔用介面與其他指令
    let result = tauri::async_runtime::spawn_blocking(move || local.chat(&id, &body, &dylib, &events)).await.map_err(|e| e.to_string()).and_then(|r| r);
    let _ = on_event.send(json!({ "__end": true }));
    result
}

/// 匯出檔（對話、角色卡）：寫到下載資料夾，回傳完整路徑給介面顯示。不蓋掉已經有的檔。
#[tauri::command(async)]
fn save_export(app: AppHandle, name: String, content: String) -> Result<String, String> {
    let name = safe_file_name(&name);
    let path = app.path();
    let dirs: Vec<PathBuf> = [path.download_dir().ok(), path.document_dir().ok(), path.app_data_dir().ok().map(|d| d.join("exports"))]
        .into_iter()
        .flatten()
        .collect();
    let mut last_error = String::from("找不到可以寫入的資料夾");
    for dir in dirs {
        match write_new(&dir, &name, content.as_bytes()) {
            Ok(p) => return Ok(p.display().to_string()),
            Err(e) => last_error = format!("{}：{e}", dir.display()),
        }
    }
    Err(format!("匯出失敗（{last_error}）"))
}

fn safe_file_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' })
        .take(80)
        .collect();
    let cleaned = cleaned.trim_matches('.').to_string();
    if cleaned.is_empty() {
        "nslm-export.json".into()
    } else {
        cleaned
    }
}

fn write_new(dir: &std::path::Path, name: &str, bytes: &[u8]) -> std::io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() => (s.to_string(), format!(".{e}")),
        _ => (name.to_string(), String::new()),
    };
    for n in 0..200 {
        let file = if n == 0 { format!("{stem}{ext}") } else { format!("{stem}-{n}{ext}") };
        let p = dir.join(file);
        match OpenOptions::new().write(true).create_new(true).open(&p) {
            Ok(mut f) => {
                f.write_all(bytes)?;
                return Ok(p);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "同名的檔案太多"))
}

#[derive(Serialize)]
struct AppInfo {
    version: String,
    /// "windows"、"android"、…
    platform: &'static str,
    mobile: bool,
    data_dir: String,
}

#[tauri::command]
fn app_info(app: AppHandle, state: State<'_, AppState>) -> AppInfo {
    AppInfo {
        version: app.package_info().version.to_string(),
        platform: std::env::consts::OS,
        mobile: cfg!(mobile),
        data_dir: state.store.lock().unwrap().dir().display().to_string(),
    }
}

/// 結束應用程式（Android 的返回鍵：沒有東西可以關的時候）
#[tauri::command]
fn app_exit(app: AppHandle) {
    app.exit(0);
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default();
    // 桌面版只開一個：第二次啟動把已經開著的視窗叫到前面（兩個視窗會互相蓋掉對方存的對話）
    #[cfg(desktop)]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
        if let Some(w) = app.get_webview_window("main") {
            let _ = w.unminimize();
            let _ = w.set_focus();
        }
    }));
    builder
        .setup(|app| {
            // 資料夾：預設是系統給這個應用程式的資料夾（Windows：%APPDATA%\app.nslm.chat\store）；
            // 測試或想放在別處時用環境變數 NSLM_APP_DATA 指定
            let root = match std::env::var_os("NSLM_APP_DATA").filter(|v| !v.is_empty()) {
                Some(custom) => PathBuf::from(custom),
                None => app.path().app_data_dir()?,
            };
            // 裝置上的模型：資料夾底下的 models\；開發時可以用 NSLM_MODELS_DIR 指到別處（例如專案的 models\）
            let models_dir = std::env::var_os("NSLM_MODELS_DIR").filter(|v| !v.is_empty()).map_or_else(|| root.join("models"), PathBuf::from);
            let _ = fs::create_dir_all(&models_dir);
            app.manage(AppState {
                client: Client::new()?,
                store: Mutex::new(Store::open(root.join("store"))?),
                chats: Mutex::default(),
                local: Arc::new(local::LocalState::new(models_dir)),
                ort_dylib: local::ort_dylib(app.path().resource_dir().ok()),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            store_load,
            store_set,
            store_remove,
            normalize_server,
            api_get,
            chat_start,
            chat_cancel,
            local_get,
            local_chat_start,
            save_export,
            app_info,
            app_exit,
        ])
        .run(tauri::generate_context!())
        .expect("NS-LM 啟動失敗");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_names_are_safe() {
        assert_eq!(safe_file_name("nslm-server-2026-11-23.json"), "nslm-server-2026-11-23.json");
        assert_eq!(safe_file_name("小晴.json"), "小晴.json");
        assert_eq!(safe_file_name("..\\..\\evil/../x.json"), "_.._evil_.._x.json");
        assert_eq!(safe_file_name("a:b*c?.json"), "a_b_c_.json");
        assert_eq!(safe_file_name("..."), "nslm-export.json");
        assert_eq!(safe_file_name(""), "nslm-export.json");
    }

    #[test]
    fn export_never_overwrites() {
        let dir = std::env::temp_dir().join(format!("nslm-app-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let a = write_new(&dir, "x.json", b"1").unwrap();
        let b = write_new(&dir, "x.json", b"2").unwrap();
        assert_eq!(a.file_name().unwrap(), "x.json");
        assert_eq!(b.file_name().unwrap(), "x-1.json");
        assert_eq!(fs::read(&a).unwrap(), b"1");
        assert_eq!(fs::read(&b).unwrap(), b"2");
        fs::remove_dir_all(&dir).unwrap();
    }
}
