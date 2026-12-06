use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::future::{select, Either};
use nslm_core::{Client, ServerUrl, Store};
use serde::Serialize;
use serde_json::{json, Value};
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};
use tokio::sync::oneshot;

mod device;
#[cfg(all(debug_assertions, any(target_os = "android", test)))]
mod fake_turn;
mod local;

pub(crate) const ABORTED: &str = "__aborted__";

struct AppState {
    client: Client,
    store: Mutex<Store>,
    chats: Mutex<HashMap<String, oneshot::Sender<()>>>,
    local: Arc<local::LocalState>,
    ort_dylib: PathBuf,
    downloader: nslm_core::models::Downloader,
    downloads: Mutex<HashMap<String, Arc<AtomicBool>>>,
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
    state.local.cancel(&id);
}

#[tauri::command(async)]
fn local_get(state: State<'_, AppState>, path: String) -> ApiResponse {
    let (status, body) = state.local.get(&path);
    ApiResponse { status, body }
}

#[tauri::command]
fn local_perf(state: State<'_, AppState>, set: Option<local::Perf>) -> Value {
    state.local.perf(set)
}

#[tauri::command]
fn local_precision(state: State<'_, AppState>, set: Option<String>) -> Result<Value, String> {
    state.local.precision(set.as_deref())
}

#[tauri::command]
async fn local_device(state: State<'_, AppState>, set: Option<String>) -> Result<Value, String> {
    let local = state.local.clone();
    tauri::async_runtime::spawn_blocking(move || local.device(set.as_deref())).await.map_err(|e| e.to_string()).and_then(|r| r)
}

#[tauri::command]
async fn local_preload(state: State<'_, AppState>, model: String, n_ctx: Option<usize>) -> Result<(), String> {
    let (local, dylib) = (state.local.clone(), state.ort_dylib.clone());
    tauri::async_runtime::spawn_blocking(move || local.preload(&model, &dylib, n_ctx)).await.map_err(|e| e.to_string()).and_then(|r| r)
}

#[tauri::command]
async fn local_chat_start(
    state: State<'_, AppState>,
    id: String,
    body: Value,
    remote: Option<local::Remote>,
    on_event: Channel<Value>,
) -> Result<Value, String> {
    let (local, dylib) = (state.local.clone(), state.ort_dylib.clone());
    let events = on_event.clone();
    let result = tauri::async_runtime::spawn_blocking(move || local.chat(&id, &body, &dylib, remote.as_ref(), &events))
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
    let _ = on_event.send(json!({ "__end": true }));
    result
}

#[tauri::command]
async fn remote_models(state: State<'_, AppState>, server: String, key: Option<String>) -> Result<ApiResponse, String> {
    let server = ServerUrl::parse(&server).map_err(|e| e.to_string())?;
    let mut r = state.client.get_json(&server, key.as_deref(), "/v1/models").await.map_err(|e| e.to_string())?;
    local::fill_caps(&mut r.body);
    Ok(ApiResponse { status: r.status, body: r.body })
}

#[tauri::command]
fn local_tool_decide(state: State<'_, AppState>, id: String, allow: bool, always: Option<bool>) -> bool {
    state.local.decide_tool(&id, allow, always)
}

#[tauri::command]
fn session_get(state: State<'_, AppState>, id: String) -> Value {
    state.local.session_get(&id)
}
#[tauri::command]
async fn session_op(state: State<'_, AppState>, id: String, op: String, to: Option<String>) -> Result<Value, String> {
    let local = state.local.clone();
    tauri::async_runtime::spawn_blocking(move || local.session_op(&id, &op, to.as_deref()))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn session_delete(state: State<'_, AppState>, id: String) -> Result<Value, String> {
    let local = state.local.clone();
    tauri::async_runtime::spawn_blocking(move || local.session_delete(&id)).await.map_err(|e| e.to_string())?
}

fn manifest_cache(state: &AppState) -> PathBuf {
    state.local.models_dir.join(".manifest.json")
}

fn cached_manifest(state: &AppState) -> Result<nslm_core::models::Manifest, String> {
    let text = fs::read_to_string(manifest_cache(state)).map_err(|_| "還沒有讀過模型清單：先按「重新讀取清單」".to_string())?;
    nslm_core::models::Manifest::parse(&text)
}

#[tauri::command]
async fn models_manifest(state: State<'_, AppState>, url: String) -> Result<Value, String> {
    let runnable = |mut manifest: nslm_core::models::Manifest| {
        if state.local.llama_dir.is_none() {
            manifest.models.retain(|m| m.format() != Some(nslm_core::models::ModelFormat::Gguf));
        }
        manifest
    };
    match nslm_core::models::fetch_manifest(&state.downloader, &url).await {
        Ok((manifest, text)) => {
            let _ = fs::write(manifest_cache(&state), text);
            Ok(json!({ "manifest": runnable(manifest), "cached": false }))
        }
        Err(e) => match cached_manifest(&state) {
            Ok(manifest) => Ok(json!({ "manifest": runnable(manifest), "cached": true, "error": e })),
            Err(_) => Err(e),
        },
    }
}

#[tauri::command(async)]
fn models_installed(state: State<'_, AppState>) -> Value {
    state.local.installed()
}

#[tauri::command]
async fn models_download(
    state: State<'_, AppState>,
    id: String,
    source: String,
    sources: std::collections::BTreeMap<String, String>,
    optional: bool,
    on_progress: Channel<Value>,
) -> Result<Value, String> {
    let manifest = cached_manifest(&state)?;
    let model = manifest.model(&id).ok_or_else(|| format!("清單裡沒有 {id}"))?;
    let mut plan = Vec::new();
    for f in model.wanted(optional) {
        plan.push((f.clone(), manifest.file_url(&sources, &source, f)?));
    }
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut downloads = state.downloads.lock().unwrap();
        if downloads.contains_key(&id) {
            return Err(format!("{id} 正在下載中"));
        }
        downloads.insert(id.clone(), cancel.clone());
    }
    state.local.unload(&id);
    let result = nslm_core::models::download_model(&state.downloader, &state.local.models_dir, &id, &plan, &cancel, |p| {
        let _ = on_progress.send(serde_json::to_value(p).unwrap_or(Value::Null));
    })
    .await;
    state.downloads.lock().unwrap().remove(&id);
    result.map(|dir| json!({ "id": id, "dir": dir.display().to_string() }))
}

#[tauri::command]
fn models_cancel(state: State<'_, AppState>, id: String) {
    if let Some(flag) = state.downloads.lock().unwrap().get(&id) {
        flag.store(true, Ordering::SeqCst);
    }
}

#[tauri::command(async)]
fn models_delete(state: State<'_, AppState>, id: String) -> Result<(), String> {
    if state.downloads.lock().unwrap().contains_key(&id) {
        return Err(format!("{id} 正在下載中，先取消"));
    }
    state.local.unload(&id);
    nslm_core::models::delete_model(&state.local.models_dir, &id)
}

#[tauri::command(async)]
fn models_verify(state: State<'_, AppState>, id: String) -> Result<Value, String> {
    let manifest = cached_manifest(&state)?;
    let model = manifest.model(&id).ok_or_else(|| format!("清單裡沒有 {id}，沒辦法校驗"))?;
    let dir = state.local.models_dir.join(&id);
    if !dir.is_dir() {
        return Err(format!("{id} 不在應用程式的模型資料夾裡"));
    }
    Ok(Value::Array(nslm_core::models::verify_model(&dir, model).into_iter().map(|(name, ok)| json!({ "name": name, "ok": ok })).collect()))
}

#[tauri::command(async)]
fn models_import(state: State<'_, AppState>, path: String) -> Result<String, String> {
    let src = PathBuf::from(path.trim().trim_matches('"'));
    if !src.is_dir() {
        return Err(format!("找不到資料夾 {}", src.display()));
    }
    let id = nslm_core::models::import_model(&state.local.models_dir, &src)?;
    state.local.unload(&id);
    Ok(id)
}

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

#[tauri::command]
fn reminders(op: String, store: Value, args: Value, now: String) -> Result<Value, String> {
    use nslm_core::reminders as R;
    let now = R::parse_when(&now).ok_or("now 要寫成 YYYY-MM-DD HH:MM")?;
    let mut list = R::Store::from_json(&store);
    let arg = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("");
    let out = match op.as_str() {
        "add" => Value::from(list.add(arg("text"), arg("when"), arg("repeat"), now)),
        "cancel" => Value::from(list.cancel(arg("id"))),
        "list" => Value::from(list.list_text()),
        "fire" => Value::from(list.fire(now).iter().map(R::Reminder::to_json).collect::<Vec<_>>()),
        _ => return Err(format!("不認得的操作：{op}")),
    };
    Ok(json!({ "store": list.to_json(), "out": out }))
}

#[tauri::command]
fn app_attention(app: AppHandle) {
    #[cfg(desktop)]
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.request_user_attention(Some(tauri::UserAttentionType::Informational));
    }
    #[cfg(not(desktop))]
    let _ = app;
}

#[tauri::command]
fn app_exit(app: AppHandle) {
    app.exit(0);
}

fn install_web_host() {
    static INSTALLED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INSTALLED.get_or_init(|| {
        let Ok(http) = nslm_core::web::http_client() else { return };
        nslm_core::web::set_web_host(Some(nslm_core::web::WebHost {
            fetch: Arc::new(move |url: &str| {
                let http = http.clone();
                let url = url.to_string();
                std::thread::spawn(move || {
                    tauri::async_runtime::block_on(async move { nslm_core::web::http_get(&http, &url).await })
                })
                .join()
                .map_err(|_| "查網頁執行緒異常結束".to_string())?
            }),
            page: Some(Arc::new(|url: &str| {
                let url = url.to_string();
                std::thread::spawn(move || {
                    tauri::async_runtime::block_on(async move { nslm_core::fetch::http_page(&url).await })
                })
                .join()
                .unwrap_or(Err(nslm_core::fetch::FetchError::Offline))
            })),
        }));
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    device::install();
    install_web_host();
    let builder = tauri::Builder::default();
    #[cfg(desktop)]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
        if let Some(w) = app.get_webview_window("main") {
            let _ = w.unminimize();
            let _ = w.set_focus();
        }
    }));
    builder
        .setup(|app| {
            let root = match std::env::var_os("NSLM_APP_DATA").filter(|v| !v.is_empty()) {
                Some(custom) => PathBuf::from(custom),
                None => app.path().app_data_dir()?,
            };
            let models_dir = std::env::var_os("NSLM_MODELS_DIR").filter(|v| !v.is_empty()).map_or_else(|| root.join("models"), PathBuf::from);
            let _ = fs::create_dir_all(&models_dir);
            let mut local = local::LocalState::new(models_dir);
            local.llama_dir = local::llama_dir(app.path().resource_dir().ok());
            local.sessions = Arc::new(Mutex::new(nslm_core::sessions::SessionStore::open(root.join("sessions"))?));
            local.remote_cache = root.join("remote");
            app.manage(AppState {
                client: Client::new()?,
                store: Mutex::new(Store::open(root.join("store"))?),
                chats: Mutex::default(),
                local: Arc::new(local),
                ort_dylib: local::ort_dylib(app.path().resource_dir().ok()),
                downloader: nslm_core::models::downloader()?,
                downloads: Mutex::default(),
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
            remote_models,
            local_tool_decide,
            session_get,
            session_op,
            session_delete,
            local_perf,
            local_device,
            local_precision,
            local_preload,
            models_manifest,
            models_installed,
            models_download,
            models_cancel,
            models_delete,
            models_verify,
            models_import,
            save_export,
            app_info,
            reminders,
            app_attention,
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
