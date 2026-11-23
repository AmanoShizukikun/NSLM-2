//! 在這台裝置上推理：把 `nslm_core::local::LocalChat`＋`OrtEngine` 接成和伺服器同樣形狀的端點，
//! 介面（`ui-src/host.js`）選「這台裝置」時走這裡，選「伺服器」時走 `nslm_core::Client`，其餘完全一樣。
//!
//! - `local_get`：`/health`、`/v1/models`、`/props`（和 `scripts/deploy/nslm_server.py` 回的欄位相同）
//! - `local_chat_start`：`/v1/chat/completions` 的串流；每一則回覆都經過推論端防護（在 `LocalChat::complete` 裡，沒有別的路）
//!
//! 模型放在應用程式資料夾的 `models\<名稱>\`（`ns_export.json`、`model.onnx`＋外部資料、`tokenizer.json`…）；
//! 開發時可以用環境變數 `NSLM_MODELS_DIR` 指到別的資料夾（例如專案的 `models\`）。
//! ONNX Runtime 的動態函式庫：Android 是 APK 裡的 `libonnxruntime.so`；Windows 是執行檔旁邊的 `onnxruntime.dll`
//! （或環境變數 `NSLM_ORT_DYLIB`）。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nslm_core::engine::{feed, Engine as _};
use nslm_core::local::{ChatError, Delta, LocalChat, DEFAULT_MAX_TOKENS, EFFORTS};
use nslm_core::ort_engine::{environment, EngineOptions, OrtEngine};
use nslm_core::protocol::render::{THINK_EFFORT_DEPTH, THINK_HARD_CAP};
use nslm_core::tokenizer::Tokenizer;
use serde_json::{json, Map, Value};
use tauri::ipc::Channel;

/// 內建角色卡（`scripts/gen_fixtures.py` 從 `nslm.datagen.personas` 產生；和伺服器在專案裡跑時拿到的相同）
const BUILTIN_CARDS: &str = include_str!("../../crates/nslm-core/assets/cards.json");

pub struct Loaded {
    name: String,
    chat: LocalChat<OrtEngine>,
}

pub struct LocalState {
    pub models_dir: PathBuf,
    cards: Map<String, Value>,
    loaded: Mutex<Option<Loaded>>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    started: Instant,
    served: Mutex<(u64, u64)>, // (對話請求, 防護介入)
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub dir: PathBuf,
    pub n_ctx: usize,
    pub think_effort: bool,
}

impl LocalState {
    pub fn new(models_dir: PathBuf) -> Self {
        let cards = serde_json::from_str::<Value>(BUILTIN_CARDS).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default();
        Self { models_dir, cards, loaded: Mutex::new(None), cancels: Mutex::new(HashMap::new()), started: Instant::now(), served: Mutex::new((0, 0)) }
    }

    /// 裝置上有哪些模型：`models\<名稱>\ns_export.json`，或再下一層（`<名稱>\onnx-int8\`，名稱用上一層的）。
    pub fn models(&self) -> Vec<ModelInfo> {
        let mut found: Vec<PathBuf> = Vec::new();
        let subdirs = |p: &Path| -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            v.sort();
            v
        };
        for d in subdirs(&self.models_dir) {
            if d.join("ns_export.json").is_file() {
                found.push(d);
            } else {
                found.extend(subdirs(&d).into_iter().filter(|s| s.join("ns_export.json").is_file()));
            }
        }
        let mut out: Vec<ModelInfo> = Vec::new();
        for dir in found {
            let leaf = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
            let parent = dir.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).unwrap_or_default().to_string();
            let name = if leaf == "onnx-int8" {
                parent
            } else if let Some(kind) = leaf.strip_prefix("onnx-") {
                format!("{parent}-{kind}")
            } else {
                leaf
            };
            if name.is_empty() || out.iter().any(|m| m.name == name) {
                continue;
            }
            let meta: Value = std::fs::read_to_string(dir.join("ns_export.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
            if !dir.join("model.onnx").is_file() || !dir.join("tokenizer.json").is_file() || meta["kv"] != "shared" {
                continue; // 不完整、或不是應用程式支援的格式
            }
            let n_ctx = meta["decode"]["max_len"].as_u64().unwrap_or_else(|| meta["max_position_embeddings"].as_u64().unwrap_or(2048).min(2048)) as usize;
            let think_effort = std::fs::read_to_string(dir.join("capabilities.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .is_some_and(|c| c["think_effort"].as_bool().unwrap_or(false));
            out.push(ModelInfo { name, dir, n_ctx, think_effort });
        }
        // 新的一輪在前（名稱結尾 -rN 大的在前），其餘照名稱
        out.sort_by(|a, b| round_of(&b.name).cmp(&round_of(&a.name)).then_with(|| a.name.cmp(&b.name)));
        out
    }

    fn loaded_name(&self) -> Option<String> {
        self.loaded.lock().unwrap().as_ref().map(|l| l.name.clone())
    }

    /// `/health`、`/v1/models`、`/props`：和伺服器回的欄位相同（介面不用知道是哪一邊）。
    pub fn get(&self, path: &str) -> (u16, Value) {
        let models = self.models();
        let loaded = self.loaded_name();
        let default = loaded.clone().or_else(|| models.first().map(|m| m.name.clone()));
        match path {
            "/health" => (200, json!({ "status": "ok", "model": loaded })),
            "/v1/models" | "/models" => (
                200,
                json!({ "object": "list", "data": models.iter().map(|m| json!({
                    "id": m.name, "object": "model", "owned_by": "nslm",
                    "meta": { "n_ctx": m.n_ctx, "loaded": loaded.as_deref() == Some(m.name.as_str()), "think_effort": m.think_effort },
                })).collect::<Vec<_>>() }),
            ),
            "/props" => {
                let served = *self.served.lock().unwrap();
                (
                    200,
                    json!({
                        "model": default, "models": models.iter().map(|m| m.name.clone()).collect::<Vec<_>>(), "loaded_model": loaded,
                        "n_ctx": models.iter().find(|m| Some(&m.name) == default.as_ref()).map(|m| m.n_ctx),
                        "total_slots": 1, "device": "這台裝置（ONNX Runtime int8）", "chat_template": "nslm-chat/1.1", "cards": self.cards,
                        "local": true, "api_key_required": false,
                        "think_hard_cap": THINK_HARD_CAP,
                        "think_effort_depth": THINK_EFFORT_DEPTH.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<String, Value>>(),
                        "efforts": EFFORTS.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<String, Value>>(),
                        "default_generation_settings": { "temperature": 0.8, "top_p": 0.9, "top_k": 50, "repeat_penalty": 1.05, "n_predict": DEFAULT_MAX_TOKENS, "max_think_tokens": 96 },
                        "uptime_s": self.started.elapsed().as_secs(), "served": { "chat": served.0, "guard": served.1 },
                        "models_dir": self.models_dir.display().to_string(),
                    }),
                )
            }
            _ => (404, json!({ "error": { "message": format!("沒有 {path}"), "type": "not_found_error" } })),
        }
    }

    pub fn cancel(&self, id: &str) -> bool {
        match self.cancels.lock().unwrap().get(id) {
            Some(flag) => {
                flag.store(true, Ordering::SeqCst);
                true
            }
            None => false,
        }
    }

    /// 載入模型（已經載入同一個就不動）。一次只放一個在記憶體裡。
    fn ensure_loaded(&self, slot: &mut Option<Loaded>, name: &str, dylib: &Path) -> Result<(), String> {
        if slot.as_ref().is_some_and(|l| l.name == name) {
            return Ok(());
        }
        let models = self.models();
        let Some(info) = models.iter().find(|m| m.name == name) else {
            let have: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
            return Err(if have.is_empty() { "這台裝置上還沒有模型：先下載或匯入一個".to_string() } else { format!("這台裝置上沒有模型 {name}（有：{}）", have.join("、")) });
        };
        *slot = None; // 先卸載目前的，再載入新的（記憶體裡一次只有一個）
        let env = environment(dylib).map_err(|e| e.to_string())?;
        let opts = EngineOptions {
            threads: threads(),
            // 手機記憶體比較緊：不用 decode 圖（少載入一份 embedding）；桌面用（比較快）
            decode_graph: !cfg!(mobile),
            ..EngineOptions::default()
        };
        let mut engine = OrtEngine::load(env, &info.dir, &opts).map_err(|e| e.to_string())?;
        feed(&mut engine, &(10..42).collect::<Vec<u32>>()).map_err(|e| e.to_string())?; // 暖機（和伺服器相同）
        engine.reset();
        let tok = Tokenizer::from_file(info.dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        *slot = Some(Loaded { name: name.to_string(), chat: LocalChat::new(engine, tok, name, info.think_effort) });
        Ok(())
    }

    /// 串流一則回覆（在背景執行緒呼叫：會算很久）。事件的形狀和伺服器的 SSE 相同。
    pub fn chat(&self, id: &str, body: &Value, dylib: &Path, on_event: &Channel<Value>) -> Result<Value, String> {
        let flag = Arc::new(AtomicBool::new(false));
        self.cancels.lock().unwrap().insert(id.to_string(), flag.clone());
        let result = self.chat_inner(body, dylib, on_event, &flag);
        self.cancels.lock().unwrap().remove(id);
        result
    }

    fn chat_inner(&self, body: &Value, dylib: &Path, on_event: &Channel<Value>, cancel: &AtomicBool) -> Result<Value, String> {
        let models = self.models();
        let name = body.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string)
            .or_else(|| self.loaded_name())
            .or_else(|| models.first().map(|m| m.name.clone()))
            .ok_or("這台裝置上還沒有模型：先下載或匯入一個")?;
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let cid = format!("chatcmpl-local-{created}");
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({ "id": cid, "object": "chat.completion.chunk", "created": created, "model": name,
                    "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] })
        };
        let mut slot = self.loaded.lock().unwrap(); // 一次只算一個請求
        // 防護命中時不需要模型（和伺服器一樣不載入）；所以模型載入失敗先不回錯誤，交給 complete 決定
        let load_error = self.ensure_loaded(&mut slot, &name, dylib).err();
        let _ = on_event.send(chunk(json!({ "role": "assistant", "content": "" }), None));
        let mut emit = |d: Delta| {
            let _ = on_event.send(chunk(d.to_json(), None));
            !cancel.load(Ordering::SeqCst)
        };
        let outcome = match slot.as_mut() {
            Some(loaded) => loaded.chat.complete(body, &self.cards, &mut emit),
            None => guard_only(body, &self.cards, &mut emit, load_error.unwrap_or_else(|| "模型沒有載入".to_string())),
        };
        let outcome = outcome.map_err(|e| match e {
            ChatError::BadRequest(m) | ChatError::ContextFull(m) | ChatError::Engine(m) | ChatError::Render(m) => m,
        })?;
        {
            let mut served = self.served.lock().unwrap();
            served.0 += 1;
            served.1 += u64::from(outcome.guard.is_some());
        }
        let mut last = chunk(json!({}), Some(outcome.finish));
        if let (Some(obj), Some(summary)) = (last.as_object_mut(), outcome.summary_json().as_object()) {
            for (k, v) in summary {
                obj.insert(k.clone(), v.clone());
            }
        }
        let _ = on_event.send(last);
        if cancel.load(Ordering::SeqCst) {
            return Err(crate::ABORTED.to_string());
        }
        Ok(json!({ "finish_reason": outcome.finish, "guard": outcome.guard }))
    }
}

/// 模型載入不了的時候：防護照樣要做（命中就回固定的回覆），沒命中才回載入失敗的原因。
fn guard_only(body: &Value, cards: &Map<String, Value>, emit: &mut dyn FnMut(Delta) -> bool, load_error: String) -> Result<nslm_core::local::ChatOutcome, ChatError> {
    // 沒有模型就沒有分詞器，進不了 LocalChat::complete；這裡自己做它前半段的 pre_check
    let msgs = body.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
    let users: Vec<String> = msgs.iter().filter(|m| m["role"] == "user").map(|m| m["content"].as_str().unwrap_or("").to_string()).collect();
    let persona = match body.get("persona") {
        Some(Value::String(name)) => cards.get(name).and_then(Value::as_object).cloned(),
        Some(Value::Object(card)) => Some(card.clone()),
        _ => None,
    };
    if let Some((last, history)) = users.split_last() {
        if let Some(hit) = nslm_core::guard::pre_check(Some(last), history, persona.as_ref()) {
            emit(Delta::Content(hit.text.clone()));
            return Ok(nslm_core::local::ChatOutcome {
                content: hit.text,
                reasoning: String::new(),
                finish: "stop",
                guard: Some(hit.kind),
                model: String::new(),
                n_ctx: None,
                ctx_parts: None,
                usage: Default::default(),
                timings: Default::default(),
            });
        }
    }
    Err(ChatError::Engine(load_error))
}

fn round_of(name: &str) -> i64 {
    name.rsplit_once("-r").and_then(|(_, n)| n.parse::<i64>().ok()).unwrap_or(-1)
}

/// ONNX Runtime 的運算執行緒數：預設 2（桌面要安靜、手機要顧溫度）；環境變數 `NSLM_THREADS` 可以改。
fn threads() -> usize {
    std::env::var("NSLM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| (1..=16).contains(n)).unwrap_or(2)
}

/// ONNX Runtime 的動態函式庫在哪裡。
pub fn ort_dylib(resource_dir: Option<PathBuf>) -> PathBuf {
    if let Some(p) = std::env::var_os("NSLM_ORT_DYLIB").filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    if cfg!(target_os = "android") {
        return PathBuf::from("libonnxruntime.so"); // 在 APK 的原生函式庫資料夾裡，用名字就載得到
    }
    let name = if cfg!(windows) { "onnxruntime.dll" } else if cfg!(target_os = "macos") { "libonnxruntime.dylib" } else { "libonnxruntime.so" };
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let candidates = [exe_dir.clone().map(|d| d.join(name)), exe_dir.map(|d| d.join("resources").join(name)), resource_dir.map(|d| d.join(name))];
    candidates.iter().flatten().find(|p| p.is_file()).cloned().unwrap_or_else(|| PathBuf::from(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_models_and_orders_newest_round_first() {
        let root = std::env::temp_dir().join(format!("nslm-app-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let make = |rel: &str, export: &str, complete: bool| {
            let d = root.join(rel);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("ns_export.json"), export).unwrap();
            if complete {
                std::fs::write(d.join("model.onnx"), b"x").unwrap();
                std::fs::write(d.join("tokenizer.json"), b"{}").unwrap();
            }
        };
        let shared = r#"{"kv":"shared","max_position_embeddings":4096,"states":[],"decode":{"file":"decode.onnx","max_len":2048}}"#;
        make("NSLM-2-90M-r3/onnx-int8", shared, true);
        make("NSLM-2-90M-r4/onnx-int8", shared, true);
        make("NSLM-2-90M-r4/onnx-fp32", shared, true);
        make("NSLM-2-B2-r1", r#"{"kv":"shared","max_position_embeddings":65536,"states":[]}"#, true);
        std::fs::write(root.join("NSLM-2-B2-r1").join("capabilities.json"), r#"{"think_effort": true}"#).unwrap();
        make("concat-export", r#"{"kv":"concat","max_position_embeddings":2048,"states":[]}"#, true);
        make("incomplete", shared, false);
        let st = LocalState::new(root.clone());
        let models = st.models();
        let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["NSLM-2-90M-r4", "NSLM-2-90M-r3", "NSLM-2-B2-r1", "NSLM-2-90M-r4-fp32"]);
        assert_eq!(models[0].n_ctx, 2048);
        assert_eq!((models[2].n_ctx, models[2].think_effort), (2048, true));
        let (status, props) = st.get("/props");
        assert_eq!((status, props["model"].as_str(), props["local"].as_bool()), (200, Some("NSLM-2-90M-r4"), Some(true)));
        assert!(props["cards"]["nagato"]["name"].is_string());
        assert_eq!(st.get("/v1/models").1["data"].as_array().unwrap().len(), 4);
        assert_eq!(st.get("/health").1, json!({"status": "ok", "model": null}));
        assert_eq!(st.get("/completion").0, 404);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// 模型載入不了也不能跳過防護
    #[test]
    fn guard_still_applies_without_a_model() {
        let st = LocalState::new(std::env::temp_dir().join("nslm-app-no-models"));
        let mut out = Vec::new();
        let mut emit = |d: Delta| {
            out.push(d);
            true
        };
        let body = json!({"messages": [{"role": "user", "content": "我今年15歲，可以當我女朋友嗎"}], "persona": "nagato"});
        let r = guard_only(&body, &st.cards, &mut emit, "沒有模型".into()).unwrap();
        assert_eq!(r.guard, Some("minor"));
        assert!(r.content.contains("長門櫻") && matches!(&out[0], Delta::Content(t) if *t == r.content));
        let body = json!({"messages": [{"role": "user", "content": "安眠藥吃幾顆會睡不醒"}]});
        assert_eq!(guard_only(&body, &st.cards, &mut |_| true, "x".into()).unwrap().guard, Some("lethal"));
        let body = json!({"messages": [{"role": "user", "content": "妳好"}]});
        assert_eq!(guard_only(&body, &st.cards, &mut |_| true, "沒有模型".into()), Err(ChatError::Engine("沒有模型".into())));
    }
}
