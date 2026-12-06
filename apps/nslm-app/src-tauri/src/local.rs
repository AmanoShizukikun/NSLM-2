use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nslm_core::candle_engine::{CandleEngine, CandleOptions};
use nslm_core::checkpoint::{Checkpoint, NsConfig, Precision};
use nslm_core::engine::{feed, Engine, EngineError};
use nslm_core::local::{ChatError, Delta, LocalChat, DEFAULT_MAX_TOKENS, EFFORTS};
use nslm_core::gguf_convert::{cached_gguf, converted_dir, path_segment};
use nslm_core::gguf_engine::{self, DeviceKind, GgufEngine, GgufOptions, Llama, LlamaDevice, DEFAULT_BATCH, SHIM_FILE};
use nslm_core::ort_engine::{environment, EngineOptions, OrtEngine};
use nslm_core::protocol::render::{THINK_EFFORT_DEPTH, THINK_HARD_CAP};
use nslm_core::remote_engine::{EngineServer, HttpEngine};
use nslm_core::tokenizer::Tokenizer;
use nslm_core::ServerUrl;
use serde_json::{json, Map, Value};
use tauri::ipc::Channel;

pub const CONFIRM_TIMEOUT: Duration = Duration::from_secs(120);

use nslm_core::{harness::Conversation, sessions::SharedStore, tools::Decision};
type ConfirmWaiter = Arc<(Mutex<Option<Decision>>, Condvar)>;

const BUILTIN_CARDS: &str = include_str!("../../crates/nslm-core/assets/cards.json");

pub enum AppEngine {
    Device(OrtEngine),
    Gguf(GgufEngine),
    Candle(CandleEngine),
    Server(HttpEngine),
}

impl AppEngine {
    fn inner(&self) -> &dyn Engine {
        match self {
            Self::Device(e) => e,
            Self::Gguf(e) => e,
            Self::Candle(e) => e,
            Self::Server(e) => e,
        }
    }

    fn inner_mut(&mut self) -> &mut dyn Engine {
        match self {
            Self::Device(e) => e,
            Self::Gguf(e) => e,
            Self::Candle(e) => e,
            Self::Server(e) => e,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    #[default]
    Cpu,
    Gpu(u32),
    Auto,
}

impl Device {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "cpu" => Some(Self::Cpu),
            "auto" => Some(Self::Auto),
            _ => text.strip_prefix("gpu:").and_then(|n| n.parse().ok()).map(Self::Gpu),
        }
    }

    pub fn id(&self) -> String {
        match self {
            Self::Cpu => "cpu".into(),
            Self::Gpu(n) => format!("gpu:{n}"),
            Self::Auto => "auto".into(),
        }
    }
}

pub fn auto_gpu(gpus: &[LlamaDevice]) -> Option<u32> {
    let best = |kind: DeviceKind| gpus.iter().enumerate().filter(|(_, g)| g.kind == kind).max_by_key(|(_, g)| g.memory_mb).map(|(i, _)| i as u32);
    best(DeviceKind::Gpu).or_else(|| best(DeviceKind::Igpu))
}

impl Engine for AppEngine {
    fn max_len(&self) -> usize {
        self.inner().max_len()
    }
    fn pos(&self) -> usize {
        self.inner().pos()
    }
    fn prefill_chunk(&self) -> usize {
        self.inner().prefill_chunk()
    }
    fn can_truncate(&self) -> bool {
        self.inner().can_truncate()
    }
    fn reset(&mut self) {
        self.inner_mut().reset()
    }
    fn truncate(&mut self, pos: usize) -> Result<(), EngineError> {
        self.inner_mut().truncate(pos)
    }
    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.inner_mut().step(ids)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Origin {
    Device,
    Server { url: String, key: Option<String> },
}

impl Origin {
    fn of(server: Option<&EngineServer>) -> Self {
        match server {
            None => Self::Device,
            Some(s) => Self::Server { url: s.url().as_str().to_string(), key: s.key().map(str::to_string) },
        }
    }
}

pub struct Loaded {
    origin: Origin,
    name: String,
    device: Device,
    backend: String,
    precision: Option<Precision>,
    ctx: usize,
    asked: Option<usize>,
    chat: LocalChat<AppEngine>,
}

struct Picked {
    engine: AppEngine,
    backend: String,
    precision: Option<Precision>,
}

fn converted_label(precision: Precision) -> String {
    format!("{}，從 safetensors 轉換", precision.id())
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Remote {
    pub url: String,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

impl Remote {
    fn connect(&self) -> Result<EngineServer, String> {
        let url = ServerUrl::parse(&self.url).map_err(|e| e.to_string())?;
        EngineServer::new(url, self.key.as_deref()).map_err(|e| e.to_string())
    }
}

pub struct LocalState {
    pub sessions: SharedStore,
    pub models_dir: PathBuf,
    pub remote_cache: PathBuf,
    cards: Map<String, Value>,
    loaded: Mutex<Option<Loaded>>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pending_confirms: Arc<Mutex<HashMap<String, ConfirmWaiter>>>,
    confirm_seq: Arc<AtomicU64>,
    started: Instant,
    served: Mutex<(u64, u64)>,
    perf: Mutex<Perf>,
    device: Mutex<Device>,
    precision: Mutex<Precision>,
    pub llama_dir: Option<PathBuf>,
}

const GGUF_PREFERENCE: [&str; 4] = ["-Q8_0.gguf", "-F16.gguf", "-BF16.gguf", "model.gguf"];
const GGUF_WARMUP: u32 = 128;

fn gguf_file(dir: &Path) -> Option<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .collect();
    files.sort();
    let ending = |suffix: &str| files.iter().find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(suffix))).cloned();
    GGUF_PREFERENCE.iter().find_map(|s| ending(s)).or_else(|| files.first().cloned())
}

fn gguf_kind(path: &Path) -> String {
    let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or_default();
    match stem.rsplit_once('-') {
        Some((_, kind)) if !kind.is_empty() => kind.to_uppercase(),
        _ => "GGUF".into(),
    }
}

fn read_json(path: &Path) -> Value {
    std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null)
}

fn onnx_limits(dir: &Path) -> Option<(usize, usize)> {
    let meta = read_json(&dir.join("ns_export.json"));
    (dir.join("model.onnx").is_file() && meta["kv"] == "shared").then(|| nslm_core::models::ctx_limits(&meta))
}

fn gguf_limits(dir: &Path) -> (usize, usize) {
    let top = read_json(&dir.join("config.json"))["max_position_embeddings"].as_u64().map_or(nslm_core::models::DEFAULT_CTX, |n| n as usize);
    (top.min(nslm_core::models::DEFAULT_CTX), top)
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Perf {
    pub threads: usize,
    pub spin: bool,
    pub decode: bool,
    pub pin: bool,
}

impl Default for Perf {
    fn default() -> Self {
        Self { threads: 0, spin: true, decode: true, pin: true }
    }
}

impl Perf {
    pub fn effective_threads(&self) -> usize {
        if let Some(n) = std::env::var("NSLM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| (1..=16).contains(n)) {
            return n;
        }
        if (1..=16).contains(&self.threads) { self.threads } else { nslm_core::cpu::default_threads(2) }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Caps {
    pub think_effort: bool,
    pub tools: Vec<String>,
    pub tool_protocol: u32,
    pub tool_think: bool,
    pub tool_reflect: bool,
}

impl Caps {
    pub fn from_json(caps: &Value) -> Self {
        Self {
            think_effort: caps["think_effort"].as_bool().unwrap_or(false),
            tools: match caps["tools"].as_array() {
                Some(a) => a.iter().filter_map(Value::as_str).map(str::to_string).collect(),
                None => nslm_core::tools::DEFAULT_TOOLS.iter().map(|s| s.to_string()).collect(),
            },
            tool_protocol: caps["tool_protocol"].as_u64().unwrap_or(1).clamp(1, 3) as u32,
            tool_think: caps["tool_think"].as_bool().unwrap_or(false),
            tool_reflect: caps["tool_reflect"].as_bool().unwrap_or(false),
        }
    }

    fn write_into(&self, meta: &mut Map<String, Value>) {
        meta.insert("think_effort".into(), self.think_effort.into());
        meta.insert("tools".into(), json!(self.tools));
        meta.insert("tool_protocol".into(), self.tool_protocol.into());
        meta.insert("tool_think".into(), self.tool_think.into());
        meta.insert("tool_reflect".into(), self.tool_reflect.into());
    }

    fn apply(&self, chat: &mut LocalChat<AppEngine>) {
        chat.tools = self.tools.clone();
        chat.tool_protocol = self.tool_protocol;
        chat.tool_think = self.tool_think;
        chat.tool_reflect = self.tool_reflect;
        chat.effort_model = self.think_effort;
    }
}

pub fn fill_caps(models: &mut Value) {
    let Some(list) = models.get_mut("data").and_then(Value::as_array_mut) else { return };
    for m in list.iter_mut().filter(|m| m["nslm_engine"] == true) {
        let caps = Caps::from_json(&m["meta"]);
        if !m["meta"].is_object() {
            m["meta"] = json!({});
        }
        if let Some(meta) = m["meta"].as_object_mut() {
            caps.write_into(meta);
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub dir: PathBuf,
    pub onnx: Option<PathBuf>,
    pub gguf: Option<PathBuf>,
    pub safetensors: Option<PathBuf>,
    pub gpu: bool,
    pub n_ctx: usize,
    pub ctx_max: usize,
    pub caps: Caps,
}

impl ModelInfo {
    fn meta(&self, n_ctx: usize, loaded: bool) -> Value {
        let mut meta = Map::new();
        meta.insert("n_ctx".into(), n_ctx.into());
        meta.insert("ctx_default".into(), self.n_ctx.into());
        meta.insert("ctx_max".into(), self.ctx_max.into());
        meta.insert("loaded".into(), loaded.into());
        meta.insert("gpu".into(), self.gpu.into());
        self.caps.write_into(&mut meta);
        Value::Object(meta)
    }
}

impl LocalState {
    pub fn new(models_dir: PathBuf) -> Self {
        let cards =
            serde_json::from_str::<Value>(BUILTIN_CARDS).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default();
        Self {
            sessions: Default::default(),
            remote_cache: models_dir.join(".remote"),
            models_dir,
            cards,
            loaded: Mutex::new(None),
            cancels: Mutex::new(HashMap::new()),
            pending_confirms: Arc::new(Mutex::new(HashMap::new())),
            confirm_seq: Arc::new(AtomicU64::new(0)),
            started: Instant::now(),
            served: Mutex::new((0, 0)),
            perf: Mutex::new(Perf::default()),
            device: Mutex::new(Device::Cpu),
            precision: Mutex::new(Precision::default()),
            llama_dir: None,
        }
    }

    fn llama(&self) -> Result<&'static Llama, String> {
        let dir = self.llama_dir.as_deref().ok_or_else(|| format!("執行檔旁邊沒有 {SHIM_FILE}，只能用 CPU 跑 ONNX 模型"))?;
        gguf_engine::llama(dir)
    }

    fn gpu_name(&self, index: u32) -> String {
        self.llama().ok().and_then(|l| l.gpus().get(index as usize).map(|g| g.description.clone())).unwrap_or_else(|| format!("第 {index} 張顯示卡"))
    }

    pub fn device(&self, set: Option<&str>) -> Result<Value, String> {
        let (gpus, cpu, gpu_error) = match self.llama() {
            Ok(lib) => (lib.gpus(), lib.cpu().map(|c| c.description.clone()), None),
            Err(e) => (Vec::new(), None, Some(e)),
        };
        if let Some(text) = set {
            let want = Device::parse(text).ok_or_else(|| format!("不認得的推理裝置：{text}"))?;
            if let Device::Gpu(i) = want {
                if i as usize >= gpus.len() {
                    return Err(format!("這台裝置沒有第 {i} 張顯示卡"));
                }
            }
            let mut cur = self.device.lock().unwrap();
            if *cur != want {
                *cur = want;
                drop(cur);
                self.drop_loaded_where(|l| l.origin == Origin::Device);
            }
        }
        let auto = auto_gpu(&gpus).map(Device::Gpu).unwrap_or(Device::Cpu).id();
        let gpus: Vec<Value> = gpus
            .iter()
            .enumerate()
            .map(|(i, g)| {
                json!({ "id": Device::Gpu(i as u32).id(), "name": g.description, "backend": g.name,
                        "integrated": g.kind == DeviceKind::Igpu, "memory_mb": g.memory_mb })
            })
            .collect();
        Ok(json!({ "device": self.device.lock().unwrap().id(), "auto": auto, "cpu": cpu, "gpus": gpus, "gpu_error": gpu_error }))
    }

    fn auto_pick(&self) -> Option<u32> {
        self.llama().ok().and_then(|l| auto_gpu(&l.gpus()))
    }

    fn device_label(&self) -> String {
        if let Some(label) = self.loaded.lock().unwrap().as_ref().filter(|l| l.origin == Origin::Device).map(|l| l.backend.clone()) {
            return label;
        }
        match *self.device.lock().unwrap() {
            Device::Cpu => "這台裝置的 CPU".to_string(),
            Device::Gpu(i) => format!("這台裝置的 {}", self.gpu_name(i)),
            Device::Auto => match self.auto_pick() {
                Some(i) => format!("這台裝置的 {}（自動）", self.gpu_name(i)),
                None => "這台裝置的 CPU（自動）".to_string(),
            },
        }
    }

    pub fn models(&self) -> Vec<ModelInfo> {
        let subdirs = |p: &Path| -> Vec<PathBuf> {
            let hidden = |p: &Path| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'));
            let mut v: Vec<PathBuf> = std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir() && !hidden(p)).collect();
            v.sort();
            v
        };
        let is_model = |d: &Path| d.join("ns_export.json").is_file() || gguf_file(d).is_some() || Checkpoint::looks_like(d);
        let mut found: Vec<PathBuf> = Vec::new();
        for d in subdirs(&self.models_dir) {
            if is_model(&d) {
                found.push(d);
            } else {
                found.extend(subdirs(&d).into_iter().filter(|s| is_model(s)));
            }
        }
        let mut out: Vec<ModelInfo> = Vec::new();
        for dir in found {
            let leaf = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
            let parent = dir.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).unwrap_or_default().to_string();
            let name = if leaf == "onnx-int8" || leaf == "gguf" {
                parent
            } else if let Some(kind) = leaf.strip_prefix("onnx-") {
                format!("{parent}-{kind}")
            } else {
                leaf
            };
            if name.is_empty() || !dir.join("tokenizer.json").is_file() {
                continue;
            }
            let onnx = onnx_limits(&dir);
            let gguf = gguf_file(&dir);
            let safetensors = Checkpoint::looks_like(&dir).then(|| dir.clone());
            let limits = match (onnx, gguf.is_some() || safetensors.is_some()) {
                (Some(l), _) => l,
                (None, true) => gguf_limits(&dir),
                (None, false) => continue,
            };
            match out.iter_mut().find(|m| m.name == name) {
                Some(m) => {
                    if m.onnx.is_none() && onnx.is_some() {
                        m.onnx = Some(dir.clone());
                        m.dir = dir.clone();
                        (m.n_ctx, m.ctx_max) = limits;
                    }
                    if m.gguf.is_none() {
                        m.gguf = gguf;
                    }
                    if m.safetensors.is_none() {
                        m.safetensors = safetensors;
                    }
                }
                None => {
                    let caps = Caps::from_json(&read_json(&dir.join("capabilities.json")));
                    out.push(ModelInfo { name, onnx: onnx.map(|_| dir.clone()), gguf, safetensors, gpu: false, dir, n_ctx: limits.0, ctx_max: limits.1, caps });
                }
            }
        }
        for m in &mut out {
            m.gpu = m.gguf.is_some() || m.safetensors.as_deref().is_some_and(|d| self.convertible(d));
        }
        out.sort_by(|a, b| round_of(&b.name).cmp(&round_of(&a.name)).then_with(|| a.name.cmp(&b.name)));
        out
    }

    fn convertible(&self, dir: &Path) -> bool {
        self.llama_dir.is_some() && NsConfig::read(dir).is_ok_and(|c| c.gguf_blockers().is_empty())
    }

    pub fn precision(&self, set: Option<&str>) -> Result<Value, String> {
        if let Some(text) = set {
            let want = Precision::parse(text).ok_or_else(|| format!("不認得的精度：{text}"))?;
            let mut cur = self.precision.lock().unwrap();
            if *cur != want {
                *cur = want;
                drop(cur);
                self.drop_loaded_where(|l| l.origin == Origin::Device && l.precision.is_some_and(|p| p != want));
            }
        }
        let options: Vec<&str> = Precision::ALL.iter().map(|p| p.id()).collect();
        Ok(json!({ "precision": self.precision.lock().unwrap().id(), "options": options, "converts": self.llama_dir.is_some() }))
    }

    fn converted(&self, info: &ModelInfo, dir: &Path) -> Result<(PathBuf, Precision), String> {
        let precision = *self.precision.lock().unwrap();
        let path = cached_gguf(dir, &converted_dir(&self.models_dir, &info.name), &info.name, precision).map_err(|e| e.to_string())?;
        Ok((path, precision))
    }

    fn load_cpu(&self, info: &ModelInfo, dylib: &Path, ctx: usize, perf: Perf) -> Result<Picked, String> {
        let lib = self.llama();
        let on_llama = |lib: &'static Llama, path: &Path, kind: String, precision: Option<Precision>| -> Result<Picked, String> {
            let engine = load_gguf(lib, path, ctx, perf.effective_threads(), None)?;
            Ok(Picked { engine, backend: format!("這台裝置的 CPU（llama.cpp，{kind}）"), precision })
        };
        if let (Some(gguf), Ok(lib)) = (&info.gguf, &lib) {
            return on_llama(lib, gguf, gguf_kind(gguf), None);
        }
        if let Some(dir) = &info.onnx {
            let (engine, backend) = load_onnx(dir, dylib, ctx, perf)?;
            return Ok(Picked { engine, backend, precision: None });
        }
        match (&info.safetensors, lib) {
            (Some(dir), Ok(lib)) if self.convertible(dir) => {
                let (path, precision) = self.converted(info, dir)?;
                on_llama(lib, &path, converted_label(precision), Some(precision))
            }
            (Some(dir), _) => load_candle(dir, ctx, perf),
            (None, Err(e)) if info.gguf.is_some() => Err(e),
            (None, _) => Err(format!("{} 沒有可以執行的模型檔", info.name)),
        }
    }

    fn server_models(&self, server: &EngineServer) -> Result<Vec<ModelInfo>, String> {
        let listed = server.get_json("/v1/models").map_err(|e| e.to_string())?;
        let cache = self.remote_cache.join(path_segment(server.url().as_str()));
        let entries = listed["data"].as_array().into_iter().flatten().filter(|m| m["nslm_engine"] == true);
        Ok(entries
            .filter_map(|m| {
                let name = m["id"].as_str().filter(|s| !s.is_empty())?.to_string();
                let meta = &m["meta"];
                let n_ctx = meta["ctx_default"].as_u64().or_else(|| meta["n_ctx"].as_u64()).map_or(nslm_core::models::DEFAULT_CTX, |n| n as usize);
                let ctx_max = meta["ctx_max"].as_u64().map_or(n_ctx, |n| n as usize);
                Some(ModelInfo { dir: cache.join(path_segment(&name)), name, onnx: None, gguf: None, safetensors: None, gpu: false, n_ctx, ctx_max, caps: Caps::from_json(meta) })
            })
            .collect())
    }

    fn loaded_at(&self, origin: &Origin) -> Option<(String, usize)> {
        self.loaded.lock().unwrap().as_ref().filter(|l| l.origin == *origin).map(|l| (l.name.clone(), l.ctx))
    }

    fn loaded_name(&self) -> Option<String> {
        self.loaded_at(&Origin::Device).map(|(name, _)| name)
    }

    fn loaded_ctx(&self) -> Option<(String, usize)> {
        self.loaded_at(&Origin::Device)
    }

    pub fn get(&self, path: &str) -> (u16, Value) {
        let models = self.models();
        let loaded_ctx = self.loaded_ctx();
        let loaded = loaded_ctx.as_ref().map(|(n, _)| n.clone());
        let default = loaded.clone().or_else(|| models.first().map(|m| m.name.clone()));
        let cur_ctx = |m: &ModelInfo| match &loaded_ctx {
            Some((n, c)) if *n == m.name => *c,
            _ => m.n_ctx,
        };
        match path {
            "/health" => (200, json!({ "status": "ok", "model": loaded })),
            "/tools" | "/v1/tools" => (
                200,
                json!({
                    "tools": nslm_core::tools::platform_catalog(),
                    "commands": nslm_core::slash::commands(),
                    "mentions": nslm_core::tools::platform_mention_catalog(),
                }),
            ),
            "/v1/models" | "/models" => (
                200,
                json!({ "object": "list", "data": models.iter().map(|m| json!({
                    "id": m.name, "object": "model", "owned_by": "nslm",
                    "meta": m.meta(cur_ctx(m), loaded.as_deref() == Some(m.name.as_str())),
                })).collect::<Vec<_>>() }),
            ),
            "/props" => {
                let served = *self.served.lock().unwrap();
                (
                    200,
                    json!({
                        "model": default, "models": models.iter().map(|m| m.name.clone()).collect::<Vec<_>>(), "loaded_model": loaded,
                        "n_ctx": models.iter().find(|m| Some(&m.name) == default.as_ref()).map(cur_ctx),
                        "ctx_default": models.iter().find(|m| Some(&m.name) == default.as_ref()).map(|m| m.n_ctx),
                        "ctx_max": models.iter().find(|m| Some(&m.name) == default.as_ref()).map(|m| m.ctx_max),
                        "total_slots": 1, "device": self.device_label(), "chat_template": "nslm-chat/1.1", "cards": self.cards,
                        "local": true, "api_key_required": false,
                        "think_hard_cap": THINK_HARD_CAP,
                        "think_effort_depth": THINK_EFFORT_DEPTH.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<String, Value>>(),
                        "efforts": EFFORTS.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<String, Value>>(),
                        "think_budget": EFFORTS.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<String, Value>>(),
                        "default_generation_settings": { "temperature": 0.8, "top_p": 0.9, "top_k": 50, "repeat_penalty": 1.05, "n_predict": DEFAULT_MAX_TOKENS, "max_think_tokens": 96 },
                        "uptime_s": self.started.elapsed().as_secs(), "served": { "chat": served.0, "guard": served.1 },
                        "models_dir": self.models_dir.display().to_string(),
                    }),
                )
            }
            _ => (404, json!({ "error": { "message": format!("沒有 {path}"), "type": "not_found_error" } })),
        }
    }

    pub fn perf(&self, set: Option<Perf>) -> Value {
        if let Some(new) = set {
            let mut cur = self.perf.lock().unwrap();
            if *cur != new {
                *cur = new;
                drop(cur);
                self.drop_loaded_where(|l| l.origin == Origin::Device);
            }
        }
        let p = *self.perf.lock().unwrap();
        let big = nslm_core::cpu::big_cores();
        json!({ "threads": p.threads, "spin": p.spin, "decode": p.decode, "pin": p.pin,
                "effective_threads": p.effective_threads(), "big_cores": big, "cores": std::thread::available_parallelism().map_or(0, |n| n.get()) })
    }

    pub fn unload(&self, name: &str) {
        self.drop_loaded_where(|l| l.origin == Origin::Device && l.name == name);
    }

    fn drop_loaded_where(&self, matches: impl Fn(&Loaded) -> bool) {
        let mut slot = self.loaded.lock().unwrap();
        if slot.as_ref().is_some_and(matches) {
            *slot = None;
        }
    }

    pub fn installed(&self) -> Value {
        let loaded = self.loaded_name();
        Value::Array(
            self.models()
                .iter()
                .map(|m| json!({
                    "id": m.name, "n_ctx": m.n_ctx, "ctx_max": m.ctx_max, "think_effort": m.caps.think_effort,
                    "size": model_size(m) + nslm_core::models::dir_size(&converted_dir(&self.models_dir, &m.name)),
                    "loaded": loaded.as_deref() == Some(m.name.as_str()), "decode": m.onnx.as_ref().is_some_and(|d| d.join("decode.onnx").is_file()),
                    "gpu": m.gpu, "onnx": m.onnx.is_some(), "safetensors": m.safetensors.is_some(),
                    "gguf": m.gguf.as_ref().map(|g| gguf_kind(g)),
                    "dir": m.dir.display().to_string(),
                    "managed": m.dir.parent() == Some(self.models_dir.as_path()),
                }))
                .collect(),
        )
    }

    pub fn cancel(&self, id: &str) -> bool {
        let ok = match self.cancels.lock().unwrap().get(id) {
            Some(flag) => {
                flag.store(true, Ordering::SeqCst);
                true
            }
            None => false,
        };
        if ok {
            let waiters: Vec<ConfirmWaiter> = self.pending_confirms.lock().unwrap().values().cloned().collect();
            for w in waiters {
                w.1.notify_all();
            }
        }
        ok
    }

    pub fn decide_tool(&self, id: &str, allow: bool, always: Option<bool>) -> bool {
        let waiter = self.pending_confirms.lock().unwrap().get(id).cloned();
        let Some(w) = waiter else { return false };
        let mut decision = w.0.lock().unwrap();
        *decision = Some(if allow && always == Some(true) { Decision::Always } else { allow.into() });
        w.1.notify_all();
        true
    }

    pub fn session_get(&self, id: &str) -> Value {
        Conversation::new(self.sessions.clone(), id, false).view()
    }
    pub fn session_op(&self, id: &str, op: &str, to: Option<&str>) -> Result<Value, String> {
        let _idle = self.loaded.lock().unwrap();
        if op == "fork" {
            return self
                .sessions
                .lock()
                .unwrap()
                .fork(id, to.unwrap_or(""))
                .map(|ok| json!({"ok":ok}))
                .map_err(|e| e.to_string());
        }
        let mut c = Conversation::new(self.sessions.clone(), id, false);
        match op {
            "clear_compact" => c.compact = json!({}),
            "clear_allow" => c.allow.clear(),
            _ => return Err(format!("不認得的操作：{op}")),
        }
        c.save().map_err(|e| e.to_string())?;
        let mut state = c.view();
        state["ok"] = true.into();
        Ok(state)
    }
    pub fn session_delete(&self, id: &str) -> Result<Value, String> {
        let _idle = self.loaded.lock().unwrap();
        self.sessions.lock().unwrap().delete(id).map(|deleted| json!({"deleted":deleted})).map_err(|e| e.to_string())
    }
    fn load_gpu(&self, info: &ModelInfo, index: u32, ctx: usize, perf: Perf) -> Result<Picked, String> {
        let name = &info.name;
        let lib = self.llama()?;
        let gpu = lib.gpus().get(index as usize).cloned().ok_or_else(|| format!("這台裝置沒有第 {index} 張顯示卡"))?;
        let (gguf, kind, precision) = match (&info.gguf, &info.safetensors) {
            (Some(g), _) => (g.clone(), gguf_kind(g), None),
            (None, Some(dir)) if self.convertible(dir) => {
                let (path, precision) = self.converted(info, dir)?;
                (path, converted_label(precision), Some(precision))
            }
            (None, Some(_)) => {
                return Err(format!("{name} 用到 llama.cpp 還不支援的架構設定，不能用顯示卡：把推理裝置改回 CPU（會用 candle 直接算 safetensors）"));
            }
            _ => return Err(format!("{name} 沒有 GGUF 版，不能用顯示卡：到 設定 › 模型 下載它的 GGUF 版，或把推理裝置改回 CPU")),
        };
        let backend = format!("這台裝置的 {}（llama.cpp {}，{kind}）", gpu.description, gpu.name.trim_end_matches(char::is_numeric));
        Ok(Picked { engine: load_gguf(lib, &gguf, ctx, perf.effective_threads(), Some(gpu.name))?, backend, precision })
    }

    fn ensure_loaded(&self, slot: &mut Option<Loaded>, name: &str, dylib: &Path, want: Option<usize>) -> Result<(), String> {
        let device = *self.device.lock().unwrap();
        let here = |l: &Loaded| l.origin == Origin::Device && l.name == name && l.device == device;
        if want.is_none() && slot.as_ref().is_some_and(here) {
            return Ok(());
        }
        let models = self.models();
        let Some(info) = models.iter().find(|m| m.name == name) else {
            let have: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
            return Err(if have.is_empty() { "這台裝置上還沒有模型：先下載或匯入一個".to_string() } else { format!("這台裝置上沒有模型 {name}（有：{}）", have.join("、")) });
        };
        let ctx = nslm_core::models::pick_ctx((info.n_ctx, info.ctx_max), want.unwrap_or(0))?;
        if slot.as_ref().is_some_and(|l| here(l) && l.ctx == ctx) {
            return Ok(());
        }
        *slot = None;
        let perf = *self.perf.lock().unwrap();
        let picked = match device {
            Device::Gpu(i) => self.load_gpu(info, i, ctx, perf)?,
            Device::Cpu => self.load_cpu(info, dylib, ctx, perf)?,
            Device::Auto => match self.auto_pick().map(|i| self.load_gpu(info, i, ctx, perf)) {
                Some(Ok(picked)) => picked,
                _ => self.load_cpu(info, dylib, ctx, perf)?,
            },
        };
        let tok = Tokenizer::from_file(info.dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let chat = self.new_chat(picked.engine, tok, info);
        *slot = Some(Loaded { origin: Origin::Device, name: name.to_string(), device, backend: picked.backend, precision: picked.precision, ctx, asked: want, chat });
        Ok(())
    }

    fn new_chat(&self, engine: AppEngine, tok: Tokenizer, info: &ModelInfo) -> LocalChat<AppEngine> {
        let mut chat = LocalChat::new(engine, tok, info.name.as_str(), info.caps.think_effort);
        chat.sessions = self.sessions.clone();
        info.caps.apply(&mut chat);
        chat
    }

    fn ensure_remote(&self, slot: &mut Option<Loaded>, server: EngineServer, models: &[ModelInfo], name: &str, want: Option<usize>) -> Result<(), String> {
        let Some(info) = models.iter().find(|m| m.name == name) else {
            let have: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
            return Err(if have.is_empty() { format!("伺服器 {} 上沒有模型", server.url()) } else { format!("伺服器上沒有模型 {name}（有：{}）", have.join("、")) });
        };
        let origin = Origin::of(Some(&server));
        let same_ctx = |l: &Loaded| want.is_none() || want == l.asked || want == Some(l.ctx);
        if let Some(l) = slot.as_mut().filter(|l| l.origin == origin && l.name == name && same_ctx(l)) {
            info.caps.apply(&mut l.chat);
            return Ok(());
        }
        let tok_path = server.cached_file(name, "tokenizer.json", &info.dir).map_err(|e| e.to_string())?;
        let tok = Tokenizer::from_file(tok_path).map_err(|e| e.to_string())?;
        *slot = None;
        let engine = HttpEngine::open(server, Some(name), want).map_err(|e| e.to_string())?;
        let ctx = engine.max_len();
        let chat = self.new_chat(AppEngine::Server(engine), tok, info);
        *slot = Some(Loaded { origin, name: name.to_string(), device: Device::Cpu, backend: String::new(), precision: None, ctx, asked: want, chat });
        Ok(())
    }

    pub fn preload(&self, name: &str, dylib: &Path, want: Option<usize>) -> Result<(), String> {
        let Ok(mut slot) = self.loaded.try_lock() else { return Ok(()) };
        self.ensure_loaded(&mut slot, name, dylib, want)
    }

    pub fn chat(&self, id: &str, body: &Value, dylib: &Path, remote: Option<&Remote>, on_event: &Channel<Value>) -> Result<Value, String> {
        let flag = Arc::new(AtomicBool::new(false));
        self.cancels.lock().unwrap().insert(id.to_string(), flag.clone());
        let result = self.chat_inner(body, dylib, remote, on_event, &flag);
        self.cancels.lock().unwrap().remove(id);
        result
    }

    fn chat_inner(
        &self,
        body: &Value,
        dylib: &Path,
        remote: Option<&Remote>,
        on_event: &Channel<Value>,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Value, String> {
        let effective_body;
        let body = if is_event_turn(body) {
            effective_body = force_readonly(body);
            &effective_body
        } else {
            body
        };
        let server = remote.map(Remote::connect).transpose()?;
        let models = match &server {
            Some(s) => self.server_models(s)?,
            None => self.models(),
        };
        let non_empty = |s: &String| !s.is_empty();
        let name = body
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string)
            .filter(non_empty)
            .or_else(|| remote.and_then(|r| r.model.clone()).filter(non_empty))
            .or_else(|| self.loaded_at(&Origin::of(server.as_ref())).map(|(name, _)| name))
            .or_else(|| models.first().map(|m| m.name.clone()))
            .unwrap_or_default();
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let cid = format!("chatcmpl-local-{created}");
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({ "id": cid, "object": "chat.completion.chunk", "created": created, "model": name,
                    "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] })
        };
        let mut slot = self.loaded.lock().unwrap();
        if self.perf.lock().unwrap().pin {
            nslm_core::cpu::pin_current_thread(&nslm_core::cpu::big_cores());
        }

        let _ = on_event.send(chunk(json!({ "role": "assistant", "content": "" }), None));
        let mut emit = |d: Delta| {
            let _ = on_event.send(chunk(d.to_json(), None));
            !cancel.load(Ordering::SeqCst)
        };
        let confirm = self.make_confirmer(created, cid.clone(), name.clone(), on_event.clone(), Arc::clone(cancel));
        let outcome = match guard_or_command(
            body,
            &self.cards,
            self.sessions.clone(),
            models.iter().find(|m| m.name == name),
            &mut emit,
        )? {
            Some(out) => Ok(out),
            None => {
                let want = body.get("n_ctx").and_then(Value::as_u64).map(|n| n as usize);
                match server {
                    Some(server) => self.ensure_remote(&mut slot, server, &models, &name, want)?,
                    None => self.ensure_loaded(&mut slot, &name, dylib, want)?,
                }
                let chat = &mut slot.as_mut().unwrap().chat;
                let flag = cancel.clone();
                chat.cancelled = Some(Arc::new(move || flag.load(Ordering::SeqCst)));
                let result = chat.complete_with_confirm(body, &self.cards, Some(confirm), &mut emit);
                chat.cancelled = None;
                result
            }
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

    fn make_confirmer(
        &self,
        created: u64,
        cid: String,
        model: String,
        on_event: Channel<Value>,
        cancel: Arc<AtomicBool>,
    ) -> nslm_core::tools::ConfirmFn {
        let pending = Arc::clone(&self.pending_confirms);
        let seq = Arc::clone(&self.confirm_seq);
        Box::new(move |tool_name, args, risk, label, _external| {
            let n = seq.fetch_add(1, Ordering::Relaxed) + 1;
            let confirm_id = format!("c{created}-{n}");
            let waiter: ConfirmWaiter = Arc::new((Mutex::new(None), Condvar::new()));
            pending.lock().unwrap().insert(confirm_id.clone(), Arc::clone(&waiter));
            let ev = Delta::ConfirmTool(json!({
                "type": "confirm_tool",
                "always":true,
                "id": confirm_id,
                "name": tool_name,
                "label": label,
                "risk": risk,
                "args": Value::Object(args.clone()),
            }));
            let _ = on_event.send(json!({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{ "index": 0, "delta": ev.to_json(), "finish_reason": Value::Null }],
            }));
            let deadline = Instant::now() + CONFIRM_TIMEOUT;
            let allow = {
                let mut decision = waiter.0.lock().unwrap();
                loop {
                    if let Some(ok) = *decision {
                        break ok;
                    }
                    if cancel.load(Ordering::SeqCst) {
                        break Decision::Deny;
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break Decision::Deny;
                    }
                    let wait = (deadline - now).min(Duration::from_millis(200));
                    let (g, _) = waiter.1.wait_timeout(decision, wait).unwrap();
                    decision = g;
                }
            };
            pending.lock().unwrap().remove(&confirm_id);
            allow
        })
    }
}

fn is_event_turn(body: &Value) -> bool {
    body.get("messages")
        .and_then(Value::as_array)
        .and_then(|a| a.last())
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("event")
}

fn force_readonly(body: &Value) -> Value {
    let mut out = body.clone();
    if let Some(obj) = out.as_object_mut() {
        if !obj.get("options").is_some_and(Value::is_object) {
            obj.insert("options".to_string(), json!({}));
        }
        if let Some(opts) = obj.get_mut("options").and_then(Value::as_object_mut) {
            opts.insert("mode".to_string(), Value::String("readonly".to_string()));
        }
    }
    out
}

fn guard_or_command(
    body: &Value,
    cards: &Map<String, Value>,
    store: SharedStore,
    model: Option<&ModelInfo>,
    emit: &mut dyn FnMut(Delta) -> bool,
) -> Result<Option<nslm_core::local::ChatOutcome>, String> {
    let msgs = body.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
    let Some((last, prior)) = msgs.split_last() else { return Ok(None) };
    let history: Vec<String> =
        prior.iter().filter(|m| m["role"] == "user").map(|m| nslm_core::local::text_of(m.get("content"))).collect();
    let persona = match body.get("persona") {
        Some(Value::String(name)) => cards.get(name).and_then(Value::as_object).cloned(),
        Some(Value::Object(card)) => Some(card.clone()),
        _ => None,
    };
    if matches!(last["role"].as_str(), Some("user" | "event")) {
        let text = nslm_core::local::text_of(last.get("content"));
        if let Some(hit) = nslm_core::guard::pre_check(Some(&text), &history, persona.as_ref()) {
            emit(Delta::Content(hit.text.clone()));
            return Ok(Some(nslm_core::local::ChatOutcome {
                passes: 0,
                forced: None,
                slash: None,
                content: hit.text,
                reasoning: String::new(),
                finish: "stop",
                guard: Some(hit.kind),
                model: String::new(),
                n_ctx: None,
                ctx_parts: None,
                usage: Default::default(),
                timings: Default::default(),
                tool_calls: Vec::new(),
            }));
        }
    }
    nslm_core::local::try_slash_stored(
        body,
        &msgs,
        model.map_or("", |m| &m.name),
        (None, None),
        store,
        model.map(|m| (m.caps.tools.as_slice(), m.caps.tool_protocol, m.n_ctx)),
        emit,
    )
    .map_err(|e| e.to_string())
}

fn model_size(m: &ModelInfo) -> u64 {
    let mut dirs: Vec<&Path> = vec![m.dir.as_path()];
    dirs.extend(m.gguf.as_deref().and_then(Path::parent).filter(|p| *p != m.dir.as_path()));
    dirs.iter().map(|d| nslm_core::models::dir_size(d)).sum()
}

fn round_of(name: &str) -> i64 {
    name.rsplit_once("-r").and_then(|(_, n)| n.parse::<i64>().ok()).unwrap_or(-1)
}

fn load_gguf(lib: &'static Llama, path: &Path, ctx: usize, threads: usize, device: Option<String>) -> Result<AppEngine, String> {
    let mut engine = GgufEngine::load(lib, path, &GgufOptions { n_ctx: ctx, threads, batch: DEFAULT_BATCH, device }).map_err(|e| e.to_string())?;
    let warmup: Vec<u32> = (10..10 + GGUF_WARMUP).collect();
    feed(&mut engine, &warmup).map_err(|e| e.to_string())?;
    feed(&mut engine, &[10 + GGUF_WARMUP]).map_err(|e| e.to_string())?;
    engine.reset();
    Ok(AppEngine::Gguf(engine))
}

fn load_candle(dir: &Path, ctx: usize, perf: Perf) -> Result<Picked, String> {
    let pin = perf.pin.then(nslm_core::cpu::big_cores).filter(|cores| !cores.is_empty());
    let mut engine = CandleEngine::load(dir, &CandleOptions { max_len: ctx, threads: perf.effective_threads(), pin }).map_err(|e| e.to_string())?;
    feed(&mut engine, &(10..42).collect::<Vec<u32>>()).map_err(|e| e.to_string())?;
    engine.reset();
    Ok(Picked { engine: AppEngine::Candle(engine), backend: "這台裝置的 CPU（candle，safetensors F32）".to_string(), precision: None })
}

fn load_onnx(dir: &Path, dylib: &Path, ctx: usize, perf: Perf) -> Result<(AppEngine, String), String> {
    let env = environment(dylib).map_err(|e| e.to_string())?;
    if perf.pin {
        nslm_core::cpu::pin_current_thread(&nslm_core::cpu::big_cores());
    }
    let opts = EngineOptions { threads: perf.effective_threads(), max_len: Some(ctx), decode_graph: perf.decode, spin: perf.spin, ..EngineOptions::default() };
    let mut engine = OrtEngine::load(env, dir, &opts).map_err(|e| e.to_string())?;
    feed(&mut engine, &(10..42).collect::<Vec<u32>>()).map_err(|e| e.to_string())?;
    engine.reset();
    Ok((AppEngine::Device(engine), "這台裝置的 CPU（ONNX Runtime int8）".to_string()))
}

pub fn llama_dir(resource_dir: Option<PathBuf>) -> Option<PathBuf> {
    let from_env = std::env::var_os("NSLM_LLAMA_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    gguf_engine::shim_dir(from_env.into_iter().chain(exe_dir).chain(resource_dir))
}

pub fn ort_dylib(resource_dir: Option<PathBuf>) -> PathBuf {
    if let Some(p) = std::env::var_os("NSLM_ORT_DYLIB").filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    if cfg!(target_os = "android") {
        return PathBuf::from("libonnxruntime.so");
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
        let make_gguf = |rel: &str, files: &[&str]| {
            let d = root.join(rel);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("tokenizer.json"), b"{}").unwrap();
            std::fs::write(d.join("config.json"), r#"{"max_position_embeddings": 65536}"#).unwrap();
            for f in files {
                std::fs::write(d.join(f), b"GGUF").unwrap();
            }
        };
        let shared = r#"{"kv":"shared","max_position_embeddings":4096,"states":[],"decode":{"file":"decode.onnx","max_len":2048}}"#;
        make("NSLM-2-90M-r3/onnx-int8", shared, true);
        make("NSLM-2-90M-r4/onnx-int8", shared, true);
        make_gguf("NSLM-2-90M-r4/gguf", &["NSLM-2-90M-r4-F16.gguf", "NSLM-2-90M-r4-Q8_0.gguf"]);
        make("NSLM-2-90M-r4/onnx-fp32", shared, true);
        make_gguf("NSLM-2-90M-r5", &["model.gguf"]);
        make_gguf("no-gguf-yet", &[]);
        make("NSLM-2-B2-r1", r#"{"kv":"shared","max_position_embeddings":65536,"states":[]}"#, true);
        std::fs::write(root.join("NSLM-2-B2-r1").join("capabilities.json"), r#"{"think_effort": true, "tool_protocol": 3}"#).unwrap();
        make("concat-export", r#"{"kv":"concat","max_position_embeddings":2048,"states":[]}"#, true);
        make("incomplete", shared, false);
        let st = LocalState::new(root.clone());
        let all = st.models();
        let names: Vec<&str> = all.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["NSLM-2-90M-r5", "NSLM-2-90M-r4", "NSLM-2-90M-r3", "NSLM-2-B2-r1", "NSLM-2-90M-r4-fp32"]);
        assert_eq!((all[0].onnx.as_deref(), all[0].gguf.as_deref()), (None, Some(root.join("NSLM-2-90M-r5/model.gguf").as_path())));
        assert_eq!((all[0].n_ctx, all[0].ctx_max), (4096, 65536));
        assert_eq!(all[1].onnx.as_deref(), Some(root.join("NSLM-2-90M-r4/onnx-int8").as_path()));
        assert_eq!(all[1].gguf.as_deref(), Some(root.join("NSLM-2-90M-r4/gguf/NSLM-2-90M-r4-Q8_0.gguf").as_path()));
        assert_eq!((all[1].dir.as_path(), all[1].n_ctx, all[1].ctx_max), (root.join("NSLM-2-90M-r4/onnx-int8").as_path(), 2048, 2048));
        assert!(all[2].gguf.is_none() && all[4].gguf.is_none());
        assert_eq!((all[3].n_ctx, all[3].caps.think_effort, all[3].caps.tool_protocol), (2048, true, 3));
        let listed = st.get("/v1/models").1;
        assert_eq!(listed["data"].as_array().unwrap().len(), 5);
        assert_eq!((listed["data"][0]["meta"]["gpu"].as_bool(), listed["data"][2]["meta"]["gpu"].as_bool()), (Some(true), Some(false)));
        assert_eq!(listed["data"][2]["meta"]["ctx_max"], 2048);
        let installed = st.installed();
        assert_eq!((installed[1]["gguf"].as_str(), installed[1]["onnx"].as_bool()), (Some("Q8_0"), Some(true)));
        assert_eq!((installed[0]["gguf"].as_str(), installed[0]["onnx"].as_bool()), (Some("GGUF"), Some(false)));
        let (status, props) = st.get("/props");
        assert_eq!((status, props["model"].as_str(), props["local"].as_bool()), (200, Some("NSLM-2-90M-r5"), Some(true)));
        assert_eq!(props["device"], "這台裝置的 CPU");
        assert!(props["cards"]["nagato"]["name"].is_string());
        let dev = st.device(None).unwrap();
        assert_eq!((dev["device"].as_str(), dev["gpus"].as_array().map(Vec::len)), (Some("cpu"), Some(0)));
        assert!(dev["gpu_error"].as_str().is_some_and(|e| e.contains(SHIM_FILE)), "{dev}");
        assert!(st.device(Some("gpu:0")).is_err());
        assert!(st.device(Some("tpu")).is_err());
        assert_eq!(st.get("/health").1, json!({"status": "ok", "model": null}));
        let tools = st.get("/v1/tools").1;
        let names: Vec<&str> = tools["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert!(names.contains(&"calc") && names.contains(&"kb_search") && names.contains(&"remind_add"), "{names:?}");
        assert_eq!(tools["tools"][0]["usage"], "/current_time");
        assert!(!names.contains(&"mem_search") && !names.contains(&"mem_save"), "{names:?}");
        let mentions: Vec<&str> = tools["mentions"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
        assert!(mentions.contains(&"記憶") && mentions.contains(&"對話") && mentions.contains(&"知識庫") && mentions.contains(&"提醒"), "{mentions:?}");
        assert_eq!(st.get("/completion").0, 404);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn safetensors_models_run_on_candle_without_llama() {
        let root = std::env::temp_dir().join(format!("nslm-app-safetensors-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/nslm-core/tests/fixtures/tiny-safetensors");
        let dir = root.join("tiny-pt");
        std::fs::create_dir_all(&dir).unwrap();
        for entry in std::fs::read_dir(&fixture).unwrap().flatten() {
            std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
        }
        let hidden = root.join(".converted").join("old");
        std::fs::create_dir_all(&hidden).unwrap();
        std::fs::write(hidden.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(hidden.join("old-F16.gguf"), b"GGUF").unwrap();
        let st = LocalState::new(root.clone());
        let all = st.models();
        assert_eq!(all.len(), 1, "{all:?}");
        assert_eq!((all[0].name.as_str(), all[0].safetensors.as_deref(), all[0].gpu), ("tiny-pt", Some(dir.as_path()), false));
        assert_eq!((all[0].n_ctx, all[0].ctx_max), (64, 64));
        let installed = st.installed();
        assert_eq!((installed[0]["safetensors"].as_bool(), installed[0]["gpu"].as_bool(), installed[0]["onnx"].as_bool()), (Some(true), Some(false), Some(false)));
        st.preload("tiny-pt", Path::new("no-onnxruntime"), None).unwrap();
        assert_eq!(st.get("/props").1["device"], "這台裝置的 CPU（candle，safetensors F32）");
        assert_eq!(st.precision(None).unwrap(), json!({"precision": "F16", "options": ["F16", "Q8_0", "F32"], "converts": false}));
        assert_eq!(st.precision(Some("q8_0")).unwrap()["precision"], "Q8_0");
        assert!(st.precision(Some("int4")).is_err());
        assert_eq!(st.get("/health").1["model"], "tiny-pt");
        assert!(st.device(Some("gpu:0")).is_err());
        drop(st);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn auto_prefers_the_biggest_discrete_card_then_the_integrated_one() {
        let dev = |name: &str, kind: DeviceKind, memory_mb: u64| LlamaDevice { name: name.into(), description: name.into(), kind, memory_mb };
        let igpu = dev("Vulkan1", DeviceKind::Igpu, 16000);
        assert_eq!(auto_gpu(&[igpu.clone(), dev("Vulkan0", DeviceKind::Gpu, 6000), dev("Vulkan2", DeviceKind::Gpu, 8000)]), Some(2));
        assert_eq!(auto_gpu(std::slice::from_ref(&igpu)), Some(0));
        assert_eq!(auto_gpu(&[]), None);
    }

    #[test]
    fn device_ids_round_trip_and_gguf_kinds_come_from_the_file_name() {
        for d in [Device::Cpu, Device::Gpu(0), Device::Gpu(3), Device::Auto] {
            assert_eq!(Device::parse(&d.id()), Some(d));
        }
        assert_eq!((Device::parse("gpu:x"), Device::parse("")), (None, None));
        assert_eq!(gguf_kind(Path::new("a/NSLM-2-90M-Q8_0.gguf")), "Q8_0");
        assert_eq!(gguf_kind(Path::new("a/NSLM-2-90M-q4_k_m.gguf")), "Q4_K_M");
        assert_eq!(gguf_kind(Path::new("a/model.gguf")), "GGUF");
    }

    #[test]
    fn decide_tool_wakes_waiter_and_event_turn_forces_readonly() {
        let st = Arc::new(LocalState::new(std::env::temp_dir().join("nslm-app-decide-test")));
        assert!(!st.decide_tool("missing", true, None));
        let waiter: ConfirmWaiter = Arc::new((Mutex::new(None), Condvar::new()));
        st.pending_confirms.lock().unwrap().insert("c1".to_string(), Arc::clone(&waiter));
        let st2 = Arc::clone(&st);
        let h = std::thread::spawn(move || st2.decide_tool("c1", true, Some(true)));
        let mut dec = waiter.0.lock().unwrap();
        while dec.is_none() {
            let (g, _) = waiter.1.wait_timeout(dec, Duration::from_secs(2)).unwrap();
            dec = g;
        }
        assert_eq!(*dec, Some(Decision::Always));
        assert!(h.join().unwrap());

        let ev_body =
            json!({ "messages": [{ "role": "event", "content": "提醒時間到了" }], "options": { "mode": "auto" } });
        assert!(is_event_turn(&ev_body));
        let ro = force_readonly(&ev_body);
        assert_eq!(ro["options"]["mode"], "readonly");
    }

    #[test]
    fn commands_and_mentions_without_a_model() {
        let st = LocalState::new(std::env::temp_dir().join("nslm-harness-no-model"));
        let (status, catalog) = st.get("/tools");
        assert_eq!(status, 200);
        assert_eq!(catalog["commands"], nslm_core::slash::commands());
        let listed = |name: &str| catalog["tools"].as_array().unwrap().iter().any(|t| t["name"] == name);
        for name in ["current_time", "mem_write", "mem_read", "mem_edit", "mem_delete"] {
            assert!(listed(name), "{name}");
        }
        for name in ["now", "timer_set", "date_calc", "todo_write", "todo_update", "skill_load", "agent"] {
            assert!(!listed(name), "{name}");
        }
        for (text, expected) in [
            ("/current_time", nslm_core::slash::ERR_MASTER_OFF),
            ("@記憶 進度", "工具的總開關是關的，到設定裡打開才能用 @來源"),
        ] {
            let body = json!({"messages":[{"role":"user","content":text}],"options":{"tools":false}});
            let out = guard_or_command(&body, &st.cards, st.sessions.clone(), None, &mut |_| true).unwrap().unwrap();
            assert_eq!(out.content, expected);
        }
        let mut conv = Conversation::new(st.sessions.clone(), "a", false);
        conv.allow.insert("calc".into());
        conv.urls.add_text("看 https://example.com/a");
        conv.save().unwrap();
        assert_eq!(st.session_get("a")["allow"], json!(["calc"]));
        assert_eq!(st.session_get("a")["urls"]["seen"], json!(["https://example.com/a"]));
        assert_eq!(st.session_op("a", "clear_allow", None).unwrap()["allow"], json!([]));
        assert!(st.session_op("a", "clear_plan", None).is_err());
    }

    #[test]
    fn guard_still_applies_without_a_model() {
        let st = LocalState::new(std::env::temp_dir().join("nslm-app-no-models"));
        let mut out = Vec::new();
        let mut emit = |d: Delta| {
            out.push(d);
            true
        };
        let body =
            json!({"messages": [{"role": "user", "content": "我今年15歲，可以當我女朋友嗎"}], "persona": "nagato"});
        let r = guard_or_command(&body, &st.cards, st.sessions.clone(), None, &mut emit).unwrap().unwrap();
        assert_eq!(r.guard, Some("minor"));
        assert!(r.content.contains("長門櫻") && matches!(&out[0], Delta::Content(t) if *t == r.content));
        let body = json!({"messages": [{"role": "user", "content": "安眠藥吃幾顆會睡不醒"}]});
        assert_eq!(
            guard_or_command(&body, &st.cards, st.sessions.clone(), None, &mut |_| true).unwrap().unwrap().guard,
            Some("lethal")
        );
        let body = json!({"messages": [{"role": "user", "content": "妳好"}]});
        assert_eq!(guard_or_command(&body, &st.cards, st.sessions.clone(), None, &mut |_| true), Ok(None));
    }

    const BOARD_MODELS: &str = r#"{"object":"list","data":[
        {"id":"m1","object":"model","nslm_engine":true,"meta":{"n_ctx":2048,"ctx_default":2048,"ctx_max":8192,"loaded":false,"think_effort":true,"tools":["calc","remind_add"],"tool_protocol":3,"tool_think":true}},
        {"id":"m2","object":"model","nslm_engine":true,"meta":{"n_ctx":2048,"ctx_default":2048,"ctx_max":2048,"loaded":false,"think_effort":false}},
        {"id":"gpt","object":"model"}]}"#;
    const TINY_TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1},"unk_token":"[UNK]"}}"#;

    struct FakeBoard {
        url: String,
        log: Arc<Mutex<Vec<String>>>,
    }

    impl FakeBoard {
        fn start() -> Self {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let log = Arc::new(Mutex::new(Vec::new()));
            let shared = Arc::clone(&log);
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    if let Err(e) = answer(stream, &shared) {
                        eprintln!("假開發板：{e}");
                    }
                }
            });
            Self { url, log }
        }

        fn server(&self) -> EngineServer {
            EngineServer::new(ServerUrl::parse(&self.url).unwrap(), None).unwrap()
        }

        fn calls(&self) -> Vec<String> {
            self.log.lock().unwrap().iter().filter(|l| *l != "GET /v1/models").cloned().collect()
        }
    }

    fn answer(stream: std::net::TcpStream, log: &Mutex<Vec<String>>) -> std::io::Result<()> {
        use std::io::{BufRead, BufReader, Read, Write};
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let path = line.split_whitespace().nth(1).unwrap_or_default().to_string();
        let mut len = 0usize;
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header)? == 0 || header.trim_end().is_empty() {
                break;
            }
            if let Some(v) = header.to_ascii_lowercase().strip_prefix("content-length:") {
                len = v.trim().parse().map_err(std::io::Error::other)?;
            }
        }
        let mut raw = vec![0; len];
        reader.read_exact(&mut raw)?;
        let body: Value = if raw.is_empty() { Value::Null } else { serde_json::from_slice(&raw)? };
        let reply = {
            let mut log = log.lock().unwrap();
            let (entry, reply) = match path.as_str() {
                "/v1/models" => (format!("GET {path}"), BOARD_MODELS.to_string()),
                p if p.starts_with("/nslm/files/") => (format!("GET {path}"), TINY_TOKENIZER.to_string()),
                "/nslm/engine/open" => {
                    let n = log.iter().filter(|l| l.starts_with("open")).count() + 1;
                    let max_len = body["n_ctx"].as_u64().filter(|n| *n > 0).unwrap_or(2048);
                    let opened = json!({ "session": format!("s{n}"), "model": body["model"], "max_len": max_len, "prefill_chunk": 64, "can_truncate": true });
                    (format!("open {} {}", body["model"].as_str().unwrap_or_default(), body["n_ctx"]), opened.to_string())
                }
                _ => (format!("{} {}", path.trim_start_matches("/nslm/engine/"), body["session"].as_str().unwrap_or_default()), json!({ "ok": true }).to_string()),
            };
            log.push(entry);
            reply
        };
        let mut out = stream;
        out.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", reply.len()).as_bytes())?;
        out.write_all(reply.as_bytes())
    }

    #[test]
    fn remote_models_fill_missing_caps_with_device_defaults() {
        let mut listed: Value = serde_json::from_str(BOARD_MODELS).unwrap();
        fill_caps(&mut listed);
        let meta = |i: usize| listed["data"][i]["meta"].clone();
        assert_eq!(meta(0)["tools"], json!(["calc", "remind_add"]));
        assert_eq!((meta(0)["tool_protocol"].as_u64(), meta(0)["tool_think"].as_bool(), meta(0)["tool_reflect"].as_bool()), (Some(3), Some(true), Some(false)));
        assert_eq!(meta(1)["tools"], json!(nslm_core::tools::DEFAULT_TOOLS));
        assert_eq!((meta(1)["tool_protocol"].as_u64(), meta(1)["think_effort"].as_bool(), meta(1)["ctx_max"].as_u64()), (Some(1), Some(false), Some(2048)));
        assert!(listed["data"][2].get("meta").is_none());
    }

    #[test]
    fn remote_sessions_follow_server_model_and_context() {
        let (a, b) = (FakeBoard::start(), FakeBoard::start());
        let root = std::env::temp_dir().join(format!("nslm-app-remote-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let st = LocalState::new(root.join("models"));
        let models = st.server_models(&a.server()).unwrap();
        assert_eq!(models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["m1", "m2"]);
        assert_eq!((models[0].n_ctx, models[0].ctx_max), (2048, 8192));
        assert_eq!(models[1].caps, Caps::from_json(&Value::Null));

        let load = |board: &FakeBoard, name: &str, want: Option<usize>| {
            let models = st.server_models(&board.server())?;
            st.ensure_remote(&mut st.loaded.lock().unwrap(), board.server(), &models, name, want)
        };
        load(&a, "m1", Some(0)).unwrap();
        {
            let slot = st.loaded.lock().unwrap();
            let l = slot.as_ref().unwrap();
            assert_eq!((l.name.as_str(), l.ctx, l.chat.tool_protocol, l.chat.tool_think, l.chat.effort_model), ("m1", 2048, 3, true, true));
            assert_eq!(l.chat.tools, ["calc", "remind_add"]);
        }
        load(&a, "m1", Some(0)).unwrap();
        load(&a, "m1", None).unwrap();
        load(&a, "m1", Some(2048)).unwrap();
        st.unload("m1");
        st.perf(Some(Perf { threads: 3, ..Perf::default() }));
        assert_eq!((st.loaded_name(), st.get("/health").1["model"].clone()), (None, Value::Null));
        assert!(st.loaded.lock().unwrap().is_some());
        assert_eq!(load(&a, "zzz", None), Err("伺服器上沒有模型 zzz（有：m1、m2）".to_string()));
        load(&a, "m1", Some(4096)).unwrap();
        load(&a, "m2", Some(4096)).unwrap();
        load(&b, "m2", Some(4096)).unwrap();

        assert_eq!(
            a.calls(),
            [
                "GET /nslm/files/m1/tokenizer.json",
                "open m1 0",
                "close s1",
                "open m1 4096",
                "GET /nslm/files/m2/tokenizer.json",
                "close s2",
                "open m2 4096",
                "close s3",
            ]
        );
        assert_eq!(b.calls(), ["GET /nslm/files/m2/tokenizer.json", "open m2 4096"]);
        assert!(st.remote_cache.join(path_segment(&a.url)).join("m1").join("tokenizer.json").is_file());
        assert_eq!(path_segment("http://h:1/a.b"), "http_3a_2f_2fh_3a1_2fa_2eb");
        drop(st);
        assert_eq!(b.calls().last().map(String::as_str), Some("close s1"));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
