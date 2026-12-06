use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use reqwest::blocking::{Client, RequestBuilder};
use reqwest::StatusCode;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use url::Url;

use crate::engine::{Engine, EngineError};
use crate::server::ServerUrl;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const CALL_TIMEOUT: Duration = Duration::from_secs(180);
const CLOSE_TIMEOUT: Duration = Duration::from_secs(3);
const RETRIES: u32 = 2;
const RETRY_PAUSE: Duration = Duration::from_millis(300);
const SESSION_GONE: &str = "session_not_found";
const CONTEXT_FULL: &str = "context_full:";
const LOGITS_TYPE: &str = "application/octet-stream";

pub struct EngineServer {
    http: Client,
    url: ServerUrl,
    key: Option<String>,
}

enum Failure {
    Gone,
    Full,
    Transport(String),
    Rejected(String),
}

struct Reply {
    bytes: Vec<u8>,
    vocab: Option<usize>,
    binary: bool,
}

struct ServerError {
    kind: String,
    message: String,
}

#[derive(Deserialize)]
struct Opened {
    session: String,
    model: String,
    max_len: usize,
    #[serde(default)]
    can_truncate: bool,
}

#[derive(Deserialize)]
struct Position {
    pos: usize,
}

impl EngineServer {
    pub fn new(url: ServerUrl, key: Option<&str>) -> Result<Self, EngineError> {
        let http = Client::builder()
            .user_agent(concat!("nslm-app/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(CALL_TIMEOUT)
            .no_proxy()
            .build()
            .map_err(|e| EngineError::Other(format!("建立連線失敗：{e}")))?;
        let key = key.map(str::trim).filter(|k| !k.is_empty()).map(str::to_string);
        Ok(Self { http, url, key })
    }

    pub fn url(&self) -> &ServerUrl {
        &self.url
    }

    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    pub fn get_json(&self, path: &str) -> Result<Value, EngineError> {
        let bytes = self.get(self.endpoint(path)?)?;
        serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("伺服器回的 {path} 看不懂：{e}")))
    }

    pub fn cached_file(&self, model: &str, file: &str, dir: &Path) -> Result<PathBuf, EngineError> {
        let path = dir.join(file);
        if path.is_file() {
            return Ok(path);
        }
        let mut url = self.endpoint("/nslm/files")?;
        url.path_segments_mut()
            .map_err(|()| EngineError::Other(format!("伺服器網址 {} 不能接路徑", self.url)))?
            .push(model)
            .push(file);
        let bytes = self.get(url)?;
        let part = dir.join(format!("{file}.part"));
        fs::create_dir_all(dir)
            .and_then(|()| fs::write(&part, &bytes))
            .and_then(|()| fs::rename(&part, &path))
            .map_err(|e| EngineError::Other(format!("存不了 {}：{e}", path.display())))?;
        Ok(path)
    }

    fn endpoint(&self, path: &str) -> Result<Url, EngineError> {
        self.url.endpoint(path).map_err(|e| EngineError::Other(e.to_string()))
    }

    fn authed(&self, req: RequestBuilder) -> RequestBuilder {
        match &self.key {
            Some(k) => req.bearer_auth(k),
            None => req,
        }
    }

    fn unreachable(&self, why: &str) -> EngineError {
        EngineError::Other(format!("連不到伺服器 {}（{why}）", self.url))
    }

    fn get(&self, url: Url) -> Result<Vec<u8>, EngineError> {
        let shown = url.path().to_string();
        let resp = self.authed(self.http.get(url)).send().map_err(|e| self.unreachable(&reason(&e)))?;
        let status = resp.status();
        let bytes = resp.bytes().map_err(|e| self.unreachable(&reason(&e)))?;
        if !status.is_success() {
            return Err(EngineError::Other(format!(
                "伺服器拒絕了 {shown}（HTTP {}）：{}",
                status.as_u16(),
                server_error(&bytes).message
            )));
        }
        Ok(bytes.to_vec())
    }

    fn post(&self, op: &str, body: &Value, timeout: Duration) -> Result<Reply, Failure> {
        let url = self.endpoint(&format!("/nslm/engine/{op}")).map_err(|e| Failure::Rejected(e.to_string()))?;
        let resp = self
            .authed(self.http.post(url))
            .json(body)
            .timeout(timeout)
            .send()
            .map_err(|e| Failure::Transport(reason(&e)))?;
        let status = resp.status();
        let header = |name: &str| resp.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_string);
        let vocab = header("x-nslm-vocab").and_then(|v| v.trim().parse::<usize>().ok());
        let binary = header("content-type").is_some_and(|t| t.starts_with(LOGITS_TYPE));
        let bytes = resp.bytes().map_err(|e| Failure::Transport(reason(&e)))?.to_vec();
        if status.is_success() {
            return Ok(Reply { bytes, vocab, binary });
        }
        let err = server_error(&bytes);
        if status == StatusCode::NOT_FOUND && err.kind == SESSION_GONE {
            return Err(Failure::Gone);
        }
        if status == StatusCode::BAD_REQUEST && err.message.starts_with(CONTEXT_FULL) {
            return Err(Failure::Full);
        }
        Err(Failure::Rejected(format!("伺服器的推理引擎拒絕了 {op}（HTTP {}）：{}", status.as_u16(), err.message)))
    }
}

impl Reply {
    fn json<T: DeserializeOwned>(&self, op: &str) -> Result<T, Failure> {
        serde_json::from_slice(&self.bytes).map_err(|e| Failure::Rejected(format!("伺服器回的 {op} 看不懂：{e}")))
    }

    fn logits(&self) -> Result<Vec<f32>, Failure> {
        let n = self.bytes.len() / 4;
        if !self.binary || n == 0 || self.bytes.len() % 4 != 0 || self.vocab.is_some_and(|v| v != n) {
            return Err(Failure::Rejected(format!("伺服器回的 logits 看不懂（{} bytes）", self.bytes.len())));
        }
        Ok(self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }
}

fn server_error(bytes: &[u8]) -> ServerError {
    let parsed: Option<Value> = serde_json::from_slice(bytes).ok();
    let err = parsed.as_ref().map(|v| &v["error"]);
    let text = |key: &str| err.and_then(|e| e[key].as_str()).map(str::to_string);
    ServerError {
        kind: text("type").unwrap_or_default(),
        message: text("message").unwrap_or_else(|| String::from_utf8_lossy(&bytes[..bytes.len().min(200)]).into_owned()),
    }
}

fn reason(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        return "太久沒有回應".to_string();
    }
    let mut why = e.to_string();
    let mut source = std::error::Error::source(e);
    while let Some(s) = source {
        why = s.to_string();
        source = s.source();
    }
    why
}

pub struct HttpEngine {
    server: EngineServer,
    model: String,
    n_ctx: Option<usize>,
    session: Option<String>,
    max_len: usize,
    can_truncate: bool,
    hist: Vec<u32>,
    dirty: bool,
}

impl HttpEngine {
    pub fn open(server: EngineServer, model: Option<&str>, n_ctx: Option<usize>) -> Result<Self, EngineError> {
        let mut engine = Self {
            server,
            model: model.unwrap_or_default().to_string(),
            n_ctx,
            session: None,
            max_len: 0,
            can_truncate: false,
            hist: Vec::new(),
            dirty: false,
        };
        engine.retrying(Self::ensure_session).map_err(|f| engine.fail(f, 0))?;
        Ok(engine)
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    fn open_session(&mut self) -> Result<(), Failure> {
        let mut body = json!({});
        if !self.model.is_empty() {
            body["model"] = Value::from(self.model.as_str());
        }
        if let Some(n) = self.n_ctx {
            body["n_ctx"] = Value::from(n);
        }
        let opened: Opened = self.server.post("open", &body, CALL_TIMEOUT)?.json("open")?;
        self.model = opened.model;
        self.max_len = opened.max_len;
        self.can_truncate = opened.can_truncate;
        self.session = Some(opened.session);
        Ok(())
    }

    fn ensure_session(&mut self) -> Result<(), Failure> {
        if self.session.is_some() {
            return Ok(());
        }
        self.open_session()?;
        let replayed = self.replay();
        if replayed.is_err() {
            self.close_best_effort();
        }
        replayed
    }

    fn replay(&mut self) -> Result<(), Failure> {
        if self.hist.len() > self.max_len {
            return Err(Failure::Full);
        }
        if !self.hist.is_empty() {
            self.post_session("feed", json!({ "ids": self.hist }))?;
        }
        self.dirty = false;
        Ok(())
    }

    fn ensure_synced(&mut self) -> Result<(), Failure> {
        self.ensure_session()?;
        if !self.dirty {
            return Ok(());
        }
        if self.hist.is_empty() {
            self.post_session("reset", json!({}))?;
        } else if self.can_truncate {
            let want = self.hist.len();
            let got: Position = self.post_session("truncate", json!({ "pos": want }))?.json("truncate")?;
            if got.pos != want {
                return Err(Failure::Rejected(format!("伺服器截斷到 {}，不是要的 {want}", got.pos)));
            }
        } else {
            self.close_best_effort();
            return self.ensure_session();
        }
        self.dirty = false;
        Ok(())
    }

    fn post_session(&self, op: &str, mut body: Value) -> Result<Reply, Failure> {
        let Some(session) = &self.session else { return Err(Failure::Gone) };
        body["session"] = Value::from(session.as_str());
        self.server.post(op, &body, CALL_TIMEOUT)
    }

    fn retrying<T>(&mut self, mut op: impl FnMut(&mut Self) -> Result<T, Failure>) -> Result<T, Failure> {
        let mut attempt = 0;
        loop {
            match op(self) {
                Err(Failure::Gone) if attempt < RETRIES => self.session = None,
                Err(Failure::Transport(_)) if attempt < RETRIES => {
                    self.dirty = true;
                    thread::sleep(RETRY_PAUSE * (attempt + 1));
                }
                done => return done,
            }
            attempt += 1;
        }
    }

    fn fail(&self, failure: Failure, add: usize) -> EngineError {
        match failure {
            Failure::Full => EngineError::ContextFull { pos: self.hist.len(), add, max: self.max_len },
            Failure::Gone => EngineError::Other(format!("伺服器 {} 上的推理 session 一直不見，重開也沒用", self.server.url)),
            Failure::Transport(why) => self.server.unreachable(&why),
            Failure::Rejected(message) => EngineError::Other(message),
        }
    }

    fn close_best_effort(&mut self) {
        if let Some(session) = self.session.take() {
            let _ = self.server.post("close", &json!({ "session": session }), CLOSE_TIMEOUT);
        }
    }
}

impl Drop for HttpEngine {
    fn drop(&mut self) {
        self.close_best_effort();
    }
}

impl Engine for HttpEngine {
    fn max_len(&self) -> usize {
        self.max_len
    }

    fn pos(&self) -> usize {
        self.hist.len()
    }

    fn prefill_chunk(&self) -> usize {
        self.max_len.max(1)
    }

    fn can_truncate(&self) -> bool {
        self.can_truncate
    }

    fn reset(&mut self) {
        self.hist.clear();
        self.dirty = true;
    }

    fn truncate(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.hist.len() {
            return Err(EngineError::Other(format!("truncate 位置 {pos} 不在 0..{}", self.hist.len())));
        }
        if pos == self.hist.len() {
            return Ok(());
        }
        if !self.can_truncate {
            return Err(EngineError::Other("伺服器上的模型有 KV 以外的狀態，不能任意截斷".into()));
        }
        self.hist.truncate(pos);
        self.dirty = true;
        self.retrying(Self::ensure_synced).map_err(|f| self.fail(f, 0))
    }

    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        if ids.is_empty() {
            return Err(EngineError::Other("step 至少要一個 token".into()));
        }
        if self.hist.len() + ids.len() > self.max_len {
            return Err(EngineError::ContextFull { pos: self.hist.len(), add: ids.len(), max: self.max_len });
        }
        let body = json!({ "ids": ids });
        let logits = self
            .retrying(|engine| {
                engine.ensure_synced()?;
                engine.post_session("feed", body.clone())?.logits()
            })
            .map_err(|f| self.fail(f, ids.len()))?;
        self.hist.extend_from_slice(ids);
        Ok(logits)
    }
}
