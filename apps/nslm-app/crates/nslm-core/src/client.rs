//! 連 NSLM 伺服器（`scripts/deploy/nslm_server.py`；OpenAI／llama.cpp 相容）。
//!
//! 介面那一邊（網頁前端）要的只有兩種東西：
//! - [`Client::get_json`]：`/health`、`/props`、`/v1/models`——狀態碼＋JSON
//! - [`Client::chat_stream`]：`/v1/chat/completions` 的串流——每個 `data:` 事件解析成 JSON 後交給回呼
//!   （形狀和伺服器送的一樣：`choices[0].delta.content`／`reasoning_content`、`timings`、`usage`、`nslm`）。
//!   第二階段在裝置上推理時，Rust 自己產生同樣形狀的事件，前端不用改。
//!
//! 取消：把 `chat_stream` 的 future 丟掉（drop）就會關連線，伺服器寫不出去就停止生成。

use std::time::Duration;

use futures_util::StreamExt;
use serde_json::Value;

use crate::error::Error;
use crate::server::ServerUrl;
use crate::sse::{SseEvent, SseParser};

/// 連線逾時（區域網路；伺服器沒開的時候不要讓使用者等太久）
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// `get_json` 整個請求的上限
const GET_TIMEOUT: Duration = Duration::from_secs(15);
/// 串流中兩塊資料之間最多等多久：開發板換模型約 17 秒、長上下文的 prefill 更久，所以放寬
const READ_TIMEOUT: Duration = Duration::from_secs(180);

/// `get_json` 的結果。2xx 以外不算錯誤（介面要自己看 401＝要 API key）。
#[derive(Debug, Clone, PartialEq)]
pub struct JsonResponse {
    pub status: u16,
    /// 回應不是 JSON 時是 `null`
    pub body: Value,
}

impl JsonResponse {
    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status)
    }
}

/// 一段串流結束後的摘要
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamSummary {
    /// 交給回呼的事件數
    pub chunks: usize,
    /// 有沒有收到 `[DONE]`
    pub done: bool,
    pub finish_reason: Option<String>,
}

/// 一個串流事件裡介面會用到的文字（方便測試與之後的裝置上推理對照）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Delta<'a> {
    pub reasoning: Option<&'a str>,
    pub content: Option<&'a str>,
    pub finish_reason: Option<&'a str>,
}

impl<'a> Delta<'a> {
    pub fn of(chunk: &'a Value) -> Self {
        let choice = chunk.pointer("/choices/0");
        let text = |key: &str| choice.and_then(|c| c.pointer(key)).and_then(Value::as_str).filter(|s| !s.is_empty());
        Self {
            reasoning: text("/delta/reasoning_content"),
            content: text("/delta/content"),
            finish_reason: text("/finish_reason"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Client {
    http: reqwest::Client,
}

impl Client {
    pub fn new() -> Result<Self, Error> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("nslm-app/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            // 伺服器多半在區域網路：不走系統的 proxy（走了反而連不到 192.168.x.x）
            .no_proxy()
            // 不留連線重複使用：nslm_server.py（Python 的 http.server）回完就關連線，重用到已經關掉的連線會白白失敗一次；
            // 區域網路重新連線的成本可以忽略
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|e| Error::Connect(e.to_string()))?;
        Ok(Self { http })
    }

    /// GET 一個回 JSON 的端點。`key` 有填就帶 `Authorization: Bearer`。
    pub async fn get_json(&self, server: &ServerUrl, key: Option<&str>, path: &str) -> Result<JsonResponse, Error> {
        let url = server.endpoint(path)?;
        // GET 重做一次沒有副作用：連線中途斷掉（不是逾時）就再試一次，避免狀態列因為一次偶發的斷線閃「連不到伺服器」
        let mut last = None;
        for _ in 0..2 {
            match self.get_json_once(url.clone(), key).await {
                Ok(r) => return Ok(r),
                Err(e) if e.is_timeout() => return Err(Error::Timeout),
                Err(e) => last = Some(e),
            }
        }
        Err(net_error(server, last.expect("迴圈至少跑一次")))
    }

    async fn get_json_once(&self, url: url::Url, key: Option<&str>) -> Result<JsonResponse, reqwest::Error> {
        let mut req = self.http.get(url).timeout(GET_TIMEOUT);
        if let Some(k) = non_empty(key) {
            req = req.bearer_auth(k);
        }
        let resp = req.send().await?;
        let status = resp.status().as_u16();
        let bytes = resp.bytes().await?;
        Ok(JsonResponse { status, body: serde_json::from_slice(&bytes).unwrap_or(Value::Null) })
    }

    /// `/v1/chat/completions` 串流：`body` 是 OpenAI 格式的請求（這裡一律設 `stream: true`），
    /// 每個事件解析成 JSON 後呼叫 `on_chunk`。伺服器回錯誤狀態、串流裡有 `error`、中途斷線都回 `Err`。
    pub async fn chat_stream<F>(&self, server: &ServerUrl, key: Option<&str>, body: &Value, mut on_chunk: F) -> Result<StreamSummary, Error>
    where
        F: FnMut(Value),
    {
        let mut body = body.clone();
        match body.as_object_mut() {
            Some(o) => o.insert("stream".into(), Value::Bool(true)),
            None => return Err(Error::Protocol("請求要是 JSON 物件".into())),
        };
        let mut req = self
            .http
            .post(server.endpoint("/v1/chat/completions")?)
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .json(&body);
        if let Some(k) = non_empty(key) {
            req = req.bearer_auth(k);
        }
        let resp = req.send().await.map_err(|e| net_error(server, e))?;
        let status = resp.status();
        if !status.is_success() {
            let bytes = resp.bytes().await.unwrap_or_default();
            let message = error_message(&bytes).unwrap_or_else(|| format!("HTTP {}", status.as_u16()));
            return Err(Error::Http { status: status.as_u16(), message });
        }

        let mut parser = SseParser::new();
        let mut summary = StreamSummary::default();
        let mut stream = resp.bytes_stream();
        while let Some(item) = stream.next().await {
            let bytes = item.map_err(|e| net_error(server, e))?;
            for ev in parser.push(&bytes) {
                handle_event(ev, false, &mut summary, &mut on_chunk)?;
            }
        }
        for ev in parser.finish() {
            handle_event(ev, true, &mut summary, &mut on_chunk)?;
        }
        Ok(summary)
    }
}

fn non_empty(key: Option<&str>) -> Option<&str> {
    key.map(str::trim).filter(|k| !k.is_empty())
}

/// `trailing`：串流結束時沒有空行收尾的那個事件——可能是被切斷的半截 JSON，解析不了就略過。
fn handle_event<F: FnMut(Value)>(ev: SseEvent, trailing: bool, summary: &mut StreamSummary, on_chunk: &mut F) -> Result<(), Error> {
    let data = ev.data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        summary.done = true;
        return Ok(());
    }
    let chunk: Value = match serde_json::from_str(data) {
        Ok(v) => v,
        Err(_) if trailing => return Ok(()),
        Err(e) => return Err(Error::Protocol(e.to_string())),
    };
    if let Some(err) = chunk.get("error").filter(|e| !e.is_null()) {
        return Err(Error::Server(message_of(err)));
    }
    if let Some(reason) = Delta::of(&chunk).finish_reason {
        summary.finish_reason = Some(reason.to_string());
    }
    summary.chunks += 1;
    on_chunk(chunk);
    Ok(())
}

/// 錯誤回應的說明：`{"error": {"message": "..."}}`（OpenAI）或 `{"error": "..."}`
fn error_message(bytes: &[u8]) -> Option<String> {
    let v: Value = serde_json::from_slice(bytes).ok()?;
    let err = v.get("error").filter(|e| !e.is_null())?;
    Some(message_of(err))
}

fn message_of(err: &Value) -> String {
    err.get("message")
        .and_then(Value::as_str)
        .or_else(|| err.as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| err.to_string())
}

fn net_error(server: &ServerUrl, e: reqwest::Error) -> Error {
    if e.is_timeout() {
        return Error::Timeout;
    }
    // reqwest 的訊息外層只有「error sending request」，原因在最裡面那一層
    let mut reason = e.to_string();
    let mut source = std::error::Error::source(&e);
    while let Some(s) = source {
        reason = s.to_string();
        source = s.source();
    }
    Error::Connect(format!("{server}（{reason}）"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(events: &[(&str, bool)]) -> (Result<StreamSummary, Error>, Vec<Value>) {
        let mut got = Vec::new();
        let mut summary = StreamSummary::default();
        for (data, trailing) in events {
            let ev = SseEvent { event: None, data: (*data).to_string() };
            if let Err(e) = handle_event(ev, *trailing, &mut summary, &mut |v| got.push(v)) {
                return (Err(e), got);
            }
        }
        (Ok(summary), got)
    }

    #[test]
    fn chunks_done_and_finish_reason() {
        let (sum, got) = run(&[
            (r#"{"choices":[{"delta":{"reasoning_content":"想一下"}}]}"#, false),
            (r#"{"choices":[{"delta":{"content":"主人好"}}]}"#, false),
            (r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":239}}"#, false),
            ("[DONE]", false),
        ]);
        assert_eq!(sum.unwrap(), StreamSummary { chunks: 3, done: true, finish_reason: Some("stop".into()) });
        assert_eq!(Delta::of(&got[0]), Delta { reasoning: Some("想一下"), content: None, finish_reason: None });
        assert_eq!(Delta::of(&got[1]).content, Some("主人好"));
        assert_eq!(got[2]["usage"]["total_tokens"], 239);
    }

    #[test]
    fn error_event_stops_the_stream() {
        let (sum, got) = run(&[(r#"{"choices":[{"delta":{"content":"a"}}]}"#, false), (r#"{"error":{"message":"上下文滿了"}}"#, false)]);
        assert!(matches!(sum, Err(Error::Server(m)) if m == "上下文滿了"));
        assert_eq!(got.len(), 1);
        // error: null 不是錯誤
        let (sum, got) = run(&[(r#"{"error":null,"choices":[{"delta":{"content":"a"}}]}"#, false)]);
        assert_eq!(sum.unwrap().chunks, 1);
        assert_eq!(got.len(), 1);
    }

    #[test]
    fn broken_json_is_an_error_unless_trailing() {
        let (sum, _) = run(&[(r#"{"choices":[{"delta":"#, false)]);
        assert!(matches!(sum, Err(Error::Protocol(_))));
        let (sum, got) = run(&[(r#"{"choices":[{"delta":"#, true)]);
        assert_eq!(sum.unwrap().chunks, 0);
        assert!(got.is_empty());
    }

    #[test]
    fn error_messages_from_bodies() {
        assert_eq!(error_message(r#"{"error":{"message":"需要 API key","type":"authentication_error"}}"#.as_bytes()).as_deref(), Some("需要 API key"));
        assert_eq!(error_message(r#"{"error":"找不到模型"}"#.as_bytes()).as_deref(), Some("找不到模型"));
        assert_eq!(error_message(b"<html>502</html>"), None);
        assert_eq!(error_message(br#"{"ok":true}"#), None);
        assert_eq!(message_of(&json!({"code": 7})), r#"{"code":7}"#);
    }
}
