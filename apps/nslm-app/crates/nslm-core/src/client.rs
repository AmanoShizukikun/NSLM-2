use std::time::Duration;

use futures_util::StreamExt;
use serde_json::Value;

use crate::error::Error;
use crate::server::ServerUrl;
use crate::sse::{SseEvent, SseParser};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const GET_TIMEOUT: Duration = Duration::from_secs(15);
const READ_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Debug, Clone, PartialEq)]
pub struct JsonResponse {
    pub status: u16,
    pub body: Value,
}

impl JsonResponse {
    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamSummary {
    pub chunks: usize,
    pub done: bool,
    pub finish_reason: Option<String>,
}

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
            .no_proxy()
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|e| Error::Connect(e.to_string()))?;
        Ok(Self { http })
    }

    pub async fn get_json(&self, server: &ServerUrl, key: Option<&str>, path: &str) -> Result<JsonResponse, Error> {
        let url = server.endpoint(path)?;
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
