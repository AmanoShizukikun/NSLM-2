//! `Client` 對一個真的 HTTP 伺服器的測試：伺服器是測試裡用 TcpListener 寫的小假伺服器，
//! 回應的形狀照 `scripts/deploy/nslm_server.py`（/health、/props、/v1/models、/v1/chat/completions 的 SSE）。
//!
//! 另外有一個預設不跑的測試 `live_server`：連真的 NSLM 伺服器（本機的 `preview_server_ui.py` 或開發板）聊一輪。
//!     $env:NSLM_TEST_SERVER = "http://127.0.0.1:8791"; cargo test -p nslm-core --test client -- --ignored --nocapture

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use nslm_core::{Client, Delta, Error, ServerUrl};
use serde_json::{json, Value};

const KEY: &str = "test-key";

#[derive(Default)]
struct Seen {
    /// 收到的 chat 請求內容
    bodies: Mutex<Vec<Value>>,
    /// 串流寫到一半發現用戶端斷線
    client_gone: AtomicBool,
}

struct Request {
    method: String,
    path: String,
    auth: Option<String>,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
    let (mut len, mut auth) = (0usize, None);
    loop {
        let mut h = String::new();
        reader.read_line(&mut h).ok()?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((name, value)) = h.split_once(':') {
            match name.to_ascii_lowercase().as_str() {
                "content-length" => len = value.trim().parse().ok()?,
                "authorization" => auth = Some(value.trim().to_string()),
                _ => {}
            }
        }
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).ok()?;
    Some(Request { method, path, auth, body })
}

fn respond_json(stream: &mut TcpStream, status: u16, body: &Value) {
    let text = body.to_string();
    let _ = write!(stream, "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len());
}

fn sse(v: &Value) -> String {
    format!("data: {v}\n\n")
}

/// 一輪對話的 SSE：思考 → 回覆 → 結尾（timings、usage、nslm）→ [DONE]
fn script() -> String {
    let mut s = String::new();
    for t in ["主人在打招呼。", "親切地回應。"] {
        s += &sse(&json!({"choices": [{"index": 0, "delta": {"reasoning_content": t}}]}));
    }
    for t in ["（狐耳輕輕抖了抖）", "主人好呀～", "長門櫻在這裡。"] {
        s += &sse(&json!({"choices": [{"index": 0, "delta": {"content": t}}]}));
    }
    s += &sse(&json!({
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 170, "completion_tokens": 69, "total_tokens": 239},
        "timings": {"predicted_n": 69, "predicted_per_second": 27.9, "prompt_ms": 310.0, "predicted_ms": 2473.0, "cache_n": 0},
        "nslm": {"guard": null, "n_ctx": 2048, "ctx_parts": {"system": 120, "memory": 18}}
    }));
    s + "data: [DONE]\n\n"
}

fn handle(mut stream: TcpStream, seen: Arc<Seen>) {
    let Some(req) = read_request(&mut stream) else { return };
    let authed = req.auth.as_deref() == Some(&format!("Bearer {KEY}"));
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => respond_json(&mut stream, 200, &json!({"status": "ok", "model": "NSLM-2-90M-r4"})),
        ("GET", "/html") => {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 13\r\nConnection: close\r\n\r\n<html></html>");
        }
        (_, p) if !authed && p != "/health" => {
            respond_json(&mut stream, 401, &json!({"error": {"message": "需要 API key（Authorization: Bearer …）", "type": "authentication_error"}}))
        }
        ("GET", "/props") => respond_json(&mut stream, 200, &json!({"model": "NSLM-2-90M-r4", "api_key_required": true, "cards": {"nagato": {"name": "長門櫻"}}})),
        ("GET", "/v1/models") => respond_json(&mut stream, 200, &json!({"data": [{"id": "NSLM-2-90M-r4", "meta": {"n_ctx": 2048, "loaded": true}}]})),
        ("POST", "/v1/chat/completions") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
            let mode = body["model"].as_str().unwrap_or("").to_string();
            seen.bodies.lock().unwrap().push(body);
            if mode == "missing" {
                return respond_json(&mut stream, 404, &json!({"error": {"message": "找不到模型 missing", "type": "invalid_request_error"}}));
            }
            if mode == "plain500" {
                let _ = stream.write_all(b"HTTP/1.1 500 X\r\nContent-Length: 4\r\nConnection: close\r\n\r\noops");
                return;
            }
            // 沒有 Content-Length：寫完就關連線（和 nslm_server.py 的串流一樣）
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            let text = match mode.as_str() {
                "error-event" => sse(&json!({"choices": [{"delta": {"content": "講到一半"}}]})) + &sse(&json!({"error": {"message": "上下文滿了", "type": "server_error"}})),
                "cut" => sse(&json!({"choices": [{"delta": {"content": "講到一半"}}]})) + "data: {\"choices\":[{\"delta\":{\"cont",
                _ => script(),
            };
            let bytes = text.as_bytes();
            if mode == "slow" {
                // 一直送，直到用戶端斷線（測取消）
                for _ in 0..400 {
                    if stream.write_all(sse(&json!({"choices": [{"delta": {"content": "字"}}]})).as_bytes()).and_then(|_| stream.flush()).is_err() {
                        seen.client_gone.store(true, Ordering::SeqCst);
                        return;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                return;
            }
            // 每 7 個位元組送一塊：一定會切在中文字中間、事件中間
            for part in bytes.chunks(7) {
                if stream.write_all(part).and_then(|_| stream.flush()).is_err() {
                    return;
                }
                thread::sleep(Duration::from_micros(300));
            }
        }
        _ => respond_json(&mut stream, 404, &json!({"error": {"message": "not found"}})),
    }
}

fn spawn_server() -> (ServerUrl, Arc<Seen>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Seen::default());
    let seen2 = seen.clone();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let seen = seen2.clone();
            thread::spawn(move || handle(stream, seen));
        }
    });
    (ServerUrl::parse(&format!("http://{addr}/v1/")).unwrap(), seen)
}

async fn collect(client: &Client, server: &ServerUrl, key: Option<&str>, body: Value) -> (Result<nslm_core::StreamSummary, Error>, String, String, Vec<Value>) {
    let (mut think, mut text, mut chunks) = (String::new(), String::new(), Vec::new());
    let r = client
        .chat_stream(server, key, &body, |c| {
            let d = Delta::of(&c);
            think += d.reasoning.unwrap_or("");
            text += d.content.unwrap_or("");
            chunks.push(c);
        })
        .await;
    (r, think, text, chunks)
}

#[tokio::test]
async fn get_json_health_props_models_and_401() {
    let (server, _) = spawn_server();
    let client = Client::new().unwrap();
    let h = client.get_json(&server, None, "/health").await.unwrap();
    assert!(h.ok());
    assert_eq!(h.body["status"], "ok");

    let p = client.get_json(&server, None, "/props").await.unwrap();
    assert_eq!(p.status, 401);
    assert!(!p.ok());
    for blank in ["", "   "] {
        assert_eq!(client.get_json(&server, Some(blank), "/props").await.unwrap().status, 401);
    }
    let p = client.get_json(&server, Some(KEY), "/props").await.unwrap();
    assert_eq!(p.body["cards"]["nagato"]["name"], "長門櫻");
    let m = client.get_json(&server, Some(KEY), "/v1/models").await.unwrap();
    assert_eq!(m.body["data"][0]["meta"]["n_ctx"], 2048);

    // 不是 JSON 的回應：狀態碼照給，body 是 null
    let html = client.get_json(&server, None, "/html").await.unwrap();
    assert_eq!((html.status, html.body.clone()), (200, Value::Null));
}

#[tokio::test]
async fn chat_stream_reassembles_split_utf8_and_reports_usage() {
    let (server, seen) = spawn_server();
    let client = Client::new().unwrap();
    let body = json!({"model": "NSLM-2-90M-r4", "messages": [{"role": "user", "content": "妳好"}], "stream": false, "enable_thinking": true, "effort": "mid"});
    let (r, think, text, chunks) = collect(&client, &server, Some(KEY), body).await;
    let sum = r.unwrap();
    assert_eq!(think, "主人在打招呼。親切地回應。");
    assert_eq!(text, "（狐耳輕輕抖了抖）主人好呀～長門櫻在這裡。");
    assert_eq!((sum.chunks, sum.done, sum.finish_reason.as_deref()), (6, true, Some("stop")));
    let last = chunks.last().unwrap();
    assert_eq!(last["usage"]["total_tokens"], 239);
    assert_eq!(last["nslm"]["ctx_parts"]["system"], 120);
    assert_eq!(last["timings"]["predicted_n"], 69);
    // 送出去的請求：其他欄位原樣，stream 一律是 true
    let sent = seen.bodies.lock().unwrap()[0].clone();
    assert_eq!(sent["stream"], true);
    assert_eq!(sent["effort"], "mid");
    assert_eq!(sent["messages"][0]["content"], "妳好");
}

#[tokio::test]
async fn chat_stream_errors() {
    let (server, _) = spawn_server();
    let client = Client::new().unwrap();
    let msg = |m: &str| json!({"model": m, "messages": [{"role": "user", "content": "嗨"}]});

    // 沒有 API key
    let (r, ..) = collect(&client, &server, None, msg("x")).await;
    let e = r.unwrap_err();
    assert_eq!(e.status(), Some(401));
    assert!(e.to_string().contains("API key"), "{e}");

    // 伺服器回錯誤狀態＋說明
    let (r, ..) = collect(&client, &server, Some(KEY), msg("missing")).await;
    let e = r.unwrap_err();
    assert_eq!((e.status(), e.to_string().as_str()), (Some(404), "找不到模型 missing"));

    // 錯誤狀態、內容不是 JSON
    let (r, ..) = collect(&client, &server, Some(KEY), msg("plain500")).await;
    assert_eq!(r.unwrap_err().to_string(), "HTTP 500");

    // 串流裡的 error 事件：前面的字已經交出去，然後回錯誤
    let (r, _, text, _) = collect(&client, &server, Some(KEY), msg("error-event")).await;
    assert!(matches!(r, Err(Error::Server(m)) if m == "上下文滿了"));
    assert_eq!(text, "講到一半");

    // 連線被切在一個事件中間：收到的字保留，半截的事件略過
    let (r, _, text, _) = collect(&client, &server, Some(KEY), msg("cut")).await;
    let sum = r.unwrap();
    assert_eq!(text, "講到一半");
    assert!(!sum.done);

    // 請求不是物件
    let (r, ..) = collect(&client, &server, Some(KEY), json!([1, 2])).await;
    assert!(matches!(r, Err(Error::Protocol(_))));
}

#[tokio::test]
async fn connection_refused_is_reported_in_chinese() {
    // 綁一個埠再放掉：這個埠上沒有人在聽
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let server = ServerUrl::parse(&format!("127.0.0.1:{port}")).unwrap();
    let client = Client::new().unwrap();
    let e = client.get_json(&server, None, "/health").await.unwrap_err();
    assert!(matches!(e, Error::Connect(_)), "{e:?}");
    assert!(e.to_string().starts_with(&format!("連不到伺服器 http://127.0.0.1:{port}")), "{e}");
    let (r, ..) = collect(&client, &server, None, json!({"messages": []})).await;
    assert!(matches!(r, Err(Error::Connect(_))));
}

#[tokio::test]
async fn dropping_the_stream_closes_the_connection() {
    let (server, seen) = spawn_server();
    let client = Client::new().unwrap();
    let body = json!({"model": "slow", "messages": [{"role": "user", "content": "說個很長的故事"}]});
    let mut got = 0usize;
    // 收幾個字之後「按停止」：用逾時把 future 丟掉
    let r = tokio::time::timeout(Duration::from_millis(300), client.chat_stream(&server, Some(KEY), &body, |_| got += 1)).await;
    assert!(r.is_err(), "應該還在串流中");
    assert!(got > 0, "停止前應該已經收到一些字");
    for _ in 0..200 {
        if seen.client_gone.load(Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("丟掉串流之後，伺服器沒有發現用戶端斷線");
}

/// 連真的 NSLM 伺服器聊一輪（預設不跑；見檔案開頭）。
#[tokio::test]
#[ignore]
async fn live_server() {
    let Ok(url) = std::env::var("NSLM_TEST_SERVER") else {
        eprintln!("沒有設定 NSLM_TEST_SERVER，略過");
        return;
    };
    let key = std::env::var("NSLM_TEST_KEY").ok();
    let server = ServerUrl::parse(&url).unwrap();
    let client = Client::new().unwrap();
    let health = client.get_json(&server, key.as_deref(), "/health").await.unwrap();
    assert_eq!(health.body["status"], "ok", "{health:?}");
    let models = client.get_json(&server, key.as_deref(), "/v1/models").await.unwrap();
    let model = std::env::var("NSLM_TEST_MODEL").unwrap_or_else(|_| models.body["data"][0]["id"].as_str().expect("伺服器上沒有模型").to_string());
    let props = client.get_json(&server, key.as_deref(), "/props").await.unwrap();
    assert!(props.body["cards"].is_object(), "{props:?}");

    let body = json!({"model": model, "persona": "nagato", "messages": [{"role": "user", "content": "妳好"}],
        "enable_thinking": true, "effort": "low", "max_tokens": 96, "temperature": 0.8});
    let (r, think, text, chunks) = collect(&client, &server, key.as_deref(), body).await;
    let sum = r.unwrap();
    eprintln!("模型：{model}\n思考：{think}\n回覆：{text}\n結束：{:?}，{} 個事件", sum.finish_reason, sum.chunks);
    assert!(sum.done);
    assert!(!text.trim().is_empty());
    let last = chunks.iter().rev().find(|c| c.get("usage").is_some()).expect("沒有 usage");
    assert!(last["usage"]["total_tokens"].as_u64().unwrap() > 0);
    assert!(last["timings"]["predicted_n"].as_u64().unwrap() > 0);
}
