use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use nslm_core::engine::{feed, Engine, EngineError};
use nslm_core::remote_engine::{EngineServer, HttpEngine};
use nslm_core::ServerUrl;
use serde_json::{json, Value};

struct Request {
    path: String,
    body: Value,
    auth: Option<String>,
}

struct Response {
    status: u16,
    content_type: &'static str,
    headers: Vec<(&'static str, String)>,
    body: Vec<u8>,
}

#[derive(Default)]
struct Board {
    sessions: HashMap<String, Vec<u32>>,
    opened: usize,
    capacity: usize,
    reported_max: usize,
    lost_replies: usize,
    files: HashMap<String, Vec<u8>>,
    log: Vec<Request>,
}

struct Fake {
    url: String,
    board: Arc<Mutex<Board>>,
}

fn logits_of(toks: &[u32]) -> Vec<f32> {
    let hash = toks.iter().fold(7u32, |h, &t| h.wrapping_mul(31).wrapping_add(t)) % 65521;
    vec![toks.len() as f32, hash as f32, toks.last().copied().unwrap_or(0) as f32, 0.5, -1.0, 2.0]
}

fn json_response(status: u16, body: Value) -> Response {
    Response { status, content_type: "application/json; charset=utf-8", headers: vec![], body: body.to_string().into_bytes() }
}

fn error_response(status: u16, kind: &str, message: &str) -> Response {
    json_response(status, json!({ "error": { "code": status, "message": message, "type": kind } }))
}

impl Board {
    fn handle(&mut self, method: &str, req: Request) -> Option<Response> {
        let (path, body) = (req.path.clone(), req.body.clone());
        self.log.push(req);
        if method == "GET" {
            return Some(match self.files.get(&path) {
                Some(bytes) => Response { status: 200, content_type: "application/octet-stream", headers: vec![], body: bytes.clone() },
                None => error_response(404, "not_found_error", &format!("沒有 {path}")),
            });
        }
        let op = path.strip_prefix("/nslm/engine/").unwrap_or_default();
        if op == "open" {
            let model = body["model"].as_str().unwrap_or("fake-a").to_string();
            if model == "missing" {
                return Some(error_response(400, "invalid_request_error", "沒有模型 'missing'（這台有：fake-a）"));
            }
            self.opened += 1;
            let sid = format!("s{}", self.opened);
            self.sessions.insert(sid.clone(), Vec::new());
            return Some(json_response(
                200,
                json!({ "session": sid, "model": model, "max_len": self.reported_max, "prefill_chunk": 16, "can_truncate": true }),
            ));
        }
        let sid = body["session"].as_str().unwrap_or_default().to_string();
        let Some(toks) = self.sessions.get_mut(&sid) else {
            return Some(error_response(404, "session_not_found", "session 不在了，請重新開啟並重送上下文"));
        };
        Some(match op {
            "feed" => {
                let ids: Vec<u32> = body["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
                if toks.len() + ids.len() > self.capacity {
                    let msg = format!("context_full: 上下文已滿：{} + {} > {}", toks.len(), ids.len(), self.capacity);
                    return Some(error_response(400, "invalid_request_error", &msg));
                }
                toks.extend(ids);
                let logits = logits_of(toks);
                if self.lost_replies > 0 {
                    self.lost_replies -= 1;
                    return None;
                }
                Response {
                    status: 200,
                    content_type: "application/octet-stream",
                    headers: vec![("X-NSLM-Vocab", logits.len().to_string())],
                    body: logits.iter().flat_map(|x| x.to_le_bytes()).collect(),
                }
            }
            "truncate" => {
                toks.truncate(body["pos"].as_u64().unwrap() as usize);
                json_response(200, json!({ "pos": toks.len() }))
            }
            "reset" => {
                toks.clear();
                json_response(200, json!({ "pos": 0 }))
            }
            "close" => {
                self.sessions.remove(&sid);
                json_response(200, json!({ "ok": true }))
            }
            _ => error_response(404, "not_found_error", &format!("沒有引擎操作 {op}")),
        })
    }
}

fn serve(stream: TcpStream, board: &Mutex<Board>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(());
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let (mut len, mut auth) = (0usize, None);
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 {
            break;
        }
        let header = header.trim_end();
        if header.is_empty() {
            break;
        }
        if let Some((k, v)) = header.split_once(':') {
            match k.to_ascii_lowercase().as_str() {
                "content-length" => len = v.trim().parse().map_err(std::io::Error::other)?,
                "authorization" => auth = Some(v.trim().to_string()),
                _ => {}
            }
        }
    }
    let mut raw = vec![0; len];
    reader.read_exact(&mut raw)?;
    let body = if raw.is_empty() { Value::Null } else { serde_json::from_slice(&raw)? };
    let reply = board.lock().unwrap().handle(&method, Request { path, body, auth });
    let Some(r) = reply else { return Ok(()) };
    let mut out = stream;
    let extra: String = r.headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
    let head = format!(
        "HTTP/1.1 {} X\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n",
        r.status,
        r.content_type,
        r.body.len()
    );
    out.write_all(head.as_bytes())?;
    out.write_all(&r.body)
}

impl Fake {
    fn start(capacity: usize, reported_max: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let board = Arc::new(Mutex::new(Board { capacity, reported_max, ..Board::default() }));
        let shared = Arc::clone(&board);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if let Err(e) = serve(stream, &shared) {
                    eprintln!("假引擎伺服器：{e}");
                }
            }
        });
        Self { url, board }
    }

    fn server(&self, key: Option<&str>) -> EngineServer {
        EngineServer::new(ServerUrl::parse(&self.url).unwrap(), key).unwrap()
    }

    fn engine(&self, key: Option<&str>, n_ctx: Option<usize>) -> HttpEngine {
        HttpEngine::open(self.server(key), Some("fake-a"), n_ctx).unwrap()
    }

    fn ops(&self) -> Vec<String> {
        self.board.lock().unwrap().log.iter().map(|r| r.path.trim_start_matches("/nslm/engine/").to_string()).collect()
    }

    fn body(&self, index: usize) -> Value {
        self.board.lock().unwrap().log[index].body.clone()
    }

    fn restart(&self) {
        self.board.lock().unwrap().sessions.clear();
    }
}

#[test]
fn open_feed_truncate_reset_round_trip() {
    let fake = Fake::start(64, 64);
    let mut eng = fake.engine(Some("k"), Some(0));
    assert_eq!((eng.max_len(), eng.pos(), eng.can_truncate(), eng.model()), (64, 0, true, "fake-a"));
    assert_eq!(fake.body(0), json!({ "model": "fake-a", "n_ctx": 0 }));

    assert_eq!(feed(&mut eng, &[5, 6, 7]).unwrap(), logits_of(&[5, 6, 7]));
    assert_eq!(eng.step(&[8]).unwrap(), logits_of(&[5, 6, 7, 8]));
    eng.truncate(2).unwrap();
    assert_eq!(eng.pos(), 2);
    assert_eq!(eng.step(&[9]).unwrap(), logits_of(&[5, 6, 9]));
    eng.reset();
    assert_eq!((eng.pos(), fake.ops().len()), (0, 5));
    assert_eq!(eng.step(&[1, 2]).unwrap(), logits_of(&[1, 2]));
    assert_eq!(fake.ops(), ["open", "feed", "feed", "truncate", "feed", "reset", "feed"]);
    assert_eq!(fake.body(1), json!({ "ids": [5, 6, 7], "session": "s1" }));
    assert_eq!(fake.body(3), json!({ "pos": 2, "session": "s1" }));
    assert!(fake.board.lock().unwrap().log.iter().all(|r| r.auth.as_deref() == Some("Bearer k")));

    drop(eng);
    assert_eq!(fake.ops().last().map(String::as_str), Some("close"));
    assert!(fake.board.lock().unwrap().sessions.is_empty());
}

#[test]
fn lost_session_is_reopened_and_history_replayed() {
    let fake = Fake::start(64, 64);
    let mut eng = fake.engine(None, None);
    assert_eq!(fake.body(0), json!({ "model": "fake-a" }));
    feed(&mut eng, &[3, 4, 5]).unwrap();
    fake.restart();
    let after = eng.step(&[6]).unwrap();
    assert_eq!(after, logits_of(&[3, 4, 5, 6]));
    assert_eq!(fake.ops(), ["open", "feed", "feed", "open", "feed", "feed"]);
    assert_eq!(fake.body(4), json!({ "ids": [3, 4, 5], "session": "s2" }));
    assert_eq!(fake.body(5), json!({ "ids": [6], "session": "s2" }));

    let mut fresh = fake.engine(None, None);
    assert_eq!(feed(&mut fresh, &[3, 4, 5, 6]).unwrap(), after);

    fake.restart();
    eng.truncate(2).unwrap();
    assert_eq!(eng.step(&[7]).unwrap(), logits_of(&[3, 4, 7]));

    eng.reset();
    fake.restart();
    assert_eq!(eng.step(&[9]).unwrap(), logits_of(&[9]));
    assert!(fake.board.lock().unwrap().log.iter().all(|r| r.auth.is_none()));
}

#[test]
fn context_full_from_either_side_is_a_context_full_error() {
    let fake = Fake::start(4, 64);
    let mut eng = fake.engine(None, None);
    feed(&mut eng, &[1, 2, 3]).unwrap();
    match eng.step(&[4, 5]) {
        Err(EngineError::ContextFull { pos: 3, add: 2, max: 64 }) => {}
        other => panic!("伺服器說滿了要變成 ContextFull：{other:?}"),
    }
    assert_eq!(eng.pos(), 3);
    assert_eq!(eng.step(&[4]).unwrap(), logits_of(&[1, 2, 3, 4]));

    let small = Fake::start(64, 4);
    let mut eng = small.engine(None, None);
    match feed(&mut eng, &[1, 2, 3, 4, 5]) {
        Err(EngineError::ContextFull { pos: 0, add: 5, max: 4 }) => {}
        other => panic!("超過 max_len 不該送出：{other:?}"),
    }
    assert_eq!(small.ops(), ["open"]);
}

#[test]
fn lost_reply_resyncs_the_session_before_retrying() {
    let fake = Fake::start(64, 64);
    let mut eng = fake.engine(None, None);
    feed(&mut eng, &[1, 2]).unwrap();
    fake.board.lock().unwrap().lost_replies = 1;
    assert_eq!(eng.step(&[3]).unwrap(), logits_of(&[1, 2, 3]));
    assert_eq!(fake.ops(), ["open", "feed", "feed", "truncate", "feed"]);
    assert_eq!(fake.body(3), json!({ "pos": 2, "session": "s1" }));
}

#[test]
fn server_errors_are_reported() {
    let fake = Fake::start(64, 64);
    match HttpEngine::open(fake.server(None), Some("missing"), None) {
        Err(EngineError::Other(m)) => assert!(m.contains("沒有模型 'missing'") && m.contains("HTTP 400"), "{m}"),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("沒有的模型不該開得起來"),
    }

    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let gone = EngineServer::new(ServerUrl::parse(&format!("127.0.0.1:{port}")).unwrap(), None).unwrap();
    match HttpEngine::open(gone, Some("fake-a"), None) {
        Err(EngineError::Other(m)) => assert!(m.starts_with("連不到伺服器 http://127.0.0.1:"), "{m}"),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("沒開的伺服器不該連得上"),
    }
}

#[test]
fn model_files_are_downloaded_once_and_cached() {
    let fake = Fake::start(64, 64);
    fake.board.lock().unwrap().files.insert("/nslm/files/NSLM%202/tokenizer.json".into(), b"{\"model\":1}".to_vec());
    fake.board.lock().unwrap().files.insert("/v1/models".into(), br#"{"data":[{"id":"NSLM 2"}]}"#.to_vec());
    let dir = tempfile::tempdir().unwrap();
    let server = fake.server(Some("k"));
    let path = server.cached_file("NSLM 2", "tokenizer.json", &dir.path().join("cache")).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"{\"model\":1}");
    assert_eq!(server.cached_file("NSLM 2", "tokenizer.json", &dir.path().join("cache")).unwrap(), path);
    assert_eq!(fake.ops(), ["/nslm/files/NSLM%202/tokenizer.json"]);
    assert!(!dir.path().join("cache").join("tokenizer.json.part").exists());

    match server.cached_file("other", "tokenizer.json", dir.path()) {
        Err(EngineError::Other(m)) => assert!(m.contains("HTTP 404"), "{m}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(server.get_json("/v1/models").unwrap()["data"][0]["id"], "NSLM 2");
    assert_eq!((server.key(), server.url().as_str()), (Some("k"), fake.url.as_str()));
}
