use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use nslm_core::checkpoint::Checkpoint;
use nslm_core::models::{download_model, downloader, fetch_manifest, sha256_file, verify_model, FileEntry, Manifest, ModelFormat, Progress, CANCELLED, IMPORT_MARK};
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Default)]
struct Server {
    files: BTreeMap<String, Vec<u8>>,
    no_range: bool,
    slow: bool,
    seen: Mutex<Vec<(String, Option<String>)>>,
    hits: AtomicUsize,
}

fn serve(server: Arc<Server>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let server = server.clone();
            thread::spawn(move || handle(stream, server));
        }
    });
    format!("http://{addr}")
}

fn handle(mut stream: TcpStream, server: Arc<Server>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("/").trim_start_matches('/').to_string();
    let mut range = None;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).is_err() || h.trim_end().is_empty() {
            break;
        }
        if let Some((name, value)) = h.trim_end().split_once(':') {
            if name.eq_ignore_ascii_case("range") {
                range = Some(value.trim().to_string());
            }
        }
    }
    server.seen.lock().unwrap().push((path.clone(), range.clone()));
    server.hits.fetch_add(1, Ordering::SeqCst);
    let Some(data) = server.files.get(&path) else {
        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    let start = range.as_deref().filter(|_| !server.no_range).and_then(|r| r.strip_prefix("bytes=")).and_then(|r| r.trim_end_matches('-').parse::<usize>().ok());
    let (status, body) = match start {
        Some(s) if s < data.len() => (format!("206 Partial Content\r\nContent-Range: bytes {s}-{}/{}", data.len() - 1, data.len()), &data[s..]),
        Some(_) => ("416 Range Not Satisfiable".to_string(), &data[..0]),
        None => ("200 OK".to_string(), &data[..]),
    };
    let _ = write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n", body.len());
    for chunk in body.chunks(4096) {
        if stream.write_all(chunk).and_then(|_| stream.flush()).is_err() {
            return;
        }
        if server.slow {
            thread::sleep(Duration::from_millis(2));
        }
    }
}

fn sha(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn model_files() -> BTreeMap<String, Vec<u8>> {
    let big: Vec<u8> = (0..400_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
    [("ns_export.json", br#"{"kv":"shared"}"#.to_vec()), ("model.onnx", b"onnx-graph".to_vec()), ("tokenizer.json", b"{}".to_vec()), ("model.onnx.data", big)]
        .into_iter()
        .map(|(k, v)| (format!("m/{k}"), v))
        .collect()
}

fn manifest_for(files: &BTreeMap<String, Vec<u8>>, base: &str) -> Manifest {
    let entries: Vec<_> = files
        .iter()
        .map(|(path, data)| json!({"name": path.trim_start_matches("m/"), "size": data.len(), "sha256": sha(data), "test": path}))
        .collect();
    Manifest::parse(&json!({"format": "nslm-models/1", "sources": {"test": base}, "models": [{"id": "tiny-r1", "title": "Tiny", "files": entries}]}).to_string()).unwrap()
}

fn plan(m: &Manifest) -> Vec<(FileEntry, String)> {
    let model = m.model("tiny-r1").unwrap();
    model.wanted(true).into_iter().map(|f| (f.clone(), m.file_url(&BTreeMap::new(), "test", f).unwrap())).collect()
}

#[tokio::test]
async fn downloads_verifies_and_installs() {
    let files = model_files();
    let server = Arc::new(Server { files: files.clone(), ..Server::default() });
    let base = serve(server.clone());
    let m = manifest_for(&files, &base);
    let tmp = tempfile::tempdir().unwrap();
    let models = tmp.path().join("models");
    let mut progress: Vec<Progress> = Vec::new();
    let dir = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &AtomicBool::new(false), |p| progress.push(p)).await.unwrap();
    assert_eq!(dir, models.join("tiny-r1"));
    for (path, data) in &files {
        assert_eq!(std::fs::read(dir.join(path.trim_start_matches("m/"))).unwrap(), *data);
    }
    assert!(verify_model(&dir, m.model("tiny-r1").unwrap()).iter().all(|(_, ok)| *ok));
    assert!(!models.join(".incoming").join("tiny-r1").exists(), "暫存資料夾要清掉");
    let total: u64 = files.values().map(|d| d.len() as u64).sum();
    let last = progress.last().unwrap();
    assert_eq!((last.stage, last.done_bytes, last.all_bytes), ("install", total, total));
    assert!(progress.windows(2).all(|w| w[0].done_bytes <= w[1].done_bytes), "進度只會往前");
    assert!(progress.iter().any(|p| p.stage == "verify"));
    download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &AtomicBool::new(false), |_| {}).await.unwrap();
    assert_eq!(sha256_file(&dir.join("model.onnx.data")).unwrap(), sha(&files["m/model.onnx.data"]));
}

#[tokio::test]
async fn resumes_after_cancel_with_range() {
    let files = model_files();
    let server = Arc::new(Server { files: files.clone(), slow: true, ..Server::default() });
    let base = serve(server.clone());
    let m = manifest_for(&files, &base);
    let tmp = tempfile::tempdir().unwrap();
    let models = tmp.path().join("models");
    let cancel = AtomicBool::new(false);
    let r = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &cancel, |p| {
        if p.file == "model.onnx.data" && p.received > 60_000 {
            cancel.store(true, Ordering::SeqCst);
        }
    })
    .await;
    assert_eq!(r.unwrap_err(), CANCELLED);
    assert!(!models.join("tiny-r1").exists(), "沒下載完的模型不能出現在模型資料夾");
    let part = models.join(".incoming").join("tiny-r1").join("model.onnx.data.part");
    let have = std::fs::metadata(&part).unwrap().len();
    assert!(have > 60_000 && have < 400_000, "留下 {have} 位元組");
    let before = server.seen.lock().unwrap().len();
    cancel.store(false, Ordering::SeqCst);
    let dir = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &cancel, |_| {}).await.unwrap();
    let seen = server.seen.lock().unwrap()[before..].to_vec();
    assert_eq!(
        seen,
        vec![("m/model.onnx.data".to_string(), Some(format!("bytes={have}-"))), ("m/ns_export.json".to_string(), None), ("m/tokenizer.json".to_string(), None)]
    );
    assert_eq!(std::fs::read(dir.join("model.onnx.data")).unwrap(), files["m/model.onnx.data"]);
}

#[tokio::test]
async fn restarts_when_server_ignores_range() {
    let files = model_files();
    let server = Arc::new(Server { files: files.clone(), no_range: true, ..Server::default() });
    let base = serve(server.clone());
    let m = manifest_for(&files, &base);
    let tmp = tempfile::tempdir().unwrap();
    let models = tmp.path().join("models");
    let staging = models.join(".incoming").join("tiny-r1");
    std::fs::create_dir_all(&staging).unwrap();
    std::fs::write(staging.join("model.onnx.data.part"), vec![7u8; 1000]).unwrap();
    let dir = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &AtomicBool::new(false), |_| {}).await.unwrap();
    assert_eq!(std::fs::read(dir.join("model.onnx.data")).unwrap(), files["m/model.onnx.data"]);
}

#[tokio::test]
async fn rejects_files_that_do_not_match_the_manifest() {
    let files = model_files();
    let m = manifest_for(&files, "http://placeholder");
    let mut tampered = files.clone();
    tampered.get_mut("m/model.onnx.data").unwrap()[12345] ^= 0xFF;
    let base = serve(Arc::new(Server { files: tampered, ..Server::default() }));
    let plan: Vec<_> = plan(&m).into_iter().map(|(f, url)| (f, url.replace("http://placeholder", &base))).collect();
    let tmp = tempfile::tempdir().unwrap();
    let models = tmp.path().join("models");
    let err = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan, &AtomicBool::new(false), |_| {}).await.unwrap_err();
    assert!(err.contains("SHA-256"), "{err}");
    assert!(!models.join("tiny-r1").exists());
    assert!(!models.join(".incoming").join("tiny-r1").join("model.onnx.data.part").exists(), "校驗不過的檔不留");
    let mut bigger = files.clone();
    bigger.get_mut("m/model.onnx").unwrap().extend_from_slice(b"extra");
    let base = serve(Arc::new(Server { files: bigger, ..Server::default() }));
    let plan2: Vec<_> = self::plan(&m).into_iter().map(|(f, url)| (f, url.replace("http://placeholder", &base))).collect();
    let err = download_model(&downloader().unwrap(), &tmp.path().join("m2"), "tiny-r1", &plan2, &AtomicBool::new(false), |_| {}).await.unwrap_err();
    assert!(err.contains("比清單寫的大"), "{err}");
    let base = serve(Arc::new(Server::default()));
    let plan3: Vec<_> = self::plan(&m).into_iter().map(|(f, url)| (f, url.replace("http://placeholder", &base))).collect();
    assert!(download_model(&downloader().unwrap(), &tmp.path().join("m3"), "tiny-r1", &plan3, &AtomicBool::new(false), |_| {}).await.unwrap_err().contains("HTTP 404"));
    assert!(download_model(&downloader().unwrap(), &tmp.path().join("m4"), "../evil", &plan3, &AtomicBool::new(false), |_| {}).await.is_err());
}

#[tokio::test]
async fn fetches_manifest_from_url_or_file() {
    let files = model_files();
    let text = serde_json::to_string(&manifest_for(&files, "http://x")).unwrap();
    let mut served = BTreeMap::new();
    served.insert("manifest.json".to_string(), text.clone().into_bytes());
    served.insert("bad.json".to_string(), b"{}".to_vec());
    let base = serve(Arc::new(Server { files: served, ..Server::default() }));
    let http = downloader().unwrap();
    let (m, raw) = fetch_manifest(&http, &format!("{base}/manifest.json")).await.unwrap();
    assert_eq!((m.models[0].id.as_str(), raw), ("tiny-r1", text.clone()));
    assert!(fetch_manifest(&http, &format!("{base}/missing.json")).await.unwrap_err().contains("HTTP 404"));
    assert!(fetch_manifest(&http, &format!("{base}/bad.json")).await.is_err());
    let (builtin, _) = fetch_manifest(&http, "  ").await.unwrap();
    assert!(builtin.model("NSLM-2-90M-Base").is_some(), "沒有設定網址時用內建的清單");
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("manifest.json");
    std::fs::write(&path, &text).unwrap();
    assert_eq!(fetch_manifest(&http, path.to_str().unwrap()).await.unwrap().0.models.len(), 1);
}

fn safetensors_files(config: &str) -> BTreeMap<String, Vec<u8>> {
    [("config.json", config.as_bytes().to_vec()), ("model.safetensors", b"weights".to_vec()), ("tokenizer.json", b"{}".to_vec()), ("generation_config.json", b"{}".to_vec())]
        .into_iter()
        .map(|(k, v)| (format!("m/{k}"), v))
        .collect()
}

#[tokio::test]
async fn downloads_safetensors_models_and_marks_them_as_installed_by_the_app() {
    let files = safetensors_files(r#"{"model_type": "nslm"}"#);
    let base = serve(Arc::new(Server { files: files.clone(), ..Server::default() }));
    let m = manifest_for(&files, &base);
    let tmp = tempfile::tempdir().unwrap();
    let models = tmp.path().join("models");
    let dir = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &AtomicBool::new(false), |_| {}).await.unwrap();
    assert!(dir.join(IMPORT_MARK).is_file() && Checkpoint::looks_like(&dir));
    assert!(verify_model(&dir, m.model("tiny-r1").unwrap()).iter().all(|(_, ok)| *ok));
    nslm_core::models::delete_model(&models, "tiny-r1").unwrap();
    assert!(!dir.exists());

    let bad = safetensors_files(r#"{"model_type": "nslm", "num_key_value_heads": 5}"#);
    let base = serve(Arc::new(Server { files: bad.clone(), ..Server::default() }));
    let m = manifest_for(&bad, &base);
    let err = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &AtomicBool::new(false), |_| {}).await.unwrap_err();
    assert!(err.contains("num_key_value_heads"), "{err}");
    assert!(!models.join("tiny-r1").exists(), "設定檔不對就不安裝");
}

#[tokio::test]
async fn downloads_gguf_models_with_their_config_and_marks_them() {
    let files: BTreeMap<String, Vec<u8>> = [("config.json", br#"{"model_type": "nslm"}"#.to_vec()), ("tiny-r1-Q8_0.gguf", b"GGUF".to_vec()), ("tokenizer.json", b"{}".to_vec())]
        .into_iter()
        .map(|(k, v)| (format!("m/{k}"), v))
        .collect();
    let base = serve(Arc::new(Server { files: files.clone(), ..Server::default() }));
    let m = manifest_for(&files, &base);
    assert_eq!(m.model("tiny-r1").unwrap().format(), Some(ModelFormat::Gguf));
    let tmp = tempfile::tempdir().unwrap();
    let models = tmp.path().join("models");
    let dir = download_model(&downloader().unwrap(), &models, "tiny-r1", &plan(&m), &AtomicBool::new(false), |_| {}).await.unwrap();
    let mark: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(IMPORT_MARK)).unwrap()).unwrap();
    assert_eq!(mark["format"], "gguf");
    assert!(dir.join("tiny-r1-Q8_0.gguf").is_file() && !Checkpoint::looks_like(&dir));
    nslm_core::models::delete_model(&models, "tiny-r1").unwrap();
    assert!(!dir.exists());
}
