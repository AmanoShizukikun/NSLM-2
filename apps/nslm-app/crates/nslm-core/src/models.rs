use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::checkpoint::{Checkpoint, NsConfig, CONFIG_FILE, WEIGHTS_FILE};
use crate::gguf_convert::{converted_dir, TOKENIZER_FILE};

pub const MANIFEST_FORMAT: &str = "nslm-models/1";
pub const REQUIRED_FILES: [&str; 3] = ["ns_export.json", "model.onnx", "tokenizer.json"];
pub const SAFETENSORS_FILES: [&str; 3] = [CONFIG_FILE, WEIGHTS_FILE, TOKENIZER_FILE];
pub const GGUF_FILES: [&str; 2] = [CONFIG_FILE, TOKENIZER_FILE];
pub const GGUF_EXT: &str = ".gguf";
pub const IMPORT_MARK: &str = "ns_import.json";
pub const BUILTIN_MANIFEST: &str = include_str!("../data/models.json");
pub const CANCELLED: &str = "已取消";
const INCOMING: &str = ".incoming";
pub const DEFAULT_CTX: usize = 4096;
pub const MIN_CTX: usize = 512;

pub fn ctx_limits(meta: &Value) -> (usize, usize) {
    let dec = &meta["decode"];
    match dec["max_len"].as_u64() {
        Some(top) if dec["kv"] == "dynamic" => ((top as usize).min(DEFAULT_CTX), top as usize),
        Some(top) => (top as usize, top as usize),
        None => {
            let n = meta["max_position_embeddings"].as_u64().unwrap_or(2048).min(2048) as usize;
            (n, n)
        }
    }
}

pub fn pick_ctx((default, top): (usize, usize), want: usize) -> Result<usize, String> {
    match want {
        0 => Ok(default),
        n if (MIN_CTX..=top).contains(&n) => Ok(n),
        n => Err(format!("上下文長度要在 {MIN_CTX}～{top} token 之間（收到 {n}）")),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
    pub models: Vec<ModelEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub n_ctx: Option<u64>,
    #[serde(default)]
    pub think_effort: bool,
    pub files: Vec<FileEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileEntry {
    pub name: String,
    pub size: u64,
    pub sha256: String,
    #[serde(default)]
    pub optional: bool,
    #[serde(flatten)]
    pub locations: BTreeMap<String, Value>,
}

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 120
        && name != "."
        && name != ".."
        && !name.starts_with('.')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Self, String> {
        let m: Manifest = serde_json::from_str(text).map_err(|e| format!("清單不是預期的格式：{e}"))?;
        if m.format != MANIFEST_FORMAT {
            return Err(format!("清單的格式是「{}」，這個版本只認得「{MANIFEST_FORMAT}」", m.format));
        }
        let mut seen = Vec::new();
        for model in &m.models {
            if !safe_name(&model.id) {
                return Err(format!("模型名稱不能用：{:?}", model.id));
            }
            if seen.contains(&&model.id) {
                return Err(format!("清單裡有兩個 {}", model.id));
            }
            seen.push(&model.id);
            for f in &model.files {
                if !safe_name(&f.name) {
                    return Err(format!("{} 的檔名不能用：{:?}", model.id, f.name));
                }
                if f.sha256.len() != 64 || !f.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                    return Err(format!("{}/{} 的 sha256 不是 64 位十六進位", model.id, f.name));
                }
            }
            if model.format().is_none() {
                return Err(format!("{} 少了必要的檔：{}", model.id, format_needs()));
            }
        }
        Ok(m)
    }

    pub fn model(&self, id: &str) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.id == id)
    }

    pub fn source_names(&self, overrides: &BTreeMap<String, String>) -> Vec<String> {
        let mut names: Vec<String> = self.sources.keys().chain(overrides.iter().filter(|(_, v)| !v.trim().is_empty()).map(|(k, _)| k)).cloned().collect();
        names.sort();
        names.dedup();
        names
    }

    pub fn file_url(&self, overrides: &BTreeMap<String, String>, source: &str, file: &FileEntry) -> Result<String, String> {
        if let Some(url) = file.locations.get("url").and_then(Value::as_str) {
            return check_http(url);
        }
        let base = overrides.get(source).map(|s| s.trim()).filter(|s| !s.is_empty()).or_else(|| self.sources.get(source).map(String::as_str)).ok_or_else(|| format!("沒有來源「{source}」的網址"))?;
        let path = file.locations.get(source).and_then(Value::as_str).ok_or_else(|| format!("{} 在來源「{source}」沒有路徑", file.name))?;
        if path.contains("://") || path.split('/').any(|seg| seg == "..") {
            return Err(format!("{} 的路徑不能用：{path}", file.name));
        }
        check_http(&format!("{}/{}", base.trim_end_matches('/'), path.trim_start_matches('/')))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    Onnx,
    Safetensors,
    Gguf,
}

impl ModelFormat {
    pub fn id(self) -> &'static str {
        match self {
            ModelFormat::Onnx => "onnx",
            ModelFormat::Safetensors => "safetensors",
            ModelFormat::Gguf => "gguf",
        }
    }

    fn detect(has_all: impl Fn(&[&str]) -> bool, has_gguf: bool) -> Option<Self> {
        if has_all(&REQUIRED_FILES) {
            Some(ModelFormat::Onnx)
        } else if has_all(&SAFETENSORS_FILES) {
            Some(ModelFormat::Safetensors)
        } else if has_all(&GGUF_FILES) && has_gguf {
            Some(ModelFormat::Gguf)
        } else {
            None
        }
    }
}

fn format_needs() -> String {
    format!(
        "ONNX 要有 {}，PyTorch 要有 {}，GGUF 要有 {} 和一個 {GGUF_EXT} 檔",
        REQUIRED_FILES.join("、"),
        SAFETENSORS_FILES.join("、"),
        GGUF_FILES.join("、")
    )
}

fn is_gguf(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(GGUF_EXT)
}

fn staged_format(dir: &Path) -> Option<ModelFormat> {
    let has_gguf = fs::read_dir(dir).into_iter().flatten().flatten().any(|e| is_gguf(&e.file_name().to_string_lossy()) && e.path().is_file());
    ModelFormat::detect(|names| names.iter().all(|need| dir.join(need).is_file()), has_gguf)
}

fn check_http(url: &str) -> Result<String, String> {
    if url.starts_with("https://") || url.starts_with("http://") {
        Ok(url.to_string())
    } else {
        Err(format!("只支援 http／https 的網址：{url}"))
    }
}

impl ModelEntry {
    fn has_all(&self, names: &[&str]) -> bool {
        names.iter().all(|need| self.files.iter().any(|f| f.name == *need && !f.optional))
    }

    pub fn format(&self) -> Option<ModelFormat> {
        ModelFormat::detect(|names| self.has_all(names), self.files.iter().any(|f| !f.optional && is_gguf(&f.name)))
    }

    pub fn wanted(&self, with_optional: bool) -> Vec<&FileEntry> {
        self.files.iter().filter(|f| with_optional || !f.optional).collect()
    }

    pub fn total_size(&self, with_optional: bool) -> u64 {
        self.wanted(with_optional).iter().map(|f| f.size).sum()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Progress {
    pub file: String,
    pub file_index: usize,
    pub file_count: usize,
    pub received: u64,
    pub total: u64,
    pub done_bytes: u64,
    pub all_bytes: u64,
    pub stage: &'static str,
}

pub type Downloader = reqwest::Client;

pub fn downloader() -> Result<Downloader, String> {
    reqwest::Client::builder()
        .user_agent(concat!("nslm-app/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())
}

pub async fn fetch_manifest(http: &reqwest::Client, location: &str) -> Result<(Manifest, String), String> {
    let location = location.trim();
    if location.is_empty() {
        return Ok((Manifest::parse(BUILTIN_MANIFEST)?, BUILTIN_MANIFEST.to_string()));
    }
    let text = if location.starts_with("http://") || location.starts_with("https://") {
        let resp = http.get(location).timeout(Duration::from_secs(30)).send().await.map_err(|e| format!("讀不到模型清單（{}）", root_cause(&e)))?;
        if !resp.status().is_success() {
            return Err(format!("讀不到模型清單（HTTP {}）", resp.status().as_u16()));
        }
        resp.text().await.map_err(|e| format!("讀不到模型清單（{}）", root_cause(&e)))?
    } else {
        fs::read_to_string(location).map_err(|e| format!("讀不到模型清單 {location}（{e}）"))?
    };
    Ok((Manifest::parse(&text)?, text))
}

fn root_cause(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        return "逾時".into();
    }
    let mut reason = e.to_string();
    let mut source = std::error::Error::source(e);
    while let Some(s) = source {
        reason = s.to_string();
        source = s.source();
    }
    reason
}

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn file_ok(path: &Path, f: &FileEntry) -> bool {
    fs::metadata(path).is_ok_and(|m| m.len() == f.size) && sha256_file(path).is_ok_and(|h| h.eq_ignore_ascii_case(&f.sha256))
}

fn io(what: &str, path: &Path, e: std::io::Error) -> String {
    format!("{what} {} 失敗（{e}）", path.display())
}

pub async fn download_model(
    http: &reqwest::Client,
    models_dir: &Path,
    id: &str,
    files: &[(FileEntry, String)],
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(Progress),
) -> Result<PathBuf, String> {
    if !safe_name(id) {
        return Err(format!("模型名稱不能用：{id:?}"));
    }
    let staging = models_dir.join(INCOMING).join(id);
    fs::create_dir_all(&staging).map_err(|e| io("建立", &staging, e))?;
    let all_bytes: u64 = files.iter().map(|(f, _)| f.size).sum();
    let mut done_bytes = 0u64;
    for (index, (f, url)) in files.iter().enumerate() {
        if !safe_name(&f.name) {
            return Err(format!("檔名不能用：{:?}", f.name));
        }
        let staged = staging.join(&f.name);
        let part = staging.join(format!("{}.part", f.name));
        let mut report = |received: u64, stage: &'static str| {
            on_progress(Progress { file: f.name.clone(), file_index: index, file_count: files.len(), received, total: f.size, done_bytes: done_bytes + received, all_bytes, stage })
        };
        if file_ok(&staged, f) {
            report(f.size, "download");
            done_bytes += f.size;
            continue;
        }
        let _ = fs::remove_file(&staged);
        let mut have = fs::metadata(&part).map_or(0, |m| m.len());
        if have > f.size {
            let _ = fs::remove_file(&part);
            have = 0;
        }
        if have < f.size {
            let mut req = http.get(url);
            if have > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
            }
            let resp = req.send().await.map_err(|e| format!("下載 {} 失敗（{}）", f.name, root_cause(&e)))?;
            let status = resp.status();
            let mut out = if status == reqwest::StatusCode::PARTIAL_CONTENT && have > 0 {
                OpenOptions::new().append(true).open(&part).map_err(|e| io("寫入", &part, e))?
            } else if status.is_success() {
                have = 0;
                File::create(&part).map_err(|e| io("寫入", &part, e))?
            } else if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
                let _ = fs::remove_file(&part);
                return Err(format!("下載 {} 失敗：伺服器上的檔和上次不一樣，請再按一次下載（會從頭開始）", f.name));
            } else {
                return Err(format!("下載 {} 失敗（HTTP {}）", f.name, status.as_u16()));
            };
            report(have, "download");
            let mut stream = resp.bytes_stream();
            let mut last = Instant::now();
            while let Some(chunk) = stream.next().await {
                if cancel.load(Ordering::SeqCst) {
                    let _ = out.flush();
                    return Err(CANCELLED.into());
                }
                let chunk = chunk.map_err(|e| format!("下載 {} 中斷（{}）；再按一次下載會接著來", f.name, root_cause(&e)))?;
                out.write_all(&chunk).map_err(|e| io("寫入", &part, e))?;
                have += chunk.len() as u64;
                if have > f.size {
                    drop(out);
                    let _ = fs::remove_file(&part);
                    return Err(format!("{} 比清單寫的大：來源的檔和清單對不上", f.name));
                }
                if last.elapsed() >= Duration::from_millis(200) {
                    last = Instant::now();
                    report(have, "download");
                }
            }
            out.sync_all().map_err(|e| io("寫入", &part, e))?;
            if cancel.load(Ordering::SeqCst) {
                return Err(CANCELLED.into());
            }
        }
        report(have, "verify");
        if have != f.size {
            return Err(format!("{} 只下載到 {have}／{} 位元組；再按一次下載會接著來", f.name, f.size));
        }
        let got = sha256_file(&part).map_err(|e| io("讀取", &part, e))?;
        if !got.eq_ignore_ascii_case(&f.sha256) {
            let _ = fs::remove_file(&part);
            return Err(format!("{} 的 SHA-256 和清單不一樣（下載到的檔已刪除）：再按一次下載，或換一個來源", f.name));
        }
        fs::rename(&part, &staged).map_err(|e| io("搬移", &part, e))?;
        done_bytes += f.size;
    }
    match staged_format(&staging) {
        None => return Err(format!("{id} 少了必要的檔：{}", format_needs())),
        Some(ModelFormat::Onnx) => {}
        Some(format) => {
            NsConfig::read(&staging).map_err(|e| e.to_string())?;
            mark_import(&staging, format)?;
        }
    }
    on_progress(Progress { file: String::new(), file_index: files.len(), file_count: files.len(), received: 0, total: 0, done_bytes, all_bytes, stage: "install" });
    install_staged(models_dir, id, &staging)
}

fn mark_import(dir: &Path, format: ModelFormat) -> Result<(), String> {
    let mark = dir.join(IMPORT_MARK);
    fs::write(&mark, serde_json::json!({ "format": format.id() }).to_string()).map_err(|e| io("寫入", &mark, e))
}

fn refuse_foreign(dest: &Path) -> Result<(), String> {
    if dest.exists() && !dest.join("ns_export.json").is_file() && !dest.join(IMPORT_MARK).is_file() {
        return Err(format!("{} 不是應用程式安裝的模型（裡面沒有 ns_export.json 或 {IMPORT_MARK}），不會蓋掉也不會刪除", dest.display()));
    }
    Ok(())
}

fn install_staged(models_dir: &Path, id: &str, staging: &Path) -> Result<PathBuf, String> {
    let dest = models_dir.join(id);
    refuse_foreign(&dest)?;
    let old = models_dir.join(INCOMING).join(format!("{id}.old"));
    let _ = fs::remove_dir_all(&old);
    if dest.exists() {
        fs::rename(&dest, &old).map_err(|e| io("移開舊的", &dest, e))?;
    }
    if let Err(e) = fs::rename(staging, &dest) {
        let _ = fs::rename(&old, &dest);
        return Err(io("安裝", &dest, e));
    }
    let _ = fs::remove_dir_all(&old);
    Ok(dest)
}

pub fn verify_model(dir: &Path, entry: &ModelEntry) -> Vec<(String, bool)> {
    entry.files.iter().filter(|f| !f.optional || dir.join(&f.name).exists()).map(|f| (f.name.clone(), file_ok(&dir.join(&f.name), f))).collect()
}

pub fn dir_size(dir: &Path) -> u64 {
    fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()
}

pub fn delete_model(models_dir: &Path, id: &str) -> Result<(), String> {
    if !safe_name(id) {
        return Err(format!("模型名稱不能用：{id:?}"));
    }
    refuse_foreign(&models_dir.join(id))?;
    for dir in [models_dir.join(id), models_dir.join(INCOMING).join(id), converted_dir(models_dir, id)] {
        match fs::remove_dir_all(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io("刪除", &dir, e)),
        }
    }
    Ok(())
}

fn check_import(src: &Path) -> Result<bool, String> {
    if Checkpoint::looks_like(src) {
        if let Some(need) = SAFETENSORS_FILES.iter().find(|f| !src.join(f).is_file()) {
            return Err(format!("{} 裡沒有 {need}：PyTorch 模型的資料夾要有 {}", src.display(), SAFETENSORS_FILES.join("、")));
        }
        NsConfig::read(src).map_err(|e| e.to_string())?;
        return Ok(true);
    }
    for need in REQUIRED_FILES {
        if !src.join(need).is_file() {
            return Err(format!(
                "{} 裡沒有 {need}：要選 ONNX 匯出的資料夾（有 ns_export.json 的那一層），或有 {} 的 PyTorch 模型資料夾",
                src.display(),
                SAFETENSORS_FILES.join("、")
            ));
        }
    }
    let meta: Value = fs::read_to_string(src.join("ns_export.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    if meta["kv"] != "shared" {
        return Err("這個匯出不是 shared KV 格式，應用程式不能用（用 scripts/deploy/export_onnx.py 重新匯出）".into());
    }
    Ok(false)
}

pub fn import_model(models_dir: &Path, src: &Path) -> Result<String, String> {
    let safetensors = check_import(src)?;
    let leaf = src.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let parent = src.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).unwrap_or_default();
    let id = match leaf.strip_prefix("onnx-") {
        Some("int8") => parent.to_string(),
        Some(kind) => format!("{parent}-{kind}"),
        None => leaf.to_string(),
    };
    if !safe_name(&id) {
        return Err(format!("資料夾名稱不能當模型名稱（只能用英數、.、_、-）：{id:?}"));
    }
    let staging = models_dir.join(INCOMING).join(format!("{id}.import"));
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging).map_err(|e| io("建立", &staging, e))?;
    for entry in fs::read_dir(src).map_err(|e| io("讀取", src, e))?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let wanted = safe_name(&name)
            && [".onnx", ".onnx.data", ".json", ".jinja", ".safetensors"].iter().any(|ext| name.ends_with(ext));
        if wanted && entry.path().is_file() {
            fs::copy(entry.path(), staging.join(&name)).map_err(|e| io("複製", &entry.path(), e))?;
        }
    }
    if safetensors {
        mark_import(&staging, ModelFormat::Safetensors)?;
    }
    install_staged(models_dir, &id, &staging)?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    #[test]
    fn ctx_limits_follow_decode_export() {
        let dynamic: Value = serde_json::from_str(r#"{"max_position_embeddings":65536,"decode":{"max_len":65536,"kv":"dynamic"}}"#).unwrap();
        let fixed: Value = serde_json::from_str(r#"{"max_position_embeddings":65536,"decode":{"max_len":4096}}"#).unwrap();
        let none: Value = serde_json::from_str(r#"{"max_position_embeddings":65536}"#).unwrap();
        assert_eq!(ctx_limits(&dynamic), (4096, 65536));
        assert_eq!(ctx_limits(&fixed), (4096, 4096));
        assert_eq!(ctx_limits(&none), (2048, 2048));
        assert_eq!(pick_ctx(ctx_limits(&dynamic), 0), Ok(4096));
        assert_eq!(pick_ctx(ctx_limits(&dynamic), 16384), Ok(16384));
        assert!(pick_ctx(ctx_limits(&dynamic), 65537).is_err() && pick_ctx(ctx_limits(&dynamic), 100).is_err());
        assert!(pick_ctx(ctx_limits(&fixed), 8192).is_err());
    }

    use super::*;
    use serde_json::json;

    fn file(name: &str) -> Value {
        json!({"name": name, "size": 3, "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "github": format!("r4/{name}"), "huggingface": format!("m/onnx-int8/{name}")})
    }

    fn manifest() -> Value {
        json!({"format": "nslm-models/1", "updated": "2026-11-23",
               "sources": {"github": "https://github.com/o/r/releases/download/", "huggingface": "https://huggingface.co/o/r/resolve/main"},
               "models": [{"id": "NSLM-2-90M-r4", "title": "r4", "n_ctx": 2048,
                           "files": [file("ns_export.json"), file("model.onnx"), file("tokenizer.json"),
                                     {"name": "decode.onnx", "size": 5, "sha256": "0".repeat(64), "optional": true, "url": "https://cdn.example/decode.onnx"}]}]})
    }

    #[test]
    fn parses_and_builds_urls() {
        let m = Manifest::parse(&manifest().to_string()).unwrap();
        let model = m.model("NSLM-2-90M-r4").unwrap();
        assert_eq!((model.wanted(false).len(), model.wanted(true).len()), (3, 4));
        assert_eq!((model.total_size(false), model.total_size(true)), (9, 14));
        let none = BTreeMap::new();
        assert_eq!(m.file_url(&none, "github", &model.files[1]).unwrap(), "https://github.com/o/r/releases/download/r4/model.onnx");
        assert_eq!(m.file_url(&none, "huggingface", &model.files[1]).unwrap(), "https://huggingface.co/o/r/resolve/main/m/onnx-int8/model.onnx");
        assert_eq!(m.file_url(&none, "github", &model.files[3]).unwrap(), "https://cdn.example/decode.onnx");
        let over: BTreeMap<String, String> = [("github".to_string(), "http://127.0.0.1:8793/gh".to_string()), ("mirror".to_string(), "  ".to_string())].into();
        assert_eq!(m.file_url(&over, "github", &model.files[0]).unwrap(), "http://127.0.0.1:8793/gh/r4/ns_export.json");
        assert_eq!(m.source_names(&over), ["github", "huggingface"]);
        assert!(m.file_url(&none, "mirror", &model.files[0]).is_err());
    }

    #[test]
    fn builtin_manifest_lists_each_release_from_its_own_repo() {
        let m = Manifest::parse(BUILTIN_MANIFEST).unwrap();
        let none = BTreeMap::new();
        for (id, format) in [("NSLM-2-90M-1206-ONNX", ModelFormat::Onnx), ("NSLM-2-90M-1206-GGUF", ModelFormat::Gguf), ("NSLM-2-90M-1206", ModelFormat::Safetensors), ("NSLM-2-90M-Base", ModelFormat::Safetensors)] {
            let model = m.model(id).unwrap();
            assert_eq!(model.format(), Some(format), "{id}");
            for f in &model.files {
                assert_eq!(m.file_url(&none, "huggingface", f).unwrap(), format!("https://huggingface.co/AmanoShizukikun/{id}/resolve/main/{}", f.name));
            }
        }
        let gguf: Vec<&str> = m.model("NSLM-2-90M-1206-GGUF").unwrap().files.iter().map(|f| f.name.as_str()).filter(|n| is_gguf(n)).collect();
        assert_eq!(gguf, ["NSLM-2-90M-1206-Q8_0.gguf"]);
        let base = m.model("NSLM-2-90M-Base").unwrap();
        assert!(!base.files.iter().any(|f| f.optional));
        let weights = base.files.iter().find(|f| f.name == WEIGHTS_FILE).unwrap();
        let mirror: BTreeMap<String, String> = [("huggingface".to_string(), "https://hf-mirror.example".to_string())].into();
        assert_eq!(m.file_url(&mirror, "huggingface", weights).unwrap(), "https://hf-mirror.example/AmanoShizukikun/NSLM-2-90M-Base/resolve/main/model.safetensors");
    }

    #[test]
    fn accepts_safetensors_and_gguf_models_and_rejects_models_with_no_format() {
        let only = |names: &[&str]| {
            let files: Vec<Value> = names.iter().map(|n| file(n)).collect();
            Manifest::parse(&json!({"format": "nslm-models/1", "models": [{"id": "pt", "files": files}]}).to_string())
        };
        let format = |names: &[&str]| only(names).map(|m| m.models[0].format());
        assert_eq!(format(&[CONFIG_FILE, WEIGHTS_FILE, TOKENIZER_FILE]), Ok(Some(ModelFormat::Safetensors)));
        assert_eq!(format(&[CONFIG_FILE, TOKENIZER_FILE, "m-Q8_0.gguf"]), Ok(Some(ModelFormat::Gguf)));
        assert_eq!(format(&["ns_export.json", "model.onnx", TOKENIZER_FILE]), Ok(Some(ModelFormat::Onnx)));
        let err = only(&[CONFIG_FILE, WEIGHTS_FILE]).unwrap_err();
        assert!(err.contains(TOKENIZER_FILE) && err.contains("model.onnx") && err.contains(GGUF_EXT), "{err}");
        assert!(only(&[CONFIG_FILE, TOKENIZER_FILE]).is_err());
        assert!(only(&[TOKENIZER_FILE, "m-Q8_0.gguf"]).is_err());
    }

    #[test]
    fn rejects_bad_manifests() {
        let edit = |f: &dyn Fn(&mut Value)| {
            let mut v = manifest();
            f(&mut v);
            Manifest::parse(&v.to_string())
        };
        assert!(edit(&|_| {}).is_ok());
        assert!(edit(&|v| v["format"] = json!("nslm-models/9")).unwrap_err().contains("nslm-models/1"));
        for bad in ["../evil", "a/b", "a\\b", "", ".hidden", "有中文", "a b"] {
            assert!(edit(&|v| v["models"][0]["id"] = json!(bad)).is_err(), "模型名稱 {bad:?}");
            assert!(edit(&|v| v["models"][0]["files"][0]["name"] = json!(bad)).is_err(), "檔名 {bad:?}");
        }
        assert!(edit(&|v| v["models"][0]["files"][0]["sha256"] = json!("abc")).is_err());
        assert!(edit(&|v| { v["models"][0]["files"].as_array_mut().unwrap().remove(1); }).unwrap_err().contains("model.onnx"));
        assert!(edit(&|v| { let m = v["models"][0].clone(); v["models"].as_array_mut().unwrap().push(m); }).is_err());
        assert!(Manifest::parse("not json").is_err());
        let m = Manifest::parse(&manifest().to_string()).unwrap();
        let mut f = m.models[0].files[0].clone();
        for bad in ["../../x", "a/../../b", "ftp://x/y"] {
            f.locations.insert("github".into(), json!(bad));
            assert!(m.file_url(&BTreeMap::new(), "github", &f).is_err(), "{bad}");
        }
        f.locations.insert("url".into(), json!("file:///etc/passwd"));
        assert!(m.file_url(&BTreeMap::new(), "github", &f).is_err());
    }

    #[test]
    fn import_delete_and_verify() {
        let tmp = tempfile::tempdir().unwrap();
        let models = tmp.path().join("models");
        let src = tmp.path().join("NSLM-2-90M-r9").join("onnx-int8");
        fs::create_dir_all(&src).unwrap();
        assert!(import_model(&models, &src).unwrap_err().contains("ns_export.json"));
        fs::write(src.join("ns_export.json"), r#"{"kv":"shared"}"#).unwrap();
        fs::write(src.join("model.onnx"), b"abc").unwrap();
        fs::write(src.join("model.onnx.data"), b"weights").unwrap();
        fs::write(src.join("tokenizer.json"), b"{}").unwrap();
        fs::write(src.join("notes.txt"), b"skip me").unwrap();
        assert_eq!(import_model(&models, &src).unwrap(), "NSLM-2-90M-r9");
        let dir = models.join("NSLM-2-90M-r9");
        assert!(dir.join("model.onnx.data").is_file() && !dir.join("notes.txt").exists());
        assert_eq!(dir_size(&dir), 15 + 3 + 7 + 2);
        assert_eq!(import_model(&models, &src).unwrap(), "NSLM-2-90M-r9");
        let entry: ModelEntry = serde_json::from_value(json!({"id": "NSLM-2-90M-r9", "files": [
            {"name": "model.onnx", "size": 3, "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
            {"name": "tokenizer.json", "size": 2, "sha256": "0".repeat(64)},
            {"name": "decode.onnx", "size": 1, "sha256": "0".repeat(64), "optional": true}]}))
        .unwrap();
        assert_eq!(verify_model(&dir, &entry), [("model.onnx".to_string(), true), ("tokenizer.json".to_string(), false)]);
        fs::write(src.join("ns_export.json"), r#"{"kv":"concat"}"#).unwrap();
        assert!(import_model(&models, &src).unwrap_err().contains("shared"));
        assert!(delete_model(&models, "../x").is_err());
        let training = models.join("NSLM-2-90M-r8");
        fs::create_dir_all(training.join("ckpt-0001000")).unwrap();
        fs::write(training.join("metrics.csv"), b"step,loss").unwrap();
        assert!(delete_model(&models, "NSLM-2-90M-r8").unwrap_err().contains("不會"));
        let src8 = tmp.path().join("NSLM-2-90M-r8").join("onnx-int8");
        fs::create_dir_all(&src8).unwrap();
        for (name, data) in [("ns_export.json", &br#"{"kv":"shared"}"#[..]), ("model.onnx", b"x"), ("tokenizer.json", b"{}")] {
            fs::write(src8.join(name), data).unwrap();
        }
        assert!(import_model(&models, &src8).unwrap_err().contains("不會"));
        assert!(training.join("ckpt-0001000").is_dir() && training.join("metrics.csv").is_file());
        delete_model(&models, "NSLM-2-90M-r9").unwrap();
        delete_model(&models, "NSLM-2-90M-r9").unwrap();
        assert!(!dir.exists());
    }

    #[test]
    fn imports_and_deletes_safetensors_folders() {
        let tmp = tempfile::tempdir().unwrap();
        let models = tmp.path().join("models");
        let src = tmp.path().join("NSLM-2-90M-pt");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join(CONFIG_FILE), r#"{"model_type": "nslm"}"#).unwrap();
        fs::write(src.join(WEIGHTS_FILE), b"weights").unwrap();
        fs::write(src.join("trainer_state.pt"), b"skip").unwrap();
        assert!(import_model(&models, &src).unwrap_err().contains(TOKENIZER_FILE));
        fs::write(src.join(TOKENIZER_FILE), b"{}").unwrap();
        assert_eq!(import_model(&models, &src).unwrap(), "NSLM-2-90M-pt");
        let dir = models.join("NSLM-2-90M-pt");
        assert!(dir.join(WEIGHTS_FILE).is_file() && dir.join(IMPORT_MARK).is_file() && !dir.join("trainer_state.pt").exists());
        assert_eq!(import_model(&models, &src).unwrap(), "NSLM-2-90M-pt");
        let cache = converted_dir(&models, "NSLM-2-90M-pt");
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join("NSLM-2-90M-pt-F16.gguf"), b"gguf").unwrap();
        delete_model(&models, "NSLM-2-90M-pt").unwrap();
        assert!(!dir.exists() && !cache.exists());
        fs::write(src.join(CONFIG_FILE), r#"{"model_type": "nslm", "num_key_value_heads": 5}"#).unwrap();
        assert!(import_model(&models, &src).unwrap_err().contains("num_key_value_heads"));
    }
}
