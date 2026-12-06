use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use regex::Regex;

use crate::fetch;
use crate::web::{collapse_ws, urlencode, Hit};

pub const BROWSER_ENV: &str = "NSLM_BROWSER";
pub const PROFILE_ENV: &str = "NSLM_BROWSER_PROFILE";
const BROWSER_CANDIDATES: &[&str] = &[
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
];
const PATH_NAMES: &[&str] = &["msedge", "chrome", "chromium", "google-chrome"];
pub const GOOGLE_URL: &str = "https://www.google.com/search";
pub const YAHOO_JP_URL: &str = "https://search.yahoo.co.jp/search";
const GOOGLE_ORIGIN: &str = "https://www.google.com";
const ENGINE_HOSTS: &[&str] = &["google.com", "yahoo.co.jp"];
const REDIRECT_CODES: &[u16] = &[301, 302, 303, 307, 308];
const MAX_HITS: usize = 6;
pub const MAX_RESOLVES: usize = 10;
const SNIPPET_CHARS: usize = 240;
const MIN_SNIPPET_CHARS: usize = 20;
const TITLE_REACH: usize = 1500;
const SEGMENT_REACH: usize = 8000;
const MAX_DUMP_BYTES: u64 = 4 * 1024 * 1024;
const DUMP_TIMEOUT: Duration = Duration::from_secs(40);
const RESOLVE_TIMEOUT: Duration = Duration::from_secs(15);
const BLOCK_MARKS: &[&str] = &["unusual traffic", "異常流量", "/sorry/", "captcha-form"];
const YAHOO_BLOCK_MARKS: &[&str] = &["自動送信", "unusual traffic"];
const BLOCKED_SUFFIX: &str = "擋下了這次搜尋";
const RELATED_MARK: &str = "相關問題";
pub const BLOCKED: &str = "google 擋下了這次搜尋";
pub const YAHOO_BLOCKED: &str = "yahoo-jp 擋下了這次搜尋";

pub fn is_blocked(err: &str) -> bool {
    err.ends_with(BLOCKED_SUFFIX)
}

fn anchor_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?is)<a\b[^>]*href="((?:/goto\?url=|/url\?|https?://)[^"]+)"[^>]*>"#).expect("搜尋結果連結的正規表示式"))
}

fn title_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<h3[^>]*>(.*?)</h3>").expect("搜尋結果標題的正規表示式"))
}

fn noise_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<script[^>]*>.*?</script>|<style[^>]*>.*?</style>|<svg[^>]*>.*?</svg>|<cite[^>]*>.*?</cite>")
            .expect("雜訊標籤的正規表示式")
    })
}

fn site_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?is)<span class="VuuXrf">.*?</span>"#).expect("網站名稱的正規表示式"))
}

fn text_node_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r">([^<]+)<").expect("文字節點的正規表示式"))
}

fn yahoo_card_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?s)<div class="sw-Card Algo[^"]*">(.*?)</section>"#).expect("Yahoo 結果卡片的正規表示式"))
}

fn yahoo_link_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"<a\b[^>]*\bclass="sw-Card__titleInner"[^>]*>"#).expect("Yahoo 標題連結的正規表示式"))
}

fn href_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"\bhref="(https?://[^"]+)""#).expect("連結網址的正規表示式"))
}

fn yahoo_summary_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?s)<p class="sw-Card__summary">(.*?)</p>"#).expect("Yahoo 摘要的正規表示式"))
}

fn bold_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"</?b>").expect("粗體標籤的正規表示式"))
}

fn tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]+>").expect("標籤的正規表示式"))
}

fn on_path(name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths)
        .flat_map(|dir| ["", ".exe"].map(|ext| dir.join(format!("{name}{ext}"))))
        .find(|candidate| candidate.is_file())
}

pub fn find_browser() -> Option<PathBuf> {
    if let Ok(configured) = std::env::var(BROWSER_ENV) {
        let configured = configured.trim();
        if !configured.is_empty() {
            let path = PathBuf::from(configured);
            return path.is_file().then_some(path);
        }
    }
    BROWSER_CANDIDATES
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
        .or_else(|| PATH_NAMES.iter().find_map(|name| on_path(name)))
}

pub fn browser_profile() -> PathBuf {
    std::env::var(PROFILE_ENV)
        .ok()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("nslm-browser-profile"))
}

pub fn engine_page(url: &str) -> bool {
    let Ok(parsed) = url::Url::parse(url) else { return true };
    if !matches!(parsed.scheme(), "http" | "https") {
        return true;
    }
    let host = parsed.host_str().unwrap_or_default().trim_end_matches('.').to_ascii_lowercase();
    host.is_empty() || ENGINE_HOSTS.iter().any(|h| host == *h || host.ends_with(&format!(".{h}")))
}

pub fn yahoo_jp_url(query: &str) -> String {
    format!("{YAHOO_JP_URL}?{}", urlencode(&[("p", query), ("ei", "UTF-8")]))
}

pub fn parse_yahoo_jp(body: &[u8]) -> Result<Vec<Hit>, String> {
    let page = String::from_utf8_lossy(body);
    let cards: Vec<&str> = yahoo_card_re().captures_iter(&page).filter_map(|c| c.get(1)).map(|m| m.as_str()).collect();
    if cards.is_empty() && YAHOO_BLOCK_MARKS.iter().any(|mark| page.contains(mark)) {
        return Err(YAHOO_BLOCKED.into());
    }
    let mut hits = Vec::new();
    for card in cards {
        let href = yahoo_link_re().find(card).and_then(|tag| href_re().captures(tag.as_str()));
        let (Some(href), Some(title), Some(summary)) = (href, title_re().captures(card), yahoo_summary_re().captures(card)) else {
            continue;
        };
        let url = fetch::unescape(&href[1]);
        let name = text_of(&bold_re().replace_all(&title[1], ""));
        if name.is_empty() || engine_page(&url) {
            continue;
        }
        let text: String = text_of(&bold_re().replace_all(&summary[1], "")).chars().take(SNIPPET_CHARS).collect();
        if text.chars().count() >= MIN_SNIPPET_CHARS {
            hits.push(Hit { title: name, text, url, source: "網頁".into() });
        }
        if hits.len() >= MAX_HITS {
            break;
        }
    }
    Ok(hits)
}

pub fn google_url(query: &str) -> String {
    format!("{GOOGLE_URL}?{}", urlencode(&[("q", query), ("hl", "zh-TW"), ("gl", "tw")]))
}

fn text_of(fragment: &str) -> String {
    collapse_ws(&fetch::unescape(&tag_re().replace_all(fragment, " ")))
}

fn floor_boundary(s: &str, mut at: usize) -> usize {
    at = at.min(s.len());
    while !s.is_char_boundary(at) {
        at -= 1;
    }
    at
}

fn advance_chars(s: &str, from: usize, chars: usize) -> usize {
    s[from..].char_indices().nth(chars).map_or(s.len(), |(i, _)| from + i)
}

pub fn google_snippet(segment: &str, title: &str) -> String {
    let cleaned = noise_re().replace_all(segment, " ");
    let cleaned = site_name_re().replace_all(&cleaned, " ");
    let body = match cleaned.find("VwiC3b") {
        Some(start) => cleaned[start..].find('>').map_or("", |gt| &cleaned[start + gt + 1..]),
        None => &cleaned[..],
    };
    let kept: String = text_node_re()
        .captures_iter(body)
        .map(|c| fetch::unescape(&c[1]))
        .filter(|node| {
            let node = node.trim();
            !node.is_empty() && !node.starts_with("http") && !(node.chars().count() > 12 && title.contains(node))
        })
        .collect();
    let joined = collapse_ws(&kept);
    let head = joined.split(RELATED_MARK).next().unwrap_or_default().trim();
    head.chars().take(SNIPPET_CHARS).collect()
}

fn query_param(href: &str, name: &str) -> Option<String> {
    let parsed = url::Url::parse(&format!("{GOOGLE_ORIGIN}{href}")).ok()?;
    parsed.query_pairs().find(|(k, v)| k == name && !v.is_empty()).map(|(_, v)| v.into_owned())
}

fn resolve_goto(href: &str) -> Option<String> {
    let target = format!("{GOOGLE_ORIGIN}{href}");
    std::thread::spawn(move || {
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(RESOLVE_TIMEOUT)
            .user_agent("Mozilla/5.0")
            .build()
            .ok()?;
        let resp = client.get(&target).send().ok()?;
        if !REDIRECT_CODES.contains(&resp.status().as_u16()) {
            return None;
        }
        resp.headers().get(reqwest::header::LOCATION)?.to_str().ok().map(str::to_string)
    })
    .join()
    .ok()
    .flatten()
}

pub fn google_destination(href: &str) -> Option<String> {
    if href.starts_with("http://") || href.starts_with("https://") {
        return Some(href.to_string());
    }
    if href.starts_with("/url?") {
        return query_param(href, "q");
    }
    resolve_goto(href)
}

struct Found {
    href: String,
    title: String,
    start: usize,
    end: usize,
}

fn results(page: &str) -> Vec<Found> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(anchor) = anchor_re().captures_at(page, at) {
        let whole = anchor.get(0).expect("完整連結");
        let after = whole.end();
        let close = page[after..].find("</a>").map_or(page.len(), |i| after + i);
        let reach = floor_boundary(page, (advance_chars(page, after, TITLE_REACH) + "<h3".len()).min(close));
        let found = page[after..reach].find("<h3").and_then(|i| title_re().captures_at(page, after + i));
        match found {
            Some(title) => {
                let end = title.get(0).expect("完整標題").end();
                out.push(Found { href: fetch::unescape(&anchor[1]), title: text_of(&title[1]), start: whole.start(), end });
                at = end;
            }
            None => at = after,
        }
    }
    out
}

pub fn parse_google(body: &[u8], resolve: &dyn Fn(&str) -> Option<String>) -> Result<Vec<Hit>, String> {
    let page = String::from_utf8_lossy(body);
    let found = results(&page);
    let mut hits = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    let mut resolves = 0;
    for (k, item) in found.iter().enumerate() {
        if item.title.is_empty() || seen.contains(&item.href.as_str()) {
            continue;
        }
        seen.push(&item.href);
        let next = found.get(k + 1).map_or(page.len(), |n| n.start);
        let stop = next.min(advance_chars(&page, item.end, SEGMENT_REACH)).max(item.end);
        let snippet = google_snippet(&page[item.end..stop], &item.title);
        if snippet.chars().count() < MIN_SNIPPET_CHARS {
            continue;
        }
        if resolves >= MAX_RESOLVES {
            break;
        }
        resolves += 1;
        let url = resolve(&item.href).unwrap_or_default();
        if !engine_page(&url) {
            hits.push(Hit { title: item.title.clone(), text: snippet, url, source: "網頁".into() });
        }
        if hits.len() >= MAX_HITS {
            break;
        }
    }
    if hits.is_empty() && BLOCK_MARKS.iter().any(|mark| page.contains(mark)) {
        return Err(BLOCKED.into());
    }
    Ok(hits)
}

#[cfg(windows)]
fn hide_window(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hide_window(_command: &mut Command) {}

fn dump_path(profile: &Path) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    profile.join(format!("dump-{}-{}.html", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)))
}

pub fn headless_dump(executable: &Path, profile: &Path, url: &str) -> Result<Vec<u8>, String> {
    std::fs::create_dir_all(profile).map_err(|e| e.to_string())?;
    let path = dump_path(profile);
    let result = run_dump(executable, profile, url, &path);
    let _ = std::fs::remove_file(&path);
    result
}

fn run_dump(executable: &Path, profile: &Path, url: &str, path: &Path) -> Result<Vec<u8>, String> {
    let out = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut command = Command::new(executable);
    command
        .args(["--headless=new", "--disable-gpu", "--no-first-run"])
        .arg(format!("--user-data-dir={}", profile.display()))
        .args(["--virtual-time-budget=3000", "--dump-dom", url])
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::null());
    hide_window(&mut command);
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    let started = Instant::now();
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if started.elapsed() > DUMP_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            return Err("無頭瀏覽器逾時".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let mut data = Vec::new();
    std::fs::File::open(path).map_err(|e| e.to_string())?.take(MAX_DUMP_BYTES).read_to_end(&mut data).map_err(|e| e.to_string())?;
    if data.is_empty() {
        return Err("無頭瀏覽器沒有輸出".into());
    }
    Ok(data)
}
