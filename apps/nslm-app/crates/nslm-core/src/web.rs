use std::fmt::{self, Write as _};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use regex::Regex;
use serde_json::Value;

use crate::browser_search;
use crate::fetch::{self, PageFetch, UrlLedger};
use crate::grammar::{ArgSpec, CallSpec, Kind};
use crate::protocol::py_str;
use crate::retrieval::{evidence, normalize};

pub const NO_RESULT: &str = "（網頁上沒有找到相關資料）";
pub const ERR_OFFLINE: &str = "錯誤：現在查不了網頁（連不上網路，或對方暫時不回應）";
pub const ERR_EMPTY: &str = "錯誤：沒有要查的內容";
pub const PLAIN_RESULTS: [&str; 3] = [NO_RESULT, ERR_OFFLINE, ERR_EMPTY];
pub const MODES: [&str; 2] = ["standard", "extended"];
pub const MAX_BYTES: usize = 256 * 1024;
pub const TIMEOUT_SECS: u64 = 6;
pub const CACHE_TTL: f64 = 900.0;
pub const CACHE_LIMIT: usize = 64;
pub const BLOCK_COOLDOWN: f64 = 900.0;
const GENERIC_TERMS: &[&str] = &[
    "時間", "日期", "什麼時候", "最新", "消息", "新聞", "價格", "多少", "資訊", "官方", "公告", "介紹", "推薦", "哪裡", "今天", "今年", "明年",
    "開始", "活動",
];
pub const USER_AGENT: &str = "NSLM/2.0 (on-device assistant; web_search tool)";
const BROWSER_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const DDG_LITE_URL: &str = "https://lite.duckduckgo.com/lite/";
const BING_URL: &str = "https://www.bing.com/search";
const DDG_AD_CLASSES: &[&str] = &["ad", "sponsored", "result-ad", "result-sponsored"];
const BING_AD_CLASSES: &[&str] = &["b_ad", "b_adTop", "b_adBottom"];
pub const WIKI_LANGS: [&str; 3] = ["zh", "en", "ja"];
pub const WIKI_NAME: &str = "維基百科";

pub type WebFetch = Arc<dyn Fn(&str) -> Result<Vec<u8>, String> + Send + Sync>;
pub type WebClock = Arc<dyn Fn() -> f64 + Send + Sync>;
pub type HttpClient = reqwest::Client;

pub fn hits_of(mode: &str) -> usize {
    if mode == "extended" { 6 } else { 3 }
}

pub fn evidence_chars(mode: &str) -> usize {
    if mode == "extended" { 180 } else { 90 }
}

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(crate) fn collapse_ws(s: &str) -> String {
    s.split(py_isspace).filter(|part| !part.is_empty()).collect::<Vec<_>>().join(" ")
}

fn tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]+>").expect("標籤的正規表示式"))
}

fn clean(text: &str) -> String {
    let stripped = tag_re().replace_all(text, "");
    let replaced: String = stripped.chars().map(|c| if c >= ' ' && c != '\u{7f}' { c } else { ' ' }).collect();
    collapse_ws(&replaced)
}

fn clean_opt(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => clean(s),
        Some(other) => clean(&py_str(other)),
    }
}

fn str_or_empty(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(false)) => String::new(),
        Some(other) => py_str(other),
    }
}

fn quote_plus(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => {
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

pub(crate) fn urlencode(params: &[(&str, &str)]) -> String {
    params.iter().map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v))).collect::<Vec<_>>().join("&")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hit {
    pub title: String,
    pub text: String,
    pub url: String,
    pub source: String,
}

fn is_cjk(c: char) -> bool {
    ('\u{3400}'..='\u{9fff}').contains(&c)
}

fn word_terms(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    let mixed = chars.iter().all(|c| c.is_ascii_alphanumeric())
        && chars.iter().any(|c| c.is_ascii_alphabetic())
        && chars.iter().any(|c| c.is_ascii_digit());
    if chars.len() > 4 && chars.iter().all(|c| is_cjk(*c)) {
        chars.chunks(2).filter(|pair| pair.len() == 2).map(|pair| pair.iter().collect::<String>()).collect()
    } else if mixed {
        split_mixed(word).into_iter().filter(|part| part.len() >= 2).collect()
    } else if chars.len() >= 2 {
        vec![word.to_string()]
    } else {
        Vec::new()
    }
}

fn script_runs(word: &str) -> Option<Vec<String>> {
    let mut runs: Vec<String> = Vec::new();
    let mut last_cjk: Option<bool> = None;
    for c in word.chars() {
        let cjk = if is_cjk(c) {
            true
        } else if c.is_ascii_lowercase() || c.is_ascii_digit() {
            false
        } else {
            return None;
        };
        match runs.last_mut() {
            Some(run) if last_cjk == Some(cjk) => run.push(c),
            _ => runs.push(c.to_string()),
        }
        last_cjk = Some(cjk);
    }
    (runs.len() > 1).then_some(runs)
}

pub fn topic_terms(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for word in query.to_lowercase().split_whitespace() {
        match script_runs(word) {
            Some(runs) => runs.iter().for_each(|run| out.extend(word_terms(run))),
            None => out.extend(word_terms(word)),
        }
    }
    out
}

fn split_mixed(word: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut last_digit: Option<bool> = None;
    for c in word.chars() {
        let digit = c.is_ascii_digit();
        if last_digit == Some(digit) {
            if let Some(part) = parts.last_mut() {
                part.push(c);
            }
        } else {
            parts.push(c.to_string());
        }
        last_digit = Some(digit);
    }
    parts
}

pub fn is_generic_term(term: &str) -> bool {
    GENERIC_TERMS.contains(&term) || term.chars().all(|c| c.is_ascii_digit())
}

pub fn on_topic(hits: Vec<Hit>, query: &str) -> Vec<Hit> {
    let words = topic_terms(query);
    if words.is_empty() {
        return hits;
    }
    let need = (words.len() / 2).max(1);
    let core: Vec<&String> =
        words.iter().filter(|w| !is_generic_term(w)).collect();
    hits.into_iter()
        .filter(|h| {
            let hay = format!("{} {}", h.title, h.text).to_lowercase();
            if !core.is_empty() && !core.iter().any(|w| hay.contains(w.as_str())) {
                return false;
            }
            words.iter().filter(|w| hay.contains(w.as_str())).count() >= need
        })
        .collect()
}

pub fn wikipedia_url(query: &str, lang: &str, limit: usize) -> String {
    let lang = if WIKI_LANGS.contains(&lang) { lang } else { "zh" };
    let limit_s = limit.to_string();
    let mut params = vec![
        ("action", "query"),
        ("format", "json"),
        ("generator", "search"),
        ("gsrsearch", query),
        ("gsrlimit", limit_s.as_str()),
        ("gsrnamespace", "0"),
        ("prop", "extracts|info"),
        ("inprop", if lang == "zh" { "url|varianttitles" } else { "url" }),
        ("exintro", "1"),
        ("explaintext", "1"),
        ("exsentences", "4"),
        ("exlimit", "max"),
        ("redirects", "1"),
        ("utf8", "1"),
    ];
    if lang == "zh" {
        params.push(("variant", "zh-tw"));
    }
    format!("https://{lang}.wikipedia.org/w/api.php?{}", urlencode(&params))
}

pub fn wiki_page_url(lang: &str, title: &str) -> String {
    let path = if lang == "zh" { "zh-tw" } else { "wiki" };
    format!("https://{lang}.wikipedia.org/{path}/{}", title.replace(' ', "_"))
}

pub fn parse_wikipedia(body: &[u8], lang: &str) -> Vec<Hit> {
    let text = String::from_utf8_lossy(body);
    let Ok(val) = serde_json::from_str::<Value>(&text) else { return Vec::new() };
    let Some(pages) = val.get("query").and_then(Value::as_object).and_then(|q| q.get("pages")).and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut rows: Vec<&Value> = pages.values().collect();
    rows.sort_by(|a, b| {
        let key = |p: &Value| {
            let idx = p.get("index").and_then(Value::as_i64).unwrap_or(1i64 << 30);
            (idx, p.get("title").map(py_str).unwrap_or_default())
        };
        key(a).cmp(&key(b))
    });
    rows.into_iter()
        .filter_map(|p| {
            let extract = clean_opt(p.get("extract"));
            if extract.is_empty() {
                return None;
            }
            let title = clean_opt(p.get("title"));
            let url = wiki_page_url(lang, &title);
            let shown = if lang == "zh" { clean_opt(p.get("varianttitles").and_then(|v| v.get("zh-tw"))) } else { String::new() };
            Some(Hit { title: if shown.is_empty() { title } else { shown }, text: extract, url, source: WIKI_NAME.into() })
        })
        .collect()
}

pub fn searx_url(base: &str, query: &str) -> String {
    let base = base.trim_end_matches('/');
    format!("{base}/search?{}", urlencode(&[("q", query), ("format", "json"), ("language", "zh-TW")]))
}

pub fn parse_searx(body: &[u8]) -> Vec<Hit> {
    let text = String::from_utf8_lossy(body);
    let Ok(val) = serde_json::from_str::<Value>(&text) else { return Vec::new() };
    let Some(rows) = val.get("results").and_then(Value::as_array) else { return Vec::new() };
    rows.iter()
        .take(10)
        .filter_map(|r| {
            let content = clean_opt(r.get("content"));
            let url = str_or_empty(r.get("url"));
            if content.is_empty() || !(url.starts_with("http://") || url.starts_with("https://")) {
                return None;
            }
            Some(Hit { title: clean_opt(r.get("title")), text: content, url, source: "網頁".into() })
        })
        .collect()
}

fn html_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?is)<!--.*?(?:-->|$)|<script\b[^>]*>.*?(?:</script\s*>|$)|<style\b[^>]*>.*?(?:</style\s*>|$)|",
            r#"<(/?)([a-z][a-z0-9:-]*)((?:\s+(?:[^<>"']|"[^"]*"|'[^']*')*)?)/?>"#,
        ))
        .expect("HTML 標籤的正規表示式")
    })
}

fn html_attr_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>`]+)))?"#)
            .expect("HTML 屬性的正規表示式")
    })
}

struct Element<'a> {
    tag: &'a str,
    attrs: &'a str,
    content: &'a str,
    start: usize,
    end: usize,
}

impl Element<'_> {
    fn attr(&self, name: &str) -> String {
        html_attr_re()
            .captures_iter(self.attrs)
            .find(|attr| attr[1].eq_ignore_ascii_case(name))
            .and_then(|attr| (2..=4).find_map(|i| attr.get(i)))
            .map(|value| fetch::unescape(value.as_str()))
            .unwrap_or_default()
    }

    fn has_class(&self, name: &str) -> bool {
        self.attr("class").split_whitespace().any(|class| class == name)
    }

    fn encloses(&self, other: &Self) -> bool {
        self.start <= other.start && other.start < self.end
    }
}

fn elements<'a>(body: &'a str, tags: &[&'a str]) -> Vec<Element<'a>> {
    let mut opened = Vec::<(&str, regex::Match<'a>, &str)>::new();
    let mut elements = Vec::new();
    for capture in html_tag_re().captures_iter(body) {
        let Some(tag) = capture.get(2) else { continue };
        let Some(&tag) = tags.iter().find(|tag_name| tag.as_str().eq_ignore_ascii_case(tag_name)) else { continue };
        let whole = capture.get(0).expect("完整 HTML 標籤");
        if capture[1].is_empty() {
            let attrs = capture.get(3).map_or("", |value| value.as_str());
            opened.push((tag, whole, attrs));
        } else if let Some(index) = opened.iter().rposition(|&(name, _, _)| name == tag) {
            let (_, start, attrs) = opened.remove(index);
            elements.push(Element { tag, attrs, content: &body[start.end()..whole.start()], start: start.start(), end: whole.end() });
        }
    }
    elements.sort_unstable_by_key(|element| element.start);
    elements
}

fn html_text(content: &str) -> String {
    let stripped = html_tag_re().replace_all(content, "");
    let text = fetch::unescape(&stripped);
    let replaced: String = text.chars().map(|c| if c >= ' ' && c != '\u{7f}' { c } else { ' ' }).collect();
    collapse_ws(&replaced)
}

fn web_url(link: &str) -> Option<(String, url::Url)> {
    let link = link.trim();
    let link = if link.starts_with("//") { format!("https:{link}") } else { link.to_string() };
    if link.bytes().any(|byte| byte <= b' ' || byte == 0x7f || byte == b'\\') || fetch::split_url(&link)?.netloc.is_empty() {
        return None;
    }
    let parsed = url::Url::parse(&link).ok()?;
    (matches!(parsed.scheme(), "http" | "https") && parsed.host_str().is_some()).then_some((link, parsed))
}

fn on_domain(url: &url::Url, name: &str) -> bool {
    let host = url.host_str().unwrap_or_default().trim_end_matches('.');
    host == name || host.strip_suffix(name).is_some_and(|prefix| prefix.ends_with('.'))
}

fn ddg_destination(link: &str) -> Option<String> {
    let (mut link, mut parsed) = web_url(link)?;
    if on_domain(&parsed, "duckduckgo.com") && parsed.path().trim_end_matches('/') == "/l" {
        let (_, target) = parsed.query_pairs().find(|(name, _)| name == "uddg")?;
        (link, parsed) = web_url(&target)?;
    }
    (!on_domain(&parsed, "duckduckgo.com")).then_some(link)
}

pub fn ddg_lite_url(query: &str) -> String {
    format!("{DDG_LITE_URL}?{}", urlencode(&[("q", query), ("kl", "tw-tzh")]))
}

pub fn parse_ddg_lite(body: &[u8]) -> Vec<Hit> {
    let body = String::from_utf8_lossy(body);
    let elements = elements(&body, &["tr", "td", "a"]);
    let ads: Vec<_> = elements.iter().filter(|element| {
        element.attr("class").split_whitespace().any(|class| DDG_AD_CLASSES.contains(&class))
    }).collect();
    let mut hits = Vec::new();
    let mut pending = None;
    for element in &elements {
        let classes = element.attr("class");
        let classes: Vec<_> = classes.split_whitespace().collect();
        let is_result = classes.contains(&"result-link");
        if element.tag == "a" && (is_result || classes.iter().any(|class| DDG_AD_CLASSES.contains(class))) {
            pending = (is_result && !ads.iter().any(|ad| ad.encloses(element))).then_some(element);
        } else if element.tag == "td" && classes.contains(&"result-snippet") {
            let Some(link) = pending.take() else { continue };
            if ads.iter().any(|ad| ad.encloses(element)) {
                continue;
            }
            let Some(url) = ddg_destination(&link.attr("href")) else { continue };
            let title = html_text(link.content);
            let text = html_text(element.content);
            if !title.is_empty() && !text.is_empty() {
                hits.push(Hit { title, text, url, source: "網頁".into() });
            }
        }
    }
    hits
}

fn decode_base64url(encoded: &str) -> Option<String> {
    let raw = encoded.trim_end_matches('=');
    let padding = encoded.len() - raw.len();
    if raw.len() % 4 == 1 || padding > 2 || (padding != 0 && encoded.len() % 4 != 0) {
        return None;
    }
    let mut bytes = Vec::with_capacity(raw.len() * 3 / 4);
    let (mut buffer, mut bits) = (0u16, 0);
    for byte in raw.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return None,
        };
        buffer = (buffer << 6) | u16::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buffer >> bits) as u8);
        }
    }
    String::from_utf8(bytes).ok()
}

fn bing_destination(link: &str) -> Option<String> {
    let (mut link, mut parsed) = web_url(link)?;
    if on_domain(&parsed, "bing.com") && parsed.path().trim_end_matches('/') == "/ck/a" {
        let (_, target) = parsed.query_pairs().find(|(name, _)| name == "u")?;
        let decoded = decode_base64url(target.strip_prefix("a1")?)?;
        (link, parsed) = web_url(&decoded)?;
    }
    let tracking = on_domain(&parsed, "bing.com") && matches!(parsed.path().trim_end_matches('/'), "/aclick" | "/ck/a");
    (!tracking).then_some(link)
}

pub fn bing_url(query: &str) -> String {
    format!("{BING_URL}?{}", urlencode(&[("q", query), ("setlang", "zh-hant"), ("cc", "TW")]))
}

pub fn parse_bing(body: &[u8]) -> Vec<Hit> {
    let body = String::from_utf8_lossy(body);
    let rows = elements(&body, &["li"]);
    let ads: Vec<_> = rows.iter().filter(|row| {
        row.attr("class").split_whitespace().any(|class| BING_AD_CLASSES.contains(&class))
    }).collect();
    let mut hits = Vec::new();
    for row in &rows {
        if !row.has_class("b_algo") || ads.iter().any(|ad| ad.encloses(row)) {
            continue;
        }
        let headings = elements(row.content, &["h2"]);
        let Some(heading) = headings.first() else { continue };
        let links = elements(heading.content, &["a"]);
        let Some(link) = links.first() else { continue };
        let Some(url) = bing_destination(&link.attr("href")) else { continue };
        let title = html_text(link.content);
        let snippets = elements(row.content, &["div", "p", "span"]);
        let captions: Vec<_> = snippets.iter().filter(|element| element.has_class("b_caption")).collect();
        let text = snippets.iter()
            .filter(|element| element.tag == "p" && captions.iter().any(|caption| caption.start < element.start && caption.encloses(element)))
            .chain(snippets.iter().filter(|element| element.attr("class").split_whitespace().any(|class| class.starts_with("b_lineclamp"))))
            .map(|element| html_text(element.content))
            .find(|text| !text.is_empty());
        if let Some(text) = text.filter(|_| !title.is_empty()) {
            hits.push(Hit { title, text, url, source: "網頁".into() });
        }
    }
    hits
}

pub fn domain(url: &str) -> String {
    let host = fetch::split_url(url).map(|s| fetch::hostname(&s.netloc)).unwrap_or_default();
    host.strip_prefix("www.").map_or(host.clone(), str::to_string)
}

pub struct WebSearch {
    pub lang: String,
    pub searx: Option<String>,
    keyless: bool,
    fetch: WebFetch,
    browser: Option<WebFetch>,
    clock: WebClock,
    cache: Vec<((String, String), f64, Vec<Hit>)>,
    blocked: Vec<(&'static str, f64)>,
}

impl fmt::Debug for WebSearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebSearch")
            .field("lang", &self.lang)
            .field("searx", &self.searx)
            .field("keyless", &self.keyless)
            .field("browser", &self.browser.is_some())
            .field("cached", &self.cache.len())
            .finish_non_exhaustive()
    }
}

impl WebSearch {
    pub fn new(lang: &str, searx: Option<&str>, fetch: WebFetch, clock: WebClock) -> Self {
        let searx = searx.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        Self { lang: lang.to_string(), searx, keyless: false, fetch, browser: None, clock, cache: Vec::new(), blocked: Vec::new() }
    }

    pub fn with_keyless(mut self, keyless: bool) -> Self {
        if self.keyless != keyless {
            self.clear_cache();
            self.keyless = keyless;
        }
        self
    }

    pub fn with_browser(mut self, browser: Option<WebFetch>) -> Self {
        self.clear_cache();
        self.browser = browser;
        self
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    fn langs(&self, mode: &str) -> Vec<String> {
        let mut out = vec![self.lang.clone()];
        if mode == "extended" {
            out.extend(WIKI_LANGS.iter().filter(|l| **l != self.lang).map(|l| l.to_string()));
        }
        out
    }

    fn gather(&self, q: &str, mode: &str, now: f64) -> (Option<Vec<Hit>>, Vec<&'static str>) {
        let mut hits = Vec::new();
        let mut reached = false;
        let mut newly_blocked = Vec::new();
        type Provider<'a> = (&'static str, Box<dyn Fn() -> Result<Vec<Hit>, String> + 'a>);
        let mut providers: Vec<Provider<'_>> = Vec::new();
        if let Some(base) = &self.searx {
            providers.push(("searx", Box::new(move || (self.fetch)(&searx_url(base, q)).map(|b| parse_searx(&b)))));
        }
        if let Some(browser) = &self.browser {
            providers.push(("google", Box::new(move || {
                let body = browser(&browser_search::google_url(q))?;
                browser_search::parse_google(&body, &browser_search::google_destination).map(|h| on_topic(h, q))
            })));
            providers.push(("yahoo-jp", Box::new(move || {
                let body = browser(&browser_search::yahoo_jp_url(q))?;
                browser_search::parse_yahoo_jp(&body).map(|h| on_topic(h, q))
            })));
        }
        if self.keyless {
            providers.push(("ddg-lite", Box::new(|| (self.fetch)(&ddg_lite_url(q)).map(|b| on_topic(parse_ddg_lite(&b), q)))));
            providers.push(("bing", Box::new(|| (self.fetch)(&bing_url(q)).map(|b| on_topic(parse_bing(&b), q)))));
        }
        for lang in self.langs(mode) {
            providers.push(("wiki", Box::new(move || (self.fetch)(&wikipedia_url(q, &lang, 5)).map(|b| parse_wikipedia(&b, &lang)))));
        }
        for (name, run) in providers {
            if self.blocked.iter().any(|(blocked, until)| *blocked == name && *until > now) {
                continue;
            }
            let rows = match run() {
                Ok(rows) => rows,
                Err(err) => {
                    if browser_search::is_blocked(&err) {
                        newly_blocked.push(name);
                    }
                    continue;
                }
            };
            reached = true;
            let found = !rows.is_empty();
            hits.extend(rows);
            if mode == "standard" && found {
                break;
            }
        }
        (reached.then_some(hits), newly_blocked)
    }

    pub fn search(&mut self, query: &str, mode: &str, ledger: Option<&mut UrlLedger>) -> String {
        let q = collapse_ws(query);
        let mode = if MODES.contains(&mode) { mode } else { "standard" };
        if q.is_empty() {
            return ERR_EMPTY.into();
        }
        let now = (self.clock)();
        let key = (mode.to_string(), q.clone());
        if let Some((_, ts, hits)) = self.cache.iter().find(|(k, _, _)| *k == key) {
            if now - *ts < CACHE_TTL {
                return render(hits, &q, mode, ledger);
            }
        }
        let (gathered, newly_blocked) = self.gather(&q, mode, now);
        for name in newly_blocked {
            self.blocked.retain(|(blocked, _)| *blocked != name);
            self.blocked.push((name, now + BLOCK_COOLDOWN));
        }
        let Some(hits) = gathered else { return ERR_OFFLINE.into() };
        let out = render(&hits, &q, mode, ledger);
        if let Some(slot) = self.cache.iter_mut().find(|(k, _, _)| *k == key) {
            slot.1 = now;
            slot.2 = hits;
        } else {
            self.cache.push((key, now, hits));
            if self.cache.len() > CACHE_LIMIT {
                self.cache.remove(0);
            }
        }
        out
    }
}

pub fn render(hits: &[Hit], query: &str, mode: &str, mut ledger: Option<&mut UrlLedger>) -> String {
    let mut seen: Vec<String> = Vec::new();
    let mut picked: Vec<&Hit> = Vec::new();
    for h in hits {
        let key = h.url.trim_end_matches('/').to_lowercase();
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        picked.push(h);
        if picked.len() >= hits_of(mode) {
            break;
        }
    }
    if picked.is_empty() {
        return NO_RESULT.into();
    }
    let nq = normalize(query);
    let limit = evidence_chars(mode);
    picked
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let r = ledger.as_deref_mut().and_then(|l| l.add_ref(&h.url)).unwrap_or_else(|| (i + 1).to_string());
            format!("[{r}] {}｜{}（{}）", h.title, evidence(&h.text, &nq, limit), domain(&h.url))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn tool_spec_v3() -> CallSpec {
    CallSpec::new("web_search", vec![ArgSpec::new("query", Kind::Str).max_len(120)], "上網查資料（需要網路）；query 寫要查的關鍵詞")
        .json()
}

pub fn tool_spec() -> CallSpec {
    CallSpec::new(
        "web_search",
        vec![ArgSpec::new("query", Kind::Str).max_len(120), ArgSpec::new("mode", Kind::Enum).choices(&MODES).optional()],
        "上網查資料；query 寫關鍵詞，mode 預設 standard（快），要多方比對、找不到時用 extended；結果的編號給 web_fetch 用",
    )
    .json()
}

#[derive(Clone)]
pub struct WebHost {
    pub fetch: WebFetch,
    pub page: Option<PageFetch>,
}

impl fmt::Debug for WebHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebHost").field("page", &self.page.is_some()).finish_non_exhaustive()
    }
}

static WEB_HOST: OnceLock<RwLock<Option<Arc<WebHost>>>> = OnceLock::new();
static GLOBAL_SEARCH: OnceLock<Mutex<WebSearch>> = OnceLock::new();

fn web_host_cell() -> &'static RwLock<Option<Arc<WebHost>>> {
    WEB_HOST.get_or_init(|| RwLock::new(None))
}

pub fn set_web_host(host: Option<WebHost>) {
    let mut slot = web_host_cell().write().unwrap_or_else(|e| e.into_inner());
    *slot = host.map(Arc::new);
    if let Some(ws) = GLOBAL_SEARCH.get() {
        ws.lock().unwrap_or_else(|e| e.into_inner()).clear_cache();
    }
}

pub fn web_host() -> Option<Arc<WebHost>> {
    web_host_cell().read().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn global_search() -> &'static Mutex<WebSearch> {
    GLOBAL_SEARCH.get_or_init(|| {
        let start = Instant::now();
        let fetch: WebFetch = Arc::new(|url: &str| {
            let host = web_host().ok_or_else(|| "尚未註冊 WebHost".to_string())?;
            (host.fetch)(url)
        });
        let clock: WebClock = Arc::new(move || start.elapsed().as_secs_f64());
        let keyless = !matches!(std::env::var("NSLM_WEB_KEYLESS").as_deref(), Ok("0"));
        Mutex::new(WebSearch::new("zh", None, fetch, clock).with_keyless(keyless).with_browser(desktop_browser()))
    })
}

fn desktop_browser() -> Option<WebFetch> {
    if cfg!(target_os = "android") || matches!(std::env::var("NSLM_WEB_BROWSER").as_deref(), Ok("0")) {
        return None;
    }
    let executable = browser_search::find_browser()?;
    let profile = browser_search::browser_profile();
    Some(Arc::new(move |url: &str| browser_search::headless_dump(&executable, &profile, url)))
}

pub fn http_client() -> Result<HttpClient, String> {
    reqwest::Client::builder()
        .user_agent(BROWSER_USER_AGENT)
        .timeout(Duration::from_secs(TIMEOUT_SECS))
        .build()
        .map_err(|e| e.to_string())
}

pub async fn http_get(client: &HttpClient, url: &str) -> Result<Vec<u8>, String> {
    if !url.starts_with("https://") {
        return Err("只連 HTTPS".into());
    }
    let keyless = url.split_once('?').is_some_and(|(base, _)| matches!(base, DDG_LITE_URL | BING_URL));
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(TIMEOUT_SECS))
        .header(reqwest::header::USER_AGENT, if keyless { BROWSER_USER_AGENT } else { USER_AGENT })
        .header(reqwest::header::ACCEPT_LANGUAGE, "zh-TW,zh;q=0.9")
        .header(reqwest::header::ACCEPT, if keyless { "text/html" } else { "application/json" })
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.url().scheme().eq_ignore_ascii_case("https") {
        return Err("只連 HTTPS".into());
    }
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status().as_u16()));
    }
    let mut out = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.to_string())?;
        let room = MAX_BYTES.saturating_sub(out.len());
        if chunk.len() >= room {
            out.extend_from_slice(&chunk[..room]);
            break;
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}
