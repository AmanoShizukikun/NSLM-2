use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use futures_util::StreamExt;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::grammar::{ArgSpec, CallSpec, Kind};
use crate::web;

pub const ERR_NOT_SEEN: &str = "錯誤：這個網址沒有在對話裡出現過；只能用搜尋結果的編號（w1），或使用者給的網址";
pub const ERR_SCHEME: &str = "錯誤：只能開 http 或 https 的網址";
pub const ERR_PRIVATE: &str = "錯誤：不能開內部網路或本機的網址";
pub const ERR_TYPE: &str = "錯誤：這個網址不是網頁（只能讀 HTML 或純文字）";
pub const ERR_OFFLINE: &str = "錯誤：現在開不了這個網頁（連不上，或對方暫時不回應）";
pub const ERR_STATUS: &str = "錯誤：網頁沒有正常回應";
pub const ERR_REDIRECTS: &str = "錯誤：重新導向太多次";
pub const ERR_ENCODING: &str = "錯誤：這個網頁的編碼讀不了";
pub const NO_TEXT: &str = "（這個網頁沒有可以讀的文字）";
pub const PLAIN_RESULTS: [&str; 9] =
    [ERR_NOT_SEEN, ERR_SCHEME, ERR_PRIVATE, ERR_TYPE, ERR_OFFLINE, ERR_STATUS, ERR_REDIRECTS, ERR_ENCODING, NO_TEXT];
pub const DEADLINE: f64 = 15.0;
pub const MAX_REFS: usize = 200;
pub const MAX_BYTES: usize = 1024 * 1024;
pub const MAX_REDIRECTS: usize = 3;
pub const TIMEOUT_SECS: u64 = 8;
pub const MAX_CHARS: usize = 1200;
pub const FOCUS_CHARS: usize = 600;
pub const FOCUS_MIN_UNIT: usize = 4;
pub const FOCUS_MAX_UNITS: usize = 8;
pub const USER_AGENT: &str = "NSLM/2.0 (on-device assistant; web_fetch tool)";
pub const TEXT_TYPES: [&str; 3] = ["text/html", "text/plain", "application/xhtml+xml"];
const TRAIL: &str = ".,;:!?)]}>'\"";
const SKIP: [&str; 17] = [
    "script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "template", "iframe", "button", "select",
    "head", "object", "canvas", "dialog",
];
const BLOCK: [&str; 21] = [
    "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "pre", "dd", "dt",
];
const BLOCK_EXTRA: [&str; 1] = ["figcaption"];
const VOID: [&str; 14] = ["br", "img", "hr", "meta", "link", "input", "source", "wbr", "area", "base", "col", "embed", "param", "track"];
const RAW_TEXT: [&str; 2] = ["script", "style"];
const SKIP_CLASSES: [&str; 15] = [
    "reference", "references", "reflist", "mw-references-wrap", "mw-cite-backlink", "mw-editsection", "navbox", "ambox", "metadata",
    "noprint", "mw-jump-link", "catlinks", "printfooter", "toc", "sistersitebox",
];

fn url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?i)https?://[^\s<>"'「」『』（）()，。！？、；]+"#).expect("網址的正規表示式"))
}

fn ref_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^w[0-9]{1,4}$").expect("編號的正規表示式"))
}

fn sentence_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^\n。！？!?]*[。！？!?]+|[^\n。！？!?]+").expect("句子的正規表示式"))
}

fn hidden_style_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)display\s*:\s*none|visibility\s*:\s*hidden").expect("隱藏樣式的正規表示式"))
}

pub fn find_urls(text: &str) -> Vec<String> {
    url_re().find_iter(text).map(|m| m.as_str().trim_end_matches(|c| TRAIL.contains(c)).to_string()).collect()
}

fn hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub struct Split {
    pub scheme: String,
    pub netloc: String,
    pub path: String,
    pub query: String,
}

pub fn split_url(url: &str) -> Option<Split> {
    let colon = url.find(':')?;
    let scheme = &url[..colon];
    if scheme.is_empty()
        || !scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        || !scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
    {
        return None;
    }
    let mut rest = &url[colon + 1..];
    let mut netloc = "";
    if let Some(after) = rest.strip_prefix("//") {
        let end = after.find(['/', '?', '#']).unwrap_or(after.len());
        netloc = &after[..end];
        rest = &after[end..];
    }
    let rest = rest.split('#').next().unwrap_or("");
    let (path, query) = match rest.split_once('?') {
        Some((p, q)) => (p, q),
        None => (rest, ""),
    };
    Some(Split { scheme: scheme.to_ascii_lowercase(), netloc: netloc.into(), path: path.into(), query: query.into() })
}

pub struct Netloc {
    pub host: String,
    pub port: Option<u16>,
}

fn host_port(netloc: &str) -> (&str, &str) {
    let hostinfo = netloc.rsplit_once('@').map_or(netloc, |(_, h)| h);
    match hostinfo.split_once('[') {
        Some((_, bracketed)) => {
            let (host, rest) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            (host, rest.split_once(':').map_or("", |(_, p)| p))
        }
        None => hostinfo.split_once(':').unwrap_or((hostinfo, "")),
    }
}

pub fn hostname(netloc: &str) -> String {
    host_port(netloc).0.to_lowercase()
}

pub fn parse_netloc(netloc: &str) -> Option<Netloc> {
    if let Some((info, _)) = netloc.rsplit_once('@') {
        let (user, pass) = info.split_once(':').unwrap_or((info, ""));
        if !user.is_empty() || !pass.is_empty() {
            return None;
        }
    }
    if netloc.contains('[') != netloc.contains(']') {
        return None;
    }
    let (host, port) = host_port(netloc);
    let host = host.to_lowercase();
    if host.is_empty() || host.contains('%') {
        return None;
    }
    let port = if port.is_empty() {
        None
    } else if port.bytes().all(|b| b.is_ascii_digit()) {
        Some(port.parse::<u16>().ok()?)
    } else {
        return None;
    };
    Some(Netloc { host, port })
}

pub fn canonical(url: &str) -> Option<String> {
    let s = split_url(url.trim())?;
    if s.scheme != "http" && s.scheme != "https" {
        return None;
    }
    let n = parse_netloc(&s.netloc)?;
    let host = n.host.trim_end_matches('.');
    let mut netloc = if host.contains(':') { format!("[{host}]") } else { host.to_string() };
    if let Some(port) = n.port {
        if !((s.scheme == "http" && port == 80) || (s.scheme == "https" && port == 443)) {
            netloc.push_str(&format!(":{port}"));
        }
    }
    let mut path = unquote(if s.path.is_empty() { "/" } else { &s.path });
    if !path.starts_with('/') {
        path.insert(0, '/');
    }
    let query = unquote(&s.query);
    Some(if query.is_empty() { format!("{}://{netloc}{path}", s.scheme) } else { format!("{}://{netloc}{path}?{query}", s.scheme) })
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UrlLedger {
    pub seen: BTreeSet<String>,
    pub refs: Vec<(String, String)>,
}

impl UrlLedger {
    pub fn add_text(&mut self, text: &str) {
        for u in find_urls(text) {
            if let Some(c) = canonical(&u) {
                self.seen.insert(c);
            }
        }
    }

    pub fn add_ref(&mut self, url: &str) -> Option<String> {
        let c = canonical(url)?;
        if let Some((r, _)) = self.refs.iter().find(|(_, u)| canonical(u).as_deref() == Some(c.as_str())) {
            return Some(r.clone());
        }
        let next = self.refs.iter().filter_map(|(r, _)| r[1..].parse::<usize>().ok()).max().unwrap_or(0) + 1;
        let r = format!("w{next}");
        self.refs.push((r.clone(), url.to_string()));
        self.seen.insert(c);
        while self.refs.len() > MAX_REFS {
            self.refs.remove(0);
        }
        Some(r)
    }

    pub fn resolve(&self, url_or_ref: &str) -> Option<String> {
        let x = url_or_ref.trim();
        let low = x.to_lowercase();
        if ref_re().is_match(&low) {
            return self.refs.iter().find(|(r, _)| *r == low).map(|(_, u)| u.clone());
        }
        let c = canonical(x)?;
        self.seen.contains(&c).then(|| x.to_string())
    }

    pub fn to_json(&self) -> Value {
        let seen: Vec<&String> = self.seen.iter().collect();
        let start = seen.len().saturating_sub(MAX_REFS);
        let refs: Map<String, Value> = self.refs.iter().map(|(r, u)| (r.clone(), Value::String(u.clone()))).collect();
        json!({"seen": seen[start..], "refs": refs})
    }

    pub fn from_json(v: &Value) -> Self {
        let seen = v["seen"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect();
        let refs = v["refs"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(k, u)| Some((k.clone(), u.as_str()?.to_string())))
            .collect();
        Self { seen, refs }
    }
}

fn v4_public(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(a == 0
        || a == 10
        || a == 127
        || (a == 100 && (64..128).contains(&b))
        || (a == 169 && b == 254)
        || (a == 172 && (16..32).contains(&b))
        || (a == 192 && b == 0 && c == 0)
        || (a == 192 && b == 0 && c == 2)
        || (a == 192 && b == 168)
        || (a == 198 && (b == 18 || b == 19))
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
        || a >= 224)
}

fn embedded_v4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    let s = ip.segments();
    if s[..5] == [0, 0, 0, 0, 0] && s[5] == 0xffff {
        return Some(Ipv4Addr::new((s[6] >> 8) as u8, s[6] as u8, (s[7] >> 8) as u8, s[7] as u8));
    }
    if s[0] == 0x2002 {
        return Some(Ipv4Addr::new((s[1] >> 8) as u8, s[1] as u8, (s[2] >> 8) as u8, s[2] as u8));
    }
    if s[0] == 0x2001 && s[1] == 0 {
        let a = !s[6];
        let b = !s[7];
        return Some(Ipv4Addr::new((a >> 8) as u8, a as u8, (b >> 8) as u8, b as u8));
    }
    None
}

pub fn public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4_public(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = embedded_v4(v6) {
                return v4_public(v4);
            }
            let s = v6.segments();
            (s[0] & 0xe000) == 0x2000
                && !(s[0] == 0x2001 && s[1] < 0x0200)
                && !(s[0] == 0x2001 && s[1] == 0x0db8)
                && !(s[0] == 0x2001 && (s[1] & 0xfff0) == 0x0010)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
    pub location: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    Blocked(&'static str),
    Offline,
}

pub type PageFetch = Arc<dyn Fn(&str) -> Result<Page, FetchError> + Send + Sync>;
pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;

#[derive(Default)]
struct TextSink {
    title: String,
    parts: String,
    skip: usize,
    in_title: bool,
    hidden: Vec<(String, usize)>,
}

impl TextSink {
    fn start(&mut self, tag: &str, attrs: &[(String, Option<String>)]) {
        if !VOID.contains(&tag) && hidden(attrs) {
            self.skip += 1;
            self.hidden.push((tag.to_string(), 0));
            return;
        }
        if !VOID.contains(&tag) {
            if let Some((_, depth)) = self.hidden.last_mut().filter(|(top, _)| top == tag) {
                *depth += 1;
            }
        }
        if VOID.contains(&tag) {
            if tag == "br" {
                self.parts.push('\n');
            }
            return;
        }
        if SKIP.contains(&tag) {
            self.skip += 1;
        } else if tag == "title" {
            self.in_title = true;
        } else if BLOCK.contains(&tag) || BLOCK_EXTRA.contains(&tag) {
            self.parts.push('\n');
        }
    }

    fn end(&mut self, tag: &str) {
        if let Some((_, depth)) = self.hidden.last_mut().filter(|(top, _)| top == tag) {
            if *depth == 0 {
                self.hidden.pop();
                self.skip = self.skip.saturating_sub(1);
                return;
            }
            *depth -= 1;
        }
        if SKIP.contains(&tag) && self.skip > 0 {
            self.skip -= 1;
        } else if tag == "title" {
            self.in_title = false;
        } else if BLOCK.contains(&tag) || BLOCK_EXTRA.contains(&tag) {
            self.parts.push('\n');
        }
    }

    fn data(&mut self, text: &str) {
        if self.in_title && self.hidden.is_empty() {
            self.title.push_str(text);
        } else if self.skip == 0 {
            self.parts.push_str(text);
        }
    }
}

fn hidden(attrs: &[(String, Option<String>)]) -> bool {
    attrs.iter().any(|(k, v)| {
        k == "hidden"
            || (k == "aria-hidden" && v.as_deref() == Some("true"))
            || (k == "style" && v.as_deref().is_some_and(|s| hidden_style_re().is_match(s)))
            || (k == "class" && v.as_deref().is_some_and(|s| s.split_whitespace().any(|c| SKIP_CLASSES.contains(&c))))
    })
}

fn named_entity(name: &str) -> Option<char> {
    Some(match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => '\u{a0}',
        "copy" => '©',
        "reg" => '®',
        "hellip" => '…',
        "mdash" => '—',
        "ndash" => '–',
        "lsquo" => '‘',
        "rsquo" => '’',
        "ldquo" => '“',
        "rdquo" => '”',
        "middot" => '·',
        "bull" => '•',
        "laquo" => '«',
        "raquo" => '»',
        "times" => '×',
        "divide" => '÷',
        "deg" => '°',
        "yen" => '¥',
        "euro" => '€',
        _ => return None,
    })
}

pub fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        let end = tail.find(';').filter(|&e| e <= 32);
        let decoded = end.and_then(|e| {
            let name = &tail[..e];
            let ch = if let Some(num) = name.strip_prefix('#') {
                let n = if let Some(h) = num.strip_prefix(['x', 'X']) { u32::from_str_radix(h, 16).ok() } else { num.parse().ok() };
                n.map(|n| char::from_u32(n).filter(|&c| c != '\0').unwrap_or('\u{fffd}'))
            } else {
                named_entity(name)
            };
            ch.map(|c| (c, e))
        });
        match decoded {
            Some((c, e)) => {
                out.push(c);
                rest = &tail[e + 1..];
            }
            None => {
                out.push('&');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_tag(inner: &str) -> (String, Vec<(String, Option<String>)>, bool) {
    let self_closing = inner.ends_with('/');
    let inner = inner.trim_end_matches('/');
    let name_end = inner.find(|c: char| c.is_whitespace() || c == '/').unwrap_or(inner.len());
    let name = inner[..name_end].to_ascii_lowercase();
    let mut attrs = Vec::new();
    let mut rest = inner[name_end..].trim_start_matches(|c: char| c.is_whitespace() || c == '/');
    while !rest.is_empty() {
        let key_end = rest.find(|c: char| c.is_whitespace() || c == '=' || c == '/').unwrap_or(rest.len());
        let key = rest[..key_end].to_ascii_lowercase();
        rest = rest[key_end..].trim_start();
        let mut value = None;
        if let Some(after) = rest.strip_prefix('=') {
            let after = after.trim_start();
            if let Some(q) = after.chars().next().filter(|c| *c == '"' || *c == '\'') {
                let body = &after[1..];
                let close = body.find(q).unwrap_or(body.len());
                value = Some(unescape(&body[..close]));
                rest = body.get(close + 1..).unwrap_or("");
            } else {
                let end = after.find(char::is_whitespace).unwrap_or(after.len());
                value = Some(unescape(&after[..end]));
                rest = &after[end..];
            }
        }
        if !key.is_empty() {
            attrs.push((key, value));
        }
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '/');
    }
    (name, attrs, self_closing)
}

fn find_ci(hay: &str, needle: &str) -> Option<usize> {
    let lower = hay.to_ascii_lowercase();
    lower.find(needle)
}

fn clean_line(line: &str) -> String {
    let visible: String = line
        .chars()
        .filter(|&c| {
            let u = c as u32;
            !((0x200B..0x2010).contains(&u) || (0x202A..0x202F).contains(&u) || (0x2066..0x206A).contains(&u) || u == 0xFEFF)
        })
        .map(|c| if c < ' ' || c == '\x7f' { ' ' } else { c })
        .collect();
    visible.split(|c: char| c.is_whitespace()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

pub fn html_to_text(raw: &str) -> (String, String) {
    let mut sink = TextSink::default();
    let mut rest = raw;
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            sink.data(&unescape(rest));
            break;
        };
        if lt > 0 {
            sink.data(&unescape(&rest[..lt]));
        }
        let tail = &rest[lt..];
        if let Some(body) = tail.strip_prefix("<!--") {
            rest = body.find("-->").map_or("", |e| &body[e + 3..]);
            continue;
        }
        if tail.starts_with("<!") || tail.starts_with("<?") {
            rest = tail.find('>').map_or("", |e| &tail[e + 1..]);
            continue;
        }
        let closing = tail.starts_with("</");
        let start = if closing { 2 } else { 1 };
        if !tail[start..].chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            sink.data("<");
            rest = &tail[1..];
            continue;
        }
        let Some(gt) = tail.find('>') else {
            break;
        };
        let inner = &tail[start..gt];
        rest = &tail[gt + 1..];
        if closing {
            let name = inner.trim().to_ascii_lowercase();
            sink.end(&name);
            continue;
        }
        let (name, attrs, self_closing) = parse_tag(inner);
        sink.start(&name, &attrs);
        if self_closing {
            sink.end(&name);
        } else if RAW_TEXT.contains(&name.as_str()) {
            let close = format!("</{name}");
            let end = find_ci(rest, &close).unwrap_or(rest.len());
            sink.data(&rest[..end]);
            rest = &rest[end..];
        }
    }
    let lines: Vec<String> = sink.parts.split('\n').map(clean_line).filter(|x| !x.is_empty()).collect();
    (clean_line(&unescape(&sink.title)), lines.join("\n"))
}

fn charset(content_type: &str, body: &[u8]) -> String {
    static CT: OnceLock<Regex> = OnceLock::new();
    static META: OnceLock<Regex> = OnceLock::new();
    let ct = CT.get_or_init(|| Regex::new(r"charset=([\w-]+)").expect("charset"));
    if let Some(m) = ct.captures(content_type) {
        return m[1].to_ascii_lowercase();
    }
    let meta = META.get_or_init(|| Regex::new(r#"(?i)<meta[^>]+charset=["']?([\w-]+)"#).expect("meta charset"));
    let head = String::from_utf8_lossy(&body[..body.len().min(4096)]).into_owned();
    meta.captures(&head).map_or_else(|| "utf-8".into(), |m| m[1].to_ascii_lowercase())
}

pub fn page_text(page: &Page) -> (String, String) {
    let label = charset(&page.content_type, &page.body);
    let encoding = encoding_rs::Encoding::for_label(label.as_bytes()).unwrap_or(encoding_rs::UTF_8);
    let (raw, _) = encoding.decode_without_bom_handling(&page.body);
    if page.content_type.contains("html") {
        return html_to_text(&raw);
    }
    let lines: Vec<String> = raw.split('\n').map(clean_line).filter(|x| !x.is_empty()).collect();
    (String::new(), lines.join("\n"))
}

pub fn render_page(title: &str, text: &str, max_chars: usize) -> String {
    if text.is_empty() {
        return NO_TEXT.into();
    }
    let total = text.chars().count();
    let body: String = text.chars().take(max_chars).collect();
    let mut out = if title.is_empty() { body } else { format!("{title}\n{body}") };
    if total > max_chars {
        out.push_str(&format!("\n（全文 {total} 字，只放前 {max_chars} 字）"));
    }
    out
}

pub fn sentence_units(text: &str) -> Vec<String> {
    sentence_re().find_iter(text).map(|m| m.as_str().trim().to_string()).filter(|u| !u.is_empty()).collect()
}

pub fn focus_page(title: &str, text: &str, query: &str, max_chars: usize, focus_chars: usize) -> String {
    let terms = web::topic_terms(query);
    let total = text.chars().count();
    if text.is_empty() || total <= max_chars || terms.is_empty() {
        return render_page(title, text, max_chars);
    }
    let core: Vec<&String> = terms.iter().filter(|t| !web::is_generic_term(t)).collect();
    let units = sentence_units(text);
    let lows: Vec<String> = units.iter().map(|u| u.to_lowercase()).collect();
    let title_low = title.to_lowercase();
    let df: Vec<f64> = terms.iter().map(|t| lows.iter().filter(|low| low.contains(t.as_str())).count() as f64).collect();
    let weight: Vec<f64> = terms
        .iter()
        .map(|t| (if core.contains(&t) { 2.0 } else { 1.0 }) * (if title_low.contains(t.as_str()) { 0.5 } else { 1.0 }))
        .collect();
    let score = |low: &str| -> f64 {
        if !core.is_empty() && !core.iter().any(|t| low.contains(t.as_str())) {
            return 0.0;
        }
        terms.iter().enumerate().filter(|(_, t)| low.contains(t.as_str())).map(|(k, _)| weight[k] / df[k]).sum()
    };
    let lens: Vec<usize> = units.iter().map(|u| u.chars().count()).collect();
    let scores: Vec<f64> = lows.iter().zip(&lens).map(|(low, n)| if *n >= FOCUS_MIN_UNIT { score(low) } else { 0.0 }).collect();
    let top = scores.iter().copied().fold(0.0, f64::max);
    let mut ranked: Vec<usize> = (0..units.len()).filter(|&i| scores[i] > 0.0 && scores[i] * 3.0 >= top).collect();
    if ranked.is_empty() {
        return render_page(title, text, max_chars);
    }
    ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut lines: Vec<String> = Vec::new();
    let mut used = 0;
    for &i in ranked.iter().take(FOCUS_MAX_UNITS) {
        if used + lens[i] <= focus_chars {
            lines.push(units[i].clone());
            used += lens[i];
        }
    }
    if lines.is_empty() {
        lines.push(units[ranked[0]].chars().take(focus_chars).collect());
    }
    let head = if title.is_empty() { String::new() } else { format!("{title}\n") };
    format!("{head}{}\n（全文 {total} 字，這裡放和搜尋關鍵詞最有關的 {} 句）", lines.join("\n"), lines.len())
}

fn join_url(base: &str, location: &str) -> Option<String> {
    url::Url::parse(base).ok()?.join(location).ok().map(|u| u.to_string())
}

pub struct WebFetch {
    pub fetch: PageFetch,
    pub max_chars: usize,
}

impl WebFetch {
    pub fn new(fetch: PageFetch) -> Self {
        Self { fetch, max_chars: MAX_CHARS }
    }

    pub fn open(&self, url: &str, resolve: &dyn Fn(&str) -> Option<String>, clock: &dyn Fn() -> f64, focus: &str) -> String {
        let url = url.trim();
        let Some(target) = resolve(url) else {
            return if ref_re().is_match(&url.to_lowercase()) || canonical(url).is_some() { ERR_NOT_SEEN } else { ERR_SCHEME }
                .into();
        };
        let mut current = target;
        let start = clock();
        for _ in 0..=MAX_REDIRECTS {
            if clock() - start > DEADLINE {
                return ERR_OFFLINE.into();
            }
            let page = match (self.fetch)(&current) {
                Ok(p) => p,
                Err(FetchError::Blocked(msg)) => return msg.into(),
                Err(FetchError::Offline) => return ERR_OFFLINE.into(),
            };
            if page.content_type.starts_with("x-encoded/") {
                return ERR_ENCODING.into();
            }
            if matches!(page.status, 301 | 302 | 303 | 307 | 308) && !page.location.is_empty() {
                let Some(next) = join_url(&current, &page.location) else { return ERR_SCHEME.into() };
                if canonical(&next).is_none()
                    || (current.to_lowercase().starts_with("https:") && !next.to_lowercase().starts_with("https:"))
                {
                    return ERR_SCHEME.into();
                }
                current = next;
                continue;
            }
            if !(200..300).contains(&page.status) {
                return ERR_STATUS.into();
            }
            let kind = page.content_type.split(';').next().unwrap_or("").trim();
            if !TEXT_TYPES.contains(&kind) {
                return ERR_TYPE.into();
            }
            let (title, text) = page_text(&page);
            return focus_page(&title, &text, focus, self.max_chars, FOCUS_CHARS);
        }
        ERR_REDIRECTS.into()
    }
}

pub fn tool_spec() -> CallSpec {
    CallSpec::new(
        "web_fetch",
        vec![ArgSpec::new("url", Kind::Str).max_len(400)],
        "打開網頁讀全文；url 填搜尋結果的編號（w1），或使用者給的網址",
    )
    .json()
}

pub fn resolve_public(host: &str, port: u16) -> Result<Vec<SocketAddr>, FetchError> {
    let addrs: Vec<SocketAddr> = (host, port).to_socket_addrs().map_err(|_| FetchError::Offline)?.collect();
    if addrs.is_empty() || !addrs.iter().all(|a| public_ip(a.ip())) {
        return Err(FetchError::Blocked(ERR_PRIVATE));
    }
    Ok(addrs)
}

pub async fn http_page(url: &str) -> Result<Page, FetchError> {
    let parsed = url::Url::parse(url).map_err(|_| FetchError::Blocked(ERR_SCHEME))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(FetchError::Blocked(ERR_SCHEME));
    }
    let host = parsed.host_str().ok_or(FetchError::Blocked(ERR_SCHEME))?.trim_matches(['[', ']']).to_string();
    let port = parsed.port_or_known_default().ok_or(FetchError::Blocked(ERR_SCHEME))?;
    let addrs = resolve_public(&host, port)?;
    let client = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(TIMEOUT_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .resolve_to_addrs(&host, &addrs)
        .build()
        .map_err(|_| FetchError::Offline)?;
    let resp = client
        .get(parsed)
        .header(reqwest::header::ACCEPT, "text/html,text/plain;q=0.9")
        .header(reqwest::header::ACCEPT_LANGUAGE, "zh-TW,zh;q=0.9,en;q=0.7,ja;q=0.6")
        .header(reqwest::header::ACCEPT_ENCODING, "identity")
        .send()
        .await
        .map_err(|_| FetchError::Offline)?;
    let header = |name: reqwest::header::HeaderName| {
        resp.headers().get(name).and_then(|v| v.to_str().ok()).unwrap_or("").to_string()
    };
    let status = resp.status().as_u16();
    let location = header(reqwest::header::LOCATION);
    let encoding = header(reqwest::header::CONTENT_ENCODING).trim().to_lowercase();
    if !encoding.is_empty() && encoding != "identity" {
        return Ok(Page { status, content_type: format!("x-encoded/{encoding}"), body: Vec::new(), location });
    }
    let content_type = header(reqwest::header::CONTENT_TYPE).to_lowercase();
    let mut body = Vec::new();
    if (200..300).contains(&status) {
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| FetchError::Offline)?;
            let room = MAX_BYTES.saturating_sub(body.len());
            if chunk.len() >= room {
                body.extend_from_slice(&chunk[..room]);
                break;
            }
            body.extend_from_slice(&chunk);
        }
    }
    Ok(Page { status, content_type, body, location })
}
