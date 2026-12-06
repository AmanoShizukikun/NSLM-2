use std::sync::OnceLock;

use regex::Regex;
use serde_json::{json, Value};
use unicode_normalization::UnicodeNormalization;

use crate::grammar::{ArgSpec, CallSpec, Kind};
use crate::recall::sensitive_re;

pub const FACT_PREFIX: &str = "- [stated] ";
pub const MAX_TITLE: usize = 40;
pub const MAX_CONTENT: usize = 600;
pub const MAX_FILES: usize = 64;
pub const MAX_READ: usize = 4;
pub const INDEX_LIMIT: usize = 24;
pub const ERR_TITLE: &str = "錯誤：標題要 1 到 40 字，不能有 / \\ : * ? \" < > | # [ ] 、 , ; 這些符號";
pub const ERR_EMPTY: &str = "錯誤：沒有內容";
pub const ERR_FORMAT: &str = "錯誤：每一條都要寫成「[stated] 使用者說的事」，多條用；分開";
pub const ERR_LONG: &str = "錯誤：內容太長（一個記憶最多 600 字），拆成兩個主題或寫精簡一點";
pub const ERR_SENSITIVE: &str = "錯誤：密碼、卡號、身分證、電話這類資料不能記";
pub const ERR_FULL: &str = "錯誤：記憶已經有 64 個了，先刪掉用不到的";
pub const ERR_NO_TITLES: &str = "錯誤：沒有要讀的標題";
pub const ERR_OLD_EMPTY: &str = "錯誤：old 要寫檔案裡要改的那段原文";
pub const INDEX_HEAD: &str = "記憶檔：";
const RESERVED: [&str; 4] = ["con", "prn", "aux", "nul"];

fn bad_title_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"[\\/:*?"<>|#\[\]、,;\x00-\x1f\x7f]"#).expect("標題的正規表示式"))
}

fn piece_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:- )?\[stated\] (\S.*)$").expect("事實的正規表示式"))
}

fn title_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[、,，;；\n]+").expect("標題分隔的正規表示式"))
}

pub fn not_found(title: &str) -> String {
    format!("（沒有「{title}」這個記憶）")
}

fn old_missing(title: &str) -> String {
    format!("錯誤：「{title}」裡找不到 old 這段文字，先用 mem_read 看原文")
}

fn old_many(title: &str) -> String {
    format!("錯誤：old 這段文字在「{title}」裡出現不只一次，多寫一點前後文")
}

fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn squash(s: &str) -> String {
    s.split(py_space).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

fn nfkc(s: &str) -> String {
    s.nfkc().collect()
}

fn reserved(t: &str) -> bool {
    let low = t.to_lowercase();
    RESERVED.contains(&low.as_str())
        || ["com", "lpt"].iter().any(|p| low.strip_prefix(p).is_some_and(|n| n.len() == 1 && ('1'..='9').contains(&n.chars().next().unwrap_or('0'))))
}

pub fn clean_title(title: &str) -> Option<String> {
    let t = squash(&nfkc(title));
    if t.is_empty()
        || t.chars().count() > MAX_TITLE
        || bad_title_re().is_match(&t)
        || t.starts_with('.')
        || t.ends_with('.')
        || reserved(&t)
    {
        return None;
    }
    Some(t)
}

pub fn title_key(title: &str) -> String {
    title.to_lowercase()
}

pub fn sensitive(text: &str) -> bool {
    sensitive_re().is_match(text) || sensitive_re().is_match(&text.to_lowercase())
}

pub fn clean_content(content: &str) -> Result<String, &'static str> {
    let text = nfkc(content).replace('\r', "");
    let pieces: Vec<String> = text.split([';', '\n']).map(squash).filter(|p| !p.is_empty()).collect();
    if pieces.is_empty() {
        return Err(ERR_EMPTY);
    }
    let mut facts = Vec::with_capacity(pieces.len());
    for piece in &pieces {
        let Some(m) = piece_re().captures(piece) else { return Err(ERR_FORMAT) };
        facts.push(format!("{FACT_PREFIX}{}", &m[1]));
    }
    let body = facts.join("\n");
    if body.chars().count() > MAX_CONTENT {
        return Err(ERR_LONG);
    }
    if sensitive(&body) {
        return Err(ERR_SENSITIVE);
    }
    Ok(body)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemFile {
    pub title: String,
    pub body: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemFiles {
    pub files: Vec<MemFile>,
}

fn change(title: &str, body: Option<&str>, before: Option<&str>) -> Value {
    json!({"memfile": {"title": title, "body": body, "before": before}})
}

impl MemFiles {
    pub fn from_json(v: &Value) -> MemFiles {
        let mut rows: Vec<(String, MemFile)> = Vec::new();
        for item in v.as_array().into_iter().flatten() {
            let Some(title) = item["title"].as_str().and_then(clean_title) else { continue };
            if rows.iter().any(|(_, f)| title_key(&f.title) == title_key(&title)) {
                continue;
            }
            let body = item["body"].as_str().unwrap_or("").lines().filter(|x| !x.trim().is_empty()).collect::<Vec<_>>().join("\n");
            let updated = item["updated"].as_str().unwrap_or("").to_string();
            rows.push((updated, MemFile { title, body }));
        }
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        MemFiles { files: rows.into_iter().map(|(_, f)| f).collect() }
    }

    fn find(&self, title: &str) -> Option<usize> {
        let key = title_key(title);
        self.files.iter().position(|f| title_key(&f.title) == key)
    }

    pub fn titles(&self) -> Vec<String> {
        self.files.iter().map(|f| f.title.clone()).collect()
    }

    pub fn index_text(&self, limit: usize) -> String {
        let titles: Vec<&str> = self.files.iter().take(limit).map(|f| f.title.as_str()).collect();
        if titles.is_empty() { String::new() } else { format!("{INDEX_HEAD}{}", titles.join("、")) }
    }

    fn put_front(&mut self, at: Option<usize>, file: MemFile) {
        if let Some(i) = at {
            self.files.remove(i);
        }
        self.files.insert(0, file);
    }

    pub fn write(&mut self, title: &str, content: &str) -> (String, Value) {
        let Some(t) = clean_title(title) else { return (ERR_TITLE.into(), Value::Null) };
        if sensitive(&t) {
            return (ERR_SENSITIVE.into(), Value::Null);
        }
        let body = match clean_content(content) {
            Ok(b) => b,
            Err(e) => return (e.into(), Value::Null),
        };
        let at = self.find(&t);
        if at.is_none() && self.files.len() >= MAX_FILES {
            return (ERR_FULL.into(), Value::Null);
        }
        let name = at.map_or(t, |i| self.files[i].title.clone());
        let before = at.map(|i| self.files[i].body.clone());
        self.put_front(at, MemFile { title: name.clone(), body: body.clone() });
        (format!("已儲存記憶：{name}"), change(&name, Some(&body), before.as_deref()))
    }

    pub fn read(&self, titles: &str) -> String {
        let names: Vec<&str> = title_split_re().split(titles).map(str::trim).filter(|x| !x.is_empty()).take(MAX_READ).collect();
        if names.is_empty() {
            return ERR_NO_TITLES.into();
        }
        names
            .iter()
            .map(|name| match clean_title(name).and_then(|t| self.find(&t)) {
                Some(i) => format!("## {}\n{}", self.files[i].title, self.files[i].body),
                None => not_found(name),
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn edit(&mut self, title: &str, old: &str, new: &str) -> (String, Value) {
        let Some(t) = clean_title(title) else { return (ERR_TITLE.into(), Value::Null) };
        let old = nfkc(old).trim().to_string();
        let new = nfkc(new).trim().to_string();
        if old.is_empty() {
            return (ERR_OLD_EMPTY.into(), Value::Null);
        }
        let Some(i) = self.find(&t) else { return (not_found(&t), Value::Null) };
        let name = self.files[i].title.clone();
        let before = self.files[i].body.clone();
        match before.matches(old.as_str()).count() {
            0 => return (old_missing(&name), Value::Null),
            1 => {}
            _ => return (old_many(&name), Value::Null),
        }
        let after = before.replace(old.as_str(), &new).split('\n').filter(|x| !x.trim().is_empty()).collect::<Vec<_>>().join("\n");
        if after.is_empty() {
            self.files.remove(i);
            return (format!("已刪除記憶：{name}"), change(&name, None, Some(&before)));
        }
        let body = match clean_content(&after) {
            Ok(b) => b,
            Err(e) => return (e.into(), Value::Null),
        };
        self.put_front(Some(i), MemFile { title: name.clone(), body: body.clone() });
        (format!("已修改記憶：{name}"), change(&name, Some(&body), Some(&before)))
    }

    pub fn delete(&mut self, title: &str) -> (String, Value) {
        let Some(t) = clean_title(title) else { return (ERR_TITLE.into(), Value::Null) };
        let Some(i) = self.find(&t) else { return (not_found(&t), Value::Null) };
        let gone = self.files.remove(i);
        (format!("已刪除記憶：{}", gone.title), change(&gone.title, None, Some(&gone.body)))
    }
}

pub fn tool_specs() -> [CallSpec; 4] {
    [
        CallSpec::new(
            "mem_write",
            vec![ArgSpec::new("title", Kind::Str).max_len(120), ArgSpec::new("content", Kind::Str).max_len(512)],
            "新增或整個重寫一個記憶：title 是主題，content 寫使用者親口說的事，每條寫成「[stated] …」，多條用；分開",
        )
        .json(),
        CallSpec::new("mem_read", vec![ArgSpec::new("titles", Kind::Str).max_len(240)], "讀記憶的內容；titles 是記憶檔的標題，多個用、分開")
            .json(),
        CallSpec::new(
            "mem_edit",
            vec![
                ArgSpec::new("title", Kind::Str).max_len(120),
                ArgSpec::new("old", Kind::Str).max_len(240),
                ArgSpec::new("new", Kind::Str).max_len(240),
            ],
            "改記憶裡的一段：old 是原文，new 是改好的（空的就是刪掉那段）",
        )
        .json(),
        CallSpec::new("mem_delete", vec![ArgSpec::new("title", Kind::Str).max_len(120)], "刪掉整個記憶").json(),
    ]
}
