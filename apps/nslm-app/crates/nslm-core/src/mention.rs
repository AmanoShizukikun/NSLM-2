use std::collections::BTreeSet;

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::recall;
use crate::tools::Toolbox;

pub const SOURCES: [(&str, &str); 12] = [
    ("記憶", "mem"),
    ("mem", "mem"),
    ("對話", "chat"),
    ("chat", "chat"),
    ("知識庫", "kb"),
    ("kb", "kb"),
    ("網頁", "web"),
    ("web", "web"),
    ("提醒", "remind"),
    ("remind", "remind"),
    ("手機", "status"),
    ("status", "status"),
];

pub const MAX_MENTIONS: usize = 3;
pub const MAX_QUERY: usize = 120;
pub const ERR_TOO_MANY: &str = "一則訊息最多 3 個 @來源";
pub const ERR_PAREN: &str = "@來源 後面的括號沒有成對";
pub const ERR_NO_QUESTION: &str = "請在 @來源 之外寫上要問的事";
pub const ERR_WEB_QUERY: &str = "查網頁要自己寫關鍵詞，例如 @網頁(台北101 高度)；整句話不會送出去";
pub const ERR_NEED_QUERY: &str = "這個來源需要查詢詞：在 @來源 之外寫上要問的事，或寫成 @來源(關鍵詞)";
pub const REMIND_HEAD: &str = "提醒清單：";
pub const STATUS_HEAD: &str = "手機狀態：";

pub fn tool_of(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "mem" | "chat" => "mem_search",
        "kb" | "doc" => "kb_search",
        "web" => "web_search",
        "remind" => "remind_list",
        "status" => "device_status",
        _ => return None,
    })
}

pub fn label_of(kind: &str) -> &'static str {
    match kind {
        "mem" => "記憶",
        "chat" => "對話",
        "kb" | "doc" => "知識庫",
        "web" => "網頁",
        "remind" => "提醒",
        "status" => "手機",
        _ => "",
    }
}

pub fn desc_of(kind: &str) -> &'static str {
    match kind {
        "mem" => "先查記住的事與以前說過的話",
        "chat" => "只查以前的對話（包含其他對話）",
        "kb" => "先查知識庫",
        "web" => "先上網查（要寫關鍵詞）",
        "remind" => "附上提醒清單",
        "status" => "附上手機的電量、音量、網路",
        _ => "",
    }
}

pub fn err_off(name: &str) -> String {
    format!("@{name} 用到的工具目前是關閉的，到設定裡打開才能用")
}

pub fn err_missing(name: &str) -> String {
    format!("這裡沒有 @{name} 可以用")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Mention {
    pub kind: String,
    pub name: String,
    pub query: String,
    pub title: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parsed {
    pub rest: String,
    pub mentions: Vec<Mention>,
    pub error: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resolved {
    pub items: Vec<Value>,
    pub scene: Vec<String>,
    pub error: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CatalogItem {
    pub name: String,
    pub kind: String,
    pub tool: String,
    pub desc: String,
    pub aliases: Vec<String>,
    pub needs_query: bool,
}

fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn is_word(ch: char) -> bool {
    ch.is_ascii() && (ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

fn low_chars(s: &str) -> Vec<char> {
    s.chars().map(|c| if c.is_ascii() { c.to_ascii_lowercase() } else { c }).collect()
}

fn collapse_ws(s: &str) -> String {
    s.split(is_py_space).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

pub fn clip(s: &str, limit: usize) -> String {
    let mut out = collapse_ws(s);
    while out.len() > limit {
        out.pop();
    }
    out
}

pub fn parse(text: &str, titles: &[String]) -> Parsed {
    let mut names: Vec<(Vec<char>, &str, &str, bool)> = SOURCES
        .iter()
        .map(|&(n, k)| {
            let lc = low_chars(n);
            let ascii = lc.iter().all(char::is_ascii);
            (lc, k, "", ascii)
        })
        .collect();
    for t in titles {
        if !t.is_empty() && !t.chars().any(is_py_space) {
            let lc = low_chars(t);
            let ascii = lc.iter().all(char::is_ascii);
            names.push((lc, "doc", t.as_str(), ascii));
        }
    }
    names.sort_by(|a, b| {
        b.0.len()
            .cmp(&a.0.len())
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(b.1))
    });

    let chars: Vec<char> = text.chars().collect();
    let low: Vec<char> = chars.iter().map(|&c| if c.is_ascii() { c.to_ascii_lowercase() } else { c }).collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len());
    let mut mentions: Vec<Mention> = Vec::new();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        if matches!(ch, '@' | '＠') && (i == 0 || !is_word(chars[i - 1])) {
            let mut hit: Option<(&str, &str, usize)> = None;
            for (name, kind, title, is_ascii) in &names {
                let j = i + 1 + name.len();
                if j <= n && low[i + 1..j] == name[..] {
                    let blocked = *is_ascii && j < n && is_word(chars[j]) && !matches!(chars[j], '.' | '-');
                    if !blocked {
                        hit = Some((*kind, *title, j));
                        break;
                    }
                }
            }
            if let Some((kind, title, mut j)) = hit {
                let shown: String = chars[i + 1..j].iter().collect();
                let mut query = String::new();
                if j < n && matches!(chars[j], ':' | '：') {
                    let mut e = j + 1;
                    while e < n && !is_py_space(chars[e]) {
                        e += 1;
                    }
                    query = chars[j + 1..e].iter().collect();
                    j = e;
                } else if j < n && matches!(chars[j], '(' | '（') {
                    let mut e = j + 1;
                    while e < n && !matches!(chars[e], ')' | '）') {
                        e += 1;
                    }
                    if e >= n {
                        return Parsed { rest: collapse_ws(text), mentions: Vec::new(), error: ERR_PAREN.to_string() };
                    }
                    query = chars[j + 1..e].iter().collect();
                    j = e + 1;
                }
                mentions.push(Mention {
                    kind: kind.to_string(),
                    name: shown,
                    query: clip(&query, MAX_QUERY),
                    title: title.to_string(),
                });
                out.push(' ');
                i = j;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }

    if mentions.is_empty() {
        return Parsed { rest: text.to_string(), mentions: Vec::new(), error: String::new() };
    }
    let rest = collapse_ws(&out);
    if mentions.len() > MAX_MENTIONS {
        return Parsed { rest, mentions: Vec::new(), error: ERR_TOO_MANY.to_string() };
    }
    if rest.is_empty() {
        return Parsed { rest, mentions: Vec::new(), error: ERR_NO_QUESTION.to_string() };
    }
    Parsed { rest, mentions, error: String::new() }
}

pub fn strip(text: &str, titles: &[String]) -> String {
    let p = parse(text, titles);
    if p.mentions.is_empty() { text.to_string() } else { p.rest }
}

pub fn text_items(result: &str, source: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for raw in result.split(|c| matches!(c, '\n' | '\r')) {
        let mut line = raw.trim_matches(is_py_space);
        if let Some(stripped) = line.strip_prefix("- ") {
            line = stripped;
        }
        if !line.is_empty() {
            out.push(json!({ "source": source, "text": line }));
        }
    }
    out
}

pub fn resolve(mentions: &[Mention], toolbox: &mut Toolbox, rest: &str, enabled: Option<&[String]>) -> Resolved {
    let mut plan: Vec<(&Mention, &'static str, String)> = Vec::with_capacity(mentions.len());
    for m in mentions {
        let Some(tool) = tool_of(&m.kind) else {
            return Resolved { error: err_missing(&m.name), ..Resolved::default() };
        };
        if !toolbox.has_tool(tool) {
            return Resolved { error: err_missing(&m.name), ..Resolved::default() };
        }
        if let Some(en) = enabled {
            if !en.iter().any(|e| e == tool) {
                return Resolved { error: err_off(&m.name), ..Resolved::default() };
            }
        }
        let mut query = m.query.clone();
        if m.kind == "web" && query.is_empty() {
            return Resolved { error: ERR_WEB_QUERY.to_string(), ..Resolved::default() };
        }
        if matches!(m.kind.as_str(), "mem" | "chat" | "kb" | "doc") && query.is_empty() {
            query = clip(rest, MAX_QUERY);
            if query.is_empty() {
                return Resolved { error: ERR_NEED_QUERY.to_string(), ..Resolved::default() };
            }
        }
        plan.push((m, tool, query));
    }

    let mut res = Resolved::default();
    for (m, tool, query) in plan {
        match m.kind.as_str() {
            "mem" | "chat" => {
                let chat_only = m.kind == "chat";
                let hits = toolbox.mem_lookup(&query, chat_only, 3);
                let text = recall::render(&hits);
                let mut args = Map::new();
                args.insert("query".to_string(), Value::String(query));
                toolbox.record_prefetch(tool, &args, &text, m.kind == "mem");
                let mut its = recall::items(&hits);
                if its.is_empty() {
                    its.push(json!({ "source": label_of(&m.kind), "text": text }));
                }
                res.items.extend(its);
            }
            "kb" | "doc" => {
                let mut args = Map::new();
                args.insert("query".to_string(), Value::String(query));
                let hidden = if m.title.is_empty() {
                    None
                } else {
                    let mut h = Map::new();
                    h.insert("_title".to_string(), Value::String(m.title.clone()));
                    Some(h)
                };
                let text = toolbox.prefetch(tool, &args, hidden.as_ref());
                res.items.extend(text_items(&text, label_of(&m.kind)));
            }
            "web" => {
                let mut args = Map::new();
                args.insert("query".to_string(), Value::String(query));
                let text = toolbox.prefetch(tool, &args, None);
                res.items.extend(text_items(&text, label_of(&m.kind)));
            }
            "remind" => {
                let text = toolbox.prefetch(tool, &Map::new(), None);
                res.scene.push(format!("{REMIND_HEAD}\n{text}"));
            }
            _ => {
                let text = toolbox.prefetch(tool, &Map::new(), None);
                res.scene.push(format!("{STATUS_HEAD}{text}"));
            }
        }
    }
    res
}

pub fn catalog(toolbox: &Toolbox, enabled: Option<&[String]>, titles: &[String]) -> Vec<CatalogItem> {
    let mut out: Vec<CatalogItem> = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let is_enabled = |tool: &str| enabled.map_or(true, |en| en.iter().any(|e| e == tool));

    for &(name, kind) in &SOURCES {
        let Some(tool) = tool_of(kind) else { continue };
        if seen.contains(kind) || !toolbox.has_tool(tool) || !is_enabled(tool) {
            continue;
        }
        seen.insert(kind);
        let aliases = SOURCES
            .iter()
            .filter(|&&(n, k)| k == kind && n != name)
            .map(|&(n, _)| n.to_string())
            .collect();
        out.push(CatalogItem {
            name: name.to_string(),
            kind: kind.to_string(),
            tool: tool.to_string(),
            desc: desc_of(kind).to_string(),
            aliases,
            needs_query: kind == "web",
        });
    }
    if toolbox.has_tool("kb_search") && is_enabled("kb_search") {
        for t in titles {
            if !t.is_empty() && !t.chars().any(is_py_space) {
                out.push(CatalogItem {
                    name: t.clone(),
                    kind: "doc".to_string(),
                    tool: "kb_search".to_string(),
                    desc: "只查這一份文件".to_string(),
                    aliases: Vec::new(),
                    needs_query: false,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_basic_and_edges() {
        let titles: Vec<String> = ["請假規定", "知識庫手冊", "RK3399", "有 空白 的標題"].iter().map(|s| s.to_string()).collect();
        let p = parse("@知識庫手冊 第三章講什麼", &titles);
        assert_eq!(p.error, "");
        assert_eq!(p.rest, "第三章講什麼");
        assert_eq!(p.mentions.len(), 1);
        assert_eq!(p.mentions[0].kind, "doc");
        assert_eq!(p.mentions[0].title, "知識庫手冊");

        let p2 = parse("寄信給 a@kb.com 好嗎", &titles);
        assert!(p2.mentions.is_empty() && p2.rest == "寄信給 a@kb.com 好嗎");

        let p3 = parse("@網頁(沒有關括號 它多高", &titles);
        assert_eq!(p3.error, ERR_PAREN);

        let p4 = parse("@記憶 @知識庫 @網頁(天氣) @提醒 太多了", &titles);
        assert_eq!(p4.error, ERR_TOO_MANY);

        let p5 = parse("  @手機  ", &titles);
        assert_eq!(p5.error, ERR_NO_QUESTION);
    }
}
