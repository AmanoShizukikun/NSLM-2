use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

pub fn limit_tokens(max_len: usize, setting: i64) -> Option<usize> {
    match setting {
        n if n < 0 => None,
        0 => Some(max_len * 3 / 4),
        n => Some(512.max((n as usize).min(max_len * 9 / 10))),
    }
}
pub fn parse_setting(text: &str) -> Option<i64> {
    static N: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^([0-9]{1,6})\s*(k)?(?:\s*tokens?)?$").unwrap());
    let t = text.trim().to_lowercase();
    match t.as_str() {
        "關" | "關閉" | "off" | "no" | "0" => Some(-1),
        "預設" | "自動" | "default" | "auto" | "on" | "開" => Some(0),
        _ => {
            let m = N.captures(&t)?;
            Some(m[1].parse::<i64>().ok()? * if m.get(2).is_some() { 1000 } else { 1 })
        }
    }
}
pub fn describe_setting(setting: i64, max_len: usize) -> String {
    match limit_tokens(if max_len == 0 { 8192 } else { max_len }, setting) {
        None => "自動壓縮：關（上下文滿了會直接丟掉最舊的對話）".into(),
        Some(n) => {
            format!("自動壓縮：超過 {n} token 時整理成摘要{}", if setting > 0 { "" } else { "（預設：上下文的 75%）" })
        }
    }
}
pub(crate) fn normalize(s: &str) -> String {
    s.split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}
fn text(m: &Value) -> String {
    let c = &m["content"];
    let text = if let Some(a) = c.as_array() {
        a.iter().filter(|p| p["type"] == "text").filter_map(|p| p["text"].as_str()).collect()
    } else if crate::protocol::truthy(c) {
        crate::protocol::py_str(c)
    } else {
        String::new()
    };
    normalize(&text)
}
pub fn anchor_of(messages: &[Value], upto: usize) -> String {
    let Some(m) = upto.checked_sub(1).and_then(|i| messages.get(i)) else { return String::new() };
    let data = format!("{upto}|{}|{}", m["role"].as_str().unwrap_or("None"), text(m));
    Sha256::digest(data.as_bytes())[..8].iter().map(|b| format!("{b:02x}")).collect()
}
pub fn split<'a, 's>(hist: &'a [Value], state: &'s Value) -> (&'a [Value], &'a [Value], &'s str) {
    let n = state["upto"].as_u64().unwrap_or(0) as usize;
    let summary = state["summary"].as_str().unwrap_or("");
    if n == 0 || summary.is_empty() || Some(anchor_of(hist, n).as_str()) != state["anchor"].as_str() {
        return (&[], hist, "");
    }
    let (folded, live) = hist.split_at(n.min(hist.len()));
    (folded, live, summary)
}
pub fn cut_point(live: &[Value], keep: usize) -> usize {
    let users: Vec<_> = live.iter().enumerate().filter(|(_, m)| m["role"] == "user").map(|(i, _)| i).collect();
    if users.len() <= keep {
        0
    } else if keep == 0 {
        live.len()
    } else {
        users[users.len() - keep]
    }
}
fn item(t: &str, limit: usize) -> String {
    let t = normalize(t).replace(['。', '；'], "，");
    let t = t.trim_end_matches(['，', ' ']).to_string();
    if t.chars().count() <= limit {
        t
    } else {
        t.chars().take(limit).chain(['…']).collect()
    }
}
pub fn extractive(folded: &[Value], prev: &str, focus: &str, results: &[String]) -> String {
    let mut said = Vec::new();
    let mut done = Vec::new();
    let mut other = Vec::new();
    let mut head = String::new();
    for seg in prev.split('。').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(s) = seg.strip_prefix("使用者說過：") {
            said.splice(0..0, s.split('；').filter(|s| !s.is_empty()).map(str::to_owned));
        } else if let Some(s) = seg.strip_prefix("做過：") {
            done.splice(0..0, s.split('；').filter(|s| !s.is_empty()).map(str::to_owned));
        } else if seg.starts_with("重點：") {
            head = seg.into()
        } else {
            other.push(seg.to_owned())
        }
    }
    if !focus.trim().is_empty() {
        head = format!("重點：{}", item(focus, 60))
    }
    said.extend(
        folded
            .iter()
            .filter(|m| m["role"] == "user")
            .map(text)
            .filter(|t| !t.is_empty() && !t.starts_with(['/', '／']))
            .map(|t| item(&t, 28)),
    );
    done.extend(
        results
            .iter()
            .filter(|s| {
                ["已設定", "已記住", "已取消", "已開始計時", "音量已", "手電筒已"]
                    .iter()
                    .any(|p| s.trim().starts_with(p))
            })
            .map(|s| item(s, 48)),
    );
    loop {
        let mut parts = Vec::new();
        if !head.is_empty() {
            parts.push(head.clone())
        }
        parts.extend_from_slice(&other);
        if !said.is_empty() {
            parts.push(format!("使用者說過：{}", said.join("；")))
        }
        if !done.is_empty() {
            parts.push(format!("做過：{}", done.join("；")))
        }
        let out = parts.join("。");
        if out.chars().count() <= 300 {
            return out;
        }
        if !other.is_empty() {
            other.remove(0);
        } else if said.len() > 1 {
            said.remove(0);
        } else if done.len() > 1 {
            done.remove(0);
        } else {
            return out.chars().take(300).collect();
        }
    }
}
pub fn new_state(history: &[Value], upto: usize, summary: &str) -> Value {
    json!({"upto":upto,"anchor":anchor_of(history,upto),"summary":summary})
}
pub fn memory_item(summary: &str, today: &str) -> Value {
    json!({"id":"s1","source":"對話摘要","time":today,"text":summary})
}
pub fn micro_compact(messages: &mut [Value]) -> bool {
    let mut turns = 0;
    let mut changed = false;
    for m in messages.iter_mut().rev() {
        if m["role"] == "user" {
            turns += 1;
            continue;
        }
        if turns < 2 || m["role"] != "assistant" {
            continue;
        }
        if let Some(calls) = m["tool_calls"].as_array_mut() {
            for c in calls {
                if c["result"].as_str().is_some_and(|s| s.chars().count() > crate::harness::OLD_RESULT.chars().count())
                {
                    c["result"] = crate::harness::OLD_RESULT.into();
                    changed = true;
                }
            }
        }
    }
    changed
}
