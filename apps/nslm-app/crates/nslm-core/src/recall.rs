use std::collections::BTreeSet;
use std::sync::OnceLock;

use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};

use crate::protocol::{py_str, truthy};
use crate::retrieval::{self, Doc, Hit, Index, MAX_SUBQUERIES, MIN_SCORE};
use crate::tools::age_label;

pub const NO_RESULT: &str = "（沒有相關記憶）";
pub const NOTE_BOOST: f64 = 0.15;
pub const POOL: usize = 8;
pub const MAX_CHARS: usize = 400;
pub const MIN_CHARS: usize = 4;
pub const EVIDENCE_CHARS: usize = 48;
pub const MAX_ARCHIVE_TURNS: usize = 4000;
pub const EARLIER: &str = "稍早";
pub const OTHER: &str = "另一段對話";

pub(crate) fn sensitive_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            concat!(
                r"密碼|password|驗證碼|身分證|身份證|[A-Z][12]\d{8}|09\d{2}-?\d{3}-?\d{3}|\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}|信用卡|卡號|帳號|提款",
                r"|passcode|pin code|credit card|card number|bank account|verification code|social security",
                r"|パスワード|暗証番号|クレジットカード|カード番号|口座番号|認証コード|マイナンバー",
            ),
        )
        .expect("合法的敏感資料正規表示式")
    })
}

fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn opt_str(v: Option<&Value>) -> String {
    match v {
        Some(val) if truthy(val) => py_str(val),
        _ => String::new(),
    }
}

fn speaker(role: &str) -> &'static str {
    if role == "user" { "使用者說：" } else { "我說過：" }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Turn {
    pub ex: usize,
    pub role: String,
    pub text: String,
    pub day: String,
    pub conv: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemHit {
    pub id: String,
    pub kind: String,
    pub when: String,
    pub text: String,
    pub day: String,
}

impl MemHit {
    pub fn line(&self) -> String {
        if self.when.is_empty() {
            format!("- {}{}", self.id, self.text)
        } else {
            format!("- {}（{}）{}", self.id, self.when, self.text)
        }
    }
}

fn clean(text: Option<&Value>) -> String {
    let raw = opt_str(text);
    let collapsed = raw
        .split(is_py_space)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    collapsed.chars().take(MAX_CHARS).collect()
}

fn usable(m: &Value) -> bool {
    let Some(obj) = m.as_object() else { return false };
    let Some(role) = obj.get("role").and_then(Value::as_str) else { return false };
    if role != "user" && role != "assistant" {
        return false;
    }
    if obj.get("slash").is_some_and(truthy) {
        return false;
    }
    let t = clean(obj.get("content"));
    t.chars().count() >= MIN_CHARS && !sensitive_re().is_match(&t)
}

fn exchanges(messages: &[Value]) -> Vec<Vec<(String, String)>> {
    let mut out: Vec<Vec<(String, String)>> = Vec::new();
    let mut skip = false;
    for m in messages {
        let Some(obj) = m.as_object() else { continue };
        let Some(role) = obj.get("role").and_then(Value::as_str) else { continue };
        if role != "user" && role != "assistant" {
            continue;
        }
        if role == "user" {
            skip = obj.get("slash").is_some_and(truthy);
            if !skip {
                out.push(Vec::new());
            }
        }
        if skip || out.is_empty() {
            continue;
        }
        if usable(m) {
            if let Some(last) = out.last_mut() {
                last.push((role.to_string(), clean(obj.get("content"))));
            }
        }
    }
    out
}

fn chat_ok(q: &BTreeSet<String>, text: &str, h: &Hit) -> bool {
    if h.exact > 0 {
        return true;
    }
    if q.is_empty() {
        return false;
    }
    let d: BTreeSet<String> = retrieval::units(&retrieval::normalize(text)).into_iter().collect();
    let hit = q.iter().filter(|u| d.contains(u.as_str())).count() + h.alias;
    hit >= 2.min(q.len()) && hit * 2 >= q.len()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recall {
    pub turns: Vec<Turn>,
}

impl Recall {
    pub fn new(overflow: &[Value], archive: &[Value], card: &str, adult: bool, current: &str) -> Self {
        let mut convs: Vec<(String, String, &serde_json::Map<String, Value>)> = Vec::new();
        for c in archive {
            let Some(obj) = c.as_object() else { continue };
            if obj.get("temp").is_some_and(truthy) {
                continue;
            }
            let cid = opt_str(obj.get("id"));
            if cid == current {
                continue;
            }
            if opt_str(obj.get("card")) != card {
                continue;
            }
            if obj.get("adult").is_some_and(truthy) != adult {
                continue;
            }
            let time = opt_str(obj.get("time"));
            convs.push((time, cid, obj));
        }
        convs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut ex = 0usize;
        let mut old: Vec<Turn> = Vec::new();
        for (time, cid, obj) in convs {
            let Some(msgs) = obj.get("messages").and_then(Value::as_array) else { continue };
            let day: String = time.chars().take(10).collect();
            let conv = if cid.is_empty() { "?".to_string() } else { cid };
            for group in exchanges(msgs) {
                if group.is_empty() {
                    continue;
                }
                ex += 1;
                for (role, text) in group {
                    old.push(Turn { ex, role, text, day: day.clone(), conv: conv.clone() });
                }
            }
        }
        let keep = old.len().saturating_sub(MAX_ARCHIVE_TURNS);
        let mut turns = old.split_off(keep);
        for group in exchanges(overflow) {
            if group.is_empty() {
                continue;
            }
            ex += 1;
            for (role, text) in group {
                turns.push(Turn { ex, role, text, day: String::new(), conv: String::new() });
            }
        }
        Self { turns }
    }

    pub fn len(&self) -> usize {
        self.turns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn search(
    notes: &[(&str, &str, &str, &str)],
    recall: Option<&Recall>,
    query: &str,
    k: usize,
    context: &str,
    today: &str,
    min_score: f64,
    chat_only: bool,
) -> Vec<MemHit> {
    let turns: &[Turn] = recall.map_or(&[], |r| r.turns.as_slice());
    let notes: &[(&str, &str, &str, &str)] = if chat_only { &[] } else { notes };
    let mut docs = Vec::with_capacity(turns.len() + notes.len());
    for t in turns {
        docs.push(Doc {
            id: format!("c{}", t.ex),
            text: t.text.clone(),
            tags: String::new(),
            time: if t.day.is_empty() { "?".to_string() } else { t.day.clone() },
            title: String::new(),
        });
    }
    for &(id, text, tags, time) in notes {
        docs.push(Doc {
            id: id.to_string(),
            text: text.to_string(),
            tags: tags.to_string(),
            time: time.chars().take(10).collect(),
            title: String::new(),
        });
    }
    let subs: Vec<String> = query
        .split(|c| matches!(c, '；' | ';' | '｜' | '|' | '\n'))
        .map(retrieval::normalize)
        .filter(|s| !s.is_empty())
        .take(MAX_SUBQUERIES)
        .collect();
    if docs.is_empty() || subs.is_empty() {
        return Vec::new();
    }
    let index = Index::new(docs, None);
    let nt = turns.len();
    let boosted = |h: &Hit| h.score + if h.index >= nt { NOTE_BOOST } else { 0.0 };

    let mut per: Vec<Vec<Hit>> = Vec::with_capacity(subs.len());
    for s in &subs {
        let q: BTreeSet<String> = retrieval::units(s).into_iter().filter(|u| u.chars().count() >= 2).collect();
        let mut hs: Vec<Hit> = index
            .search(s, POOL, context, min_score)
            .into_iter()
            .filter(|h| h.index >= nt || chat_ok(&q, &turns[h.index].text, h))
            .collect();
        hs.sort_by(|a, b| boosted(b).total_cmp(&boosted(a)).then_with(|| b.index.cmp(&a.index)));
        per.push(hs);
    }

    let k = k.max(1);
    let mut out: Vec<Hit> = Vec::new();
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut used_ex: BTreeSet<usize> = BTreeSet::new();
    let mut used_conv: BTreeSet<String> = BTreeSet::new();

    fn take(
        h: &Hit,
        k: usize,
        turns: &[Turn],
        seen: &mut BTreeSet<usize>,
        used_ex: &mut BTreeSet<usize>,
        used_conv: &mut BTreeSet<String>,
        out: &mut Vec<Hit>,
    ) -> bool {
        if seen.contains(&h.index) || out.len() >= k {
            return false;
        }
        if h.index < turns.len() {
            let t = &turns[h.index];
            if used_ex.contains(&t.ex) || (!t.conv.is_empty() && used_conv.contains(&t.conv)) {
                return false;
            }
            used_ex.insert(t.ex);
            if !t.conv.is_empty() {
                used_conv.insert(t.conv.clone());
            }
        }
        seen.insert(h.index);
        out.push(h.clone());
        true
    }

    for hs in &per {
        for h in hs {
            if seen.contains(&h.index) {
                break;
            }
            if take(h, k, turns, &mut seen, &mut used_ex, &mut used_conv, &mut out) {
                break;
            }
        }
    }
    let mut rest: Vec<Hit> = per
        .into_iter()
        .flatten()
        .filter(|h| !seen.contains(&h.index))
        .collect();
    rest.sort_by(|a, b| boosted(b).total_cmp(&boosted(a)).then_with(|| b.index.cmp(&a.index)));
    for h in &rest {
        take(h, k, turns, &mut seen, &mut used_ex, &mut used_conv, &mut out);
    }

    let full = subs.join(" ");
    let mut res = Vec::with_capacity(out.len());
    for h in out {
        if h.index >= nt {
            let &(id, text, _, time) = &notes[h.index - nt];
            let day: String = time.chars().take(10).collect();
            res.push(MemHit {
                id: id.to_string(),
                kind: "note".to_string(),
                when: age_label(&day, today),
                text: text.to_string(),
                day,
            });
        } else {
            let t = &turns[h.index];
            let when = if t.conv.is_empty() {
                EARLIER.to_string()
            } else {
                let age = age_label(&t.day, today);
                if age.is_empty() { OTHER.to_string() } else { format!("{age}・{OTHER}") }
            };
            let day = if t.day.is_empty() { today.to_string() } else { t.day.clone() };
            let ev = retrieval::evidence(&t.text, &full, EVIDENCE_CHARS);
            res.push(MemHit {
                id: format!("c{}", t.ex),
                kind: "chat".to_string(),
                when,
                text: format!("{}{}", speaker(&t.role), ev),
                day,
            });
        }
    }
    res
}

pub fn search_default(
    notes: &[(&str, &str, &str, &str)],
    recall: Option<&Recall>,
    query: &str,
    k: usize,
    context: &str,
    today: &str,
    chat_only: bool,
) -> Vec<MemHit> {
    search(notes, recall, query, k, context, today, MIN_SCORE, chat_only)
}

pub fn render(hits: &[MemHit]) -> String {
    if hits.is_empty() {
        return NO_RESULT.to_string();
    }
    hits.iter().map(MemHit::line).collect::<Vec<_>>().join("\n")
}

pub fn items(hits: &[MemHit]) -> Vec<Value> {
    hits.iter()
        .map(|h| {
            let source = if h.kind == "note" {
                "筆記"
            } else if h.when == EARLIER {
                "對話"
            } else {
                OTHER
            };
            json!({ "source": source, "time": h.day, "text": h.text })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_sensitive_short_and_slash() {
        let overflow = vec![
            json!({"role": "user", "content": "我的車停在 B2-37 號車位"}),
            json!({"role": "assistant", "content": "好的，記得是 B2-37 號車位。"}),
            json!({"role": "user", "content": "好"}),
            json!({"role": "assistant", "content": "嗯嗯"}),
            json!({"role": "user", "content": "/calc 37*2", "slash": true}),
            json!({"role": "assistant", "content": "37*2 = 74", "slash": true}),
            json!({"role": "user", "content": "我的提款卡密碼是 1234"}),
            json!({"role": "assistant", "content": "這種資料我不會記下來，請自己保管好。"}),
        ];
        let rc = Recall::new(&overflow, &[], "", false, "");
        assert_eq!(rc.len(), 3);
        assert_eq!(rc.turns[0].ex, 1);
        assert_eq!(rc.turns[1].ex, 1);
        assert_eq!(rc.turns[2].ex, 2);
        assert_eq!(rc.turns[2].role, "assistant");
    }

    #[test]
    fn sensitive_patterns_match_python() {
        let rx = sensitive_re();
        for s in ["密碼123", "my password", "驗證碼 8888", "A123456789", "0912-345-678", "0912345678", "1234-5678-9012-3456", "信用卡", "提款",
                  "my bank account is 1234", "the passcode is 0000", "暗証番号は1234", "パスワードは abc"] {
            assert!(rx.is_match(s), "should match: {s}");
        }
        for s in ["B2-37 號車位", "ABC-1234", "台北101"] {
            assert!(!rx.is_match(s), "should not match: {s}");
        }
    }
}
