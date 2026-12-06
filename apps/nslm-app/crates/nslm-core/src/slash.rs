use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::grammar::{CallSpec, Kind, BARE_CHARS};
use crate::protocol::{py_str, py_strip};

pub const ALIASES: [(&str, &str); 20] = [
    ("記憶", "mem_read"),
    ("讀記憶", "mem_read"),
    ("記住", "mem_write"),
    ("改記憶", "mem_edit"),
    ("刪記憶", "mem_delete"),
    ("提醒", "remind_add"),
    ("提醒清單", "remind_list"),
    ("取消提醒", "remind_cancel"),
    ("時間", "current_time"),
    ("計算", "calc"),
    ("算", "calc"),
    ("裝置狀態", "device_status"),
    ("手機狀態", "device_status"),
    ("手電筒", "flashlight_set"),
    ("音量", "volume_set"),
    ("知識庫", "kb_search"),
    ("查資料", "kb_search"),
    ("查網頁", "web_search"),
    ("搜尋", "web_search"),
    ("讀網頁", "web_fetch"),
];

pub const HELP_NAMES: [&str; 5] = ["help", "?", "指令", "工具", "說明"];
pub const TRUE_WORDS: [&str; 6] = ["true", "on", "1", "yes", "開", "是"];
pub const FALSE_WORDS: [&str; 6] = ["false", "off", "0", "no", "關", "否"];

pub const ERR_DISABLED: &str = "這個工具目前是關閉的，到設定裡打開才能用";
pub const ERR_QUOTE: &str = "引號沒有成對";
pub const ERR_JSON: &str = r#"JSON 的格式不對，要寫成 {"參數":值}"#;
pub const ERR_EXTRA: &str = "參數太多了";
pub const NO_COMMANDS: &str = "目前沒有可以用的指令";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlashKind {
    Call,
    Help,
    Error,
}

impl SlashKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SlashKind::Call => "call",
            SlashKind::Help => "help",
            SlashKind::Error => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Slash {
    pub kind: SlashKind,
    pub name: String,
    pub args: Map<String, Value>,
    pub text: String,
}

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn usage(spec: &CallSpec) -> String {
    let mut parts = Vec::with_capacity(spec.args.len() + 1);
    parts.push(format!("/{}", spec.name));
    for a in &spec.args {
        if a.required {
            parts.push(format!("<{}>", a.name));
        } else {
            parts.push(format!("[{}]", a.name));
        }
    }
    parts.join(" ")
}

pub fn help_text(specs: &[CallSpec]) -> String {
    if specs.is_empty() {
        return NO_COMMANDS.into();
    }
    let mut lines = Vec::with_capacity(specs.len());
    for s in specs {
        let al: Vec<String> = ALIASES
            .iter()
            .filter(|&&(_, n)| n == s.name)
            .map(|&(a, _)| format!("/{a}"))
            .collect();
        let mut line = usage(s);
        if !s.desc.is_empty() {
            line.push('\u{3000}');
            line.push_str(&s.desc);
        }
        if !al.is_empty() {
            line.push_str(&format!("（也可以打 {}）", al.join("、")));
        }
        lines.push(line);
    }
    lines.join("\n")
}

fn tokens(s: &str) -> Option<Vec<(String, bool)>> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(first) = rest.chars().next() {
        if py_isspace(first) {
            rest = &rest[first.len_utf8()..];
            continue;
        }
        if first == '"' {
            let after = &rest[1..];
            let j = after.find('"')?;
            out.push((after[..j].to_string(), true));
            rest = &after[j + 1..];
        } else {
            let end = rest
                .char_indices()
                .find(|&(_, c)| py_isspace(c))
                .map_or(rest.len(), |(i, _)| i);
            out.push((rest[..end].to_string(), false));
            rest = &rest[end..];
        }
    }
    Some(out)
}

fn clean(v: &str) -> String {
    let replaced: String = v
        .chars()
        .map(|c| if (c as u32) < 0x20 || c == '\u{7f}' { ' ' } else { c })
        .collect();
    py_strip(&replaced).to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flag {
    JsonStr,
    JsonLit,
}

fn make_item(spec: &CallSpec, key: &str, val: &str) -> (String, String, Flag) {
    let kind = spec.args.iter().find(|a| a.name == key).map(|a| a.kind);
    match kind {
        Some(Kind::Int | Kind::Float) => (key.to_string(), py_strip(val).to_string(), Flag::JsonLit),
        Some(Kind::Bool) => {
            let low = py_strip(val).to_lowercase();
            let norm = if TRUE_WORDS.contains(&low.as_str()) {
                "true".to_string()
            } else if FALSE_WORDS.contains(&low.as_str()) {
                "false".to_string()
            } else {
                low
            };
            (key.to_string(), norm, Flag::JsonLit)
        }
        _ => (key.to_string(), clean(val), Flag::JsonStr),
    }
}

fn is_int(s: &str) -> bool {
    let d = s.strip_prefix('-').unwrap_or(s);
    (1..=9).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit())
}

fn is_float(s: &str) -> bool {
    let d = s.strip_prefix('-').unwrap_or(s);
    match d.split_once('.') {
        Some((a, b)) => {
            (1..=9).contains(&a.len())
                && a.bytes().all(|c| c.is_ascii_digit())
                && (1..=6).contains(&b.len())
                && b.bytes().all(|c| c.is_ascii_digit())
        }
        None => (1..=9).contains(&d.len()) && d.bytes().all(|c| c.is_ascii_digit()),
    }
}

fn is_datetime(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 16
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
        && b[10] == b' '
        && b[11..13].iter().all(u8::is_ascii_digit)
        && b[13] == b':'
        && b[14..16].iter().all(u8::is_ascii_digit)
}

fn is_bare(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| BARE_CHARS.as_bytes().contains(&b))
}

struct CallErr {
    code: &'static str,
    detail: String,
}

fn call_err(code: &'static str, detail: impl Into<String>) -> CallErr {
    CallErr { code, detail: detail.into() }
}

fn validate_call(spec: &CallSpec, items: &[(String, String, Flag)]) -> Result<Map<String, Value>, CallErr> {
    let mut last: isize = -1;
    let mut args = Map::new();
    for (key, val, flag) in items {
        let Some(pos) = spec.args.iter().position(|a| a.name == *key) else {
            return Err(call_err("unexpected_arg", key.clone()));
        };
        if (pos as isize) <= last {
            return Err(call_err("arg_order", key.clone()));
        }
        last = pos as isize;
        let a = &spec.args[pos];
        match flag {
            Flag::JsonStr => {
                if !matches!(a.kind, Kind::Str | Kind::Enum | Kind::Id | Kind::Bare | Kind::Datetime) {
                    return Err(call_err("arg_type", format!("{key}：要寫成數字或 true／false，不加引號")));
                }
            }
            Flag::JsonLit => {
                if !matches!(a.kind, Kind::Int | Kind::Float | Kind::Bool) {
                    return Err(call_err("arg_type", format!("{key}：要加引號")));
                }
            }
        }
        let value = match a.kind {
            Kind::Str => {
                if val.len() > a.max_len {
                    return Err(call_err("arg_too_long", key.clone()));
                }
                Value::String(val.clone())
            }
            Kind::Int => {
                if !is_int(val) {
                    return Err(call_err("arg_type", format!("{key}={val}")));
                }
                let n = val.parse::<i64>().map_err(|_| call_err("arg_type", format!("{key}={val}")))?;
                Value::from(n)
            }
            Kind::Float => {
                if !is_float(val) {
                    return Err(call_err("arg_type", format!("{key}={val}")));
                }
                let f = val.parse::<f64>().map_err(|_| call_err("arg_type", format!("{key}={val}")))?;
                Value::from(f)
            }
            Kind::Bool => {
                if val != "true" && val != "false" {
                    return Err(call_err("arg_type", format!("{key}={val}")));
                }
                Value::Bool(val == "true")
            }
            Kind::Datetime => {
                if !is_datetime(val) {
                    return Err(call_err("arg_type", format!("{key}：要寫成 YYYY-MM-DD HH:MM")));
                }
                Value::String(val.clone())
            }
            Kind::Enum | Kind::Id => {
                if !a.choices.iter().any(|c| c == val) {
                    return Err(call_err("invalid_choice", format!("{key}={val}")));
                }
                Value::String(val.clone())
            }
            Kind::Bare => {
                if !is_bare(val) {
                    let preview: String = val.chars().take(20).collect();
                    return Err(call_err("arg_type", format!("{key}={preview}")));
                }
                if val.chars().count() > a.max_len {
                    return Err(call_err("arg_too_long", key.clone()));
                }
                Value::String(val.clone())
            }
        };
        args.insert(key.clone(), value);
    }
    let missing: Vec<&str> = spec
        .args
        .iter()
        .filter(|a| a.required && !args.contains_key(&a.name))
        .map(|a| a.name.as_str())
        .collect();
    if !missing.is_empty() {
        return Err(call_err("missing_arg", missing.join(",")));
    }
    if !spec.one_of.is_empty() && !spec.one_of.iter().any(|n| args.contains_key(n)) {
        return Err(call_err("missing_arg", spec.one_of.join(" 或 ")));
    }
    Ok(args)
}

fn explain(e: &CallErr) -> String {
    match e.code {
        "missing_arg" => format!("少了 {}", e.detail),
        "arg_too_long" => format!("{} 太長了", e.detail),
        "invalid_choice" => format!("{} 不在可以選的值裡", e.detail),
        "arg_type" => format!("{} 的格式不對", e.detail),
        _ => {
            if e.detail.is_empty() {
                e.code.to_string()
            } else {
                e.detail.clone()
            }
        }
    }
}

pub fn parse<I, S>(text: &str, specs: &[CallSpec], known: I) -> Option<Slash>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let t = py_strip(text);
    let mut chars = t.chars();
    let first = chars.next()?;
    if (first != '/' && first != '／') || t.contains('\n') {
        return None;
    }
    let body = chars.as_str();
    let cut = body
        .char_indices()
        .find(|&(_, c)| py_isspace(c))
        .map_or(body.len(), |(i, _)| i);
    let (head, rest_raw) = (&body[..cut], &body[cut..]);
    let low = head.to_lowercase();
    let name = ALIASES
        .iter()
        .find(|&&(a, _)| a == low)
        .map_or(low, |&(_, target)| target.to_string());
    if HELP_NAMES.contains(&name.as_str()) {
        return Some(Slash {
            kind: SlashKind::Help,
            name: String::new(),
            args: Map::new(),
            text: help_text(specs),
        });
    }
    let Some(spec) = specs.iter().find(|s| s.name == name) else {
        return if known.into_iter().any(|k| k.as_ref() == name) {
            Some(Slash {
                kind: SlashKind::Error,
                name,
                args: Map::new(),
                text: ERR_DISABLED.into(),
            })
        } else {
            None
        };
    };
    let rest = py_strip(rest_raw);
    let names: Vec<&str> = spec.args.iter().map(|a| a.name.as_str()).collect();
    let fail = |msg: &str| Slash {
        kind: SlashKind::Error,
        name: name.clone(),
        args: Map::new(),
        text: format!("{msg}\n用法：{}", usage(spec)),
    };

    let items: Vec<(String, String, Flag)> = if rest.starts_with('{') {
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(rest) else {
            return Some(fail(ERR_JSON));
        };
        let mut given: HashMap<String, String> = HashMap::with_capacity(obj.len());
        let mut extra_first: Option<String> = None;
        for (k, v) in &obj {
            if extra_first.is_none() && !names.contains(&k.as_str()) {
                extra_first = Some(k.clone());
            }
            let val_s = match v {
                Value::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
                other => py_str(other),
            };
            given.insert(k.clone(), val_s);
        }
        if let Some(extra) = extra_first {
            return Some(fail(&format!("沒有 {extra} 這個參數")));
        }
        names
            .iter()
            .filter_map(|&k| given.get(k).map(|v| make_item(spec, k, v)))
            .collect()
    } else {
        let Some(toks) = tokens(rest) else {
            return Some(fail(ERR_QUOTE));
        };
        let mut given: HashMap<String, String> = HashMap::new();
        let mut rest_toks: Vec<(String, bool)> = Vec::new();
        for (tok, quoted) in toks {
            if !quoted {
                if let Some((k, v)) = tok.split_once('=') {
                    if names.contains(&k) {
                        if given.contains_key(k) {
                            return Some(fail(&format!("{k} 寫了兩次")));
                        }
                        given.insert(k.to_string(), v.to_string());
                        continue;
                    }
                }
            }
            rest_toks.push((tok, quoted));
        }
        let pos: Vec<_> = spec.args.iter().filter(|a| !given.contains_key(&a.name)).collect();
        let mut ti = 0usize;
        for (ai, a) in pos.iter().enumerate() {
            if ti >= rest_toks.len() {
                break;
            }
            let later_required = pos[ai + 1..].iter().any(|b| b.required);
            let later_text = pos[ai + 1..].iter().any(|b| b.kind == Kind::Str);
            if a.kind == Kind::Int && !a.required && later_text && !is_int(&rest_toks[ti].0) {
                continue;
            }
            if a.kind == Kind::Str && !later_required {
                let joined = rest_toks[ti..]
                    .iter()
                    .map(|(tok, _)| tok.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                given.insert(a.name.clone(), joined);
                ti = rest_toks.len();
            } else if a.kind == Kind::Datetime && ti + 1 < rest_toks.len() {
                given.insert(a.name.clone(), format!("{} {}", rest_toks[ti].0, rest_toks[ti + 1].0));
                ti += 2;
            } else {
                given.insert(a.name.clone(), rest_toks[ti].0.clone());
                ti += 1;
            }
        }
        if ti < rest_toks.len() {
            return Some(fail(ERR_EXTRA));
        }
        names
            .iter()
            .filter_map(|&k| given.get(k).map(|v| make_item(spec, k, v)))
            .collect()
    };

    match validate_call(spec, &items) {
        Ok(args) => Some(Slash {
            kind: SlashKind::Call,
            name,
            args,
            text: String::new(),
        }),
        Err(e) => Some(fail(&explain(&e))),
    }
}
pub const HARNESS: [(&str, &str); 2] = [
    ("compact", "把較早的對話整理成摘要，後面可以加要保留的重點"),
    ("autocompact", "上下文超過多少 token 就自動整理：數字、關、預設"),
];
pub const HARNESS_ALIASES: [(&str, &str); 2] = [("壓縮", "compact"), ("自動壓縮", "autocompact")];
pub const ERR_MASTER_OFF: &str = "工具的總開關是關的，到設定裡打開才能用工具指令";
pub fn commands() -> Value {
    Value::Array(HARNESS.iter().map(|(n,d)|serde_json::json!({"name":n,"desc":d,"aliases":HARNESS_ALIASES.iter().filter(|(_,t)|t==n).map(|(a,_)|a).collect::<Vec<_>>()})).collect())
}
pub fn harness_help() -> String {
    HARNESS
        .iter()
        .map(|(n, d)| {
            let al = HARNESS_ALIASES
                .iter()
                .filter(|(_, v)| v == n)
                .map(|(a, _)| format!("/{a}"))
                .collect::<Vec<_>>()
                .join("、");
            format!("/{n}　{d}（也可以打 {al}）")
        })
        .collect::<Vec<_>>()
        .join("\n")
}
#[derive(Default, Debug, serde::Serialize)]
pub struct Route {
    pub kind: &'static str,
    pub name: String,
    pub args: Map<String, Value>,
    pub rest: String,
    pub text: String,
    pub message: String,
}
fn head_rest(text: &str) -> Option<(&str, &str)> {
    let body = py_strip(text).strip_prefix(['/', '／'])?;
    if body.contains('\n') {
        return None;
    }
    Some(body.split_once(py_isspace).map_or((body, ""), |(h, r)| (h, py_strip(r))))
}
fn tool_name(head: &str) -> String {
    let lower = head.to_lowercase();
    ALIASES.iter().find(|(a, _)| *a == lower).map_or(lower, |(_, v)| v.to_string())
}
pub fn canonical(text: &str, known: &[String]) -> String {
    let Some((h, r)) = head_rest(text) else { return text.into() };
    let n = tool_name(h);
    if !known.contains(&n) {
        return text.into();
    }
    format!("/{n} {r}").trim_end().into()
}
pub fn route(
    text: &str,
    specs: &[CallSpec],
    known: &[String],
    model: &[CallSpec],
    tools_on: bool,
) -> Option<Route> {
    let (h, rest) = head_rest(text)?;
    let name = tool_name(h);
    let name = HARNESS_ALIASES.iter().find(|(a, _)| *a == name).map_or(name, |(_, v)| v.to_string());
    let mut r = Route::default();
    if HELP_NAMES.contains(&name.as_str()) {
        r.kind = "help";
        r.text = format!("{}\n{}", if tools_on { help_text(specs) } else { ERR_MASTER_OFF.into() }, harness_help());
        return Some(r);
    }
    r.name = name.clone();
    if HARNESS.iter().any(|(n, _)| *n == name) {
        r.kind = "harness";
        r.rest = rest.into();
        return Some(r);
    }
    if !specs.iter().any(|s| s.name == name) {
        if !known.contains(&name) {
            return None;
        }
        r.kind = "error";
        r.text = ERR_DISABLED.into();
        return Some(r);
    }
    if !tools_on {
        r.kind = "error";
        r.text = ERR_MASTER_OFF.into();
        return Some(r);
    }
    let model_spec = model.iter().find(|s| s.name == name);
    let msg = format!("/{name} {rest}").trim_end().to_owned();
    if let Some(spec) = model_spec {
        let explicit = rest.starts_with('{')
            || tokens(rest).is_some_and(|ts| {
                !ts.is_empty()
                    && ts.iter().all(|(t, q)| {
                        !q && t.split_once('=').is_some_and(|(k, _)| spec.args.iter().any(|a| a.name == k))
                    })
            });
        if !rest.is_empty() && !explicit {
            r.kind = "force";
            r.message = msg;
            r.rest = rest.into();
            return Some(r);
        }
    }
    let parsed = parse(&msg, model_spec.map_or(specs, std::slice::from_ref), known)?;
    if parsed.kind != SlashKind::Call {
        r.kind = "error";
        r.text = parsed.text;
        return Some(r);
    }
    r.kind = if model_spec.is_some() {
        r.message = msg;
        "call"
    } else {
        "direct"
    };
    r.rest = rest.into();
    r.args = parsed.args;
    Some(r)
}
