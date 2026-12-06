use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::fetch::{self, PageFetch, UrlLedger};
use crate::grammar::{ArgSpec, CallSpec, Kind};
use crate::kb::{self, KnowledgeBase, LoreEntry};
use crate::memfiles::{self, MemFiles};
use crate::protocol::py_str;
use crate::recall::{self, MemHit, Recall};
use crate::reminders::{self, Store, When, REPEATS};
use crate::slash;
use crate::web::{self, WebClock, WebFetch, WebSearch};
use crate::{calc, retrieval};

pub const DEFAULT_TOOLS: [&str; 2] = ["mem_search", "mem_save"];
pub const MEMORY_KINDS: [&str; 4] = ["fact", "preference", "event", "promise"];
pub const DEVICE_TOOLS: [&str; 3] = ["device_status", "flashlight_set", "volume_set"];
pub const DEVICE_STATUS_SCOPES: [&str; 4] = ["all", "battery", "audio", "network"];
pub const NO_MEMORY: &str = "（沒有相關記憶）";

pub const GREEN: &str = "green";
pub const YELLOW: &str = "yellow";
pub const RED: &str = "red";
pub const REPEAT_NOTE: &str = "（剛剛查過同樣的內容，結果一樣）";
pub const ERR_TAINTED: &str = "錯誤：這一輪讀過網頁的內容，不能再做會改變東西的操作；請使用者再說一次";
pub const ERR_DENIED: &str = "使用者沒有同意";
pub const ERR_READONLY: &str = "錯誤：現在是唯讀模式，不能做會改變東西的操作";
pub const MODES: [&str; 3] = ["auto", "ask", "readonly"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolRecord {
    pub ok: bool,
    pub name: String,
    pub args: Map<String, Value>,
    pub result: String,
    pub risk: &'static str,
    pub label: &'static str,
    pub undo: Option<String>,
    pub by_user: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Deny,
    Always,
}
impl From<bool> for Decision {
    fn from(ok: bool) -> Self {
        if ok {
            Self::Allow
        } else {
            Self::Deny
        }
    }
}
pub const ERR_RULE_DENY: &str = "錯誤：這個工具被設定成不允許";
pub const ERR_LOOP: &str = "錯誤：這一輪已經用太多次這個工具了，先把目前的結果告訴使用者";
pub type ConfirmFn = Box<dyn FnMut(&str, &Map<String, Value>, &'static str, &'static str, bool) -> Decision + Send>;

pub const ALL_TOOLS: [&str; 17] = [
    "mem_search",
    "mem_save",
    "current_time",
    "calc",
    "remind_add",
    "remind_list",
    "remind_cancel",
    "device_status",
    "flashlight_set",
    "volume_set",
    "kb_search",
    "web_search",
    "web_fetch",
    "mem_write",
    "mem_read",
    "mem_edit",
    "mem_delete",
];
pub const TIME_TOOLS: [&str; 2] = ["current_time", "now"];
pub const MEMFILE_TOOLS: [&str; 4] =["mem_write", "mem_read", "mem_edit", "mem_delete"];
pub const LEGACY_MEMORY: [&str; 2] = ["mem_search", "mem_save"];
pub const RESULT_LIMITS: [(&str, usize); 3] = [("web_search", 224), ("web_fetch", 384), ("mem_read", 192)];

pub fn result_limit(name: &str) -> Option<usize> {
    RESULT_LIMITS.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

pub fn plain_result(name: &str, result: &str) -> bool {
    match name {
        "web_search" => web::PLAIN_RESULTS.contains(&result),
        "web_fetch" => fetch::PLAIN_RESULTS.contains(&result),
        _ => false,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CatalogEntry {
    pub name: String,
    pub desc: String,
    pub risk: &'static str,
    pub label: &'static str,
    pub usage: String,
    pub aliases: Vec<String>,
    pub external: bool,
}

pub fn tool_info(name: &str) -> Option<(&'static str, &'static str, bool)> {
    Some(match name {
        "mem_search" => (GREEN, "想起了", false),
        "mem_save" => (YELLOW, "記住了", false),
        "current_time" => (GREEN, "看了時間", false),
        "calc" => (GREEN, "算了一下", false),
        "remind_add" => (YELLOW, "設了提醒", false),
        "remind_list" => (GREEN, "看了提醒", false),
        "remind_cancel" => (YELLOW, "取消了提醒", false),
        "device_status" => (GREEN, "看了裝置狀態", false),
        "flashlight_set" => (YELLOW, "切換手電筒", false),
        "volume_set" => (YELLOW, "調了音量", false),
        "kb_search" => (GREEN, "查了知識庫", false),
        "web_search" => (GREEN, "查了網頁", true),
        "web_fetch" => (GREEN, "讀了網頁", true),
        "mem_write" => (YELLOW, "已儲存記憶", false),
        "mem_read" => (GREEN, "讀了記憶", false),
        "mem_edit" => (YELLOW, "已修改記憶", false),
        "mem_delete" => (YELLOW, "已刪除記憶", false),
        _ => return None,
    })
}

pub fn spec(name: &str, version: u32) -> Option<CallSpec> {
    if version >= 2 {
        return Some(match name {
            "mem_search" => CallSpec::new(
                "mem_search",
                vec![ArgSpec::new("query", Kind::Str).max_len(120)],
                "搜尋以前記住、關於使用者的事",
            )
            .json(),
            "mem_save" => CallSpec::new(
                "mem_save",
                vec![
                    ArgSpec::new("text", Kind::Str).max_len(180),
                    ArgSpec::new("tags", Kind::Str).max_len(40).optional(),
                ],
                "記住一件之後用得到、關於使用者的事；tags 寫一到三個關鍵詞",
            )
            .json(),
            "remind_add" => {
                if version >= 4 {
                    reminders::add_spec_v4()
                } else if version == 3 {
                    reminders::add_spec_v3()
                } else {
                    CallSpec::new(
                        "remind_add",
                        vec![
                            ArgSpec::new("text", Kind::Str).max_len(180),
                            ArgSpec::new("when", Kind::Datetime),
                            ArgSpec::new("repeat", Kind::Enum).choices(&REPEATS).optional(),
                        ],
                        "設定提醒；when 是 YYYY-MM-DD HH:MM，repeat 預設 none",
                    )
                    .json()
                }
            }
            "remind_list" => CallSpec::new("remind_list", vec![], "列出提醒和它們的編號").json(),
            "remind_cancel" => {
                CallSpec::new("remind_cancel", vec![ArgSpec::new("id", Kind::Bare).max_len(8)], "用編號取消提醒").json()
            }
            "current_time" => CallSpec::new("current_time", vec![], "查現在的日期、星期與時間").json(),
            "calc" => {
                CallSpec::new("calc", vec![ArgSpec::new("expr", Kind::Str).max_len(80)], "計算四則運算，例如 120*3+45")
                    .json()
            }
            "device_status" if version >= 4 => {
                CallSpec::new("device_status", vec![], "查裝置的電量、音量、網路狀態").json()
            }
            "device_status" => CallSpec::new("device_status", vec![], "查手機的電量、音量、網路、勿擾狀態").json(),
            "flashlight_set" => {
                CallSpec::new("flashlight_set", vec![ArgSpec::new("on", Kind::Bool)], "開或關手電筒").json()
            }
            "volume_set" => CallSpec::new(
                "volume_set",
                vec![ArgSpec::new("level", Kind::Int).optional(), ArgSpec::new("delta", Kind::Int).optional()],
                "調媒體音量：level 是調到多少（0 到 100），delta 是加減多少（大聲一點 15、小聲一點 -15）；只給一個",
            )
            .json(),
            "kb_search" => kb::tool_spec(),
            "web_search" if version >= 4 => web::tool_spec(),
            "web_search" => web::tool_spec_v3(),
            "web_fetch" => fetch::tool_spec(),
            n if MEMFILE_TOOLS.contains(&n) => memfiles::tool_specs().into_iter().find(|s| s.name == n)?,
            _ => return None,
        });
    }
    Some(match name {
        "mem_search" => CallSpec::new(
            "mem_search",
            vec![ArgSpec::new("q", Kind::Str).max_len(120), ArgSpec::new("k", Kind::Int).optional()],
            "搜尋關於使用者的記憶",
        ),
        "mem_save" => CallSpec::new(
            "mem_save",
            vec![
                ArgSpec::new("text", Kind::Str).max_len(180),
                ArgSpec::new("kind", Kind::Enum).choices(&MEMORY_KINDS).optional(),
                ArgSpec::new("tags", Kind::Str).max_len(40).optional(),
            ],
            "記住一件關於使用者的事；tags 寫幾個關鍵詞（例如：工作 職業）",
        ),
        "calc" => {
            CallSpec::new("calc", vec![ArgSpec::new("expr", Kind::Str).max_len(80)], "計算四則運算，例如 120*3+45")
        }
        _ => return None,
    })
}

fn tool_enabled(enabled: &[String], name: &str) -> bool {
    let on = |n: &str| enabled.iter().any(|e| e == n);
    on(name) || (LEGACY_MEMORY.contains(&name) && MEMFILE_TOOLS.iter().any(|m| on(m)))
}

pub fn spec_user(name: &str) -> Option<CallSpec> {
    spec(name, if name == "remind_add" { 2 } else { 4 })
}

pub fn spec_line(s: &CallSpec) -> String {
    let args: Vec<String> = s
        .args
        .iter()
        .map(|a| {
            let kind = if a.kind == Kind::Enum && !a.choices.is_empty() {
                a.choices.join("|")
            } else {
                a.kind.name().to_string()
            };
            format!("{}{}:{}", a.name, if a.required { "" } else { "?" }, kind)
        })
        .collect();
    if s.desc.is_empty() {
        format!("{}({})", s.name, args.join(","))
    } else {
        format!("{}({})：{}", s.name, args.join(","), s.desc)
    }
}

#[derive(Clone)]
pub struct DeviceHost {
    pub supported: Arc<dyn Fn() -> Vec<String> + Send + Sync>,
    pub run: Arc<dyn Fn(&str, &str) -> String + Send + Sync>,
}

impl DeviceHost {
    pub fn fixed(supported: Vec<String>, run: Arc<dyn Fn(&str, &str) -> String + Send + Sync>) -> Self {
        Self { supported: Arc::new(move || supported.clone()), run }
    }
}

impl fmt::Debug for DeviceHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceHost").finish_non_exhaustive()
    }
}

static DEVICE_HOST: OnceLock<RwLock<Option<Arc<DeviceHost>>>> = OnceLock::new();

fn host_cell() -> &'static RwLock<Option<Arc<DeviceHost>>> {
    DEVICE_HOST.get_or_init(|| RwLock::new(None))
}

pub fn set_device_host(host: Option<DeviceHost>) {
    let mut slot = host_cell().write().unwrap_or_else(|e| e.into_inner());
    *slot = host.map(Arc::new);
}

pub fn device_host() -> Option<Arc<DeviceHost>> {
    host_cell().read().unwrap_or_else(|e| e.into_inner()).clone()
}

fn is_device_tool(name: &str) -> bool {
    DEVICE_TOOLS.contains(&name)
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryItem {
    pub id: String,
    pub text: String,
    pub time: String,
    pub tags: String,
}

fn parse_day(s: &str) -> Option<i64> {
    let s: String = s.chars().take(10).collect();
    let w = reminders::parse_when(&format!("{s} 00:00"))?;
    Some(w.minutes().div_euclid(1440))
}

pub fn age_label(then: &str, now: &str) -> String {
    let (Some(a), Some(b)) = (parse_day(then), parse_day(now)) else { return String::new() };
    if b < a {
        return String::new();
    }
    let d = b - a;
    match d {
        0 => "今天".into(),
        1 => "昨天".into(),
        2..=13 => format!("{d} 天前"),
        14..=59 => format!("{} 週前", d / 7),
        60..=729 => format!("{} 個月前", d / 30),
        _ => format!("{} 年前", d / 365),
    }
}

pub fn search<'a>(items: &'a [MemoryItem], query: &str, k: usize, context: &str) -> Vec<&'a MemoryItem> {
    let docs: Vec<retrieval::Doc> = items
        .iter()
        .map(|it| retrieval::Doc {
            id: it.id.clone(),
            text: it.text.clone(),
            tags: it.tags.clone(),
            time: it.time.clone(),
            title: String::new(),
        })
        .collect();
    let index = retrieval::Index::new(docs, None);
    index
        .search(query, k, context, retrieval::MIN_SCORE)
        .into_iter()
        .map(|h| &items[h.index])
        .collect()
}

pub fn render_result(items: &[&MemoryItem], today: &str) -> String {
    let out: Vec<String> = items
        .iter()
        .map(|i| {
            let age = age_label(&i.time, today);
            if age.is_empty() { format!("- {}{}", i.id, i.text) } else { format!("- {}（{age}）{}", i.id, i.text) }
        })
        .collect();
    if out.is_empty() { NO_MEMORY.into() } else { out.join("\n") }
}

pub fn memory_of(messages: &[Value]) -> Vec<MemoryItem> {
    messages
        .iter()
        .filter(|m| m["role"] == "memory")
        .flat_map(|m| m["content"].as_array().cloned().unwrap_or_default())
        .filter_map(|it| {
            Some(MemoryItem {
                id: it["id"].as_str()?.to_string(),
                text: it["text"].as_str()?.to_string(),
                time: it["time"].as_str().unwrap_or("?").to_string(),
                tags: it["tags"].as_str().unwrap_or("").to_string(),
            })
        })
        .collect()
}

pub fn now_text(t: When) -> String {
    const WK: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];
    let (y, mo, d, h, mi) = t.parts();
    let part = if h < 5 { "凌晨" } else if h < 11 { "早上" } else if h < 13 { "中午" } else if h < 18 { "下午" } else { "晚上" };
    let h12 = if h % 12 == 0 { 12 } else { h % 12 };
    format!("現在是 {y} 年 {mo} 月 {d} 日（星期{}）{part} {h12}:{mi:02}", WK[t.weekday()])
}

pub fn tool_now_text(t: When) -> String {
    const WK: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];
    let (y, mo, d, h, mi) = t.parts();
    format!("現在：{y:04}-{mo:02}-{d:02}（{}）{h:02}:{mi:02}", WK[t.weekday()])
}

pub fn now_result_text(t: When) -> String {
    const WK: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];
    let (y, mo, d, h, mi) = t.parts();
    format!("現在：{y:04}-{mo:02}-{d:02}（星期{}）{h:02}:{mi:02}", WK[t.weekday()])
}

fn user_context(messages: &[Value]) -> String {
    let Some(content) = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|m| m.get("content"))
    else {
        return String::new();
    };
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(Value::as_object)
            .filter(|p| p.get("type").map_or(true, |t| t == "text"))
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

fn enabled_of(body: &Value) -> Option<Vec<String>> {
    let arr = body
        .get("options")
        .and_then(|o| o.get("enabled_tools"))
        .or_else(|| body.get("enabled_tools"))
        .and_then(Value::as_array)?;
    Some(arr.iter().filter_map(Value::as_str).map(str::to_string).collect())
}

pub fn mode_of(body: &Value) -> String {
    let raw = body
        .get("options")
        .and_then(|o| o.get("mode"))
        .or_else(|| body.get("mode"))
        .and_then(Value::as_str);
    match raw {
        Some(m) if MODES.contains(&m) => m.to_string(),
        _ => "auto".to_string(),
    }
}

fn web_disabled(body: &Value) -> bool {
    body.get("web")
        .or_else(|| body.get("options").and_then(|o| o.get("web")))
        == Some(&Value::Bool(false))
}

fn kb_of(body: &Value) -> Option<KnowledgeBase> {
    let arr = body.get("kb").and_then(Value::as_array)?;
    let mut base = KnowledgeBase::new();
    for item in arr {
        let Some(obj) = item.as_object() else { continue };
        let title = obj.get("title").and_then(Value::as_str).unwrap_or("");
        if let Some(lore) = obj.get("lore").and_then(Value::as_array) {
            let entries: Vec<LoreEntry> = lore
                .iter()
                .filter_map(Value::as_object)
                .map(|e| {
                    let keys = e
                        .get("keys")
                        .and_then(Value::as_array)
                        .map(|ks| ks.iter().map(py_str).collect())
                        .unwrap_or_default();
                    let text = e.get("text").filter(|v| !v.is_null()).map(py_str).unwrap_or_default();
                    LoreEntry { keys, text }
                })
                .collect();
            base.add_lore(&entries, title);
        } else if let Some(text) = obj.get("text").and_then(Value::as_str) {
            let tags = obj.get("tags").and_then(Value::as_str).unwrap_or("");
            base.add(title, text, tags);
        }
    }
    Some(base)
}

fn canonical_value(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut pairs: Vec<(&String, &Value)> = map.iter().collect();
            pairs.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = Map::with_capacity(pairs.len());
            for (k, val) in pairs {
                out.insert(k.clone(), canonical_value(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonical_value).collect()),
        other => other.clone(),
    }
}

pub fn platform_catalog() -> Vec<CatalogEntry> {
    let mut t = Toolbox::default();
    t.reminders = Some(Store::default());
    t.now = reminders::parse_when("2026-01-01 00:00");
    t.device = device_host();
    t.kb = Some(KnowledgeBase::new());
    t.web = web::web_host().is_some();
    t.page = web::web_host().is_some_and(|h| h.page.is_some());
    t.memfiles = Some(MemFiles::default());
    t.catalog()
}

pub fn platform_mention_catalog() -> Vec<crate::mention::CatalogItem> {
    let mut t = Toolbox::default();
    t.reminders = Some(Store::default());
    t.now = reminders::parse_when("2026-01-01 00:00");
    t.device = device_host();
    t.kb = Some(KnowledgeBase::new());
    t.web = web::web_host().is_some();
    t.page = web::web_host().is_some_and(|h| h.page.is_some());
    t.memfiles = Some(MemFiles::default());
    crate::mention::catalog(&t, None, &[])
}

fn cache_key(name: &str, args: &Map<String, Value>) -> String {
    let sorted = canonical_value(&Value::Object(args.clone()));
    format!("{name}{}", serde_json::to_string(&sorted).unwrap_or_default())
}

pub fn step_done(result: &str) -> bool {
    !result.starts_with("錯誤") && !result.starts_with('（') && result != ERR_DENIED
}

pub type AllowFn = Box<dyn FnMut(&str) -> std::io::Result<()> + Send>;

pub struct Toolbox {
    pub urls: UrlLedger,
    pub memfiles: Option<MemFiles>,
    pub page: bool,
    page_local: Option<PageFetch>,
    pub rules: Map<String, Value>,
    pub session_allow: BTreeSet<String>,
    pub on_allow: Option<AllowFn>,
    pub preauthorized: Option<(String, Map<String, Value>)>,
    counts: HashMap<String, usize>,
    pub memory: Vec<MemoryItem>,
    pub reminders: Option<Store>,
    pub now: Option<When>,
    pub device: Option<Arc<DeviceHost>>,
    pub context: String,
    pub last_query: String,
    pub enabled: Option<Vec<String>>,
    pub kb: Option<KnowledgeBase>,
    pub web: bool,
    web_local: Option<WebSearch>,
    pub tainted: bool,
    pub seen: HashMap<String, String>,
    pub mode: String,
    pub confirm: Option<ConfirmFn>,
    pub recall: Option<Recall>,
    pub log: Vec<ToolRecord>,
}

impl Default for Toolbox {
    fn default() -> Self {
        Self {
            urls: UrlLedger::default(),
            memfiles: None,
            page: false,
            page_local: None,
            rules: Map::new(),
            session_allow: BTreeSet::new(),
            on_allow: None,
            preauthorized: None,
            counts: HashMap::new(),
            memory: Vec::new(),
            reminders: None,
            now: None,
            device: None,
            context: String::new(),
            last_query: String::new(),
            enabled: None,
            kb: None,
            web: false,
            web_local: None,
            tainted: false,
            seen: HashMap::new(),
            mode: "auto".to_string(),
            confirm: None,
            recall: None,
            log: Vec::new(),
        }
    }
}

impl Toolbox {
    pub fn from_request(body: &Value, messages: &[Value]) -> Toolbox {
        let now = body.get("now").and_then(Value::as_str).and_then(reminders::parse_when);
        let reminders = body.get("reminders").filter(|v| v.is_object() && now.is_some()).map(Store::from_json);
        let enabled = enabled_of(body);
        let kb = kb_of(body);
        let host = if web_disabled(body) { None } else { web::web_host() };
        let mode = mode_of(body);
        Toolbox {
            memory: memory_of(messages),
            memfiles: body.get("memory_files").filter(|v| v.is_array()).map(MemFiles::from_json),
            reminders,
            now,
            device: device_host(),
            context: user_context(messages),
            enabled,
            kb,
            web: host.is_some(),
            page: host.is_some_and(|h| h.page.is_some()),
            mode,
            rules: body["options"]["rules"]
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(_, v)| matches!(v.as_str(), Some("allow" | "ask" | "deny")))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            ..Self::default()
        }
    }

    pub fn with_web(mut self, fetch: WebFetch, clock: WebClock) -> Self {
        self.set_web(fetch, clock);
        self
    }

    pub fn set_web(&mut self, fetch: WebFetch, clock: WebClock) {
        self.web = true;
        self.web_local = Some(WebSearch::new("zh", None, fetch, clock));
    }

    pub fn set_page(&mut self, fetch: PageFetch) {
        self.page = true;
        self.page_local = Some(fetch);
    }

    pub fn begin_turn(&mut self, context: &str) {
        self.context = context.to_string();
        self.last_query.clear();
        self.tainted = false;
        self.seen.clear();
        self.counts.clear();
        self.preauthorized = None;
        self.urls.add_text(context);
    }

    pub fn has_tool(&self, name: &str) -> bool {
        match name {
            "mem_search" | "mem_save" | "calc" | "current_time" => true,
            "remind_add" | "remind_list" | "remind_cancel" => self.reminders.is_some(),
            "device_status" | "flashlight_set" | "volume_set" => {
                self.device.as_ref().is_some_and(|h| (h.supported)().iter().any(|s| s == name))
            }
            "kb_search" => self.kb.is_some(),
            "web_search" => self.web,
            "web_fetch" => self.page,
            n if MEMFILE_TOOLS.contains(&n) => self.memfiles.is_some(),
            _ => false,
        }
    }

    pub fn exposed(
        &self,
        allowed: &[String],
        version: u32,
        enabled: Option<&[String]>,
        mode: Option<&str>,
    ) -> Vec<CallSpec> {
        let readonly = mode.unwrap_or(&self.mode) == "readonly";
        let device_supported: Vec<String> = if version >= 2 && allowed.iter().any(|n| is_device_tool(n)) {
            self.device.as_ref().map(|h| (h.supported)()).unwrap_or_default()
        } else {
            Vec::new()
        };
        allowed
            .iter()
            .filter(|n| tool_info(n).is_some_and(|(risk, _, _)| risk != RED && (!readonly || risk == GREEN)))
            .filter(|n| enabled.map_or(true, |en| tool_enabled(en, n)))
            .filter(|n| self.rules.get(n.as_str()).and_then(Value::as_str) != Some("deny"))
            .filter(|n| if is_device_tool(n) { device_supported.contains(n) } else { self.has_tool(n) })
            .filter_map(|n| spec(n, version))
            .collect()
    }

    pub fn specs(&self, allowed: &[String], version: u32) -> Vec<CallSpec> {
        self.exposed(allowed, version, self.enabled.as_deref(), None)
    }

    pub fn known(&self) -> Vec<String> {
        let device_supported: Vec<String> = self.device.as_ref().map(|h| (h.supported)()).unwrap_or_default();
        ALL_TOOLS
            .iter()
            .copied()
            .filter(|&n| if is_device_tool(n) { device_supported.iter().any(|s| s == n) } else { self.has_tool(n) })
            .map(str::to_string)
            .collect()
    }

    pub fn available(&self, enabled: Option<&[String]>) -> Vec<CallSpec> {
        self.known()
            .into_iter()
            .filter(|n| !LEGACY_MEMORY.contains(&n.as_str()))
            .filter(|n| enabled.map_or(true, |en| en.iter().any(|e| e == n)))
            .filter_map(|n| spec_user(&n))
            .collect()
    }

    pub fn catalog(&self) -> Vec<CatalogEntry> {
        self.known()
            .into_iter()
            .filter(|n| !LEGACY_MEMORY.contains(&n.as_str()))
            .filter_map(|n| {
                let s = spec_user(&n)?;
                let (risk, label, external) = tool_info(&n)?;
                let aliases =
                    slash::ALIASES.iter().filter(|&&(_, target)| target == n).map(|&(a, _)| a.to_string()).collect();
                Some(CatalogEntry {
                    name: n,
                    desc: s.desc.clone(),
                    risk,
                    label,
                    usage: slash::usage(&s),
                    aliases,
                    external,
                })
            })
            .collect()
    }

    pub fn mem_lookup(&self, query: &str, chat_only: bool, k: usize) -> Vec<MemHit> {
        let notes: Vec<(&str, &str, &str, &str)> = self
            .memory
            .iter()
            .map(|m| (m.id.as_str(), m.text.as_str(), m.tags.as_str(), m.time.as_str()))
            .collect();
        let today = self.today();
        recall::search(&notes, self.recall.as_ref(), query, k, &self.context, &today, retrieval::MIN_SCORE, chat_only)
    }

    pub fn attach_harness(&mut self, urls: UrlLedger) {
        let fresh = std::mem::replace(&mut self.urls, urls);
        self.urls.seen.extend(fresh.seen);
        self.now = Some(self.clock());
    }

    pub fn memory_index(&self) -> String {
        self.memfiles.as_ref().map(|m| m.index_text(memfiles::INDEX_LIMIT)).unwrap_or_default()
    }

    fn clock(&self) -> When {
        self.now.unwrap_or_else(|| {
            reminders::parse_when(&chrono::Local::now().format("%Y-%m-%d %H:%M").to_string()).expect("系統時鐘")
        })
    }
    pub fn today(&self) -> String {
        self.now.map(|t| reminders::iso(t)[..10].to_string()).unwrap_or_else(|| "?".into())
    }

    pub fn take_log(&mut self) -> Vec<ToolRecord> {
        std::mem::take(&mut self.log)
    }

    pub fn record_prefetch(&mut self, name: &str, args: &Map<String, Value>, result: &str, cache: bool) {
        let Some((risk, label, external)) = tool_info(name) else { return };
        if cache && risk == GREEN {
            self.seen.insert(cache_key(name, args), result.to_string());
        }
        if external && !plain_result(name, result) {
            self.tainted = true;
        }
        self.log.push(ToolRecord {
            name: name.to_string(),
            args: args.clone(),
            result: result.to_string(),
            risk,
            label,
            undo: None,
            ok: !result.starts_with("錯誤") && result != ERR_DENIED,
            by_user: true,
        });
    }

    pub fn prefetch(&mut self, name: &str, args: &Map<String, Value>, hidden: Option<&Map<String, Value>>) -> String {
        let Some((risk, _, _)) = tool_info(name) else {
            return format!("錯誤：沒有 {name} 這個工具");
        };
        if risk != GREEN {
            return "錯誤：這個工具不能用 @ 指定".into();
        }
        let mut merged = args.clone();
        let has_hidden = hidden.is_some_and(|h| !h.is_empty());
        if let Some(h) = hidden {
            for (k, v) in h {
                merged.insert(k.clone(), v.clone());
            }
        }
        let (result, _) = self.dispatch(name, &merged);
        self.record_prefetch(name, args, &result, !has_hidden);
        result
    }

    pub fn run(&mut self, name: &str, args: &Map<String, Value>) -> (String, Value) {
        self.exec(name, args, false)
    }

    pub fn run_direct(&mut self, name: &str, args: &Map<String, Value>) -> (String, Value) {
        self.exec(name, args, true)
    }

    fn exec(&mut self, name: &str, args: &Map<String, Value>, direct: bool) -> (String, Value) {
        self.exec_with(name, args, direct, |tb| Ok(tb.dispatch(name, args)))
            .unwrap_or_else(|e| (format!("錯誤：{e}"), Value::Null))
    }

    pub fn exec_with<F>(
        &mut self,
        name: &str,
        args: &Map<String, Value>,
        direct: bool,
        execute: F,
    ) -> Result<(String, Value), crate::local::ChatError>
    where
        F: FnOnce(&mut Toolbox) -> Result<(String, Value), crate::local::ChatError>,
    {
        let (risk, label, external) = tool_info(name).unwrap_or((GREEN, "", false));
        let key = cache_key(name, args);
        let cache = risk == GREEN;
        let rule = self.rules.get(name).and_then(Value::as_str);
        let mut rejected = if tool_info(name).is_none() {
            Some(format!("錯誤：沒有 {name} 這個工具"))
        } else if rule == Some("deny") {
            Some(ERR_RULE_DENY.into())
        } else if !direct && {
            let n = self.counts.entry(name.into()).or_default();
            *n += 1;
            *n > 6
        } {
            Some(ERR_LOOP.into())
        } else if !direct && self.mode == "readonly" && risk != GREEN {
            Some(ERR_READONLY.into())
        } else if !direct && self.tainted && risk != GREEN {
            Some(ERR_TAINTED.into())
        } else {
            None
        };
        if !direct && rejected.is_none() {
            if let Some(prev) = self.seen.get(&key).filter(|_| cache) {
                return Ok((format!("{REPEAT_NOTE}\n{prev}"), Value::Null));
            }
            let ask =
                rule == Some("ask") || (rule != Some("allow") && self.mode == "ask" && (risk != GREEN || external));
            if ask
                && !self.session_allow.contains(name)
                && !self.preauthorized.as_ref().is_some_and(|(n, a)| n == name && a == args)
            {
                if let Some(cb) = self.confirm.as_mut() {
                    match cb(name, args, risk, label, external) {
                        Decision::Deny => rejected = Some(ERR_DENIED.into()),
                        Decision::Always => {
                            if let Some(save) = &mut self.on_allow {
                                save(name).map_err(|e| crate::local::ChatError::Engine(e.to_string()))?
                            }
                            self.session_allow.insert(name.into());
                        }
                        Decision::Allow => {}
                    }
                }
            }
        }
        let (result, change) = if let Some(err) = rejected {
            (err, Value::Null)
        } else {
            let (result, change) = execute(self)?;
            if !direct {
                if cache {
                    self.seen.insert(key, result.clone());
                } else if risk != GREEN {
                    self.seen.clear();
                }
                if external && !plain_result(name, &result) {
                    self.tainted = true
                }
            }
            (result, change)
        };
        let ok = !result.starts_with("錯誤") && result != ERR_DENIED;
        let undo = if risk == YELLOW {
            if let Some(rest) = result.strip_prefix("已記住 [") {
                Some(rest.trim_end_matches(']').to_string())
            } else if result.starts_with("已設定 r") {
                result["已設定 ".len()..].split('：').next().map(str::to_string)
            } else {
                None
            }
        } else {
            None
        };
        self.log.push(ToolRecord {
            name: name.to_string(),
            args: args.clone(),
            result: result.clone(),
            risk,
            label,
            undo,
            ok,
            by_user: false,
        });
        Ok((result, change))
    }

    pub(crate) fn dispatch(&mut self, name: &str, args: &Map<String, Value>) -> (String, Value) {
        let s = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        match name {
            "mem_search" => {
                let k = args.get("k").and_then(Value::as_i64).filter(|&v| v != 0).unwrap_or(3).clamp(1, 5) as usize;
                let q = if args.contains_key("query") { s("query") } else { s("q") };
                let hits = self.mem_lookup(&q, false, k);
                (recall::render(&hits), Value::Null)
            }
            "mem_save" => {
                let text = s("text").trim().to_string();
                if text.is_empty() {
                    return ("沒有內容，未儲存".into(), Value::Null);
                }
                if let Some(it) = self.memory.iter().find(|it| it.text == text) {
                    return (format!("已記住 [{}]", it.id), Value::Null);
                }
                let kind =
                    Some(s("kind")).filter(|k| MEMORY_KINDS.contains(&k.as_str())).unwrap_or_else(|| "fact".into());
                let item = MemoryItem {
                    id: format!("m{}", self.memory.len() + 1),
                    text: text.clone(),
                    time: self.today(),
                    tags: s("tags").trim().to_string(),
                };
                let change = json!({ "memory": { "id": item.id, "text": text, "time": item.time, "kind": kind, "tags": item.tags } });
                let out = format!("已記住 [{}]", item.id);
                self.memory.push(item);
                (out, change)
            }
            "remind_add" | "remind_list" | "remind_cancel" => {
                let (Some(store), Some(now)) = (self.reminders.as_mut(), self.now) else {
                    return (format!("錯誤：沒有 {name} 這個工具的處理程式"), Value::Null);
                };
                let out = match name {
                    "remind_add" => {
                        if args.contains_key("when") {
                            store.add(&s("text"), &s("when"), &s("repeat"), now)
                        } else {
                            store.add_fields(args, now)
                        }
                    }
                    "remind_list" => store.list_text(),
                    _ => store.cancel(&s("id")),
                };
                let change = if name == "remind_list" { Value::Null } else { json!({ "reminders": store.to_json() }) };
                (out, change)
            }
            "current_time" => (now_result_text(self.clock()), Value::Null),
            "calc" => (calc::calc(&s("expr")), Value::Null),
            "device_status" | "flashlight_set" | "volume_set" => {
                let Some(host) = &self.device else {
                    return (format!("錯誤：這台裝置不支援 {name}"), Value::Null);
                };
                let args_json = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_string());
                let out = (host.run)(name, &args_json);
                (out, json!({ "device": { "name": name } }))
            }
            "kb_search" => {
                let Some(kb) = self.kb.as_mut() else {
                    return (format!("錯誤：沒有 {name} 這個工具"), Value::Null);
                };
                (kb.search(&s("query"), kb::MAX_HITS, &self.context, &s("_title")), Value::Null)
            }
            "web_search" => {
                let mode = Some(s("mode")).filter(|m| !m.is_empty()).unwrap_or_else(|| "standard".into());
                if self.web_local.is_none() && !self.web {
                    return (format!("錯誤：沒有 {name} 這個工具"), Value::Null);
                }
                self.last_query = s("query");
                let out = match self.web_local.as_mut() {
                    Some(ws) => ws.search(&self.last_query, &mode, Some(&mut self.urls)),
                    None => web::global_search().lock().unwrap_or_else(|e| e.into_inner()).search(
                        &self.last_query,
                        &mode,
                        Some(&mut self.urls),
                    ),
                };
                (out, Value::Null)
            }
            "web_fetch" => {
                let page = self.page_local.clone().or_else(|| web::web_host().and_then(|h| h.page.clone()));
                let Some(page) = page.filter(|_| self.page) else {
                    return (format!("錯誤：沒有 {name} 這個工具"), Value::Null);
                };
                let reader = fetch::WebFetch::new(page);
                let start = Instant::now();
                let urls = &self.urls;
                let focus = if self.last_query.is_empty() { &self.context } else { &self.last_query };
                (reader.open(&s("url"), &|u| urls.resolve(u), &|| start.elapsed().as_secs_f64(), focus), Value::Null)
            }
            "mem_write" | "mem_read" | "mem_edit" | "mem_delete" => {
                let Some(files) = self.memfiles.as_mut() else {
                    return (format!("錯誤：沒有 {name} 這個工具"), Value::Null);
                };
                match name {
                    "mem_write" => files.write(&s("title"), &s("content")),
                    "mem_read" => (files.read(&s("titles")), Value::Null),
                    "mem_edit" => files.edit(&s("title"), &s("old"), &s("new")),
                    _ => files.delete(&s("title")),
                }
            }
            _ => (format!("錯誤：沒有 {name} 這個工具"), Value::Null),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard};

    use super::*;
    use crate::grammar::{build_json_dfa, parse_call};
    use crate::protocol::render::{render_system, RenderOptions};

    static HOST_LOCK: Mutex<()> = Mutex::new(());

    struct HostScope {
        _guard: MutexGuard<'static, ()>,
    }

    impl HostScope {
        fn set(host: Option<DeviceHost>) -> Self {
            let guard = HOST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            set_device_host(host);
            Self { _guard: guard }
        }
    }

    impl Drop for HostScope {
        fn drop(&mut self) {
            set_device_host(None);
        }
    }

    fn names_of(specs: &[CallSpec]) -> Vec<String> {
        specs.iter().map(|s| s.name.clone()).collect()
    }

    fn str_vec(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn device_tools_hidden_without_host() {
        let _scope = HostScope::set(None);
        let tb = Toolbox::from_request(&Value::Null, &[]);
        let allowed = str_vec(&["mem_search", "device_status", "flashlight_set", "volume_set"]);
        assert_eq!(names_of(&tb.specs(&allowed, 2)), ["mem_search"]);
        assert!(device_host().is_none());
    }

    #[test]
    fn device_tools_filtered_by_supported_and_protocol() {
        let _scope = HostScope::set(Some(DeviceHost::fixed(
            str_vec(&["device_status", "volume_set"]),
            Arc::new(|_, _| String::new()),
        )));
        let tb = Toolbox::from_request(&Value::Null, &[]);
        let allowed = str_vec(&["mem_search", "device_status", "flashlight_set", "volume_set"]);
        assert_eq!(names_of(&tb.specs(&allowed, 2)), ["mem_search", "device_status", "volume_set"]);
        assert_eq!(names_of(&tb.specs(&allowed, 1)), ["mem_search"]);
    }

    #[test]
    fn device_tool_run_passes_json_args_and_returns_verbatim() {
        let calls: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = calls.clone();
        let _scope = HostScope::set(Some(DeviceHost::fixed(
            str_vec(&DEVICE_TOOLS),
            Arc::new(move |name, args| {
                recorded.lock().unwrap().push((name.to_string(), args.to_string()));
                match name {
                    "volume_set" => "音量已調到 30%".into(),
                    "flashlight_set" => "手電筒已開啟".into(),
                    "device_status" => "電量 80%，沒有在充電".into(),
                    _ => format!("錯誤：沒有 {name} 這個工具"),
                }
            }),
        )));

        let mut tb = Toolbox::from_request(&Value::Null, &[]);
        let args: Map<String, Value> = serde_json::from_value(json!({ "level": 30 })).unwrap();
        let (out, change) = tb.run("volume_set", &args);
        assert_eq!(out, "音量已調到 30%");
        assert_eq!(change, json!({ "device": { "name": "volume_set" } }));

        let fl_args: Map<String, Value> = serde_json::from_value(json!({ "on": true })).unwrap();
        let (fl_out, fl_change) = tb.run("flashlight_set", &fl_args);
        assert_eq!(fl_out, "手電筒已開啟");
        assert_eq!(fl_change, json!({ "device": { "name": "flashlight_set" } }));

        let empty = Map::new();
        let (st_out, st_change) = tb.run("device_status", &empty);
        assert_eq!(st_out, "電量 80%，沒有在充電");
        assert_eq!(st_change, json!({ "device": { "name": "device_status" } }));

        let log = calls.lock().unwrap().clone();
        assert_eq!(
            log,
            vec![
                ("volume_set".into(), r#"{"level":30}"#.into()),
                ("flashlight_set".into(), r#"{"on":true}"#.into()),
                ("device_status".into(), "{}".into()),
            ]
        );
    }

    #[test]
    fn device_tool_run_without_host_returns_error() {
        let _scope = HostScope::set(None);
        let mut tb = Toolbox::from_request(&Value::Null, &[]);
        let args: Map<String, Value> = serde_json::from_value(json!({ "level": 30 })).unwrap();
        assert_eq!(tb.run("volume_set", &args), ("錯誤：這台裝置不支援 volume_set".into(), Value::Null));
        assert_eq!(tb.run("device_status", &Map::new()), ("錯誤：這台裝置不支援 device_status".into(), Value::Null));
        assert_eq!(tb.run("flashlight_set", &Map::new()), ("錯誤：這台裝置不支援 flashlight_set".into(), Value::Null));
    }

    #[test]
    fn device_specs_match_grammar_and_system_prompt() {
        let specs: Vec<CallSpec> = DEVICE_TOOLS.iter().map(|n| spec(n, 2).unwrap()).collect();
        for name in DEVICE_TOOLS {
            assert!(spec(name, 1).is_none());
        }
        assert_eq!(
            specs.iter().map(spec_line).collect::<Vec<_>>(),
            vec![
                "device_status()：查手機的電量、音量、網路、勿擾狀態",
                "flashlight_set(on:bool)：開或關手電筒",
                "volume_set(level?:int,delta?:int)：調媒體音量：level 是調到多少（0 到 100），delta 是加減多少（大聲一點 15、小聲一點 -15）；只給一個",
            ]
        );
        let rendered = render_system(
            None,
            &RenderOptions { tools: specs.iter().map(CallSpec::tool_dict).collect(), ..RenderOptions::default() },
        )
        .unwrap();
        for s in &specs {
            assert!(rendered.contains(&format!("{}\n", spec_line(s))), "渲染結果缺少 {}", s.name);
        }
        let dfa = build_json_dfa(&specs);
        for (raw, expect_name, expect_args) in [
            (r#"{"name":"device_status","arguments":{}}"#, "device_status", json!({})),
            (r#"{"name":"flashlight_set","arguments":{"on":true}}"#, "flashlight_set", json!({ "on": true })),
            (r#"{"name":"volume_set","arguments":{"level":30}}"#, "volume_set", json!({ "level": 30 })),
            (r#"{"name":"volume_set","arguments":{"delta":15}}"#, "volume_set", json!({ "delta": 15 })),
        ] {
            let st = dfa.advance(dfa.initial(), raw.as_bytes()).expect(raw);
            assert!(dfa.accepting(st), "{raw}");
            let (name, args) = parse_call(raw, &specs).expect(raw);
            assert_eq!(name, expect_name);
            assert_eq!(Value::Object(args), expect_args);
        }
    }

    #[test]
    fn toolbox_context_extracts_last_user_message_and_feeds_mem_search() {
        let msgs = vec![
            json!({
                "role": "memory",
                "content": [
                    { "id": "m1", "text": "使用者的開發板是 RK3399，記憶體 2 GB", "time": "2026-11-01", "tags": "開發板" },
                    { "id": "m2", "text": "使用者的另一塊板子是 RK3588，記憶體 8 GB", "time": "2026-11-02", "tags": "開發板" },
                ]
            }),
            json!({ "role": "user", "content": "先前提到的舊問題" }),
            json!({ "role": "assistant", "content": "好的" }),
            json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "我那塊 " },
                    { "type": "image_url", "image_url": { "url": "ignored" } },
                    { "type": "text", "text": "RK3588 板子記憶體多大" }
                ]
            }),
        ];
        let mut tb = Toolbox::from_request(&json!({ "now": "2026-11-24 15:00" }), &msgs);
        assert_eq!(tb.context, "我那塊 RK3588 板子記憶體多大");

        let args: Map<String, Value> = serde_json::from_value(json!({ "query": "開發板 記憶體" })).unwrap();
        let (out, change) = tb.run("mem_search", &args);
        assert_eq!(change, Value::Null);
        assert!(out.starts_with("- m2（3 週前）使用者的另一塊板子是 RK3588"), "{out}");
    }
}
