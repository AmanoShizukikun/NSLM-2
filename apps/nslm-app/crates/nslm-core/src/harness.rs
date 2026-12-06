use crate::{
    compact,
    fetch::UrlLedger,
    grammar::CallSpec,
    local::Delta,
    sessions::{safe_id, SharedStore},
    slash::Route,
    tools::Toolbox,
};
use serde_json::{json, Value};
use std::{collections::BTreeSet, io};

pub const OLD_RESULT: &str = "（之前查過，結果已省略）";
pub type Force = (String, Option<String>);
#[derive(Clone)]
pub struct Conversation {
    store: SharedStore,
    key: String,
    id: String,
    pub compact: Value,
    pub urls: UrlLedger,
    pub allow: BTreeSet<String>,
}
impl Conversation {
    pub fn new(store: SharedStore, id: &str, temp: bool) -> Self {
        let disk = if temp { "" } else { safe_id(id) };
        let key = if disk.is_empty() && !id.is_empty() { format!("~{id}") } else { disk.into() };
        let st = store.lock().unwrap().state(&key);
        Self {
            store,
            key,
            id: disk.into(),
            compact: st["compact"].as_object().cloned().map(Value::Object).unwrap_or_else(|| json!({})),
            urls: UrlLedger::from_json(&st["urls"]),
            allow: st["allow"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect(),
        }
    }
    pub fn save(&self) -> io::Result<()> {
        if self.key.is_empty() {
            return Ok(());
        }
        self.store
            .lock()
            .unwrap()
            .save_state(&self.key, &json!({"compact":self.compact,"allow":self.allow,"urls":self.urls.to_json()}))
    }
    pub fn log(&self, v: Value) -> io::Result<()> {
        self.store.lock().unwrap().append(&self.id, v)
    }
    pub fn view(&self) -> Value {
        json!({"compact":self.compact,"allow":self.allow,"urls":self.urls.to_json()})
    }
    pub fn sync(&mut self, t: &Toolbox) {
        self.urls = t.urls.clone();
        self.allow = t.session_allow.clone();
    }
}

pub struct History {
    pub all: Vec<Value>,
    pub upto: usize,
    pub overflow: usize,
}
fn dialogue(m: &Value) -> bool {
    matches!(m["role"].as_str(), Some("user" | "assistant"))
}

pub fn attach(
    conv: &mut Conversation,
    t: &mut Toolbox,
    body: &Value,
    messages: &mut Vec<Value>,
    emit: &mut dyn FnMut(Delta) -> bool,
) -> io::Result<History> {
    t.attach_harness(conv.urls.clone());
    t.session_allow = conv.allow.clone();

    let mut all: Vec<_> = body["overflow"].as_array().into_iter().flatten().filter(|m| dialogue(m)).cloned().collect();
    let overflow = all.len();
    let raw = body["messages"].as_array().unwrap_or(messages);
    all.extend(raw.iter().take(raw.len().saturating_sub(1)).filter(|m| dialogue(m)).cloned());
    let (folded, _, summary) = compact::split(&all, &conv.compact);
    let upto = folded.len();
    let summary = summary.to_owned();
    if upto == 0 && conv.compact.as_object().is_some_and(|s| !s.is_empty()) {
        conv.compact = json!({});
        conv.save()?;
        emit(Delta::Compact(json!({"reset":true})));
    }
    if upto > 0 {
        let mut skip = upto.saturating_sub(overflow);
        messages.retain(|m| {
            if skip > 0 && dialogue(m) {
                skip -= 1;
                false
            } else {
                true
            }
        });
        let today = t
            .now
            .map(|w| crate::reminders::iso(w)[..10].to_string())
            .unwrap_or_else(|| chrono::Local::now().format("%Y-%m-%d").to_string());
        let item = compact::memory_item(&summary, &today);
        if let Some(items) =
            messages.iter_mut().find(|m| m["role"] == "memory").and_then(|m| m["content"].as_array_mut())
        {
            items.insert(0, item)
        } else {
            messages.insert(0, json!({"role":"memory","content":[item]}))
        }
    }
    let mut permits = conv.clone();
    t.on_allow = Some(Box::new(move |name| {
        permits.allow.insert(name.into());
        permits.save()?;
        permits.log(json!({"kind":"permit","tool":name}))
    }));
    Ok(History { all, upto, overflow })
}

pub fn apply_route(rt: &Route, specs: &[CallSpec], t: &mut Toolbox, messages: &mut Vec<Value>) -> Option<Force> {
    let i = messages.len() - 1;
    let spec = specs.iter().find(|s| s.name == rt.name);
    messages[i]["content"] = json!(rt.message);
    if rt.kind == "force" {
        return Some((rt.name.clone(), None));
    }
    let mut args = serde_json::Map::new();
    for a in &spec?.args {
        if let Some(v) = rt.args.get(&a.name) {
            args.insert(a.name.clone(), v.clone());
        }
    }
    let raw = json!({"name":rt.name,"arguments":args}).to_string();
    t.preauthorized = Some((rt.name.clone(), rt.args.clone()));
    Some((rt.name.clone(), Some(raw)))
}
pub fn do_compact(
    hist: &History,
    conv: &mut Conversation,
    keep: usize,
    focus: &str,
    manual: bool,
    results: &[String],
) -> io::Result<Option<Value>> {
    let live = &hist.all[hist.upto..];
    let n = compact::cut_point(live, keep);
    if n == 0 {
        return Ok(None);
    }
    let summary = compact::extractive(&live[..n], conv.compact["summary"].as_str().unwrap_or(""), focus, results);
    let upto = hist.upto + n;
    conv.compact = compact::new_state(&hist.all, upto, &summary);
    conv.save()?;
    conv.log(json!({"kind":"compact","folded":n,"upto":upto,"summary":summary,"manual":manual}))?;
    Ok(Some(json!({"folded":n,"upto":upto,"summary":summary,"manual":manual})))
}
pub fn should_compact(tokens: usize, max_len: usize, setting: i64, turns: usize, window: usize) -> Option<usize> {
    let limit = compact::limit_tokens(max_len, setting)?;
    if tokens > limit {
        Some(2)
    } else if window > 0 && turns >= window {
        Some(2.max(window / 2))
    } else {
        None
    }
}
pub fn setting(body: &Value) -> i64 {
    let v = &body["options"]["autocompact"];
    v.as_i64().or_else(|| v.as_str()?.trim().parse().ok()).unwrap_or(0)
}
pub fn command(
    rt: &Route,
    conv: &mut Conversation,
    h: &History,
    setting: i64,
    max_len: usize,
) -> io::Result<(String, Vec<Delta>)> {
    let mut events = vec![];
    let text = match rt.name.as_str() {
        "autocompact" if rt.rest.trim().is_empty() => compact::describe_setting(setting, max_len),
        "autocompact" => {
            if let Some(n) = compact::parse_setting(&rt.rest) {
                events.push(Delta::Setting(json!({"key":"autocompact","value":n})));
                compact::describe_setting(n, max_len)
            } else {
                "看不懂這個設定。用法：/autocompact 3000（超過 3000 token 就整理）、/autocompact 關、/autocompact 預設"
                    .into()
            }
        }
        "compact" => {
            if let Some(ev) = do_compact(h, conv, 1, &rt.rest, true, &[])? {
                let s =
                    format!("已整理 {} 則較早的訊息。\n摘要：{}", ev["folded"], ev["summary"].as_str().unwrap_or(""));
                events.push(Delta::Compact(ev));
                s
            } else {
                "對話還很短，沒有需要整理的。".into()
            }
        }
        _ => return Err(io::Error::other("不認得的指令")),
    };
    Ok((text, events))
}
#[derive(serde::Serialize)]
pub struct TurnStats<'a> {
    pub context_tokens: usize,
    pub gen_tokens: usize,
    pub think_tokens: usize,
    pub stop_reason: &'a str,
}
pub fn finish(
    body: &Value,
    conv: &mut Conversation,
    h: &mut History,
    t: &Toolbox,
    user: &str,
    out: &crate::local::ChatOutcome,
    stats: TurnStats<'_>,
    emit: &mut dyn FnMut(Delta) -> bool,
) -> io::Result<()> {
    conv.sync(t);
    let records: Vec<_> = t
        .log
        .iter()
        .map(|r| {
            let mut record = json!({
                "name": r.name, "args": r.args, "risk": r.risk, "ok": r.ok,
                "result": r.result.chars().take(400).collect::<String>(),
            });
            if r.by_user {
                record["by_user"] = true.into();
            }
            record
        })
        .collect();
    let mut journal_stats = json!(&stats);
    journal_stats["passes"] = out.passes.into();
    conv.log(
        json!({"kind":"turn","user":user,"think":out.reasoning,"reply":out.content,"tools":records,"model":out.model,
        "stats":journal_stats}),
    )?;
    conv.save()?;
    if let Some(last) = body["messages"].as_array().and_then(|a| a.last()).filter(|m| m["role"] == "user") {
        h.all.push(last.clone());
        h.all.push(json!({"role":"assistant","content":out.content}));
    }
    let turns = h.all[h.upto..].iter().filter(|m| m["role"] == "user").count();
    let window =
        body["options"]["history_turns"].as_u64().or_else(|| body["history_turns"].as_u64()).unwrap_or(12) as usize;
    if let Some(keep) = should_compact(stats.context_tokens, out.n_ctx.unwrap_or(0), setting(body), turns, window) {
        let results = records.iter().filter_map(|r| r["result"].as_str().map(str::to_owned)).collect::<Vec<_>>();
        if let Some(ev) = do_compact(h, conv, keep, "", false, &results)? {
            emit(Delta::Compact(ev));
        }
    }
    Ok(())
}
#[derive(Default)]
pub(crate) struct ToolHistory {
    scope: String,
    turns: std::collections::HashMap<[u8; 32], Vec<Value>>,
}
impl ToolHistory {
    pub fn restore(&mut self, scope: String, history: &History, messages: &mut Vec<Value>) -> sha2::Sha256 {
        use sha2::{Digest, Sha256};
        if self.scope != scope {
            self.scope = scope;
            self.turns.clear();
        }
        let mut digest = Sha256::new();
        let mut live = std::collections::HashMap::new();
        let mut keys = Vec::new();
        for (i, m) in history.all.iter().enumerate() {
            Self::hash_message(&mut digest, m);
            if i >= history.upto.max(history.overflow) {
                let key = digest.clone().finalize().into();
                keys.push(key);
                if let Some(turn) = self.turns.remove(&key) {
                    live.insert(key, turn);
                }
            }
        }
        self.turns = live;
        let mut keys = keys.into_iter();
        let last = messages.pop().unwrap();
        *messages = messages
            .drain(..)
            .flat_map(|m| {
                if dialogue(&m) {
                    if let Some(turn) = keys.next().and_then(|k| self.turns.get(&k)) {
                        return turn.clone();
                    }
                }
                vec![m]
            })
            .collect();
        messages.push(last);
        digest
    }
    fn hash_message(digest: &mut sha2::Sha256, m: &Value) {
        use sha2::Digest;
        digest.update(json!([m["role"], m["content"]]).to_string().as_bytes());
        digest.update([0]);
    }
    pub fn remember(&mut self, mut digest: sha2::Sha256, user: &Value, reply: &str, turn: Vec<Value>) {
        use sha2::Digest;
        if user["role"] != "user" || !turn.iter().any(|m| m["tool_calls"].as_array().is_some_and(|a| !a.is_empty())) {
            return;
        }
        Self::hash_message(&mut digest, user);
        Self::hash_message(&mut digest, &json!({"role":"assistant","content":reply}));
        self.turns.insert(digest.finalize().into(), turn);
    }
}
