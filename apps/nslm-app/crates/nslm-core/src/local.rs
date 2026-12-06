use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::engine::{self, Engine, EngineError};
use crate::grammar::{CallSpec, Matcher, Vocab};
use crate::guard::{post_check, pre_check, Card};
use crate::mention;
use crate::protocol::parser::{Event, StreamParser, DONE};
use crate::protocol::render::{esc, render_conversation, render_message, MessageOptions, RenderOptions, THINK_EFFORTS};
use crate::protocol::{py_str, py_strip, tokens, truthy};
use crate::recall::Recall;
use crate::reminders;
use crate::sampling::{sample_masked, sample_next, GenConfig, NumpyRng};
use crate::tokenizer::Tokenizer;
use crate::tools::{ConfirmFn, Toolbox, DEFAULT_TOOLS};
use crate::turn::{tool_matcher, TurnConfig, TurnEvent, TurnFsm};
use crate::fetch::PageFetch;
use crate::web::WebFetch;
use crate::{
    harness::{self, Conversation, Force, History},
    sessions::SharedStore,
    slash,
};

pub const MAX_RESULT_TOKENS: usize = 64;
pub const MAX_RESULT_TOKENS_V2: usize = 96;
pub const TOOL_ROUNDS: usize = 6;

pub const DEFAULT_MAX_TOKENS: usize = 320;
pub const EFFORTS: [(&str, usize); 4] = [("low", 64), ("mid", 128), ("high", 256), ("max", 512)];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChatError {
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    ContextFull(String),
    #[error("{0}")]
    Engine(String),
    #[error("{0}")]
    Render(String),
}

impl From<std::io::Error> for ChatError {
    fn from(e: std::io::Error) -> Self {
        Self::Engine(e.to_string())
    }
}

impl From<EngineError> for ChatError {
    fn from(e: EngineError) -> Self {
        match e {
            EngineError::ContextFull { .. } => ChatError::ContextFull(e.to_string()),
            EngineError::Other(m) => ChatError::Engine(m),
        }
    }
}

fn bad<T>(msg: impl Into<String>) -> Result<T, ChatError> {
    Err(ChatError::BadRequest(msg.into()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
    ToolStart(Value),
    Tool(Value),
    ConfirmTool(Value),
    Compact(Value),
    Setting(Value),
}

impl Delta {
    pub fn to_json(&self) -> Value {
        match self {
            Delta::Content(t) => json!({ "content": t }),
            Delta::Reasoning(t) => json!({ "reasoning_content": t }),
            Delta::ToolStart(v) => json!({ "nslm_tool_start": v }),
            Delta::Tool(v) => json!({ "nslm_tool": v }),
            Delta::Compact(v) => json!({"nslm_compact":v}),
            Delta::Setting(v) => json!({"nslm_setting":v}),
            Delta::ConfirmTool(v) => json!({ "nslm_confirm": v }),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt: usize,
    pub reused: usize,
    pub completion: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timings {
    pub prompt_ms: f64,
    pub predicted_ms: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatOutcome {
    pub passes: usize,
    pub forced: Option<String>,
    pub slash: Option<&'static str>,
    pub content: String,
    pub reasoning: String,
    pub finish: &'static str,
    pub guard: Option<&'static str>,
    pub model: String,
    pub n_ctx: Option<usize>,
    pub ctx_parts: Option<(usize, usize)>,
    pub usage: Usage,
    pub timings: Timings,
    pub tool_calls: Vec<Value>,
}

impl ChatOutcome {
    fn immediate(content: String, model: &str, finish: &'static str) -> Self {
        Self {
            passes: 0, forced: None, slash: None, content, reasoning: String::new(), finish,
            guard: None, model: model.into(), n_ctx: None, ctx_parts: None,
            usage: Usage::default(), timings: Timings::default(), tool_calls: Vec::new(),
        }
    }

    pub fn summary_json(&self) -> Value {
        let n = self.usage.completion;
        let per_second = if n > 0 {
            ((n as f64 / (self.timings.predicted_ms / 1e3).max(1e-6)) * 100.0).round() / 100.0
        } else {
            0.0
        };
        json!({
            "usage": { "prompt_tokens": self.usage.prompt, "completion_tokens": n, "total_tokens": self.usage.prompt + n },
            "timings": { "prompt_n": self.usage.prompt.saturating_sub(self.usage.reused), "prompt_ms": (self.timings.prompt_ms * 10.0).round() / 10.0,
                         "predicted_n": n, "predicted_ms": (self.timings.predicted_ms * 10.0).round() / 10.0,
                         "predicted_per_second": per_second, "cache_n": self.usage.reused },
            "nslm": { "passes":self.passes,"forced":self.forced,"slash":self.slash,"guard": self.guard, "n_ctx": self.n_ctx,
                      "ctx_parts": self.ctx_parts.map(|(system, memory)| json!({ "system": system, "memory": memory })) },
        })
    }
}

pub struct LocalChat<E: Engine> {
    history: harness::ToolHistory,
    pub sessions: SharedStore,
    pub cancelled: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    pub engine: E,
    pub tok: Tokenizer,
    pub model: String,
    pub effort_model: bool,
    pub tools: Vec<String>,
    pub tool_protocol: u32,
    pub tool_think: bool,
    pub tool_reflect: bool,
    pub web_override: Option<WebFetch>,
    pub page_override: Option<PageFetch>,
    cache: Vec<u32>,
    last_reused: usize,
    vocab: Option<Arc<Vocab>>,
    matchers: Vec<(Vec<String>, Arc<Matcher>)>,
}

struct Pass {
    history: Vec<Value>,
    generated: usize,
    think_tokens: usize,
    text: String,
    reasoning: String,
    finish: &'static str,
    calls: Vec<Value>,
    tail: Vec<u32>,
    stopped: bool,
}

struct Turn<'a> {
    system: Option<String>,
    opts: RenderOptions,
    messages: Vec<Value>,
    gen: &'a GenConfig,
}

impl<E: Engine> LocalChat<E> {
    pub fn new(engine: E, tok: Tokenizer, model: impl Into<String>, effort_model: bool) -> Self {
        Self {
            history: Default::default(),
            sessions: Default::default(),
            cancelled: None,
            engine,
            tok,
            model: model.into(),
            effort_model,
            tools: DEFAULT_TOOLS.iter().map(|s| s.to_string()).collect(),
            tool_protocol: 1,
            tool_think: false,
            tool_reflect: false,
            web_override: None,
            page_override: None,
            cache: Vec::new(),
            last_reused: 0,
            vocab: None,
            matchers: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.history = Default::default();
        self.cache.clear();
        self.engine.reset();
    }

    fn render_ids(&self, turn: &Turn, messages: &[Value], add_generation_prompt: bool) -> Result<Vec<u32>, ChatError> {
        let mut all = Vec::with_capacity(messages.len() + 1);
        if let Some(s) = turn.system.as_ref().filter(|s| !s.is_empty()) {
            all.push(json!({ "role": "system", "content": s }));
        }
        all.extend_from_slice(messages);
        let opts = RenderOptions { add_generation_prompt, ..turn.opts.clone() };
        let text = render_conversation(&all, &opts).map_err(|e| ChatError::Render(e.to_string()))?;
        Ok(self.tok.encode(&text))
    }

    fn fit_history(
        &self,
        turn: &Turn,
        messages: &mut Vec<Value>,
        ids: &mut Vec<u32>,
        reserve: usize,
    ) -> Result<(), ChatError> {
        let limit = self.engine.max_len();
        while ids.len().saturating_add(reserve) > limit {
            let end = messages.len() - 1;
            let Some(first) =
                messages[..end].iter().position(|m| matches!(m["role"].as_str(), Some("assistant" | "user")))
            else {
                return Err(ChatError::ContextFull(format!(
                    "上下文放不下這一輪：目前 {}＋需要 {reserve} > {limit}",
                    ids.len()
                )));
            };
            let stop = messages[first + 1..end].iter().position(|m| m["role"] == "user").map_or(end, |i| first + 1 + i);
            let last =
                messages[first..stop].iter().rposition(|m| m["role"] == "assistant").map_or(first, |i| first + i);
            messages.drain(first..=last);
            *ids = self.render_ids(turn, messages, true)?;
        }
        Ok(())
    }

    fn prime(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        let mut n = 0;
        while n < ids.len().min(self.cache.len()) && ids[n] == self.cache[n] {
            n += 1;
        }
        if n == ids.len() {
            n = n.saturating_sub(1);
        }
        self.last_reused = 0;
        if n < self.cache.len() {
            if n > 0 && self.engine.can_truncate() {
                self.engine.truncate(n)?;
                self.cache.truncate(n);
            } else {
                self.engine.reset();
                self.cache.clear();
                n = 0;
            }
        }
        self.last_reused = n;
        let logits = engine::feed(&mut self.engine, &ids[n..])?;
        self.cache = ids.to_vec();
        Ok(logits)
    }

    fn vocab(&mut self) -> Result<Arc<Vocab>, ChatError> {
        if self.vocab.is_none() {
            let v = Vocab::from_tokenizer_json(&self.tok.to_json()).map_err(ChatError::Render)?;
            self.vocab = Some(Arc::new(v));
        }
        Ok(self.vocab.clone().expect("剛建好"))
    }

    fn matcher(&mut self, specs: &[CallSpec]) -> Option<Arc<Matcher>> {
        let key: Vec<String> = specs.iter().map(|s| format!("{:?}", s)).collect();
        if let Some((_, m)) = self.matchers.iter().find(|(k, _)| *k == key) {
            return Some(m.clone());
        }
        let m = tool_matcher(specs)?;
        if self.matchers.len() >= 8 {
            self.matchers.remove(0);
        }
        self.matchers.push((key, m.clone()));
        Some(m)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_tools(
        &mut self,
        first_logits: Vec<f32>,
        prefilled: &[u32],
        cfg: TurnConfig,
        mut raw: Option<&str>,
        toolbox: &mut Toolbox,
        gen: &GenConfig,
        rng: &mut NumpyRng,
        emit: &mut dyn FnMut(Delta) -> bool,
        t_first: &mut Option<Instant>,
    ) -> Result<Pass, ChatError> {
        let vocab = self.vocab()?;
        let matcher = self.matcher(&cfg.tools);
        let mut fsm = TurnFsm::new(&vocab, cfg, matcher, prefilled).map_err(|e| ChatError::Render(e.to_string()))?;
        let mut logits: Option<Vec<f32>> = Some(first_logits);
        let mut pending: Vec<u32> = Vec::new();
        let mut recent: Vec<u32> = Vec::new();
        let mut content = String::new();
        let mut tool_records: Vec<Value> = Vec::new();
        let mut history = Vec::new();
        let mut stopped = false;
        let mut context_full = false;
        fn deliver(
            evs: Vec<TurnEvent>,
            emit: &mut dyn FnMut(Delta) -> bool,
            t_first: &mut Option<Instant>,
            content: &mut String,
        ) -> bool {
            for ev in evs {
                t_first.get_or_insert_with(Instant::now);
                let go = match ev {
                    TurnEvent::Text(t) => {
                        content.push_str(&t);
                        emit(Delta::Content(t))
                    }
                    TurnEvent::Think(t) => emit(Delta::Reasoning(t)),
                    TurnEvent::ToolCall(v) => emit(Delta::ToolStart(json!({ "name": v["name"], "args": v["args"] }))),
                    _ => true,
                };
                if !go {
                    return false;
                }
            }
            true
        }
        macro_rules! put {
            ($tid:expr, $forced:expr) => {{
                let tid: u32 = $tid;
                pending.push(tid);
                let evs = fsm.push(tid, true, true, $forced).map_err(|e| ChatError::Render(e.to_string()))?;
                deliver(evs, &mut *emit, &mut *t_first, &mut content)
            }};
        }
        while !fsm.done() {
            if self.cancelled.as_ref().is_some_and(|stop| stop()) {
                stopped = true;
                break;
            }
            if fsm.waiting_tool() {
                let call = fsm.tool_calls.last().cloned().unwrap_or(Value::Null);
                let name = call["name"].as_str().unwrap_or("").to_string();
                let args = TurnFsm::args_map(&call);
                let (result, change) = toolbox.exec_with(&name, &args, false, |tb| Ok(tb.dispatch(&name, &args)))?;
                let limit = crate::tools::result_limit(&name)
                    .unwrap_or(if self.tool_protocol >= 2 { MAX_RESULT_TOKENS_V2 } else { MAX_RESULT_TOKENS });
                let mut fitted = fit_tool_result(&result, |t| self.tok.encode(t).len(), limit);
                let mut ids = self.tok.encode(&esc(&fitted));
                if self.cache.len() + pending.len() + ids.len() + 1 + 8 >= self.engine.max_len() {
                    fitted = harness::OLD_RESULT.into();
                    ids = self.tok.encode(&esc(&fitted))
                }
                history.push(json!({"raw":call["raw"],"result":fitted}));
                pending.extend(ids);
                pending.push(tokens::TOOL_END);
                fsm.feed_tool_result();
                if result.starts_with(crate::tools::REPEAT_NOTE) {
                    fsm.close_tools();
                }
                let mut rec = json!({ "name": name, "args": call["args"].clone(), "result": result });
                if let (Some(o), Some(c)) = (rec.as_object_mut(), change.as_object()) {
                    o.extend(c.clone());
                }
                rec["ok"] = json!(!result.starts_with("錯誤") && result != crate::tools::ERR_DENIED);
                tool_records.push(rec.clone());
                t_first.get_or_insert_with(Instant::now);
                if !emit(Delta::Tool(rec)) {
                    stopped = true;
                    break;
                }
                logits = None;
                continue;
            }
            if fsm.phase == crate::turn::Phase::Dsl {
                if let Some(text) = raw.take() {
                    for tid in self.tok.encode(text) {
                        put!(tid, true);
                    }
                    logits = None;
                    continue;
                }
            }
            if let Some(tid) = fsm.forced() {
                if !put!(tid, true) {
                    stopped = true;
                    break;
                }
                logits = None;
                continue;
            }
            let fb = fsm.forced_bytes();
            let ids: Vec<u32> = if fb.is_empty() {
                Vec::new()
            } else {
                let mut v = match complete_text(&fb) {
                    Some(text) => self.tok.encode(text),
                    None => vocab.encode_bytes(&fb).map_err(ChatError::Render)?,
                };
                v.pop();
                v
            };
            let mut n_put = 0;
            for &t in &ids {
                if !fsm.allowed().get(t as usize).copied().unwrap_or(false) {
                    break;
                }
                if !put!(t, true) {
                    stopped = true;
                    break;
                }
                n_put += 1;
            }
            if stopped {
                break;
            }
            if !ids.is_empty() && n_put < ids.len() {
                let rest = fsm.forced_bytes();
                let mut bytes = vocab.encode_bytes(complete_text(&rest).unwrap_or("").as_bytes()).map_err(ChatError::Render)?;
                bytes.pop();
                for t in bytes {
                    put!(t, true);
                    n_put += 1;
                }
            }
            if n_put > 0 {
                logits = None;
                continue;
            }
            let l = match logits.take() {
                Some(l) => l,
                None => match engine::feed(&mut self.engine, &pending) {
                    Ok(l) => {
                        self.cache.extend(pending.drain(..));
                        l
                    }
                    Err(EngineError::ContextFull { .. }) => {
                        context_full = true;
                        break;
                    }
                    Err(e) => return Err(e.into()),
                },
            };
            let mask = fsm.allowed();
            let free = fsm.free_text();
            let window = &recent[recent.len().saturating_sub(gen.repetition_window)..];
            let tid = sample_masked(&l, rng, gen, if free { window } else { &[] }, &mask);
            if free && tid >= 64 {
                recent.push(tid);
            }
            if !put!(tid, false) {
                stopped = true;
                break;
            }
        }
        for (i, tc) in fsm.tool_calls.iter().enumerate() {
            if let Some(note) = tc.get("think").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                if let Some(obj) = tool_records.get_mut(i).and_then(Value::as_object_mut) {
                    obj.insert("think".into(), Value::String(note.to_string()));
                }
            }
        }
        let finish = if stopped {
            "stop"
        } else if context_full || fsm.stop_reason == "length" || !fsm.done() {
            "length"
        } else {
            "stop"
        };
        Ok(Pass {
            history,
            generated: fsm.gen_count,
            think_tokens: fsm.think_tokens(),
            text: content,
            reasoning: fsm.reasoning(),
            finish,
            calls: tool_records,
            tail: pending,
            stopped,
        })
    }

    pub fn complete(
        &mut self,
        body: &Value,
        cards: &Map<String, Value>,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatOutcome, ChatError> {
        self.complete_with_confirm(body, cards, None, emit)
    }

    pub fn complete_with_confirm(
        &mut self,
        body: &Value,
        cards: &Map<String, Value>,
        confirm: Option<ConfirmFn>,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatOutcome, ChatError> {
        let Some(msgs) = body.get("messages").and_then(Value::as_array).filter(|a| !a.is_empty()) else {
            return bad("messages 要是非空的陣列");
        };
        let mut system: Option<String> = None;
        let mut rest: Vec<Value> = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            let content = m.get("content");
            match m.as_object().and_then(|o| o.get("role")).and_then(Value::as_str) {
                Some("system") => {
                    let prefix = system.filter(|s| !s.is_empty()).map_or_else(String::new, |s| s + "\n");
                    system = Some(prefix + &text_of(content));
                }
                Some(role @ ("memory" | "scene" | "event")) => {
                    rest.push(json!({ "role": role, "content": content.cloned().unwrap_or(Value::Null) }))
                }
                Some(role @ ("user" | "assistant")) => {
                    let mut msg = json!({"role":role,"content":text_of(content)});
                    if role == "assistant" {
                        if let Some(calls) = m["tool_calls"].as_array() {
                            msg["tool_calls"] = json!(calls
                                .iter()
                                .filter(|c| c["raw"].is_string())
                                .map(|c| json!({"raw":c["raw"],"result":c["result"]}))
                                .collect::<Vec<_>>());
                        }
                    }
                    rest.push(msg);
                }
                _ => return bad(format!("messages[{i}] 的 role 不支援")),
            }
        }
        if !matches!(rest.last().and_then(|m| m["role"].as_str()), Some("user" | "event")) {
            return bad("最後一則訊息要是 user");
        }
        let last_is_user = rest.last().and_then(|m| m["role"].as_str()) == Some("user");
        let persona = persona_of(cards, body.get("persona"))?;
        let empty = Map::new();
        let kw = body.get("chat_template_kwargs").and_then(Value::as_object).unwrap_or(&empty);
        let opts_obj = body.get("options").and_then(Value::as_object);
        let flag = |key: &str| body.get(key).or_else(|| kw.get(key)).is_some_and(truthy);
        let user_think = flag("enable_thinking");
        let adult = flag("enable_adult") || opts_obj.and_then(|o| o.get("adult")).is_some_and(truthy);
        let temp = opts_obj.and_then(|o| o.get("temp")).or_else(|| body.get("temp")).is_some_and(truthy);
        let tools_on = tools_enabled(body);
        let think = user_think || (tools_on && self.tool_think);
        let user_text = rest[rest.len() - 1]["content"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| py_str(&rest[rest.len() - 1]["content"]));
        let stops = stops_of(body);
        let history_user: Vec<String> = rest[..rest.len() - 1]
            .iter()
            .filter(|m| m["role"] == "user")
            .map(|m| m["content"].as_str().unwrap_or("").to_string())
            .collect();
        let t0 = Instant::now();
        let mut t_first: Option<Instant> = None;
        let requested_model = body.get("model").filter(|v| truthy(v)).map(py_str);

        if let Some(hit) = pre_check(Some(&user_text), &history_user, persona.as_ref()) {
            emit(Delta::Content(hit.text.clone()));
            let elapsed = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(ChatOutcome {
                passes: 0,
                forced: None,
                slash: None,
                content: hit.text,
                reasoning: String::new(),
                finish: "stop",
                guard: Some(hit.kind),
                model: requested_model.unwrap_or_else(|| self.model.clone()),
                n_ctx: None,
                ctx_parts: None,
                usage: Usage::default(),
                timings: Timings { prompt_ms: elapsed, predicted_ms: 0.0 },
                tool_calls: Vec::new(),
            });
        }

        if let Some(name) = &requested_model {
            if *name != self.model {
                return bad(format!("沒有模型 {}（這台有：{}）", py_repr(name), self.model));
            }
        }

        let mut toolbox = Toolbox::from_request(body, &rest);
        let scene_clock = toolbox.now;
        apply_web_override(&mut toolbox, body, self.web_override.as_ref(), self.page_override.as_ref());
        toolbox.confirm = confirm;
        toolbox.begin_turn(&user_text);
        let conv_id = body.get("conv_id").and_then(Value::as_str).unwrap_or("");
        let card_id = body.get("card_id").and_then(Value::as_str).unwrap_or("");
        let archive = if temp {
            &[][..]
        } else {
            body.get("archive").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
        };
        let mut conv = Conversation::new(self.sessions.clone(), conv_id, temp);
        let mut history = harness::attach(&mut conv, &mut toolbox, body, &mut rest, emit)?;
        let index = if tools_on { toolbox.memory_index() } else { String::new() };
        if !index.is_empty() {
            let item = json!({"id": "idx", "source": "記憶檔", "time": "", "text": index});
            match rest.iter_mut().find(|m| m["role"] == "memory").and_then(|m| m["content"].as_array_mut()) {
                Some(items) => items.push(item),
                None => rest.insert(0, json!({"role": "memory", "content": index})),
            }
        }
        let specs =if tools_on { toolbox.specs(&self.tools, self.tool_protocol) } else { vec![] };
        let model_specs = if self.tool_protocol >= 2 { specs.as_slice() } else { &[] };
        let known = toolbox.known();
        let mut force = None;
        let mut slash_kind = None;
        if last_is_user {
            if let Some(rt) =
                slash::route(&user_text, &toolbox.available(toolbox.enabled.as_deref()), &known, model_specs, tools_on)
            {
                if matches!(rt.kind, "force" | "call") {
                    force = harness::apply_route(&rt, model_specs, &mut toolbox, &mut rest);
                    slash_kind = Some("call");
                } else {
                    return direct_response(
                        rt,
                        &user_text,
                        body,
                        &self.model,
                        self.engine.max_len(),
                        &mut toolbox,
                        &mut conv,
                        &history,
                        emit,
                    );
                }
            }
        }
        let user_text = rest.last().and_then(|m| m["content"].as_str()).unwrap_or("").to_owned();
        toolbox.context = user_text.clone();
        let overflow = &history.all[..history.overflow.max(history.upto)];
        toolbox.recall = Some(Recall::new(overflow, archive, card_id, adult, conv_id));
        let titles: Vec<String> = toolbox.kb.as_ref().map_or_else(Vec::new, |kb| kb.titles());
        let hist_end = rest.len() - 1;
        for m in &mut rest[..hist_end] {
            if m.get("role").and_then(Value::as_str) == Some("user") {
                if let Some(s) = m.get("content").and_then(Value::as_str) {
                    let canonical = slash::canonical(s, &known);
                    m["content"] = json!(canonical);
                    let s = canonical.as_str();
                    if s.contains('@') || s.contains('＠') {
                        let stripped = mention::strip(s, &titles);
                        if !stripped.is_empty() {
                            m["content"] = Value::String(stripped);
                        }
                    }
                }
            }
        }
        let mut prefetch_calls: Vec<Value> = Vec::new();
        if last_is_user {
            let parsed = parsed_mention(&user_text, &titles, tools_on);
            if !parsed.error.is_empty() {
                emit(Delta::Content(parsed.error.clone()));
                return Ok(ChatOutcome {
                    passes: 0,
                    forced: None,
                    slash: None,
                    content: parsed.error,
                    reasoning: String::new(),
                    finish: "mention",
                    guard: None,
                    model: requested_model.unwrap_or_else(|| self.model.clone()),
                    n_ctx: None,
                    ctx_parts: None,
                    usage: Usage::default(),
                    timings: Timings { prompt_ms: t0.elapsed().as_secs_f64() * 1e3, predicted_ms: 0.0 },
                    tool_calls: Vec::new(),
                });
            }
            if !parsed.mentions.is_empty() {
                let enabled = toolbox.enabled.clone();
                let res = mention::resolve(&parsed.mentions, &mut toolbox, &parsed.rest, enabled.as_deref());
                if !res.error.is_empty() {
                    emit(Delta::Content(res.error.clone()));
                    return Ok(ChatOutcome {
                        passes: 0,
                        forced: None,
                        slash: None,
                        content: res.error,
                        reasoning: String::new(),
                        finish: "mention",
                        guard: None,
                        model: requested_model.unwrap_or_else(|| self.model.clone()),
                        n_ctx: None,
                        ctx_parts: None,
                        usage: Usage::default(),
                        timings: Timings { prompt_ms: t0.elapsed().as_secs_f64() * 1e3, predicted_ms: 0.0 },
                        tool_calls: Vec::new(),
                    });
                }
                for rec in &toolbox.log {
                    if rec.by_user {
                        let ev = json!({
                            "name": rec.name,
                            "args": Value::Object(rec.args.clone()),
                            "result": rec.result,
                            "by_user": true,"ok":rec.ok,
                        });
                        prefetch_calls.push(ev.clone());
                        if !emit(Delta::Tool(ev)) {
                            return Ok(ChatOutcome {
                                passes: 0,
                                forced: None,
                                slash: None,
                                content: String::new(),
                                reasoning: String::new(),
                                finish: "stop",
                                guard: None,
                                model: requested_model.unwrap_or_else(|| self.model.clone()),
                                n_ctx: None,
                                ctx_parts: None,
                                usage: Usage::default(),
                                timings: Timings { prompt_ms: t0.elapsed().as_secs_f64() * 1e3, predicted_ms: 0.0 },
                                tool_calls: prefetch_calls,
                            });
                        }
                    }
                }
                let last_idx = rest.len() - 1;
                rest[last_idx]["content"] = Value::String(parsed.rest);
                let today = today_iso(toolbox.now);
                let mem_items = format_memory_items(&res.items, &today);
                if !mem_items.is_empty() {
                    let at = rest.len() - 1;
                    rest.insert(at, json!({ "role": "memory", "content": mem_items }));
                }
                for s in res.scene {
                    let at = rest.len() - 1;
                    rest.insert(at, json!({ "role": "scene", "content": s }));
                }
            }
        }
        if tools_on {
            show_digits_in_user_messages(&mut rest);
        }

        let n_ctx = self.engine.max_len();
        let mut gen = gen_config(body, n_ctx)?;
        let effort = effort_key(
            ["effort", "think_effort"]
                .iter()
                .filter_map(|k| body.get(*k))
                .chain(opts_obj.and_then(|o| o.get("effort")))
                .chain(kw.get("think_effort"))
                .find(|v| truthy(v)),
        );
        let think_effort = (user_think && self.effort_model).then(|| if effort.is_empty() { "mid" } else { effort });
        if think
            && (tools_on || think_effort.is_some() || !effort.is_empty())
            && body.get("max_think_tokens").map_or(true, Value::is_null)
        {
            let key = if effort.is_empty() { "mid" } else { effort };
            gen.max_think_tokens =
                EFFORTS.iter().find(|(k, _)| *k == key).map_or(gen.max_think_tokens, |(_, cap)| *cap);
        }
        if tools_on && self.tool_think && self.tool_protocol == 2 {
            gen.max_think_tokens = gen.max_think_tokens.max(256);
        }
        let reply_budget = gen.max_new_tokens;
        if think {
            gen.max_new_tokens = n_ctx.min(gen.max_new_tokens + gen.max_think_tokens);
        }
        let can_ask_clock = tools_on
            && crate::tools::TIME_TOOLS.iter().any(|t| {
                self.tools.iter().any(|n| n == t)
                    && toolbox.has_tool(t)
                    && toolbox.enabled.as_ref().map_or(true, |ns| ns.iter().any(|n| n == t))
            });
        if let Some(now) = scene_clock {
            let reminder = tools_on && self.tools.iter().any(|n| n == "remind_add");
            let previous = history_user.last().map(String::as_str).unwrap_or("");
            if can_ask_clock {
                let start = rest[..rest.len() - 1]
                    .iter()
                    .rposition(|m| matches!(m["role"].as_str(), Some("assistant" | "user")))
                    .map_or(0, |i| i + 1);
                let iso = crate::tools::tool_now_text(now);
                let long = crate::tools::now_text(now);
                let mut i = 0;
                rest.retain(|m| {
                    let keep = i < start || m["role"] != "scene" || (m["content"] != iso && m["content"] != long);
                    i += 1;
                    keep
                });
            } else if reminder || time_question(&user_text, previous) {
                let text = if reminder && self.tool_protocol >= 2 {
                    crate::tools::tool_now_text(now)
                } else {
                    crate::tools::now_text(now)
                };
                if !rest
                    .iter()
                    .rev()
                    .skip(1)
                    .take_while(|m| m["role"] != "assistant" && m["role"] != "user")
                    .any(|m| m["content"] == text)
                {
                    rest.insert(rest.len() - 1, json!({"role":"scene","content":text}));
                }
            }
        }
        if specs.is_empty() {
            for m in &mut rest {
                m.as_object_mut().unwrap().remove("tool_calls");
            }
        }
        let scope = json!([
            conv_id,
            temp,
            system,
            persona,
            body["user_nickname"],
            think,
            adult,
            think_effort,
            specs.iter().map(CallSpec::tool_dict).collect::<Vec<_>>()
        ])
        .to_string();
        let history_prefix = self.history.restore(scope, &history, &mut rest);
        let mut generated_history = vec![];
        let turn = Turn {
            system,
            opts: RenderOptions {
                enable_thinking: think,
                enable_adult: adult,
                persona: persona.clone().map(Value::Object),
                user_nickname: body.get("user_nickname").filter(|v| truthy(v)).cloned(),
                think_effort: think_effort.map(|e| json!(e)),
                tools: specs.iter().map(CallSpec::tool_dict).collect(),
                ..RenderOptions::default()
            },
            messages: rest[..rest.len() - 1].to_vec(),
            gen: &gen,
        };
        let mut rng = NumpyRng::new(gen.seed);

        let total = self.render_ids(&turn, &rest, true)?.len();
        let sys_len = self.render_ids(&turn, &[], false)?.len();
        let mut mem_len = 0;
        for m in rest.iter().filter(|m| matches!(m["role"].as_str(), Some("memory" | "scene" | "event"))) {
            mem_len += self
                .tok
                .encode(&render_message(m, &MessageOptions::default()).map_err(|e| ChatError::Render(e.to_string()))?)
                .len();
        }
        let ctx_parts = (sys_len.min(total), mem_len.min(total.saturating_sub(sys_len)));
        let mut usage = Usage { prompt: total, ..Usage::default() };

        let mut messages = turn.messages.clone();
        messages.push(rest[rest.len() - 1].clone());
        let mut ids = self.render_ids(&turn, &messages, true)?;
        if ids.len() > n_ctx / 2 && crate::compact::micro_compact(&mut messages) {
            ids = self.render_ids(&turn, &messages, true)?;
        }
        let reflect = self.tool_reflect && think && tools_on;
        let base = reply_budget + if think { gen.max_think_tokens + 2 } else { 0 } + self.tok.encode("\n").len() + 4;
        let result_limit = if self.tool_protocol >= 2 { MAX_RESULT_TOKENS_V2 } else { MAX_RESULT_TOKENS };
        let per_round = result_limit + 1 + if reflect { 66 } else { 0 };
        let extra = specs
            .iter()
            .filter_map(|s| crate::tools::result_limit(&s.name))
            .map(|v| v.saturating_sub(result_limit))
            .max()
            .unwrap_or(0);
        let mut rounds = if self.tool_protocol >= 4 {
            TOOL_ROUNDS
        } else if self.tool_protocol < 2 {
            2
        } else if self.tool_reflect {
            4
        } else {
            3
        };
        if rounds > 4 {
            rounds = ((n_ctx / 2).saturating_sub(base + extra) / per_round).clamp(4, rounds);
        }
        let need = |r: usize| base + per_round * r + extra;
        let fits = |len: usize| n_ctx.saturating_sub(len + need(0)) / per_round;
        if !specs.is_empty() && ids.len() + need(rounds) > n_ctx {
            rounds = fits(ids.len()).clamp(rounds.min(3), rounds);
        }
        if !specs.is_empty() {
            if let Err(e) = self.fit_history(&turn, &mut messages, &mut ids, need(rounds)) {
                let fit = fits(ids.len());
                if fit == 0 {
                    return Err(e);
                }
                rounds = rounds.min(fit);
            }
        }
        usage.prompt = ids.len();
        let mut logits = match self.prime(&ids) {
            Ok(l) => l,
            Err(EngineError::ContextFull { .. }) => {
                messages.drain(..messages.len() - 1);
                self.engine.reset();
                self.cache.clear();
                ids = self.render_ids(&turn, &messages, true)?;
                self.prime(&ids)?
            }
            Err(e) => return Err(e.into()),
        };
        let prefilled: Vec<u32> =
            ids.last().copied().filter(|t| matches!(*t, tokens::THINK_START | tokens::ACT_START)).into_iter().collect();
        let passes = 1;
        let mut gen_tokens = 0;
        let mut think_tokens = 0;
        let mut tail_len = 0;
        let (mut content, reasoning, finish, journal_stop, mut tool_calls) = if !specs.is_empty() {
            let cfg = TurnConfig {
                force_tool: force.as_ref().map(|f: &Force| f.0.clone()).unwrap_or_default(),
                thinking: think,
                tools: specs.clone(),
                max_think_tokens: gen.max_think_tokens.max(5),
                max_new_tokens: reply_budget,
                max_tool_rounds: rounds,
                reflect: self.tool_reflect && think && tools_on,
                ..TurnConfig::default()
            };
            let p = self.generate_tools(
                logits,
                &prefilled,
                cfg,
                force.as_ref().and_then(|f| f.1.as_deref()),
                &mut toolbox,
                turn.gen,
                &mut rng,
                emit,
                &mut t_first,
            )?;
            gen_tokens += p.generated;
            think_tokens += p.think_tokens;
            generated_history.push(json!({"role":"assistant","content":p.text,"tool_calls":p.history}));
            tail_len = p.tail.len();
            let stop_reason = if p.stopped { "stop" } else if p.finish == "stop" { "eos" } else { p.finish };
            (p.text, p.reasoning, p.finish, stop_reason.to_owned(), p.calls)
        } else {
            let tok = &self.tok;
            let mut parser =
                StreamParser::new(|xs: &[u32]| tok.decode(xs), think, false, &prefilled, turn.gen.max_think_tokens, 32);
            let (mut content, mut reasoning) = (String::new(), String::new());
            let mut generated: Vec<u32> = Vec::new();
            let mut reason = "length".to_string();
            let mut stopped = false;
            'generate: for _ in 0..turn.gen.max_new_tokens {
                let tid = match parser.forced_id() {
                    Some(t) => t,
                    None => {
                        let recent = &generated[generated.len().saturating_sub(turn.gen.repetition_window)..];
                        sample_next(&logits, &mut rng, turn.gen, recent, &parser.banned_ids())
                    }
                };
                generated.push(tid);
                for ev in parser.feed(tid) {
                    t_first.get_or_insert_with(Instant::now);
                    match ev {
                        Event::TextDelta(piece) => {
                            let before = content.len();
                            content.push_str(&piece);
                            let before_chars = content[..before].chars().count();
                            for s in &stops {
                                let start = (before_chars + 1).saturating_sub(s.chars().count());
                                let from = content.char_indices().nth(start).map_or(content.len(), |(i, _)| i);
                                if let Some(k) = content[from..].find(s.as_str()).map(|k| k + from) {
                                    content.truncate(k);
                                    if k > before {
                                        emit(Delta::Content(content[before..].to_string()));
                                    }
                                    stopped = true;
                                    break 'generate;
                                }
                            }
                            if !emit(Delta::Content(piece)) {
                                stopped = true;
                                break 'generate;
                            }
                        }
                        Event::ThinkDelta(piece) => {
                            reasoning.push_str(&piece);
                            if !emit(Delta::Reasoning(piece)) {
                                stopped = true;
                                break 'generate;
                            }
                        }
                        _ => {}
                    }
                }
                if parser.state == DONE {
                    reason = if parser.stop_reason.is_empty() { "eos".into() } else { parser.stop_reason.clone() };
                    break;
                }
                match engine::feed(&mut self.engine, &[tid]) {
                    Ok(l) => logits = l,
                    Err(EngineError::ContextFull { .. }) => {
                        reason = "context_full".into();
                        break;
                    }
                    Err(e) => return Err(e.into()),
                }
                self.cache.push(tid);
            }
            let res = parser.finish(&reason);
            think_tokens = res.think_tokens;
            let finish = if stopped {
                "stop"
            } else {
                if matches!(res.stop_reason.as_str(), "length" | "context_full") {
                    "length"
                } else {
                    "stop"
                }
            };
            let stop_reason = if stopped { "stop".to_owned() } else { res.stop_reason };
            (content, reasoning, finish, stop_reason, Vec::new())
        };
        if !prefetch_calls.is_empty() {
            prefetch_calls.extend(tool_calls);
            tool_calls = prefetch_calls;
        }
        usage.reused = self.last_reused;
        usage.completion = (self.cache.len() + if specs.is_empty() { usize::from(finish == "stop") } else { tail_len })
            .saturating_sub(usage.prompt);

        let mut guard = None;
        if let Some(add) = post_check(Some(&user_text), Some(&content), persona.as_ref()) {
            guard = Some("self_harm_resources");
            content.push_str(&add);
            if let Some(last) = generated_history.last_mut() {
                last["content"] = json!(format!("{}{}", last["content"].as_str().unwrap_or(""), add));
            }
            emit(Delta::Content(add));
        }
        self.history.remember(history_prefix, msgs.last().unwrap(), &content, generated_history);
        let t1 = Instant::now();
        let tf = t_first.unwrap_or(t1);
        let out = ChatOutcome {
            passes,
            forced: force.map(|f| f.0),
            slash: slash_kind,
            content,
            reasoning,
            finish,
            guard,
            model: self.model.clone(),
            n_ctx: Some(n_ctx),
            ctx_parts: Some(ctx_parts),
            usage,
            timings: Timings {
                prompt_ms: tf.duration_since(t0).as_secs_f64() * 1e3,
                predicted_ms: t1.duration_since(tf).as_secs_f64() * 1e3,
            },
            tool_calls,
        };
        harness::finish(
            body,
            &mut conv,
            &mut history,
            &toolbox,
            &user_text,
            &out,
            harness::TurnStats {
                context_tokens: self.cache.len() + tail_len + usize::from(!specs.is_empty()),
                gen_tokens: if specs.is_empty() { usage.completion } else { gen_tokens },
                think_tokens,
                stop_reason: &journal_stop,
            },
            emit,
        )?;
        Ok(out)
    }
}

fn complete_text(data: &[u8]) -> Option<&str> {
    (0..=data.len().min(3)).find_map(|cut| std::str::from_utf8(&data[..data.len() - cut]).ok())
}

fn time_question(current: &str, previous: &str) -> bool {
    use regex::Regex;
    use std::sync::LazyLock;
    static NOW: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)幾點|幾號|幾月|幾日|幾年|哪一年|哪年|年份|星期|禮拜[一二三四五六日天幾]|週[一二三四五六日末幾]|周末|日期|今天.{0,6}(?:幾|日子|什麼日)|明天|後天|昨天|前天|今年|現在.{0,4}(?:幾|時間|早上|晚上|中午|下午|白天|半夜|凌晨|什麼時候)|早上還是晚上|白天還是晚上|什麼時候了|時間.{0,3}(?:多少|幾)|還有幾天|還要幾天|剩下?幾天|幾天後|月底|月初|倒數|連假|放假|what time|what day|today|tonight").unwrap()
    });
    static PREV: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)幾點|幾號|幾月幾|幾年|哪一年|哪年|年份|星期幾|禮拜幾|週幾|今天.{0,4}(?:日期|什麼日)|早上還是晚上|白天還是晚上|還有幾天|還要幾天|剩下?幾天|what time|what day").unwrap()
    });
    NOW.is_match(current) || PREV.is_match(previous)
}
fn today_iso(now: Option<reminders::When>) -> String {
    if let Some(t) = now {
        return reminders::iso(t)[..10].to_string();
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let epoch = reminders::parse_when("1970-01-01 00:00").expect("合法的 Unix 基準時間");
    reminders::iso(epoch.plus_minutes(secs.div_euclid(60)))[..10].to_string()
}

fn clean_field(v: Option<&Value>, limit: usize) -> String {
    let raw = match v {
        Some(val) if truthy(val) => py_str(val),
        _ => String::new(),
    };
    let norm = raw.replace("\r\n", "\n");
    py_strip(&norm).chars().take(limit).collect()
}

fn format_memory_items(raw: &[Value], today: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for (i, it) in raw.iter().enumerate() {
        let obj = it.as_object();
        let text_val = match obj {
            Some(o) => o.get("text"),
            None => Some(it),
        };
        let text = clean_field(text_val, 300);
        if text.is_empty() {
            continue;
        }
        let src = clean_field(obj.and_then(|o| o.get("source")), 20);
        let when = clean_field(obj.and_then(|o| o.get("time")), 20);
        out.push(json!({
            "id": format!("m{}", i + 1),
            "source": if src.is_empty() { "使用者自述".to_string() } else { src },
            "time": if when.is_empty() { today.to_string() } else { when },
            "text": text,
        }));
        if out.len() >= 30 {
            break;
        }
    }
    out
}

fn show_digits_in_user_messages(messages: &mut [Value]) {
    for m in messages.iter_mut() {
        if m.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        if let Some(text) = m.get("content").and_then(Value::as_str) {
            let shown = crate::numerals::normalize_numbers(text);
            m["content"] = Value::String(shown);
        }
    }
}

fn parsed_mention(text: &str, titles: &[String], tools_on: bool) -> mention::Parsed {
    let mut parsed = mention::parse(text, titles);
    if !tools_on && parsed.error.is_empty() && !parsed.mentions.is_empty() {
        parsed.error = "工具的總開關是關的，到設定裡打開才能用 @來源".into();
    }
    parsed
}

fn tools_enabled(body: &Value) -> bool {
    let settings = [body.get("tools"), body["options"].get("tools")];
    settings.iter().any(Option::is_some) && settings.into_iter().flatten().all(truthy)
}

fn apply_web_override(
    toolbox: &mut Toolbox,
    body: &Value,
    web_override: Option<&WebFetch>,
    page_override: Option<&PageFetch>,
) {
    let web_off =
        body.get("web").or_else(|| body.get("options").and_then(|o| o.get("web"))) == Some(&Value::Bool(false));
    if web_off {
        return;
    }
    if let Some(fetch) = web_override {
        toolbox.set_web(fetch.clone(), Arc::new(|| 0.0));
    }
    if let Some(page) = page_override {
        toolbox.set_page(page.clone());
    }
}

pub fn try_slash(
    body: &Value,
    messages: &[Value],
    model: &str,
    web_override: Option<&WebFetch>,
    page_override: Option<&PageFetch>,
    emit: &mut dyn FnMut(Delta) -> bool,
) -> Option<ChatOutcome> {
    try_slash_stored(body, messages, model, (web_override, page_override), Default::default(), None, emit).ok().flatten()
}

pub fn try_slash_stored(
    body: &Value,
    messages: &[Value],
    model: &str,
    overrides: (Option<&WebFetch>, Option<&PageFetch>),
    store: SharedStore,
    model_info: Option<(&[String], u32, usize)>,
    emit: &mut dyn FnMut(Delta) -> bool,
) -> Result<Option<ChatOutcome>, ChatError> {
    let Some(last) = messages.last().filter(|m| m["role"] == "user") else { return Ok(None) };
    let user = text_of(last.get("content"));
    if !user.trim_start().starts_with(['/', '／']) {
        if !tools_enabled(body) && user.contains(['@', '＠']) {
            let t = Toolbox::from_request(body, messages);
            let titles = t.kb.as_ref().map_or_else(Vec::new, |kb| kb.titles());
            let error = parsed_mention(&user, &titles, false).error;
            if !error.is_empty() {
                emit(Delta::Content(error.clone()));
                return Ok(Some(ChatOutcome::immediate(error, model, "mention")));
            }
        }
        return Ok(None);
    }
    let mut t = Toolbox::from_request(body, messages);
    apply_web_override(&mut t, body, overrides.0, overrides.1);
    let mut conv = Conversation::new(
        store,
        body["conv_id"].as_str().unwrap_or(""),
        body["options"]["temp"].as_bool().or(body["temp"].as_bool()).unwrap_or(false),
    );
    t.attach_harness(conv.urls.clone());
    t.urls.add_text(&user);
    let on = tools_enabled(body);
    let specs = model_info.filter(|(_, v, _)| on && *v >= 2).map(|(names, v, _)| t.specs(names, v)).unwrap_or_default();
    let Some(rt) = slash::route(&user, &t.available(t.enabled.as_deref()), &t.known(), &specs, on) else {
        return Ok(None);
    };
    if matches!(rt.kind, "force" | "call") {
        return Ok(None);
    }
    let hist = harness::attach(&mut conv, &mut t, body, &mut messages.to_vec(), emit)?;
    direct_response(rt, &user, body, model, model_info.map_or(0, |(_, _, n)| n), &mut t, &mut conv, &hist, emit)
        .map(Some)
}

fn direct_response(
    rt: slash::Route,
    user: &str,
    body: &Value,
    model: &str,
    max_len: usize,
    t: &mut Toolbox,
    conv: &mut Conversation,
    hist: &History,
    emit: &mut dyn FnMut(Delta) -> bool,
) -> Result<ChatOutcome, ChatError> {
    let mut calls = vec![];
    let mut kind = rt.kind;
    let content = match rt.kind {
        "direct"
            if t.mode == "readonly"
                && crate::tools::tool_info(&rt.name).is_some_and(|(r, _, _)| r != crate::tools::GREEN)
                && t.rules.get(&rt.name) != Some(&json!("deny")) =>
        {
            kind = "error";
            crate::tools::ERR_READONLY.to_string()
        }
        "direct" => {
            let (result, change) = t.run_direct(&rt.name, &rt.args);
            let mut rec = json!({"name":rt.name,"args":rt.args,"result":result,"direct":true,"ok":!result.starts_with("錯誤") && result!=crate::tools::ERR_DENIED});
            if let Some(c) = change.as_object() {
                rec.as_object_mut().unwrap().extend(c.clone())
            }
            emit(Delta::Tool(rec.clone()));
            calls.push(rec);
            conv.sync(t);
            conv.save()?;
            kind = "call";
            result
        }
        "harness" => {
            let (text, events) = harness::command(&rt, conv, hist, harness::setting(body), max_len)?;
            for e in events {
                emit(e);
            }
            text
        }
        _ => rt.text,
    };
    if matches!(kind, "call" | "harness") {
        conv.log(json!({"kind":"command","text":user,"reply":content}))?;
    }
    emit(Delta::Content(content.clone()));
    Ok(ChatOutcome { slash: Some(kind), tool_calls: calls, ..ChatOutcome::immediate(content, model, "slash") })
}

pub fn fit_tool_result(text: &str, count: impl Fn(&str) -> usize, max_tokens: usize) -> String {
    let cleaned: String =
        text.chars().map(|c| if (c >= ' ' || c == '\n' || c == '\t') && c != '\u{7f}' { c } else { ' ' }).collect();
    let (head, cue) = split_plan_cue(&cleaned);
    let mut chars: Vec<char> = head.chars().collect();
    let mut out: String = chars.iter().collect();
    while !out.is_empty() && count(&esc(&out)) > max_tokens {
        let n = chars.len();
        if n > 1 {
            chars.truncate(((n as f64 * 0.85) as usize).max(1) - 1);
        } else {
            chars.clear();
        }
        out = if chars.is_empty() { String::new() } else { chars.iter().collect::<String>() + "…" };
    }
    out + cue
}

fn split_plan_cue(text: &str) -> (&str, &str) {
    match text.rfind("\n〔計畫〕") {
        Some(at) if text[at..].chars().count() <= 96 && !text[at + 1..].contains('\n') => text.split_at(at),
        _ => (text, ""),
    }
}

pub fn text_of(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(Value::as_object)
            .filter(|p| p.get("type").map_or(true, |t| t == "text"))
            .map(|p| p.get("text").map_or_else(String::new, py_str))
            .collect(),
        Some(other) => py_str(other),
    }
}

fn stops_of(body: &Value) -> Vec<String> {
    match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string).collect(),
        _ => Vec::new(),
    }
}

fn persona_of(cards: &Map<String, Value>, persona: Option<&Value>) -> Result<Option<Card>, ChatError> {
    match persona {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => {
            if name.is_empty() {
                return Ok(None);
            }
            match cards.get(name).and_then(Value::as_object) {
                Some(card) => Ok(Some(card.clone())),
                None => {
                    let names: Vec<&str> = cards.keys().map(String::as_str).collect();
                    bad(format!("不認得的角色卡 {}（可用：{}）", py_repr(name), if names.is_empty() { "無".to_string() } else { names.join("、") }))
                }
            }
        }
        Some(Value::Object(card)) => {
            if card.is_empty() {
                return Ok(None);
            }
            Ok(Some(card.iter().filter(|(_, v)| truthy(v)).map(|(k, v)| (k.clone(), Value::String(py_str(v)))).collect()))
        }
        Some(_) => bad("persona 要是角色卡物件或內建卡的名稱"),
    }
}

fn effort_key(v: Option<&Value>) -> &'static str {
    let text = v.map(py_str).unwrap_or_default();
    let text = py_strip(&text);
    THINK_EFFORTS.iter().find(|(k, label)| *k == text || *label == text).map_or("", |(k, _)| *k)
}

fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::String(s) => py_strip(s).replace('_', "").parse::<f64>().ok(),
        _ => None,
    }
}

fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_u64().map(|u| u.min(i64::MAX as u64) as i64)).or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64)),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::String(s) => py_strip(s).replace('_', "").parse::<i64>().ok(),
        _ => None,
    }
}

fn gen_config(body: &Value, n_ctx: usize) -> Result<GenConfig, ChatError> {
    let given = |keys: &[&'static str]| keys.iter().find_map(|k| body.get(*k).filter(|v| !v.is_null()).map(|v| (*k, v)));
    let float = |keys: &[&'static str], default: f64, lo: f64, hi: f64| -> Result<f64, ChatError> {
        match given(keys) {
            None => Ok(default),
            Some((k, v)) => {
                let x = py_float(v).ok_or_else(|| ChatError::BadRequest(format!("{k} 不是數字")))?;
                let x = if lo > x { lo } else { x };
                Ok(if hi < x { hi } else { x })
            }
        }
    };
    let int = |keys: &[&'static str], default: i64, lo: i64, hi: i64| -> Result<i64, ChatError> {
        match given(keys) {
            None => Ok(default),
            Some((k, v)) => Ok(py_int(v).ok_or_else(|| ChatError::BadRequest(format!("{k} 不是數字")))?.max(lo).min(hi)),
        }
    };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let s = py_int(v).ok_or_else(|| ChatError::BadRequest("seed 不是整數".into()))?;
            (s >= 0).then_some(s as u64)
        }
    };
    Ok(GenConfig {
        max_new_tokens: int(&["max_tokens", "max_completion_tokens", "n_predict"], DEFAULT_MAX_TOKENS as i64, 1, n_ctx as i64)? as usize,
        temperature: float(&["temperature"], 0.8, 0.0, 2.0)?,
        top_p: float(&["top_p"], 0.9, 0.01, 1.0)?,
        top_k: int(&["top_k"], 50, 1, 1000)?,
        repetition_penalty: float(&["repeat_penalty", "repetition_penalty"], 1.05, 1.0, 2.0)?,
        repetition_window: 64,
        max_think_tokens: int(&["max_think_tokens"], 96, 8, 4096)? as usize,
        seed,
    })
}

fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_follow_python() {
        assert_eq!(py_repr("nobody"), "'nobody'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_float(&json!("0.5")), Some(0.5));
        assert_eq!(py_float(&json!("hot")), None);
        assert_eq!(py_float(&json!(true)), Some(1.0));
        assert_eq!(py_int(&json!(3.9)), Some(3));
        assert_eq!(py_int(&json!("5.5")), None);
        assert_eq!(py_int(&json!(" 7 ")), Some(7));
        assert_eq!(effort_key(Some(&json!(" 最高 "))), "max");
        assert_eq!(effort_key(Some(&json!("bogus"))), "");
        assert_eq!(effort_key(None), "");
        assert_eq!(text_of(Some(&json!([{"type": "text", "text": "看"}, {"type": "image_url"}, {"text": "這個"}, "x"]))), "看這個");
        assert_eq!(stops_of(&json!({"stop": ["a", "", 3, "b"]})), ["a", "b"]);
        assert!(stops_of(&json!({"stop": 5})).is_empty());
    }

    #[test]
    fn try_slash_handles_call_help_error_and_non_command() {
        let body = json!({
            "now": "2026-12-02 15:00",
            "reminders": { "seq": 0, "items": [] },
            "kb": [{ "title": "手冊", "text": "音量範圍 0 到 100。", "tags": "" }],
            "options": { "tools":true, "enabled_tools": ["calc", "kb_search", "remind_add"] },
        });
        let msgs = |text: &str| vec![json!({ "role": "user", "content": text })];

        assert!(try_slash(&body, &msgs("你好"), "m", None, None, &mut |_| true).is_none());
        assert!(try_slash(&body, &[json!({ "role": "event", "content": "/calc 1+1" })], "m", None, None, &mut |_| true).is_none());

        let mut deltas = Vec::new();
        let out = try_slash(&body, &msgs("/計算 12*3"), "m", None, None, &mut |d| {
            deltas.push(d);
            true
        })
        .unwrap();
        assert_eq!(out.finish, "slash");
        assert_eq!(out.content, "12*3 = 36");
        assert_eq!(out.usage, Usage::default());
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0]["name"], "calc");
        assert_eq!(out.tool_calls[0]["direct"], true);
        assert!(matches!(&deltas[0], Delta::Tool(v) if v["direct"] == true && v["result"] == "12*3 = 36"));
        assert_eq!(deltas[1], Delta::Content("12*3 = 36".into()));

        let mut help_deltas = Vec::new();
        let help = try_slash(&body, &msgs("/help"), "m", None, None, &mut |d| {
            help_deltas.push(d);
            true
        })
        .unwrap();
        assert_eq!(help.finish, "slash");
        assert!(help.tool_calls.is_empty());
        assert!(help.content.contains("/calc <expr>"));
        assert!(help.content.contains("/kb_search <query>"));
        assert!(!help.content.contains("/mem_search"));
        assert_eq!(help_deltas.len(), 1);

        let err = try_slash(&body, &msgs("/mem_search 貓"), "m", None, None, &mut |_| true).unwrap();
        assert_eq!(err.finish, "slash");
        assert_eq!(err.content, slash::ERR_DISABLED);
        assert!(err.tool_calls.is_empty());

        let rem = try_slash(&body, &msgs("/提醒 開會 2026-12-03 08:30"), "m", None, None, &mut |_| true).unwrap();
        assert_eq!(rem.finish, "slash");
        assert!(rem.content.starts_with("已設定 r1："));
        assert_eq!(rem.tool_calls[0]["direct"], true);
        assert_eq!(rem.tool_calls[0]["reminders"]["items"][0]["id"], "r1");
    }

    #[test]
    fn format_memory_items_matches_service() {
        let raw = vec![
            json!({ "source": "筆記", "time": "2026-11-18", "text": "使用者對花生過敏" }),
            json!({ "source": "對話", "text": "（沒有相關記憶）" }),
            json!({ "source": "空白項目" }),
            json!("純字串項目"),
        ];
        let items = format_memory_items(&raw, "2026-12-02");
        assert_eq!(
            items,
            vec![
                json!({ "id": "m1", "source": "筆記", "time": "2026-11-18", "text": "使用者對花生過敏" }),
                json!({ "id": "m2", "source": "對話", "time": "2026-12-02", "text": "（沒有相關記憶）" }),
                json!({ "id": "m4", "source": "使用者自述", "time": "2026-12-02", "text": "純字串項目" }),
            ]
        );
        assert_eq!(today_iso(reminders::parse_when("2026-12-02 15:00")), "2026-12-02");
    }
}
