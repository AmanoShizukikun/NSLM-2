use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};

use nslm_core::engine::{Engine, EngineError};
use nslm_core::fetch::{Page, PageFetch};
use nslm_core::grammar::Vocab;
use nslm_core::local::{Delta, LocalChat};
use nslm_core::protocol::tokens;
use nslm_core::reminders::Store as ReminderStore;
use nslm_core::tokenizer::Tokenizer;
use nslm_core::web::WebFetch;
use serde::Deserialize;
use serde_json::{json, Map, Value};

const FAKE_WEB_BODY: &str = r#"{"query":{"pages":{"1":{"index":1,"title":"玉山","extract":"玉山是臺灣的最高峰，海拔3952公尺。"}}}}"#;
const FAKE_PAGE_HTML: &str = "<title>玉山</title><nav>選單</nav><p>玉山主峰海拔3952公尺，是東北亞第一高峰。</p>";

const FAKE_MAX_LEN: usize = 4096;
const CTRL_BOOST: f32 = 2_000_000.0;
const PREFIX_BASE: f32 = 32.0;
const PREFIX_RATIO: f32 = 1.5;
const PREFIX_MAX_RANK: usize = 24;

#[derive(Deserialize)]
struct TurnArgs {
    #[serde(default)]
    model_dir: String,
    #[serde(default)]
    tools: Vec<String>,
    #[serde(default)]
    user: String,
    #[serde(default)]
    think: String,
    #[serde(default)]
    calls: Vec<String>,
    #[serde(default)]
    notes: Vec<String>,
    #[serde(default)]
    reflect: bool,
    #[serde(default)]
    reply: String,
    #[serde(default)]
    now: Option<String>,
    #[serde(default)]
    kb: Option<Value>,
    #[serde(default)]
    enabled_tools: Option<Vec<String>>,
    #[serde(default)]
    web: Option<String>,
    #[serde(default)]
    slash: Option<String>,
    #[serde(default)]
    memory: Option<Value>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    confirm: Vec<bool>,
    #[serde(default)]
    overflow: Option<Value>,
    #[serde(default)]
    archive: Option<Value>,
    #[serde(default)]
    conv_id: Option<String>,
    #[serde(default)]
    card_id: Option<String>,
    #[serde(default)]
    protocol: Option<u32>,
    #[serde(default)]
    more: Vec<PassArgs>,
    #[serde(default)]
    memory_files: Option<Value>,
    #[serde(default)]
    rules: Option<Value>,
    #[serde(default)]
    master: Option<bool>,
    #[serde(default)]
    autocompact: Option<i64>,
    #[serde(default)]
    history: Option<Value>,
}

#[derive(Deserialize, Default, Clone)]
struct PassArgs {
    #[serde(default)]
    think: String,
    #[serde(default)]
    calls: Vec<String>,
    #[serde(default)]
    notes: Vec<String>,
    #[serde(default)]
    reply: String,
}

type Script = (Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<u8>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnPhase<'a> {
    Think { note_idx: Option<usize>, emitted: &'a [u32] },
    Call { call_idx: usize, emitted: &'a [u32] },
    ToolResult,
    Body { done_calls: usize, noted_calls: usize, emitted: &'a [u32] },
}

fn parse_phase<'a>(after: &'a [u32]) -> TurnPhase<'a> {
    enum Mode {
        Think,
        Call,
        ToolResult,
        Body,
    }
    let mut mode = Mode::Body;
    let mut seg_start = 0usize;
    let mut done_calls = 0usize;
    let mut noted_calls = 0usize;
    for (i, &tid) in after.iter().enumerate() {
        match tid {
            tokens::THINK_START => {
                mode = Mode::Think;
                seg_start = i + 1;
            }
            tokens::THINK_END => {
                if done_calls > 0 {
                    noted_calls = done_calls;
                }
                mode = Mode::Body;
                seg_start = i + 1;
            }
            tokens::TOOL_CALL => {
                mode = Mode::Call;
                seg_start = i + 1;
            }
            tokens::TOOL_RESULT => {
                mode = Mode::ToolResult;
                seg_start = i + 1;
            }
            tokens::TOOL_END => {
                done_calls += 1;
                mode = Mode::Body;
                seg_start = i + 1;
            }
            _ => {}
        }
    }
    let seg = &after[seg_start..];
    match mode {
        Mode::Think => TurnPhase::Think { note_idx: done_calls.checked_sub(1), emitted: seg },
        Mode::Call => TurnPhase::Call { call_idx: done_calls, emitted: seg },
        Mode::ToolResult => TurnPhase::ToolResult,
        Mode::Body => TurnPhase::Body { done_calls, noted_calls, emitted: seg },
    }
}

struct FakeEngine {
    max_len: usize,
    gen_prompt: Vec<u32>,
    token_bytes: Vec<Option<Vec<u8>>>,
    by_first_byte: Vec<Vec<u32>>,
    text_fallback: Vec<f32>,
    dsl_fallback: Vec<f32>,
    think: Vec<u8>,
    calls: Vec<Vec<u8>>,
    notes: Vec<Vec<u8>>,
    reply: Vec<u8>,
    toks: Vec<u32>,
    scripts: Vec<Script>,
    cur: usize,
}

impl FakeEngine {
    fn with_more(mut self, more: Vec<PassArgs>) -> Self {
        if more.is_empty() {
            return self;
        }
        self.scripts = vec![(self.think.clone(), self.calls.clone(), self.notes.clone(), self.reply.clone())];
        for m in more {
            self.scripts.push((
                m.think.into_bytes(),
                m.calls.into_iter().map(String::into_bytes).collect(),
                m.notes.into_iter().map(String::into_bytes).collect(),
                m.reply.into_bytes(),
            ));
        }
        self
    }

    fn pass_index(&self) -> usize {
        let g = self.gen_prompt.len();
        if g == 0 || self.toks.len() < g {
            return 0;
        }
        let user_at = (0..self.toks.len())
            .rev()
            .find(|&i| {
                self.toks[i] == tokens::IM_START
                    && self.decode_bytes(&self.toks[i + 1..(i + 4).min(self.toks.len())]).starts_with(b"user")
            })
            .unwrap_or(0);
        let n = (user_at..=self.toks.len() - g).filter(|&i| self.toks[i..].starts_with(&self.gen_prompt)).count();
        n.saturating_sub(1)
    }

    fn new(tok: &Tokenizer, vocab: &Vocab, think: String, calls: Vec<String>, notes: Vec<String>, reply: String) -> Self {
        Self::from_parts(
            FAKE_MAX_LEN,
            tok.vocab_size(),
            tok.encode("<|im_start|>assistant\n"),
            vocab,
            think.into_bytes(),
            calls.into_iter().map(String::into_bytes).collect(),
            notes.into_iter().map(String::into_bytes).collect(),
            reply.into_bytes(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        max_len: usize,
        vocab_size: usize,
        gen_prompt: Vec<u32>,
        vocab: &Vocab,
        think: Vec<u8>,
        calls: Vec<Vec<u8>>,
        notes: Vec<Vec<u8>>,
        reply: Vec<u8>,
    ) -> Self {
        let mut by_first_byte = vec![Vec::new(); 256];
        let mut text_fallback: Vec<f32> = (0..vocab_size).map(|tid| -400.0 - (tid as f32) * 1e-4).collect();
        let mut dsl_fallback: Vec<f32> = (0..vocab_size).map(|tid| -400.0 - (tid as f32) * 1e-4).collect();

        for (tid, bytes) in vocab.token_bytes.iter().enumerate() {
            if tid >= vocab_size {
                break;
            }
            let Some(b) = bytes.as_deref().filter(|b| !b.is_empty()) else {
                continue;
            };
            by_first_byte[b[0] as usize].push(tid as u32);
            if b == b" " {
                text_fallback[tid] = -80.0;
            }
            dsl_fallback[tid] = match b {
                b"}}" => -30.0,
                b"}" => -40.0,
                b"\"}}" => -50.0,
                b"\"}" => -55.0,
                b"\"" => -60.0,
                b"0" => -70.0,
                &[x] if x < 128 => -85.0 - f32::from(x) * 2.0,
                _ => continue,
            };
        }

        Self {
            max_len,
            gen_prompt,
            token_bytes: vocab.token_bytes.clone(),
            by_first_byte,
            text_fallback,
            dsl_fallback,
            think,
            calls,
            notes,
            reply,
            toks: Vec::new(),
            scripts: Vec::new(),
            cur: 0,
        }
    }

    fn decode_bytes(&self, slice: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &tid in slice {
            if let Some(Some(b)) = self.token_bytes.get(tid as usize) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    fn boost_token(&self, out: &mut [f32], tid: u32, score: f32) {
        if let Some(slot) = out.get_mut(tid as usize) {
            *slot = score;
        }
    }

    fn boost_prefixes(&self, out: &mut [f32], remaining: &[u8]) {
        let Some(&first) = remaining.first() else {
            return;
        };
        let mut matches: Vec<(usize, u32)> = Vec::new();
        for &tid in &self.by_first_byte[first as usize] {
            if let Some(Some(bytes)) = self.token_bytes.get(tid as usize) {
                if remaining.starts_with(bytes) {
                    matches.push((bytes.len(), tid));
                }
            }
        }
        matches.sort_unstable();
        for (rank, &(_, tid)) in matches.iter().enumerate() {
            let score = PREFIX_BASE * PREFIX_RATIO.powi(rank.min(PREFIX_MAX_RANK) as i32);
            self.boost_token(out, tid, score);
        }
    }

    fn boost_text_segment(&self, out: &mut [f32], target: &[u8], emitted_toks: &[u32], end_token: u32) {
        let emitted = self.decode_bytes(emitted_toks);
        if let Some(rem) = target.strip_prefix(emitted.as_slice()) {
            if rem.is_empty() {
                self.boost_token(out, end_token, CTRL_BOOST);
            } else {
                self.boost_prefixes(out, rem);
            }
        } else {
            self.boost_token(out, end_token, CTRL_BOOST);
        }
    }
}

impl Engine for FakeEngine {
    fn max_len(&self) -> usize {
        self.max_len
    }

    fn pos(&self) -> usize {
        self.toks.len()
    }

    fn prefill_chunk(&self) -> usize {
        64
    }

    fn can_truncate(&self) -> bool {
        true
    }

    fn reset(&mut self) {
        self.toks.clear();
    }

    fn truncate(&mut self, pos: usize) -> Result<(), EngineError> {
        self.toks.truncate(pos);
        Ok(())
    }

    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.toks.extend_from_slice(ids);
        if self.scripts.len() > 1 {
            let pass = self.pass_index().min(self.scripts.len() - 1);
            if pass != self.cur {
                let (think, calls, notes, reply) = self.scripts[pass].clone();
                (self.think, self.calls, self.notes, self.reply, self.cur) = (think, calls, notes, reply, pass);
            }
        }
        let g = self.gen_prompt.len();
        let after = if g > 0 && self.toks.len() >= g {
            (0..=self.toks.len() - g)
                .rev()
                .find(|&i| self.toks[i..].starts_with(&self.gen_prompt))
                .map(|k| &self.toks[k + g..])
        } else {
            None
        };
        let Some(after) = after else {
            return Ok(self.text_fallback.clone());
        };
        match parse_phase(after) {
            TurnPhase::Think { note_idx, emitted } => {
                let mut out = self.text_fallback.clone();
                let target = match note_idx {
                    None => self.think.as_slice(),
                    Some(idx) => self.notes.get(idx).map_or(&[][..], Vec::as_slice),
                };
                self.boost_text_segment(&mut out, target, emitted, tokens::THINK_END);
                Ok(out)
            }
            TurnPhase::Call { call_idx, emitted } => {
                let mut out = self.dsl_fallback.clone();
                if let Some(want) = self.calls.get(call_idx) {
                    let done = self.decode_bytes(emitted);
                    if let Some(rem) = want.strip_prefix(done.as_slice()) {
                        if rem.is_empty() {
                            self.boost_token(&mut out, tokens::TOOL_RESULT, CTRL_BOOST);
                        } else {
                            self.boost_prefixes(&mut out, rem);
                        }
                    }
                }
                Ok(out)
            }
            TurnPhase::ToolResult => Ok(self.text_fallback.clone()),
            TurnPhase::Body { done_calls, noted_calls, emitted } => {
                let mut out = self.text_fallback.clone();
                let want_note = emitted.is_empty()
                    && done_calls > noted_calls
                    && done_calls
                        .checked_sub(1)
                        .and_then(|i| self.notes.get(i))
                        .is_some_and(|n| !n.is_empty());
                let want_call = emitted.is_empty() && done_calls < self.calls.len();
                if want_note || want_call {
                    if !self.reply.is_empty() {
                        self.boost_prefixes(&mut out, &self.reply);
                    } else {
                        self.boost_token(&mut out, tokens::IM_END, CTRL_BOOST * 0.25);
                    }
                    if want_call {
                        self.boost_token(
                            &mut out,
                            tokens::TOOL_CALL,
                            if want_note { CTRL_BOOST * 0.5 } else { CTRL_BOOST },
                        );
                    }
                    if want_note {
                        self.boost_token(&mut out, tokens::THINK_START, CTRL_BOOST);
                    }
                } else {
                    self.boost_text_segment(&mut out, &self.reply, emitted, tokens::IM_END);
                }
                Ok(out)
            }
        }
    }
}

pub fn error_json(msg: &str) -> String {
    json!({
        "tool_table": "",
        "reasoning": "",
        "content": "",
        "finish": "",
        "tools": [],
        "confirms": [],
        "error": msg,
    })
    .to_string()
}

fn extract_tool_table(tok: &Tokenizer, toks: &[u32]) -> String {
    let sys_end = toks.iter().position(|&t| t == tokens::IM_END).unwrap_or(toks.len());
    let sys = tok.decode(&toks[..sys_end]);
    match sys.split_once("[可用工具]\n") {
        Some((_, rest)) => rest.trim_end_matches('\n').to_string(),
        None => String::new(),
    }
}

pub fn run_turn(args_json: &str) -> String {
    match run_turn_inner(args_json) {
        Ok(val) => val.to_string(),
        Err(msg) => error_json(&msg),
    }
}

fn build_request_body(req: &TurnArgs, user_text: &str) -> Value {
    let mut messages: Vec<Value> = req.history.as_ref().and_then(Value::as_array).cloned().unwrap_or_default();
    messages.push(json!({ "role": "user", "content": user_text }));
    let mut body = json!({
        "messages": messages,
        "tools": req.master.unwrap_or(true),
        "reminders": ReminderStore::default().to_json(),
    });
    if let Some(obj) = body.as_object_mut() {
        if let Some(now) = req.now.as_ref().filter(|s| !s.is_empty()) {
            obj.insert("now".to_string(), Value::String(now.clone()));
        }
        if let Some(kb) = &req.kb {
            obj.insert("kb".to_string(), kb.clone());
        }
        let mut opts = Map::new();
        if let Some(enabled) = &req.enabled_tools {
            opts.insert("enabled_tools".to_string(), json!(enabled));
        }
        if let Some(mode) = req.mode.as_ref().filter(|s| !s.is_empty()) {
            opts.insert("mode".to_string(), Value::String(mode.clone()));
        }
        if let Some(master) = req.master {
            opts.insert("tools".to_string(), json!(master));
        }
        if let Some(rules) = req.rules.as_ref().filter(|r| r.is_object()) {
            opts.insert("rules".to_string(), rules.clone());
        }
        if let Some(n) = req.autocompact {
            opts.insert("autocompact".to_string(), json!(n));
        }
        if !opts.is_empty() {
            obj.insert("options".to_string(), Value::Object(opts));
        }
        if let Some(files) = req.memory_files.as_ref().filter(|s| s.is_array()) {
            obj.insert("memory_files".to_string(), files.clone());
        }
        if let Some(overflow) = &req.overflow {
            obj.insert("overflow".to_string(), overflow.clone());
        }
        if let Some(archive) = &req.archive {
            obj.insert("archive".to_string(), archive.clone());
        }
        if let Some(conv_id) = req.conv_id.as_ref().filter(|s| !s.is_empty()) {
            obj.insert("conv_id".to_string(), Value::String(conv_id.clone()));
        }
        if let Some(card_id) = req.card_id.as_ref().filter(|s| !s.is_empty()) {
            obj.insert("card_id".to_string(), Value::String(card_id.clone()));
        }
        if let (Some(mem), Some(msgs)) = (req.memory.as_ref().filter(|m| m.is_array()), obj.get_mut("messages").and_then(Value::as_array_mut)) {
            msgs.insert(0, json!({ "role": "memory", "content": mem }));
        }
    }
    body
}

fn run_turn_inner(args_json: &str) -> Result<Value, String> {
    let req: TurnArgs = serde_json::from_str(args_json).map_err(|e| format!("參數 JSON 解析失敗：{e}"))?;
    let web_override: Option<WebFetch> = match req.web.as_deref() {
        Some("fake") => Some(Arc::new(|_| Ok(FAKE_WEB_BODY.as_bytes().to_vec()))),
        _ => None,
    };
    let page_override: Option<PageFetch> = match req.web.as_deref() {
        Some("fake") => Some(Arc::new(|_| {
            Ok(Page {
                status: 200,
                content_type: "text/html; charset=utf-8".into(),
                body: FAKE_PAGE_HTML.as_bytes().to_vec(),
                location: String::new(),
            })
        })),
        _ => None,
    };

    if let Some(slash_cmd) = &req.slash {
        let body = build_request_body(&req, slash_cmd);
        let msgs = body["messages"].as_array().cloned().unwrap_or_default();
        let mut tool_events: Vec<Value> = Vec::new();
        let outcome = nslm_core::local::try_slash(&body, &msgs, "fake-turn", web_override.as_ref(), page_override.as_ref(), &mut |d: Delta| {
            if let Delta::Tool(v) = d {
                tool_events.push(v);
            }
            true
        });
        return Ok(match outcome {
            Some(o) => json!({
                "tool_table": "",
                "reasoning": o.reasoning,
                "content": o.content,
                "finish": o.finish,
                "tools": o.tool_calls,
                "confirms": [],
                "error": Value::Null,
            }),
            None => json!({
                "tool_table": "",
                "reasoning": "",
                "content": "",
                "finish": "",
                "tools": tool_events,
                "confirms": [],
                "error": Value::Null,
            }),
        });
    }

    if req.model_dir.trim().is_empty() {
        return Err("缺少 model_dir".to_string());
    }
    let tok_path = Path::new(&req.model_dir).join("tokenizer.json");
    let tok = Tokenizer::from_file(&tok_path).map_err(|e| format!("分詞器載入失敗：{e}"))?;
    if tok.vocab_size() == 0 {
        return Err("分詞器詞表是空的".to_string());
    }
    let vocab = Vocab::from_tokenizer_json(&tok.to_json()).map_err(|e| format!("詞表建立失敗：{e}"))?;

    let body = build_request_body(&req, &req.user);
    let protocol = req.protocol.unwrap_or(2).clamp(1, 4);
    let confirms_log: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let confirms_ref = Arc::clone(&confirms_log);
    let mut answers = VecDeque::from(req.confirm);
    let confirm_cb: nslm_core::tools::ConfirmFn = Box::new(move |name, args, _risk, _label, _external| {
        let allow = answers.pop_front().unwrap_or(false);
        confirms_ref.lock().unwrap().push(json!({
            "name": name,
            "args": Value::Object(args.clone()),
        }));
        allow.into()
    });

    let engine = FakeEngine::new(&tok, &vocab, req.think, req.calls, req.notes, req.reply).with_more(req.more);
    let mut chat = LocalChat::new(engine, tok, "fake-turn", false);
    chat.tools = req.tools;
    chat.tool_protocol = protocol;
    chat.tool_think = true;
    chat.tool_reflect = req.reflect;
    chat.web_override = web_override;
    chat.page_override = page_override;

    let cards = Map::new();
    let mut tool_events: Vec<Value> = Vec::new();
    let mut events: Vec<Value> = Vec::new();
    match chat.complete_with_confirm(&body, &cards, Some(confirm_cb), &mut |d: Delta| {
        match d {
            Delta::Tool(v) => tool_events.push(v),
            Delta::Compact(_) | Delta::Setting(_) => events.push(d.to_json()),
            _ => {}
        }
        true
    }) {
        Ok(outcome) => {
            let tool_table = extract_tool_table(&chat.tok, &chat.engine.toks);
            let confirms = confirms_log.lock().unwrap().clone();
            Ok(json!({
                "tool_table": tool_table,
                "reasoning": outcome.reasoning,
                "content": outcome.content,
                "finish": outcome.finish,
                "tools": outcome.tool_calls,
                "confirms": confirms,
                "events": events,
                "error": Value::Null,
            }))
        }
        Err(err) => {
            let tool_table = extract_tool_table(&chat.tok, &chat.engine.toks);
            let confirms = confirms_log.lock().unwrap().clone();
            Ok(json!({
                "tool_table": tool_table,
                "reasoning": "",
                "content": "",
                "finish": "",
                "tools": tool_events,
                "confirms": confirms,
                "events": events,
                "error": err.to_string(),
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ascii_vocab() -> (Vocab, u32) {
        let mut table: Vec<Option<Vec<u8>>> = vec![None; 64];
        for b in 0..128u8 {
            table.push(Some(vec![b]));
        }
        let close2 = table.len() as u32;
        table.push(Some(b"}}".to_vec()));
        (Vocab::new(table), close2)
    }

    fn tok_of(b: u8) -> u32 {
        64 + u32::from(b)
    }

    fn argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    }

    #[test]
    fn phase_tracks_think_chained_calls_and_body() {
        let seq = [
            tokens::THINK_START,
            tok_of(b'a'),
            tokens::THINK_END,
            tokens::TOOL_CALL,
            tok_of(b'{'),
            tokens::TOOL_RESULT,
            tok_of(b'r'),
            tokens::TOOL_END,
            tokens::TOOL_CALL,
            tok_of(b'{'),
            tok_of(b'}'),
            tokens::TOOL_RESULT,
            tok_of(b'z'),
            tokens::TOOL_END,
            tok_of(b'o'),
            tok_of(b'k'),
        ];
        assert_eq!(parse_phase(&seq[..2]), TurnPhase::Think { note_idx: None, emitted: &seq[1..2] });
        assert_eq!(parse_phase(&seq[..3]), TurnPhase::Body { done_calls: 0, noted_calls: 0, emitted: &[] });
        assert_eq!(parse_phase(&seq[..5]), TurnPhase::Call { call_idx: 0, emitted: &seq[4..5] });
        assert_eq!(parse_phase(&seq[..7]), TurnPhase::ToolResult);
        assert_eq!(parse_phase(&seq[..8]), TurnPhase::Body { done_calls: 1, noted_calls: 0, emitted: &[] });
        assert_eq!(parse_phase(&seq[..11]), TurnPhase::Call { call_idx: 1, emitted: &seq[9..11] });
        assert_eq!(parse_phase(&seq), TurnPhase::Body { done_calls: 2, noted_calls: 0, emitted: &seq[14..16] });
    }

    #[test]
    fn fake_engine_follows_script_and_recovers_after_divergence() {
        let (vocab, close2) = ascii_vocab();
        let gen_prompt = vec![tokens::IM_START, tok_of(b'a'), tok_of(b'\n')];
        let mut eng = FakeEngine::from_parts(
            512,
            vocab.v,
            gen_prompt.clone(),
            &vocab,
            b"hi".to_vec(),
            vec![b"{1}}".to_vec(), b"{2}}".to_vec()],
            Vec::new(),
            b"ok".to_vec(),
        );
        assert_eq!(eng.max_len(), 512);
        assert_eq!(eng.prefill_chunk(), 64);
        assert!(eng.can_truncate());

        let mut init = gen_prompt;
        init.push(tokens::THINK_START);
        assert_eq!(argmax(&eng.step(&init).unwrap()), tok_of(b'h'));
        assert_eq!(argmax(&eng.step(&[tok_of(b'h')]).unwrap()), tok_of(b'i'));
        assert_eq!(argmax(&eng.step(&[tok_of(b'i')]).unwrap()), tokens::THINK_END);

        assert_eq!(argmax(&eng.step(&[tokens::THINK_END]).unwrap()), tokens::TOOL_CALL);
        assert_eq!(argmax(&eng.step(&[tokens::TOOL_CALL]).unwrap()), tok_of(b'{'));
        let after_diverge = eng.step(&[tok_of(b'{'), tok_of(b'x')]).unwrap();
        assert_eq!(argmax(&after_diverge), close2);

        let after_first = eng.step(&[close2, tokens::TOOL_RESULT, tok_of(b'R'), tokens::TOOL_END]).unwrap();
        assert_eq!(argmax(&after_first), tokens::TOOL_CALL);
        assert_eq!(argmax(&eng.step(&[tokens::TOOL_CALL]).unwrap()), tok_of(b'{'));
        assert_eq!(argmax(&eng.step(&[tok_of(b'{'), tok_of(b'2')]).unwrap()), close2);
        assert_eq!(argmax(&eng.step(&[close2]).unwrap()), tokens::TOOL_RESULT);

        let after_second = eng.step(&[tokens::TOOL_RESULT, tok_of(b'Z'), tokens::TOOL_END]).unwrap();
        assert_eq!(argmax(&after_second), tok_of(b'o'));
        assert_eq!(argmax(&eng.step(&[tok_of(b'o')]).unwrap()), tok_of(b'k'));
        assert_eq!(argmax(&eng.step(&[tok_of(b'k')]).unwrap()), tokens::IM_END);

        let before = eng.pos();
        eng.truncate(before - 1).unwrap();
        assert_eq!(eng.pos(), before - 1);
        eng.reset();
        assert_eq!(eng.pos(), 0);
    }

    #[test]
    fn run_turn_errors_return_valid_json() {
        for bad in ["not-json", "{}"] {
            let v: Value = serde_json::from_str(&run_turn(bad)).expect("錯誤回傳要是合法 JSON");
            assert!(v["error"].as_str().is_some_and(|s| !s.is_empty()), "{v}");
            assert_eq!(v["tools"], json!([]));
        }
        let e: Value = serde_json::from_str(&error_json("boom")).unwrap();
        assert_eq!(e["error"], "boom");
    }

    #[test]
    fn fake_engine_emits_interleaved_notes_and_slash_runs_without_model() {
        let (vocab, close2) = ascii_vocab();
        let gen_prompt = vec![tokens::IM_START, tok_of(b'a'), tok_of(b'\n')];
        let mut eng = FakeEngine::from_parts(
            512,
            vocab.v,
            gen_prompt.clone(),
            &vocab,
            b"t0".to_vec(),
            vec![b"{1}}".to_vec(), b"{2}}".to_vec()],
            vec![b"n1".to_vec(), b"".to_vec()],
            b"ok".to_vec(),
        );
        let mut init = gen_prompt;
        init.push(tokens::THINK_START);
        assert_eq!(argmax(&eng.step(&init).unwrap()), tok_of(b't'));
        let after_c0 = eng
            .step(&[tok_of(b't'), tok_of(b'0'), tokens::THINK_END, tokens::TOOL_CALL, tok_of(b'{'), tok_of(b'1'), close2, tokens::TOOL_RESULT, tok_of(b'R'), tokens::TOOL_END])
            .unwrap();
        assert_eq!(argmax(&after_c0), tokens::THINK_START);
        assert_eq!(argmax(&eng.step(&[tokens::THINK_START]).unwrap()), tok_of(b'n'));
        assert_eq!(argmax(&eng.step(&[tok_of(b'n')]).unwrap()), tok_of(b'1'));
        assert_eq!(argmax(&eng.step(&[tok_of(b'1')]).unwrap()), tokens::THINK_END);
        assert_eq!(argmax(&eng.step(&[tokens::THINK_END]).unwrap()), tokens::TOOL_CALL);
        let after_c1 = eng
            .step(&[tokens::TOOL_CALL, tok_of(b'{'), tok_of(b'2'), close2, tokens::TOOL_RESULT, tok_of(b'Z'), tokens::TOOL_END])
            .unwrap();
        assert_eq!(argmax(&after_c1), tok_of(b'o'));

        let out: Value = serde_json::from_str(&run_turn(
            r#"{"slash":"/web_search 玉山","web":"fake"}"#,
        ))
        .unwrap();
        assert_eq!(out["finish"], "slash");
        assert!(out["content"].as_str().unwrap().contains("玉山是臺灣的最高峰，海拔3952公尺。"));
        assert_eq!(out["tools"][0]["name"], "web_search");
        assert_eq!(out["tools"][0]["direct"], true);

        let page: Value = serde_json::from_str(&run_turn(r#"{"slash":"/web_fetch https://example.com/yushan","web":"fake"}"#)).unwrap();
        assert_eq!(page["finish"], "slash", "{page}");
        assert_eq!(page["tools"][0]["name"], "web_fetch", "{page}");
        assert!(page["content"].as_str().unwrap().contains("玉山主峰海拔3952公尺"), "{page}");
        assert!(!page["content"].as_str().unwrap().contains("選單"), "{page}");
        let unseen: Value = serde_json::from_str(&run_turn(r#"{"slash":"/web_fetch w3","web":"fake"}"#)).unwrap();
        assert_eq!(unseen["tools"][0]["result"], nslm_core::fetch::ERR_NOT_SEEN, "{unseen}");

        let kb_out: Value = serde_json::from_str(&run_turn(
            r#"{"slash":"/kb_search 音量","kb":[{"title":"手冊","text":"音量範圍 0 到 100。","tags":""}]}"#,
        ))
        .unwrap();
        assert_eq!(kb_out["finish"], "slash");
        assert!(kb_out["content"].as_str().unwrap().contains("音量範圍 0 到 100。"));

        let off: Value = serde_json::from_str(&run_turn(
            r#"{"slash":"/calc 1+1","enabled_tools":[]}"#,
        ))
        .unwrap();
        assert_eq!(off["finish"], "slash");
        assert_eq!(off["content"], nslm_core::slash::ERR_DISABLED);
        assert_eq!(off["tools"], json!([]));
        assert_eq!(off["confirms"], json!([]));
    }

    #[test]
    fn turn_args_supports_agent2_fields_and_protocol3() {
        let req: TurnArgs = serde_json::from_value(json!({
            "user": "@記憶 過敏",
            "mode": "ask",
            "confirm": [true, false],
            "overflow": [{"role": "user", "content": "我的車停在 B2-37 號車位"}],
            "archive": [{"id": "a1", "time": "2026-11-29", "card": "", "adult": false, "messages": []}],
            "conv_id": "cur",
            "card_id": "rp",
            "protocol": 3,
            "now": "2026-12-02 15:00",
        }))
        .unwrap();
        let body = build_request_body(&req, &req.user);
        assert_eq!(body["options"]["mode"], "ask");
        assert_eq!(body["conv_id"], "cur");
        assert_eq!(body["card_id"], "rp");
        assert_eq!(body["overflow"].as_array().unwrap().len(), 1);
        assert_eq!(body["archive"].as_array().unwrap().len(), 1);
        assert_eq!(req.confirm, vec![true, false]);
        assert_eq!(req.protocol, Some(3));

        let tok_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/tokenizer/bbpe32k-zh3");
        if !tok_dir.join("tokenizer.json").is_file() {
            return;
        }
        let ask_args = json!({
            "model_dir": tok_dir.display().to_string(),
            "tools": ["remind_add", "current_time"],
            "protocol": 4,
            "mode": "ask",
            "confirm": [true, false],
            "now": "2026-12-02 15:00",
            "user": "明天九點開會，另外五分鐘後叫我",
            "think": "先設明天的提醒，再設五分鐘後的",
            "calls": [
                r#"{"name":"remind_add","arguments":{"text":"開會","hour":9,"day":"明天"}}"#,
                r#"{"name":"remind_add","arguments":{"text":"泡麵","in_minutes":5}}"#,
            ],
            "reply": "提醒已設好，計時沒有同意。",
        });
        let out: Value = serde_json::from_str(&run_turn(&ask_args.to_string())).unwrap();
        assert_eq!(out["error"], Value::Null, "{out}");
        assert_eq!(out["finish"], "stop");
        assert!(out["tool_table"].as_str().unwrap().contains("day?:今天|明天|後天"), "{out}");
        assert!(out["tool_table"].as_str().unwrap().contains("in_minutes?:int"), "{out}");
        assert_eq!(out["confirms"].as_array().unwrap().len(), 2);
        assert_eq!(out["confirms"][0]["name"], "remind_add");
        assert_eq!(out["confirms"][1]["name"], "remind_add");
        assert_eq!(out["tools"][0]["result"], "已設定 r1：12/3（四）09:00 開會");
        assert_eq!(out["tools"][1]["result"], nslm_core::tools::ERR_DENIED);

        let err_args = json!({
            "model_dir": tok_dir.display().to_string(),
            "tools": ["mem_search"],
            "user": "@網頁(沒有關括號 台北101",
            "reply": "不應走到模型",
        });
        let err_out: Value = serde_json::from_str(&run_turn(&err_args.to_string())).unwrap();
        assert_eq!(err_out["error"], Value::Null, "{err_out}");
        assert_eq!(err_out["finish"], "mention");
        assert_eq!(err_out["content"], nslm_core::mention::ERR_PAREN);
    }

    #[test]
    fn memory_files_and_rules_reach_the_core() {
        let files = json!([{"title": "飲食", "body": "- [stated] 不吃香菜", "updated": "2026-12-01 09:00"}]);
        let req: TurnArgs = serde_json::from_value(json!({
            "user": "x",
            "master": false,
            "rules": {"calc": "deny"},
            "autocompact": 2500,
            "memory_files": files,
            "history": [{"role": "user", "content": "早"}, {"role": "assistant", "content": "早安。"}],
        }))
        .unwrap();
        let body = build_request_body(&req, &req.user);
        assert_eq!(body["tools"], false);
        assert_eq!(body["options"]["tools"], false);
        assert_eq!(body["options"]["rules"]["calc"], "deny");
        assert_eq!(body["options"]["autocompact"], 2500);
        assert_eq!(body["memory_files"][0]["title"], "飲食");
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);

        let tok_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/tokenizer/bbpe32k-zh3");
        if !tok_dir.join("tokenizer.json").is_file() {
            return;
        }
        let args = json!({
            "model_dir": tok_dir.display().to_string(),
            "tools": ["current_time", "mem_write", "mem_read"],
            "protocol": 4,
            "now": "2026-12-03 09:00",
            "memory_files": files,
            "user": "我對花生過敏",
            "think": "使用者說了自己的過敏，先記下來。",
            "calls": [r#"{"name":"mem_write","arguments":{"title":"飲食","content":"[stated] 不吃香菜；[stated] 對花生過敏"}}"#],
            "reply": "好，我會注意。",
        });
        let out: Value = serde_json::from_str(&run_turn(&args.to_string())).unwrap();
        assert_eq!(out["error"], Value::Null, "{out}");
        assert!(out["tool_table"].as_str().unwrap().contains("mem_write("), "{out}");
        assert_eq!(out["tools"][0]["result"], "已儲存記憶：飲食", "{out}");
        assert_eq!(out["tools"][0]["memfile"]["body"], "- [stated] 不吃香菜\n- [stated] 對花生過敏", "{out}");
        assert_eq!(out["tools"][0]["memfile"]["before"], "- [stated] 不吃香菜", "{out}");

        let denied = json!({
            "model_dir": tok_dir.display().to_string(), "tools": ["calc", "current_time"], "protocol": 4, "now": "2026-12-03 09:00",
            "rules": {"calc": "deny"}, "user": "現在幾點", "think": "查時間。", "calls": [r#"{"name":"current_time","arguments":{}}"#], "reply": "九點。",
        });
        let out: Value = serde_json::from_str(&run_turn(&denied.to_string())).unwrap();
        assert_eq!(out["error"], Value::Null, "{out}");
        let table = out["tool_table"].as_str().unwrap();
        assert!(table.contains("current_time(") && !table.contains("calc("), "{out}");
        assert!(out["tools"][0]["result"].as_str().unwrap().contains("09:00"), "{out}");
        let off = json!({
            "model_dir": tok_dir.display().to_string(), "tools": ["calc", "current_time"], "protocol": 4, "now": "2026-12-03 09:00",
            "master": false, "user": "你好", "think": "", "calls": [], "reply": "你好。",
        });
        let out: Value = serde_json::from_str(&run_turn(&off.to_string())).unwrap();
        assert_eq!(out["error"], Value::Null, "{out}");
        assert_eq!(out["tool_table"], "", "{out}");
    }
}
