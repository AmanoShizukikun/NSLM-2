use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::grammar::{
    build_call_dfa, build_json_dfa, parse_call, usable_specs, ByteSet, CallSpec, Matcher, St, Vocab, U8_DEAD, U8_PEND,
};
use crate::protocol::tokens::{IM_END, THINK_END, THINK_START, TOOL_CALL, TOOL_RESULT};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Start,
    Think,
    Dsl,
    Body,
    ToolWait,
    Done,
}

#[derive(Debug, Clone)]
pub struct TurnConfig {
    pub thinking: bool,
    pub tools: Vec<CallSpec>,
    pub max_think_tokens: usize,
    pub min_think_tokens: usize,
    pub think_loop_window: usize,
    pub think_loop_repeats: usize,
    pub body_loop_window: usize,
    pub body_loop_repeats: usize,
    pub max_new_tokens: usize,
    pub max_tool_rounds: usize,
    pub reflect: bool,
    pub reflect_tokens: usize,
    pub force_tool: String,
    pub min_text_tokens: usize,
}

impl Default for TurnConfig {
    fn default() -> Self {
        TurnConfig {
            thinking: false,
            tools: Vec::new(),
            max_think_tokens: 96,
            min_think_tokens: 1,
            think_loop_window: 16,
            think_loop_repeats: 3,
            body_loop_window: 16,
            body_loop_repeats: 3,
            max_new_tokens: 256,
            max_tool_rounds: 2,
            reflect: false,
            reflect_tokens: 64,
            force_tool: String::new(),
            min_text_tokens: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TurnEvent {
    Text(String),
    Think(String),
    ToolCall(Value),
    Done(String),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{code}（token {tid}）")]
pub struct FsmViolation {
    pub code: String,
    pub tid: u32,
}

fn violation(code: &str, tid: u32) -> FsmViolation {
    FsmViolation { code: code.into(), tid }
}

pub struct TurnFsm<'a> {
    vocab: &'a Vocab,
    cfg: TurnConfig,
    tool_specs: Vec<CallSpec>,
    m_tool: Option<Arc<Matcher>>,
    m_force: Option<Arc<Matcher>>,
    dsl_matcher: Option<Arc<Matcher>>,
    tool_need: usize,
    text_masks: HashMap<(u8, u8), Arc<Vec<bool>>>,
    pub phase: Phase,
    u8: u8,
    think_done: bool,
    think_count: usize,
    spent: usize,
    pub gen_count: usize,
    pub forced_count: usize,
    think_ids: Vec<u32>,
    think_windows: HashMap<Vec<u32>, usize>,
    pub think_looped: bool,
    body_ids: Vec<u32>,
    body_windows: HashMap<Vec<u32>, usize>,
    pub body_looped: bool,
    note_at: Option<usize>,
    note_count: usize,
    noted_round: usize,
    lead_think_len: usize,
    text_tokens: usize,
    tool_rounds: usize,
    tools_closed: bool,
    body_started: bool,
    dsl_state: Option<St>,
    dsl_bytes: Vec<u8>,
    text_bytes: Vec<u8>,
    think_bytes: Vec<u8>,
    text_emitted: usize,
    think_emitted: usize,
    pub tool_calls: Vec<Value>,
    pub stop_reason: String,
    budget_closed: bool,
}

pub fn tool_matcher(tools: &[CallSpec]) -> Option<Arc<Matcher>> {
    let specs = usable_specs(tools);
    if specs.is_empty() {
        return None;
    }
    let dfa = if specs.iter().all(|s| s.json) { build_json_dfa(&specs) } else { build_call_dfa(&specs) };
    Some(Arc::new(Matcher::new(dfa)))
}

impl<'a> TurnFsm<'a> {
    pub fn new(
        vocab: &'a Vocab,
        cfg: TurnConfig,
        matcher: Option<Arc<Matcher>>,
        prefilled: &[u32],
    ) -> Result<TurnFsm<'a>, FsmViolation> {
        let tool_specs = usable_specs(&cfg.tools);
        let m_tool = if tool_specs.is_empty() { None } else { matcher };
        let tool_need = m_tool.as_ref().map_or(0, |m| m.max_completion() + 2);
        let m_force = if cfg.force_tool.is_empty() {
            None
        } else {
            let spec = tool_specs
                .iter()
                .find(|s| s.name == cfg.force_tool)
                .ok_or_else(|| violation(&format!("指定的工具不在這一輪的工具表裡：{}", cfg.force_tool), TOOL_CALL))?;
            tool_matcher(std::slice::from_ref(spec))
        };
        let think_done = !cfg.thinking;
        let mut fsm = TurnFsm {
            vocab,
            cfg,
            tool_specs,
            m_tool,
            m_force,
            dsl_matcher: None,
            tool_need,
            text_masks: HashMap::new(),
            phase: Phase::Start,
            u8: 0,
            think_done,
            think_count: 0,
            spent: 0,
            gen_count: 0,
            forced_count: 0,
            think_ids: Vec::new(),
            think_windows: HashMap::new(),
            think_looped: false,
            body_ids: Vec::new(),
            body_windows: HashMap::new(),
            body_looped: false,
            note_at: None,
            note_count: 0,
            noted_round: 0,
            lead_think_len: 0,
            text_tokens: 0,
            tool_rounds: 0,
            tools_closed: false,
            body_started: false,
            dsl_state: None,
            dsl_bytes: Vec::new(),
            text_bytes: Vec::new(),
            think_bytes: Vec::new(),
            text_emitted: 0,
            think_emitted: 0,
            tool_calls: Vec::new(),
            stop_reason: String::new(),
            budget_closed: false,
        };
        for &t in prefilled {
            fsm.push(t, true, false, false)?;
        }
        Ok(fsm)
    }

    pub fn think_tokens(&self) -> usize {
        self.think_count
    }
    pub fn spent(&self) -> usize {
        self.spent
    }

    fn remaining(&self) -> isize {
        self.cfg.max_new_tokens as isize - self.spent as isize
    }

    fn repeats(ids: &mut Vec<u32>, windows: &mut HashMap<Vec<u32>, usize>, tid: u32, w: usize, n: usize) -> bool {
        if n == 0 || w == 0 {
            return false;
        }
        ids.push(tid);
        if ids.len() < w {
            return false;
        }
        let c = windows.entry(ids[ids.len() - w..].to_vec()).or_insert(0);
        *c += 1;
        *c >= n
    }

    fn watch_think_loop(&mut self, tid: u32) {
        let (w, n) = (self.cfg.think_loop_window, self.cfg.think_loop_repeats);
        if Self::repeats(&mut self.think_ids, &mut self.think_windows, tid, w, n) {
            self.think_looped = true;
        }
    }

    fn watch_body_loop(&mut self, tid: u32) {
        let (w, n) = (self.cfg.body_loop_window, self.cfg.body_loop_repeats);
        if Self::repeats(&mut self.body_ids, &mut self.body_windows, tid, w, n) {
            self.body_looped = true;
        }
    }

    fn text_mask(&mut self, mode: u8) -> Arc<Vec<bool>> {
        let key = (self.u8, mode);
        if let Some(m) = self.text_masks.get(&key) {
            return m.clone();
        }
        let flags = self.vocab.flags(ByteSet::Text);
        let pend = U8_PEND[self.u8 as usize];
        let m: Vec<bool> = (0..self.vocab.v)
            .map(|tid| {
                let nxt = self.vocab.utf8_after(self.u8, tid);
                nxt != U8_DEAD && flags[tid] && (mode != 1 || nxt == 0) && (mode != 2 || self.vocab.nbytes[tid] <= pend)
            })
            .collect();
        let m = Arc::new(m);
        self.text_masks.insert(key, m.clone());
        m
    }

    fn free(&mut self, tight: bool) -> Vec<bool> {
        let mode = if !tight {
            0
        } else if self.u8 != 0 {
            2
        } else {
            1
        };
        self.text_mask(mode).as_ref().clone()
    }

    fn only(&self, tid: u32) -> Vec<bool> {
        let mut m = vec![false; self.vocab.v];
        m[tid as usize] = true;
        m
    }

    pub fn allowed(&mut self) -> Vec<bool> {
        if self.phase == Phase::Start {
            if !self.think_done {
                return self.only(THINK_START);
            }
            self.phase = Phase::Body;
        }
        match self.phase {
            Phase::Think => {
                let mut left = self.cfg.max_think_tokens as isize - self.think_count as isize;
                if self.note_at.is_some() {
                    left = self.cfg.reflect_tokens as isize - self.note_count as isize;
                }
                if (left <= 0 || self.think_looped) && self.u8 == 0 {
                    return self.only(THINK_END);
                }
                let mut m = self.free(left <= 3);
                let wrote = if self.note_at.is_some() {
                    self.note_count >= 1
                } else {
                    self.think_count >= self.cfg.min_think_tokens
                };
                if self.u8 == 0 && wrote {
                    m[THINK_END as usize] = true;
                }
                m
            }
            Phase::Dsl => {
                let matcher = self.dsl_matcher.clone().expect("DSL 階段一定有工具");
                let st = self.dsl_state.expect("DSL 階段一定有狀態");
                if matcher.dfa.accepting(st) {
                    return self.only(TOOL_RESULT);
                }
                if self.remaining() <= matcher.max_completion() as isize + 2 {
                    self.budget_closed = true;
                    let b = matcher.dfa.completion(st)[0];
                    return self.only(self.vocab.byte_token[b as usize] as u32);
                }
                matcher.allowed(self.vocab, st).as_ref().clone()
            }
            Phase::Body => {
                if self.m_force.is_some() {
                    return self.only(TOOL_CALL);
                }
                let rem = self.remaining();
                if rem <= 1 && self.u8 == 0 {
                    self.budget_closed = true;
                    return self.only(IM_END);
                }
                if self.body_looped && self.u8 == 0 {
                    return self.only(IM_END);
                }
                let mut m = self.free(rem <= 4);
                if self.u8 == 0 {
                    if self.text_tokens >= self.cfg.min_text_tokens {
                        m[IM_END as usize] = true;
                    }
                    if self.m_tool.is_some()
                        && !self.body_started
                        && !self.tools_closed
                        && self.tool_rounds < self.cfg.max_tool_rounds
                        && rem > self.tool_need as isize + 4
                    {
                        m[TOOL_CALL as usize] = true;
                    }
                    if self.cfg.reflect && !self.body_started && self.tool_rounds > self.noted_round {
                        m[THINK_START as usize] = true;
                    }
                }
                m
            }
            _ => panic!("TOOLWAIT／DONE 沒有下一個 token：先 feed_tool_result() 或結束這一輪"),
        }
    }

    pub fn forced(&mut self) -> Option<u32> {
        if matches!(self.phase, Phase::ToolWait | Phase::Done) {
            return None;
        }
        let m = self.allowed();
        let mut it = m.iter().enumerate().filter(|(_, &x)| x);
        let first = it.next()?;
        it.next().is_none().then_some(first.0 as u32)
    }

    pub fn forced_bytes(&self) -> Vec<u8> {
        let (Phase::Dsl, Some(m), Some(mut st)) = (self.phase, self.dsl_matcher.as_ref(), self.dsl_state) else {
            return Vec::new();
        };
        let d = &m.dfa;
        let mut out = Vec::new();
        while let St::D(s) = st {
            if d.accept[s] || d.trans[s].len() != 1 {
                break;
            }
            let (b, t) = d.trans[s][0];
            out.push(b);
            st = d.norm(t);
        }
        out
    }

    pub fn push(&mut self, tid: u32, check: bool, count: bool, forced: bool) -> Result<Vec<TurnEvent>, FsmViolation> {
        if matches!(self.phase, Phase::ToolWait | Phase::Done) {
            return Err(violation(
                if self.phase == Phase::Done { "token_after_done" } else { "token_while_waiting_tool" },
                tid,
            ));
        }
        if check && !self.allowed().get(tid as usize).copied().unwrap_or(false) {
            return Err(violation("not_allowed", tid));
        }
        let mut ev = Vec::new();
        if count {
            self.gen_count += 1;
            self.forced_count += usize::from(forced);
            if !matches!(self.phase, Phase::Think | Phase::Dsl) && !matches!(tid, THINK_START | TOOL_CALL | TOOL_RESULT)
            {
                self.spent += 1;
            }
        }
        match tid {
            THINK_START => {
                self.think_ids.clear();
                self.think_windows.clear();
                self.think_looped = false;
                if self.think_done {
                    self.note_at = Some(self.think_bytes.len());
                    self.note_count = 0;
                    ev.push(TurnEvent::Think("\n".into()));
                }
                self.phase = Phase::Think;
            }
            THINK_END => {
                self.flush(&mut ev, true);
                if let Some(at) = self.note_at.take() {
                    let note = String::from_utf8_lossy(&self.think_bytes[at..self.think_emitted]).into_owned();
                    if let Some(last) = self.tool_calls.last_mut().and_then(Value::as_object_mut) {
                        last.insert("think".into(), Value::String(note));
                    }
                    self.noted_round = self.tool_rounds;
                } else {
                    self.lead_think_len = self.think_emitted;
                }
                self.think_done = true;
                self.phase = Phase::Start;
            }
            TOOL_CALL => {
                let m = self
                    .m_force
                    .take()
                    .or_else(|| self.m_tool.clone())
                    .ok_or_else(|| violation("channel_not_enabled:tool", tid))?;
                self.phase = Phase::Dsl;
                self.dsl_state = Some(m.dfa.initial());
                self.dsl_matcher = Some(m);
                self.dsl_bytes.clear();
            }
            TOOL_RESULT => {
                let raw = String::from_utf8(self.dsl_bytes.clone()).map_err(|_| violation("dsl_invalid", tid))?;
                let (name, args) = parse_call(&raw, &self.tool_specs).ok_or_else(|| violation("dsl_invalid", tid))?;
                let rec = json!({ "name": name, "args": Value::Object(args), "raw": raw });
                self.tool_calls.push(rec.clone());
                self.phase = Phase::ToolWait;
                ev.push(TurnEvent::ToolCall(rec));
            }
            IM_END => {
                self.flush(&mut ev, false);
                self.phase = Phase::Done;
                self.stop_reason = if self.body_looped {
                    "loop"
                } else if self.budget_closed {
                    "length"
                } else {
                    "eos"
                }
                .into();
                ev.push(TurnEvent::Done(self.stop_reason.clone()));
            }
            _ => {
                let data = self
                    .vocab
                    .token_bytes
                    .get(tid as usize)
                    .cloned()
                    .flatten()
                    .ok_or_else(|| violation("control_token_leak", tid))?;
                if self.phase == Phase::Dsl {
                    self.dsl_bytes.extend_from_slice(&data);
                    let m = self.dsl_matcher.clone().expect("DSL 階段一定有工具");
                    self.dsl_state = Some(
                        m.advance(self.vocab, self.dsl_state.expect("DSL 狀態"), tid as usize)
                            .ok_or_else(|| violation("dsl_invalid", tid))?,
                    );
                } else {
                    self.u8 = self.vocab.utf8_after(self.u8, tid as usize);
                    if self.u8 == U8_DEAD {
                        return Err(violation("invalid_utf8", tid));
                    }
                    if self.phase == Phase::Think {
                        self.think_count += 1;
                        if self.note_at.is_some() {
                            self.note_count += 1;
                        }
                        self.think_bytes.extend_from_slice(&data);
                        self.watch_think_loop(tid);
                        self.flush(&mut ev, true);
                    } else {
                        self.phase = Phase::Body;
                        self.text_tokens += 1;
                        self.body_started = true;
                        self.text_bytes.extend_from_slice(&data);
                        self.watch_body_loop(tid);
                        self.flush(&mut ev, false);
                    }
                }
            }
        }
        Ok(ev)
    }

    pub fn feed_tool_result(&mut self) {
        assert_eq!(self.phase, Phase::ToolWait, "目前沒有在等工具結果");
        self.tool_rounds += 1;
        self.phase = Phase::Body;
    }

    pub fn close_tools(&mut self) {
        self.tools_closed = true;
    }

    fn flush(&mut self, ev: &mut Vec<TurnEvent>, think: bool) {
        if self.u8 != 0 {
            return;
        }
        let (buf, done) =
            if think { (&self.think_bytes, self.think_emitted) } else { (&self.text_bytes, self.text_emitted) };
        if buf.len() > done {
            let s = String::from_utf8_lossy(&buf[done..]).into_owned();
            let n = buf.len();
            if think {
                self.think_emitted = n;
                ev.push(TurnEvent::Think(s));
            } else {
                self.text_emitted = n;
                ev.push(TurnEvent::Text(s));
            }
        }
    }

    pub fn done(&self) -> bool {
        self.phase == Phase::Done
    }
    pub fn waiting_tool(&self) -> bool {
        self.phase == Phase::ToolWait
    }
    pub fn free_text(&self) -> bool {
        matches!(self.phase, Phase::Think | Phase::Body)
    }
    pub fn final_text(&self) -> String {
        String::from_utf8_lossy(&self.text_bytes[..self.text_emitted]).into_owned()
    }
    pub fn reasoning(&self) -> String {
        if !self.cfg.thinking {
            return String::new();
        }
        let len = if self.think_done { self.lead_think_len } else { self.think_emitted };
        String::from_utf8_lossy(&self.think_bytes[..len]).into_owned()
    }
    pub fn args_map(call: &Value) -> Map<String, Value> {
        call["args"].as_object().cloned().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools;

    fn byte_vocab() -> Vocab {
        let mut table: Vec<Option<Vec<u8>>> = vec![None; 64];
        for b in 0..=255u8 {
            table.push(Some(vec![b]));
        }
        Vocab::new(table)
    }

    fn push_str(fsm: &mut TurnFsm<'_>, vocab: &Vocab, text: &str) -> Vec<TurnEvent> {
        let mut out = Vec::new();
        for tid in vocab.encode_bytes(text.as_bytes()).unwrap() {
            out.extend(fsm.push(tid, true, true, false).unwrap());
        }
        out
    }

    fn push_tool_call(fsm: &mut TurnFsm<'_>, vocab: &Vocab, raw: &str) {
        fsm.push(TOOL_CALL, true, true, false).unwrap();
        push_str(fsm, vocab, raw);
        fsm.push(TOOL_RESULT, true, true, false).unwrap();
        assert!(fsm.waiting_tool());
    }

    #[test]
    fn reflect_interleaved_thinking_flow_and_constraints() {
        let vocab = byte_vocab();
        let specs = vec![tools::spec("calc", 2).unwrap(), tools::spec("kb_search", 2).unwrap()];
        let matcher = tool_matcher(&specs);
        let cfg = TurnConfig {
            thinking: true,
            tools: specs,
            max_think_tokens: 200,
            min_think_tokens: 1,
            max_new_tokens: 512,
            max_tool_rounds: 4,
            reflect: true,
            reflect_tokens: 64,
            ..TurnConfig::default()
        };
        let mut fsm = TurnFsm::new(&vocab, cfg, matcher, &[THINK_START]).unwrap();

        push_str(&mut fsm, &vocab, "先算一下");
        fsm.push(THINK_END, true, true, false).unwrap();
        assert!(!fsm.allowed()[THINK_START as usize], "呼叫工具前不應允許第二次 THINK_START");

        push_tool_call(&mut fsm, &vocab, r#"{"name":"calc","arguments":{"expr":"1+1"}}"#);
        fsm.feed_tool_result();
        assert!(fsm.allowed()[THINK_START as usize], "第一次工具結果之後應允許穿插思考");

        let start_evs = fsm.push(THINK_START, true, true, false).unwrap();
        assert_eq!(start_evs, vec![TurnEvent::Think("\n".into())]);
        push_str(&mut fsm, &vocab, "算出來是2，再查知識庫");
        fsm.push(THINK_END, true, true, false).unwrap();
        assert_eq!(fsm.tool_calls[0]["think"], "算出來是2，再查知識庫");
        assert!(!fsm.allowed()[THINK_START as usize], "同一個結果後面不可再進穿插思考");
        assert!(fsm.push(THINK_START, true, true, false).is_err());

        push_tool_call(&mut fsm, &vocab, r#"{"name":"kb_search","arguments":{"query":"音量"}}"#);
        fsm.feed_tool_result();
        assert!(fsm.allowed()[THINK_START as usize], "第二次工具結果之後應再次允許穿插思考");
        let start_evs2 = fsm.push(THINK_START, true, true, false).unwrap();
        assert_eq!(start_evs2, vec![TurnEvent::Think("\n".into())]);
        push_str(&mut fsm, &vocab, "資料齊了");
        fsm.push(THINK_END, true, true, false).unwrap();
        assert_eq!(fsm.tool_calls[1]["think"], "資料齊了");
        assert!(!fsm.allowed()[THINK_START as usize], "第二次結果也不可連續想兩次");

        push_str(&mut fsm, &vocab, "答案是2。");
        assert!(!fsm.allowed()[THINK_START as usize]);
        assert!(!fsm.allowed()[TOOL_CALL as usize]);
        fsm.push(IM_END, true, true, false).unwrap();
        assert!(fsm.done());

        assert_eq!(fsm.reasoning(), "先算一下");
        assert_eq!(fsm.final_text(), "答案是2。");
    }

    #[test]
    fn closing_tools_after_a_repeat_still_allows_the_note_and_the_reply() {
        let vocab = byte_vocab();
        let specs = vec![tools::spec("calc", 2).unwrap()];
        let matcher = tool_matcher(&specs);
        let cfg = TurnConfig {
            thinking: true,
            tools: specs,
            max_think_tokens: 200,
            min_think_tokens: 1,
            max_new_tokens: 512,
            max_tool_rounds: 6,
            reflect: true,
            reflect_tokens: 64,
            ..TurnConfig::default()
        };
        let mut fsm = TurnFsm::new(&vocab, cfg, matcher, &[THINK_START]).unwrap();
        push_str(&mut fsm, &vocab, "算一下");
        fsm.push(THINK_END, true, true, false).unwrap();
        push_tool_call(&mut fsm, &vocab, r#"{"name":"calc","arguments":{"expr":"1+1"}}"#);
        fsm.feed_tool_result();
        assert!(fsm.allowed()[TOOL_CALL as usize], "還沒重複時可以繼續呼叫");
        fsm.close_tools();
        assert!(!fsm.allowed()[TOOL_CALL as usize], "重複之後不能再呼叫工具");
        assert!(fsm.allowed()[THINK_START as usize], "重複之後仍可寫結果後的想法");
        fsm.push(THINK_START, true, true, false).unwrap();
        push_str(&mut fsm, &vocab, "結果一樣，直接回答");
        fsm.push(THINK_END, true, true, false).unwrap();
        assert!(!fsm.allowed()[TOOL_CALL as usize]);
        push_str(&mut fsm, &vocab, "是2。");
        fsm.push(IM_END, true, true, false).unwrap();
        assert_eq!(fsm.final_text(), "是2。");
    }

    #[test]
    fn reflect_disabled_never_allows_second_think() {
        let vocab = byte_vocab();
        let specs = vec![tools::spec("calc", 2).unwrap()];
        let matcher = tool_matcher(&specs);
        let cfg = TurnConfig {
            thinking: true,
            tools: specs,
            max_think_tokens: 200,
            max_new_tokens: 512,
            max_tool_rounds: 3,
            reflect: false,
            ..TurnConfig::default()
        };
        let mut fsm = TurnFsm::new(&vocab, cfg, matcher, &[THINK_START]).unwrap();
        push_str(&mut fsm, &vocab, "ok");
        fsm.push(THINK_END, true, true, false).unwrap();
        push_tool_call(&mut fsm, &vocab, r#"{"name":"calc","arguments":{"expr":"1+1"}}"#);
        fsm.feed_tool_result();
        assert!(!fsm.allowed()[THINK_START as usize], "reflect=false 不應允許穿插思考");
        assert!(fsm.push(THINK_START, true, true, false).is_err());
    }

    #[test]
    fn reflect_respects_independent_note_caps() {
        let vocab = byte_vocab();
        let specs = vec![tools::spec("calc", 2).unwrap()];
        let matcher = tool_matcher(&specs);
        let cfg = TurnConfig {
            thinking: true,
            tools: specs,
            max_think_tokens: 2,
            min_think_tokens: 1,
            max_new_tokens: 512,
            max_tool_rounds: 4,
            reflect: true,
            reflect_tokens: 3,
            ..TurnConfig::default()
        };
        let mut fsm = TurnFsm::new(&vocab, cfg, matcher, &[THINK_START]).unwrap();
        push_str(&mut fsm, &vocab, "ab");
        fsm.push(THINK_END, true, true, false).unwrap();

        push_tool_call(&mut fsm, &vocab, r#"{"name":"calc","arguments":{"expr":"1+1"}}"#);
        fsm.feed_tool_result();
        assert!(fsm.allowed()[THINK_START as usize]);
        fsm.push(THINK_START, true, true, false).unwrap();
        push_str(&mut fsm, &vocab, "xyz");
        assert_eq!(fsm.forced(), Some(THINK_END), "達到 reflect_tokens 上限後只允許 THINK_END");
        fsm.push(THINK_END, true, true, false).unwrap();
        assert_eq!(fsm.tool_calls[0]["think"], "xyz");

        push_tool_call(&mut fsm, &vocab, r#"{"name":"calc","arguments":{"expr":"2+2"}}"#);
        fsm.feed_tool_result();
        assert!(fsm.allowed()[THINK_START as usize]);
        fsm.push(THINK_START, true, true, false).unwrap();
        push_str(&mut fsm, &vocab, "pq");
        fsm.push(THINK_END, true, true, false).unwrap();
        assert_eq!(fsm.tool_calls[1]["think"], "pq");

        push_tool_call(&mut fsm, &vocab, r#"{"name":"calc","arguments":{"expr":"3+3"}}"#);
        fsm.feed_tool_result();
        assert!(fsm.allowed()[THINK_START as usize]);
        assert_eq!(fsm.reasoning(), "ab");
    }

    #[test]
    fn reflect_note_after_a_looping_lead_think_is_not_cut() {
        let vocab = byte_vocab();
        let specs = vec![tools::spec("calc", 2).unwrap()];
        let matcher = tool_matcher(&specs);
        let cfg = TurnConfig {
            thinking: true,
            tools: specs,
            max_think_tokens: 4096,
            max_new_tokens: 8192,
            max_tool_rounds: 3,
            reflect: true,
            reflect_tokens: 64,
            think_loop_window: 4,
            ..TurnConfig::default()
        };
        let mut fsm = TurnFsm::new(&vocab, cfg, matcher, &[THINK_START]).unwrap();
        while !fsm.think_looped {
            push_str(&mut fsm, &vocab, "ab");
        }
        fsm.push(THINK_END, true, true, false).unwrap();
        push_tool_call(&mut fsm, &vocab, r#"{"name":"calc","arguments":{"expr":"1+1"}}"#);
        fsm.feed_tool_result();
        fsm.push(THINK_START, true, true, false).unwrap();
        assert!(!fsm.allowed()[THINK_END as usize], "工具後推理不能一個字都沒寫就結束");
        push_str(&mut fsm, &vocab, "two");
        let allowed = fsm.allowed();
        assert!(allowed[THINK_END as usize] && allowed.iter().filter(|&&x| x).count() > 1);
    }

    #[test]
    fn body_loop_guard_ends_a_repeating_reply() {
        let vocab = byte_vocab();
        let mut fsm = TurnFsm::new(&vocab, TurnConfig { max_new_tokens: 8192, ..TurnConfig::default() }, None, &[]).unwrap();
        let mut pushed = 0;
        while !fsm.body_looped && pushed < 2000 {
            for b in "steam was delisted again, ".bytes() {
                fsm.push(vocab.byte_token[b as usize] as u32, true, true, false).unwrap();
                pushed += 1;
                if fsm.body_looped {
                    break;
                }
            }
        }
        assert!(fsm.body_looped && pushed < 200);
        assert_eq!(fsm.forced(), Some(IM_END));
        fsm.push(IM_END, true, true, false).unwrap();
        assert_eq!(fsm.stop_reason, "loop");
        let mut ok = TurnFsm::new(&vocab, TurnConfig { max_new_tokens: 8192, ..TurnConfig::default() }, None, &[]).unwrap();
        push_str(&mut ok, &vocab, "day one jiufen, day two tamsui, day three yangmingshan, day four rest.");
        assert!(!ok.body_looped);
    }
}
