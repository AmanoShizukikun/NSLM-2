//! 輸出串流的解析與取樣約束（`src/nslm/protocol/parser.py` 的移植）。
//!
//! - 只用 token ID 判斷通道：模型或使用者用「一般文字」寫出的 `<|act_start|>` 永遠只是文字。
//! - `banned_ids()`／`forced_id()` 給取樣層做遮罩：關閉的通道在取樣時就不可能出現。
//! - 截斷、重複、沒開的通道、控制 token 外洩都回報錯誤碼，內容不會混進最後的文字。
//!
//! 沒有移植的：`validate_action`（要技能清單與場景物件；應用程式和開發板伺服器一樣不開動作通道）。

use std::sync::OnceLock;

use regex::Regex;

use super::py_strip;
use super::tokens::{self, control_tokens, is_control};

pub const START: u8 = 0;
pub const THINK: u8 = 1;
pub const AFTER_THINK: u8 = 2;
pub const ACT: u8 = 3;
pub const TEXT: u8 = 4;
pub const DONE: u8 = 5;
pub const Q_THINK: u8 = 6;
pub const Q_ACT: u8 = 7;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    TextDelta(String),
    ThinkDelta(String),
    Action { raw: String },
    Error(String),
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionIntent {
    pub skill: String,
    /// 參數（照出現的順序）
    pub args: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseResult {
    pub final_text: String,
    pub reasoning: Option<String>,
    pub action_raw: Option<String>,
    pub action: Option<ActionIntent>,
    pub errors: Vec<String>,
    pub stop_reason: String,
    pub think_tokens: usize,
    pub act_tokens: usize,
}

const RESERVED_ARG_NAMES: [&str; 5] = ["session_id", "turn_id", "action_id", "user_id", "timestamp"];

/// `skill(k=v,...)` → 動作；`none`／`none()` → `Ok(None)`；格式錯誤 → `Err("invalid_action")`。
pub fn parse_action(raw: &str) -> Result<Option<ActionIntent>, String> {
    static ACTION: OnceLock<Regex> = OnceLock::new();
    static ARG: OnceLock<Regex> = OnceLock::new();
    let action = ACTION.get_or_init(|| Regex::new(r"(?s)^([a-z_][a-z0-9_]{0,31})\((.*)\)$").unwrap());
    let arg = ARG.get_or_init(|| Regex::new(r"^([a-z_][a-z0-9_]{0,31})=([A-Za-z0-9_\-:.]{1,64})$").unwrap());
    let invalid = || "invalid_action".to_string();
    let s = py_strip(raw);
    if s == "none" || s == "none()" {
        return Ok(None);
    }
    let m = action.captures(s).ok_or_else(invalid)?;
    let (skill, inner) = (m[1].to_string(), py_strip(&m[2]));
    let mut args: Vec<(String, String)> = Vec::new();
    if !inner.is_empty() {
        for part in inner.split(',') {
            let am = arg.captures(py_strip(part)).ok_or_else(invalid)?;
            let (k, v) = (am[1].to_string(), am[2].to_string());
            if args.iter().any(|(name, _)| *name == k) || RESERVED_ARG_NAMES.contains(&k.as_str()) {
                return Err(invalid());
            }
            args.push((k, v));
        }
    }
    Ok(Some(ActionIntent { skill, args }))
}

/// 串流解析器。`decode`：token ID 串 → 文字（分詞器的 decode）。
pub struct StreamParser<D: Fn(&[u32]) -> String> {
    decode: D,
    enable_thinking: bool,
    enable_actions: bool,
    max_think_tokens: usize,
    max_action_tokens: usize,
    pub state: u8,
    prev_state: u8,
    text: Vec<u32>,
    think: Vec<u32>,
    act: Vec<u32>,
    emitted_text: String,
    emitted_think: String,
    seen_think: bool,
    seen_act: bool,
    think_closed: bool,
    act_closed: bool,
    pub errors: Vec<String>,
    pub stop_reason: String,
}

impl<D: Fn(&[u32]) -> String> StreamParser<D> {
    pub fn new(decode: D, enable_thinking: bool, enable_actions: bool, prefilled: &[u32], max_think_tokens: usize, max_action_tokens: usize) -> Self {
        let mut p = Self {
            decode,
            enable_thinking,
            enable_actions,
            max_think_tokens,
            max_action_tokens,
            state: START,
            prev_state: START,
            text: Vec::new(),
            think: Vec::new(),
            act: Vec::new(),
            emitted_text: String::new(),
            emitted_think: String::new(),
            seen_think: false,
            seen_act: false,
            think_closed: false,
            act_closed: false,
            errors: Vec::new(),
            stop_reason: String::new(),
        };
        let mut ignored = Vec::new();
        for &t in prefilled {
            p.control(t, &mut ignored); // 生成提示已經預填的控制 token
        }
        p
    }

    // ---------- 取樣層的約束 ----------
    /// 這一步一定要是哪個 token（沒有就 None）。
    pub fn forced_id(&self) -> Option<u32> {
        if self.state == THINK && self.think.len() >= self.max_think_tokens {
            return Some(tokens::THINK_END); // 思考額度用完：強制關閉
        }
        if self.state == AFTER_THINK && self.enable_actions && !self.seen_act {
            return Some(tokens::ACT_START);
        }
        if self.state == ACT && self.act.len() >= self.max_action_tokens {
            return Some(tokens::ACT_END);
        }
        None
    }

    /// 這一步不可以出現的控制 token（由小到大）。
    pub fn banned_ids(&self) -> Vec<u32> {
        let mut allowed: Vec<u32> = Vec::new();
        match self.state {
            START => {
                if self.enable_thinking && !self.seen_think {
                    allowed.push(tokens::THINK_START);
                }
                if self.enable_actions && !self.seen_act && (!self.enable_thinking || self.seen_think) {
                    allowed.push(tokens::ACT_START);
                }
                if !self.enable_actions {
                    allowed.push(tokens::IM_END);
                }
            }
            THINK => allowed.push(tokens::THINK_END),
            ACT => allowed.push(tokens::ACT_END),
            TEXT | AFTER_THINK => allowed.push(tokens::IM_END),
            _ => {}
        }
        (0..tokens::NUM_RESERVED_IDS).filter(|t| !allowed.contains(t)).collect()
    }

    // ---------- 串流 ----------
    pub fn feed(&mut self, tid: u32) -> Vec<Event> {
        let mut ev = Vec::new();
        if self.state == DONE {
            self.err("token_after_done", &mut ev);
            return ev;
        }
        if is_control(tid) {
            self.control(tid, &mut ev);
            return ev;
        }
        match self.state {
            Q_THINK | Q_ACT => return ev, // 隔離區的內容直接丟掉，不進最後的文字
            THINK => {
                self.think.push(tid);
                if self.think.len() > self.max_think_tokens {
                    self.err("think_budget_exceeded", &mut ev);
                }
                self.delta(true, &mut ev);
                return ev;
            }
            ACT => {
                self.act.push(tid);
                if self.act.len() > self.max_action_tokens {
                    self.err("action_too_long", &mut ev);
                }
                return ev;
            }
            START | AFTER_THINK => {
                if self.enable_actions && !self.seen_act {
                    self.err("missing_action_block", &mut ev); // 當成沒有動作，繼續當一般文字
                    self.seen_act = true;
                    self.act_closed = true;
                }
                self.state = TEXT;
            }
            _ => {}
        }
        self.text.push(tid);
        self.delta(false, &mut ev);
        ev
    }

    fn control(&mut self, tid: u32, ev: &mut Vec<Event>) {
        match tid {
            tokens::IM_END | tokens::ENDOFTEXT => {
                match self.state {
                    THINK | Q_THINK => self.err("truncated_channel:think", ev),
                    ACT | Q_ACT => self.err("truncated_channel:act", ev),
                    _ => {}
                }
                self.state = DONE;
                self.stop_reason = "eos".into();
                ev.push(Event::Done);
            }
            tokens::THINK_START => {
                if !self.enable_thinking {
                    self.err("channel_not_enabled:think", ev);
                    self.prev_state = self.state;
                    self.state = Q_THINK;
                } else if self.seen_think || self.state != START {
                    self.err("duplicate_or_misplaced:think", ev);
                    self.prev_state = self.state;
                    self.state = Q_THINK;
                } else {
                    self.seen_think = true;
                    self.state = THINK;
                }
            }
            tokens::THINK_END => match self.state {
                THINK => {
                    self.think_closed = true;
                    self.state = AFTER_THINK;
                }
                Q_THINK => self.state = self.prev_state,
                _ => self.err("unexpected_control:think_end", ev),
            },
            tokens::ACT_START => {
                if !self.enable_actions {
                    self.err("channel_not_enabled:act", ev);
                    self.prev_state = self.state;
                    self.state = Q_ACT;
                } else if self.seen_act || !matches!(self.state, START | AFTER_THINK) || (self.enable_thinking && !self.seen_think) {
                    self.err("duplicate_or_misplaced:act", ev);
                    self.prev_state = self.state;
                    self.state = Q_ACT;
                } else {
                    self.seen_act = true;
                    self.state = ACT;
                }
            }
            tokens::ACT_END => match self.state {
                ACT => {
                    self.act_closed = true;
                    self.state = TEXT;
                    ev.push(Event::Action { raw: (self.decode)(&self.act) });
                }
                Q_ACT => self.state = if matches!(self.prev_state, START | AFTER_THINK) { TEXT } else { self.prev_state },
                _ => self.err("unexpected_control:act_end", ev),
            },
            _ => {
                // im_start、工具、多模態、reserved、pad：出現在輸出就是外洩
                let name = control_tokens().get(tid as usize).cloned().unwrap_or_else(|| tid.to_string());
                self.err(&format!("control_token_leak:{name}"), ev);
                self.state = DONE;
                self.stop_reason = "control_leak".into();
                ev.push(Event::Done);
            }
        }
    }

    fn delta(&mut self, think: bool, ev: &mut Vec<Event>) {
        let text = (self.decode)(if think { &self.think } else { &self.text });
        if text.ends_with('\u{FFFD}') {
            return; // UTF-8 還沒完整（BBPE 的半個中文字），先不送
        }
        let prev = if think { &mut self.emitted_think } else { &mut self.emitted_text };
        if text.len() > prev.len() && text.starts_with(prev.as_str()) {
            let piece = text[prev.len()..].to_string();
            *prev = text;
            ev.push(if think { Event::ThinkDelta(piece) } else { Event::TextDelta(piece) });
        }
    }

    fn err(&mut self, code: &str, ev: &mut Vec<Event>) {
        self.errors.push(code.to_string());
        ev.push(Event::Error(code.to_string()));
    }

    pub fn finish(&mut self, reason: &str) -> ParseResult {
        if self.state != DONE {
            match self.state {
                THINK | Q_THINK => self.errors.push("truncated_channel:think".into()),
                ACT | Q_ACT => self.errors.push("truncated_channel:act".into()),
                _ => {}
            }
            self.stop_reason = reason.to_string();
            self.state = DONE;
        }
        let reasoning = (self.seen_think && self.think_closed).then(|| (self.decode)(&self.think));
        let action_raw = (self.seen_act && self.act_closed && !self.act.is_empty()).then(|| (self.decode)(&self.act));
        let mut action = None;
        if let Some(raw) = &action_raw {
            match parse_action(raw) {
                Ok(a) => action = a,
                Err(code) => self.errors.push(code), // 無效的動作一律當成沒有動作
            }
        }
        ParseResult {
            final_text: (self.decode)(&self.text),
            reasoning,
            action_raw,
            action,
            errors: self.errors.clone(),
            stop_reason: self.stop_reason.clone(),
            think_tokens: self.think.len(),
            act_tokens: self.act.len(),
        }
    }
}
