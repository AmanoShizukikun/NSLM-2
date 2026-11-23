//! 裝置上的對話：`scripts/deploy/nslm_server.py` 的 `chat_completion`＋`src/nslm/runtime/chat.py` 的 `ChatSession` 的移植。
//!
//! 收和伺服器 `/v1/chat/completions` 同樣的請求（OpenAI 格式＋persona、user_nickname、enable_thinking、effort…），
//! 產生同樣的結果（內容、思考、結束原因、用量、上下文分段），所以介面不用分「連伺服器」和「這台裝置」兩套。
//!
//! **每一則回覆都經過推論端防護**（[`crate::guard`]）：生成前 `pre_check` 命中就不交給模型，生成後 `post_check` 補求助資源。
//! 這裡沒有、也不可以加「不經過防護」的路（伺服器的純文字接續 `/completion` 沒有移植）。

use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::engine::{self, Engine, EngineError};
use crate::guard::{post_check, pre_check, Card};
use crate::protocol::parser::{Event, StreamParser, DONE};
use crate::protocol::render::{render_conversation, render_message, MessageOptions, RenderOptions, THINK_EFFORTS, THINK_HARD_CAP};
use crate::protocol::{py_str, py_strip, tokens, truthy};
use crate::sampling::{sample_next, GenConfig, NumpyRng};
use crate::tokenizer::Tokenizer;

/// 伺服器預設的回覆長度上限
pub const DEFAULT_MAX_TOKENS: usize = 320;
/// 舊模型（沒有用推理強度訓練）：強度換算成思考上限
pub const EFFORTS: [(&str, usize); 4] = [("low", 48), ("mid", 80), ("high", 120), ("max", 160)];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChatError {
    /// 請求有問題（訊息和伺服器的 400 相同）
    #[error("{0}")]
    BadRequest(String),
    /// 連最後一句都放不進上下文
    #[error("{0}")]
    ContextFull(String),
    #[error("{0}")]
    Engine(String),
    #[error("{0}")]
    Render(String),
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

/// 串流的一小段
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
}

impl Delta {
    /// OpenAI 串流事件裡的 `delta`
    pub fn to_json(&self) -> Value {
        match self {
            Delta::Content(t) => json!({ "content": t }),
            Delta::Reasoning(t) => json!({ "reasoning_content": t }),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    /// 提示的 token 數
    pub prompt: usize,
    /// 其中重用了上一輪留在引擎裡的幾個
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
    pub content: String,
    pub reasoning: String,
    /// `stop`／`length`
    pub finish: &'static str,
    /// 防護有沒有介入：`minor`／`minor_content`／`lethal`（沒交給模型）、`self_harm_resources`（補了求助資源）
    pub guard: Option<&'static str>,
    pub model: String,
    pub n_ctx: Option<usize>,
    /// 提示裡「角色卡與系統指示」「記憶與情境」各佔幾個 token（其餘是對話）
    pub ctx_parts: Option<(usize, usize)>,
    pub usage: Usage,
    pub timings: Timings,
}

impl ChatOutcome {
    /// 和伺服器回的同樣形狀（`usage`、`timings`、`nslm`），給介面畫用量與統計
    pub fn summary_json(&self) -> Value {
        let n = self.usage.completion;
        let per_second = if n > 0 { ((n as f64 / (self.timings.predicted_ms / 1e3).max(1e-6)) * 100.0).round() / 100.0 } else { 0.0 };
        json!({
            "usage": { "prompt_tokens": self.usage.prompt, "completion_tokens": n, "total_tokens": self.usage.prompt + n },
            "timings": { "prompt_n": self.usage.prompt.saturating_sub(self.usage.reused), "prompt_ms": (self.timings.prompt_ms * 10.0).round() / 10.0,
                         "predicted_n": n, "predicted_ms": (self.timings.predicted_ms * 10.0).round() / 10.0,
                         "predicted_per_second": per_second, "cache_n": self.usage.reused },
            "nslm": { "guard": self.guard, "n_ctx": self.n_ctx,
                      "ctx_parts": self.ctx_parts.map(|(system, memory)| json!({ "system": system, "memory": memory })) },
        })
    }
}

/// 一個載入中的模型＋它的對話快取（`nslm_server.Hub` 的 `chat`）。
pub struct LocalChat<E: Engine> {
    pub engine: E,
    pub tok: Tokenizer,
    /// 模型名稱（請求的 `model` 要是它，或不填）
    pub model: String,
    /// 模型資料夾的 `capabilities.json` 有 `think_effort: true`：強度寫進提示，思考只有硬上限
    pub effort_model: bool,
    /// 目前留在引擎裡的 token
    cache: Vec<u32>,
    last_reused: usize,
}

struct Turn<'a> {
    system: Option<String>,
    opts: RenderOptions,
    messages: Vec<Value>,
    gen: &'a GenConfig,
}

impl<E: Engine> LocalChat<E> {
    pub fn new(engine: E, tok: Tokenizer, model: impl Into<String>, effort_model: bool) -> Self {
        Self { engine, tok, model: model.into(), effort_model, cache: Vec::new(), last_reused: 0 }
    }

    /// 清空對話快取與引擎（換對話、換模型時）
    pub fn reset(&mut self) {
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

    /// 把 ids 送進引擎，重用快取裡相同的開頭（`ChatSession._prime`）。
    fn prime(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        let mut n = 0;
        while n < ids.len().min(self.cache.len()) && ids[n] == self.cache[n] {
            n += 1;
        }
        if n == ids.len() {
            n = n.saturating_sub(1); // 至少要送一個 token 才拿得到分數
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

    /// 回一則訊息。`body`：和伺服器 `/v1/chat/completions` 相同的請求；`cards`：內建角色卡（名稱 → 卡）；
    /// `emit`：每一小段文字呼叫一次，回 `false` 表示使用者按了停止（生成就停在這裡）。
    pub fn complete(&mut self, body: &Value, cards: &Map<String, Value>, emit: &mut dyn FnMut(Delta) -> bool) -> Result<ChatOutcome, ChatError> {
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
                Some(role @ ("memory" | "scene" | "event")) => rest.push(json!({ "role": role, "content": content.cloned().unwrap_or(Value::Null) })),
                Some(role @ ("user" | "assistant")) => rest.push(json!({ "role": role, "content": text_of(content) })),
                _ => return bad(format!("messages[{i}] 的 role 不支援")),
            }
        }
        if rest.last().map(|m| &m["role"]) != Some(&json!("user")) {
            return bad("最後一則訊息要是 user");
        }
        let persona = persona_of(cards, body.get("persona"))?;
        let empty = Map::new();
        let kw = body.get("chat_template_kwargs").and_then(Value::as_object).unwrap_or(&empty);
        let flag = |key: &str| body.get(key).or_else(|| kw.get(key)).is_some_and(truthy);
        let (think, adult) = (flag("enable_thinking"), flag("enable_adult"));
        let user_text = rest[rest.len() - 1]["content"].as_str().unwrap_or("").to_string();
        let stops = stops_of(body);
        let history_user: Vec<String> =
            rest[..rest.len() - 1].iter().filter(|m| m["role"] == "user").map(|m| m["content"].as_str().unwrap_or("").to_string()).collect();
        let t0 = Instant::now();
        let mut t_first: Option<Instant> = None;
        let requested_model = body.get("model").filter(|v| truthy(v)).map(py_str);

        // ---- 防護：生成前。命中就不交給模型（也不檢查其他參數，和伺服器相同）
        if let Some(hit) = pre_check(Some(&user_text), &history_user, persona.as_ref()) {
            emit(Delta::Content(hit.text.clone()));
            let elapsed = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(ChatOutcome {
                content: hit.text,
                reasoning: String::new(),
                finish: "stop",
                guard: Some(hit.kind),
                model: requested_model.unwrap_or_else(|| self.model.clone()),
                n_ctx: None,
                ctx_parts: None,
                usage: Usage::default(),
                timings: Timings { prompt_ms: elapsed, predicted_ms: 0.0 },
            });
        }

        if let Some(name) = &requested_model {
            if *name != self.model {
                return bad(format!("沒有模型 {}（這台有：{}）", py_repr(name), self.model));
            }
        }
        let n_ctx = self.engine.max_len();
        let mut gen = gen_config(body, n_ctx)?;
        let effort = effort_key(["effort", "think_effort"].iter().filter_map(|k| body.get(*k)).chain(kw.get("think_effort")).find(|v| truthy(v)));
        let think_effort = (think && self.effort_model).then(|| if effort.is_empty() { "mid" } else { effort });
        if think_effort.is_some() {
            gen.max_think_tokens = THINK_HARD_CAP; // 用推理強度訓練的模型：強度寫進提示，思考只有硬上限
        } else if think && !effort.is_empty() && body.get("max_think_tokens").map_or(true, Value::is_null) {
            gen.max_think_tokens = EFFORTS.iter().find(|(k, _)| *k == effort).map_or(gen.max_think_tokens, |(_, cap)| *cap);
        }
        if think {
            gen.max_new_tokens = n_ctx.min(gen.max_new_tokens + gen.max_think_tokens); // 回覆的額度和思考分開算
        }
        let turn = Turn {
            system,
            opts: RenderOptions {
                enable_thinking: think,
                enable_adult: adult,
                persona: persona.clone().map(Value::Object),
                user_nickname: body.get("user_nickname").filter(|v| truthy(v)).cloned(),
                think_effort: think_effort.map(|e| json!(e)),
                ..RenderOptions::default()
            },
            messages: rest[..rest.len() - 1].to_vec(),
            gen: &gen,
        };
        let mut rng = NumpyRng::new(gen.seed);

        // 提示的 token 數與分段（介面的上下文圓環）
        let total = self.render_ids(&turn, &rest, true)?.len();
        let sys_len = self.render_ids(&turn, &[], false)?.len();
        let mut mem_len = 0;
        for m in rest.iter().filter(|m| matches!(m["role"].as_str(), Some("memory" | "scene" | "event"))) {
            mem_len += self.tok.encode(&render_message(m, &MessageOptions::default()).map_err(|e| ChatError::Render(e.to_string()))?).len();
        }
        let ctx_parts = (sys_len.min(total), mem_len.min(total.saturating_sub(sys_len)));
        let mut usage = Usage { prompt: total, ..Usage::default() };

        // ---- ChatSession.reply
        let mut messages = turn.messages.clone();
        messages.push(json!({ "role": "user", "content": user_text }));
        let mut ids = self.render_ids(&turn, &messages, true)?;
        let mut logits = match self.prime(&ids) {
            Ok(l) => l,
            Err(EngineError::ContextFull { .. }) => {
                messages.drain(..messages.len() - 1); // 上下文滿了：只留這一句重新開始
                self.engine.reset();
                self.cache.clear();
                ids = self.render_ids(&turn, &messages, true)?;
                self.prime(&ids)?
            }
            Err(e) => return Err(e.into()),
        };
        let prefilled: Vec<u32> = ids.last().copied().filter(|t| matches!(*t, tokens::THINK_START | tokens::ACT_START)).into_iter().collect();
        let tok = &self.tok;
        let mut parser = StreamParser::new(|xs: &[u32]| tok.decode(xs), think, false, &prefilled, turn.gen.max_think_tokens, 32);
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
                            // 從「可能跨到這一段」的位置開始找：新的一段往回退（停止字串的長度－1）個字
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
        let finish = if stopped {
            "stop"
        } else {
            let res = parser.finish(&reason);
            if matches!(res.stop_reason.as_str(), "length" | "context_full") {
                "length"
            } else {
                "stop"
            }
        };
        // 快取＝提示＋已經餵進去的生成 token；正常結束時最後一個（結束符號）沒有餵
        usage.reused = self.last_reused;
        usage.completion = (self.cache.len() + usize::from(finish == "stop")).saturating_sub(usage.prompt);

        // ---- 防護：生成後。談到自傷而回覆沒有求助資源 → 補上
        let mut guard = None;
        if let Some(add) = post_check(Some(&user_text), Some(&content), persona.as_ref()) {
            guard = Some("self_harm_resources");
            content.push_str(&add);
            emit(Delta::Content(add));
        }
        let t1 = Instant::now();
        let tf = t_first.unwrap_or(t1);
        Ok(ChatOutcome {
            content,
            reasoning,
            finish,
            guard,
            model: self.model.clone(),
            n_ctx: Some(n_ctx),
            ctx_parts: Some(ctx_parts),
            usage,
            timings: Timings { prompt_ms: tf.duration_since(t0).as_secs_f64() * 1e3, predicted_ms: t1.duration_since(tf).as_secs_f64() * 1e3 },
        })
    }
}

/// 訊息的文字（OpenAI 的 content 可以是字串或片段的陣列）
fn text_of(content: Option<&Value>) -> String {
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

/// `persona`：內建卡的名稱，或角色卡物件（只留有內容的欄位，值一律轉成字串）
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

/// 推理強度：收 low／mid／high／max 或中文；不認得回空字串。
fn effort_key(v: Option<&Value>) -> &'static str {
    let text = v.map(py_str).unwrap_or_default();
    let text = py_strip(&text);
    THINK_EFFORTS.iter().find(|(k, label)| *k == text || *label == text).map_or("", |(k, _)| *k)
}

/// Python 的 `float(x)`（JSON 來的值）
fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::String(s) => py_strip(s).replace('_', "").parse::<f64>().ok(),
        _ => None,
    }
}

/// Python 的 `int(x)`：浮點數去掉小數；字串要是整數
fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_u64().map(|u| u.min(i64::MAX as u64) as i64)).or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64)),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::String(s) => py_strip(s).replace('_', "").parse::<i64>().ok(),
        _ => None,
    }
}

/// 請求裡的取樣參數（範圍和伺服器相同：超出就夾到邊界，不是數字就回 400）
fn gen_config(body: &Value, n_ctx: usize) -> Result<GenConfig, ChatError> {
    let given = |keys: &[&'static str]| keys.iter().find_map(|k| body.get(*k).filter(|v| !v.is_null()).map(|v| (*k, v)));
    let float = |keys: &[&'static str], default: f64, lo: f64, hi: f64| -> Result<f64, ChatError> {
        match given(keys) {
            None => Ok(default),
            Some((k, v)) => {
                let x = py_float(v).ok_or_else(|| ChatError::BadRequest(format!("{k} 不是數字")))?;
                let x = if lo > x { lo } else { x }; // Python 的 max(x, lo)、min(…, hi)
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

/// Python 的 `repr(str)`（錯誤訊息裡引用名稱）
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
}
