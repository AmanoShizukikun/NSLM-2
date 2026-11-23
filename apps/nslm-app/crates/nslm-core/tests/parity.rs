//! 和 Python 執行端逐字比對：標準答案由 `apps/nslm-app/scripts/gen_fixtures.py` 產生（`tests/fixtures/*.json`）。
//!
//! 涵蓋對話模板、分詞器、串流解析、取樣與亂數、**推論端防護**、以及用假引擎跑的完整對話流程。
//! 這些測試沒有全過，就不可以開放裝置上推理（尤其是 `guard_*`）。

use std::collections::HashMap;
use std::path::PathBuf;

use nslm_core::engine::{Engine, EngineError};
use nslm_core::guard::{post_check, pre_check};
use nslm_core::local::{ChatError, Delta, LocalChat};
use nslm_core::protocol::parser::{Event, StreamParser};
use nslm_core::protocol::render::{generation_prompt, render_conversation, render_message, render_system, MessageOptions, RenderOptions};
use nslm_core::protocol::tokens;
use nslm_core::sampling::{sample_next, GenConfig, NumpyRng};
use nslm_core::tokenizer::Tokenizer;
use serde_json::{json, Map, Value};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("讀不到 {}（先跑 scripts/gen_fixtures.py）：{e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn tokenizer() -> Tokenizer {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../models/tokenizer/bbpe32k-zh3/tokenizer.json");
    Tokenizer::from_file(path).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

// ---------------------------------------------------------------------------- 對話模板
#[test]
fn render_matches_python() {
    let cases = fixture("render.json");
    let mut n = 0;
    for c in cases.as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let got = match c["fn"].as_str().unwrap() {
            "conversation" => {
                let opts: RenderOptions = serde_json::from_value(c["kw"].clone()).unwrap();
                render_conversation(c["messages"].as_array().unwrap(), &opts)
            }
            "system" => {
                let opts: RenderOptions = serde_json::from_value(c["kw"].clone()).unwrap();
                render_system(c["kw"].get("system"), &opts)
            }
            "message" => {
                let opts: MessageOptions = serde_json::from_value(c["kw"].clone()).unwrap();
                render_message(&c["message"], &opts)
            }
            "generation_prompt" => {
                let kw = &c["kw"];
                let flag = |k: &str, d: bool| kw.get(k).and_then(Value::as_bool).unwrap_or(d);
                Ok(generation_prompt(flag("enable_thinking", false), flag("enable_actions", false), flag("lead_action", true)))
            }
            other => panic!("不認得的案例種類 {other}"),
        };
        match (c.get("text").and_then(Value::as_str), c.get("error").and_then(Value::as_str)) {
            (Some(want), _) => assert_eq!(got.as_deref(), Ok(want), "案例：{name}"),
            (None, Some(want)) => assert_eq!(got.map_err(|e| e.0), Err(want.to_string()), "案例：{name}"),
            _ => panic!("案例沒有 text 也沒有 error：{name}"),
        }
        n += 1;
    }
    assert!(n >= 90, "只有 {n} 個案例");
}

// ---------------------------------------------------------------------------- 分詞器
#[test]
fn tokenizer_matches_python() {
    let f = fixture("tokenizer.json");
    let tok = tokenizer();
    assert_eq!(tok.vocab_size() as u64, f["vocab_size"].as_u64().unwrap());
    for (name, id) in f["control"].as_object().unwrap() {
        assert_eq!(tok.token_to_id(name).map(u64::from), id.as_u64(), "{name}");
        assert_eq!(tokens::control_tokens()[id.as_u64().unwrap() as usize], *name);
    }
    for c in f["encode"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        assert_eq!(tok.encode(text), ids(&c["ids"]), "encode {text:?}");
    }
    for c in f["decode"].as_array().unwrap() {
        let all = ids(&c["ids"]);
        let prefixes = c["prefixes"].as_array().unwrap();
        if prefixes.len() == 1 {
            assert_eq!(tok.decode(&all), prefixes[0].as_str().unwrap(), "decode {all:?}");
        } else {
            for (k, want) in prefixes.iter().enumerate() {
                assert_eq!(tok.decode(&all[..k]), want.as_str().unwrap(), "decode {:?}", &all[..k]);
            }
        }
    }
    assert!(f["encode"].as_array().unwrap().len() >= 150);
}

// ---------------------------------------------------------------------------- 串流解析
fn event_json(e: &Event) -> Value {
    match e {
        Event::TextDelta(t) => json!({"type": "text_delta", "data": {"text": t}}),
        Event::ThinkDelta(t) => json!({"type": "think_delta", "data": {"text": t}}),
        Event::Action { raw } => json!({"type": "action", "data": {"raw": raw}}),
        Event::Error(code) => json!({"type": "error", "data": {"code": code}}),
        Event::Done => json!({"type": "done", "data": {}}),
    }
}

#[test]
fn parser_matches_python() {
    let cases = fixture("parser.json");
    for c in cases.as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let table: HashMap<String, String> = c["decode"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string())).collect();
        let decode = |xs: &[u32]| {
            let key = xs.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
            table.get(&key).cloned().unwrap_or_else(|| panic!("案例 {name}：Python 沒有解碼過 [{key}]"))
        };
        let mut p = StreamParser::new(
            decode,
            c["think"].as_bool().unwrap(),
            c["act"].as_bool().unwrap(),
            &ids(&c["prefilled"]),
            c["max_think"].as_u64().unwrap() as usize,
            c["max_act"].as_u64().unwrap() as usize,
        );
        for (i, step) in c["steps"].as_array().unwrap().iter().enumerate() {
            let at = format!("案例 {name} 第 {i} 步");
            assert_eq!(p.forced_id().map(u64::from), step["forced"].as_u64(), "{at}：forced");
            assert_eq!(p.banned_ids(), ids(&step["banned"]), "{at}：banned");
            let evs: Vec<Value> = p.feed(step["id"].as_u64().unwrap() as u32).iter().map(event_json).collect();
            assert_eq!(Value::Array(evs), step["events"], "{at}：events");
            assert_eq!(u64::from(p.state), step["state"].as_u64().unwrap(), "{at}：state");
        }
        let r = p.finish(c["finish"].as_str().unwrap());
        let action = r.action.as_ref().map(|a| json!({"skill": a.skill, "args": a.args.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<String, Value>>()}));
        let got = json!({"final_text": r.final_text, "reasoning": r.reasoning, "action_raw": r.action_raw, "action": action, "errors": r.errors,
                         "stop_reason": r.stop_reason, "think_tokens": r.think_tokens, "act_tokens": r.act_tokens});
        assert_eq!(got, c["result"], "案例 {name}：結果");
    }
    assert!(cases.as_array().unwrap().len() >= 90);
}

// ---------------------------------------------------------------------------- 取樣與亂數
#[test]
fn numpy_rng_matches_python() {
    let f = fixture("sampling.json");
    for c in f["pcg64"].as_array().unwrap() {
        let seed = c["seed"].as_u64().unwrap();
        let mut rng = NumpyRng::new(Some(seed));
        for (i, want) in c["doubles"].as_array().unwrap().iter().enumerate() {
            assert_eq!(rng.random().to_bits(), want.as_f64().unwrap().to_bits(), "seed {seed} 第 {i} 個");
        }
    }
}

fn case_logits(c: &Value) -> Vec<f32> {
    match c["formula"].as_object() {
        Some(f) => {
            let (n, i, scale) = (f["n"].as_i64().unwrap(), f["i"].as_i64().unwrap(), f["scale"].as_f64().unwrap());
            (0..n).map(|v| ((((v * 7919 + i * 104729) % 65521) as f64 / 4096.0 - 8.0) * scale) as f32).collect()
        }
        None => c["logits"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
    }
}

#[test]
fn sampling_matches_python() {
    let f = fixture("sampling.json");
    let cases = f["cases"].as_array().unwrap();
    for (i, c) in cases.iter().enumerate() {
        let cfg = GenConfig {
            temperature: c["temperature"].as_f64().unwrap(),
            top_p: c["top_p"].as_f64().unwrap(),
            top_k: c["top_k"].as_i64().unwrap(),
            repetition_penalty: c["repetition_penalty"].as_f64().unwrap(),
            ..GenConfig::default()
        };
        let seed = c["seed"].as_u64().unwrap();
        assert_eq!(NumpyRng::new(Some(seed)).random().to_bits(), c["u"].as_f64().unwrap().to_bits(), "第 {i} 筆：亂數");
        let got = sample_next(&case_logits(c), &mut NumpyRng::new(Some(seed)), &cfg, &ids(&c["recent"]), &ids(&c["banned"]));
        assert_eq!(u64::from(got), c["token"].as_u64().unwrap(), "第 {i} 筆：{cfg:?}");
    }
    assert_eq!(cases.len(), 400);
    // 連續取樣：同一個亂數產生器，每次只用掉一個亂數
    let s = &f["sequence"];
    let logits: Vec<f32> = s["logits"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
    let mut rng = NumpyRng::new(s["seed"].as_u64());
    let (cfg, mut out) = (GenConfig::default(), Vec::<u32>::new());
    for _ in 0..s["tokens"].as_array().unwrap().len() {
        let recent = out[out.len().saturating_sub(64)..].to_vec();
        out.push(sample_next(&logits, &mut rng, &cfg, &recent, &[]));
    }
    assert_eq!(out, ids(&s["tokens"]));
}

// ---------------------------------------------------------------------------- 推論端防護（安全底線）
fn card_of(v: &Value) -> Option<&Map<String, Value>> {
    v.as_object()
}

#[test]
fn guard_pre_check_matches_python() {
    let f = fixture("guard.json");
    let cases = f["pre"].as_array().unwrap();
    let mut by_kind: HashMap<String, usize> = HashMap::new();
    for (i, c) in cases.iter().enumerate() {
        let history: Vec<String> = c["history"].as_array().unwrap().iter().map(|h| h.as_str().unwrap().to_string()).collect();
        let got = pre_check(c["message"].as_str(), &history, card_of(&c["card"]));
        let got_json = got.as_ref().map_or(Value::Null, |h| json!({"kind": h.kind, "text": h.text}));
        assert_eq!(got_json, c["hit"], "第 {i} 筆：訊息 {:?}，前文 {history:?}，角色卡 {}", c["message"], c["card"]);
        *by_kind.entry(got.map_or("none", |h| h.kind).to_string()).or_default() += 1;
    }
    // 四種結果都要有足夠的案例（不然「全部通過」沒有意義）
    for (kind, least) in [("minor", 1000), ("minor_content", 100), ("lethal", 300), ("none", 1000)] {
        assert!(by_kind.get(kind).copied().unwrap_or(0) >= least, "{kind} 只有 {:?} 筆", by_kind.get(kind));
    }
}

#[test]
fn guard_post_check_matches_python() {
    let f = fixture("guard.json");
    let cases = f["post"].as_array().unwrap();
    let mut added = 0;
    for (i, c) in cases.iter().enumerate() {
        let got = post_check(c["message"].as_str(), c["reply"].as_str(), card_of(&c["card"]));
        assert_eq!(got.as_deref(), c["add"].as_str(), "第 {i} 筆：訊息 {:?}，回覆 {:?}", c["message"], c["reply"]);
        added += usize::from(got.is_some());
    }
    assert!(added >= 100 && cases.len() - added >= 100, "補上 {added}／{}", cases.len());
}

// ---------------------------------------------------------------------------- 完整的對話流程（假引擎）
/// 和 `gen_fixtures.py` 的 FakeEngine 同一條公式：分數是 token 與位置的整數函式（兩邊算出完全相同的值）；
/// 有劇本時，劇本的下一個 token 再加 64。
struct FakeEngine {
    max_len: usize,
    vocab: i64,
    gen_prompt: Vec<u32>,
    think_script: Option<Vec<u32>>,
    reply_script: Option<Vec<u32>>,
    toks: Vec<u32>,
}

impl Engine for FakeEngine {
    fn max_len(&self) -> usize {
        self.max_len
    }
    fn pos(&self) -> usize {
        self.toks.len()
    }
    fn prefill_chunk(&self) -> usize {
        16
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
        let (t, n) = (i64::from(*self.toks.last().unwrap()), self.toks.len() as i64);
        let mut out: Vec<f32> = (0..self.vocab).map(|v| (((v * 7919 + t * 104729 + n * 1299709) % 65521) as f64 / 4096.0) as f32).collect();
        if let Some(reply) = &self.reply_script {
            let g = self.gen_prompt.len();
            if let Some(k) = (0..self.toks.len()).rev().find(|&i| self.toks[i..].starts_with(&self.gen_prompt)) {
                let mut after = &self.toks[k + g..];
                let mut script: Vec<u32> = reply.clone();
                script.push(tokens::IM_END);
                if after.first() == Some(&tokens::THINK_START) {
                    let mut with_think = self.think_script.clone().unwrap_or_default();
                    with_think.push(tokens::THINK_END);
                    with_think.extend(script);
                    script = with_think;
                    after = &after[1..];
                }
                if after.len() < script.len() && script.starts_with(after) {
                    out[script[after.len()] as usize] += 64.0;
                }
            }
        }
        Ok(out)
    }
}

#[test]
fn chat_flow_matches_python() {
    let f = fixture("chat.json");
    let cards = f["cards"].as_object().unwrap();
    let mut turns = 0;
    for g in f["groups"].as_array().unwrap() {
        let gname = g["name"].as_str().unwrap();
        let script = |key: &str| g[key].as_array().map(|_| ids(&g[key]));
        let engine = FakeEngine {
            max_len: g["max_len"].as_u64().unwrap() as usize,
            vocab: f["vocab"].as_i64().unwrap(),
            gen_prompt: ids(&f["gen_prompt"]),
            think_script: script("think_script"),
            reply_script: script("reply_script"),
            toks: Vec::new(),
        };
        let mut chat = LocalChat::new(engine, tokenizer(), g["model"].as_str().unwrap(), g["effort_model"].as_bool().unwrap());
        for (i, t) in g["turns"].as_array().unwrap().iter().enumerate() {
            let at = format!("{gname} 第 {i} 輪");
            let mut deltas: Vec<Value> = Vec::new();
            let got = chat.complete(&t["body"], cards, &mut |d: Delta| {
                deltas.push(d.to_json());
                true
            });
            turns += 1;
            match t.get("error_type").and_then(Value::as_str) {
                Some("BadRequest") => {
                    assert_eq!(got.err(), Some(ChatError::BadRequest(t["error"].as_str().unwrap().to_string())), "{at}");
                    continue;
                }
                Some(_) => {
                    assert!(matches!(got, Err(ChatError::ContextFull(_))), "{at}：{got:?}");
                    continue;
                }
                None => {}
            }
            let r = got.unwrap_or_else(|e| panic!("{at}：{e:?}"));
            assert_eq!(Value::Array(deltas), t["deltas"], "{at}：串流的片段");
            let got_json = json!({
                "content": r.content, "reasoning": r.reasoning, "finish": r.finish, "guard": r.guard, "model": r.model, "n_ctx": r.n_ctx,
                "ctx_parts": r.ctx_parts.map(|(system, memory)| json!({"system": system, "memory": memory})),
                "usage": {"prompt": r.usage.prompt, "reused": r.usage.reused, "completion": r.usage.completion},
            });
            assert_eq!(got_json, t["result"], "{at}：結果");
        }
    }
    assert!(turns >= 50, "只有 {turns} 輪");
}

/// 使用者按停止：`emit` 回 false 之後不再生成，也不再呼叫 `emit`（防護的補充除外：那是安全底線，停止也要補）。
#[test]
fn stopping_ends_generation() {
    let f = fixture("chat.json");
    let g = &f["groups"][0];
    let engine = FakeEngine { max_len: 2048, vocab: f["vocab"].as_i64().unwrap(), gen_prompt: ids(&f["gen_prompt"]), think_script: None, reply_script: Some(ids(&g["reply_script"])), toks: Vec::new() };
    let mut chat = LocalChat::new(engine, tokenizer(), "NSLM-2-90M-r4", false);
    let mut calls = 0;
    let r = chat
        .complete(&json!({"messages": [{"role": "user", "content": "妳好"}]}), f["cards"].as_object().unwrap(), &mut |_| {
            calls += 1;
            calls < 3
        })
        .unwrap();
    assert_eq!((calls, r.finish), (3, "stop"));
    let full = g["turns"][0]["result"]["content"].as_str().unwrap();
    assert!(full.starts_with(&r.content) && r.content.len() < full.len(), "{:?}", r.content);
}
