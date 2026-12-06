use nslm_core::{
    compact, datecalc,
    engine::{Engine, EngineError},
    grammar::Vocab,
    harness::Conversation,
    local::{Delta, LocalChat},
    reminders::parse_when,
    sessions::{safe_id, SessionStore},
    slash,
    tokenizer::Tokenizer,
    tools::{Decision, Toolbox},
    turn::{tool_matcher, TurnConfig, TurnFsm},
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    sync::{Arc, LazyLock, Mutex},
};

static F: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(include_str!("fixtures/harness.json")).unwrap());
fn items(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}
fn text(v: &Value) -> &str {
    v.as_str().unwrap()
}
fn strings(v: &Value) -> Vec<String> {
    items(v).iter().map(|s| text(s).into()).collect()
}
fn toolbox() -> Toolbox {
    Toolbox::from_request(&json!({"now":"2026-12-03 14:30","reminders":{},"memory_files":[]}), &[])
}
#[test]
fn routes_and_dates() {
    let t = toolbox();
    let model = t.specs(&["current_time", "calc", "remind_add", "mem_write"].map(String::from), 4);
    for c in items(&F["routes"]) {
        let s = text(&c[0]);
        assert_eq!(json!(slash::route(s, &t.available(None), &t.known(), &model, c[1].as_bool().unwrap())), c[2], "{s}");
        assert_eq!(slash::canonical(s, &t.known()), c[3], "{s}");
    }
    let now = parse_when("2026-12-03 14:30").unwrap();
    for c in items(&F["dates"]) {
        assert_eq!(datecalc::date_calc_any(c[0].as_object().unwrap(), now), c[1]);
    }
}
#[test]
fn compression_functions() {
    let c = &F["compact"];
    let hist = items(&c["history"]);
    for row in items(&c["cases"]) {
        let n = row["upto"].as_u64().unwrap() as usize;
        let summary =
            compact::extractive(&hist[..n.min(hist.len())], text(&c["prev"]), "這次；摘要", &strings(&c["results"]));
        assert_eq!(summary, row["summary"]);
        assert_eq!(compact::new_state(hist, n, &summary), row["state"]);
        assert_eq!(json!(compact::split(hist, &row["state"])), row["split"]);
        assert_eq!(compact::memory_item(&summary, "今天"), row["memory"]);
    }
    for (k, n) in items(&c["cut"]).iter().enumerate() {
        assert_eq!(json!(compact::cut_point(hist, k)), *n);
    }
    for r in items(&c["limits"]) {
        let n = r[0].as_u64().unwrap() as usize;
        let v = r[1].as_i64().unwrap();
        assert_eq!(json!(compact::limit_tokens(n, v)), r[2]);
        assert_eq!(compact::describe_setting(v, n), r[3]);
    }
    for r in items(&c["settings"]) {
        assert_eq!(json!(compact::parse_setting(text(&r[0]))), r[1]);
    }
}
#[test]
fn registry_and_confirmations() {
    let mut t = toolbox();
    t.mode = "ask".into();
    t.rules = json!({"current_time":"ask","calc":"ask","remind_add":"deny","mem_write":"allow"}).as_object().unwrap().clone();
    assert!(t.specs(&["remind_add".into()], 4).is_empty());
    let asked = Arc::new(Mutex::new(Vec::<String>::new()));
    let log = asked.clone();
    t.confirm = Some(Box::new(move |n, _, _, _, _| {
        log.lock().unwrap().push(n.into());
        if n == "current_time" {
            Decision::Always
        } else {
            Decision::Deny
        }
    }));
    let permits = Arc::new(Mutex::new(Vec::<String>::new()));
    let log = permits.clone();
    t.on_allow = Some(Box::new(move |n| {
        log.lock().unwrap().push(n.into());
        Ok(())
    }));
    t.begin_turn("");
    t.preauthorized = Some(("calc".into(), json!({"expr":"1+1"}).as_object().unwrap().clone()));
    for r in items(&F["permissions"]) {
        let name = text(&r["name"]);
        let a = r["args"].as_object().unwrap();
        let (result, _) = if r["direct"] == true { t.run_direct(name, a) } else { t.run(name, a) };
        assert_eq!(result, r["result"], "{name} {a:?}");
        assert_eq!(json!(t.take_log().iter().map(|r| r.ok).collect::<Vec<_>>()), r["ok"], "{name}");
        assert_eq!(json!(*asked.lock().unwrap()), r["asked"], "{name}");
        assert_eq!(json!(*permits.lock().unwrap()), r["permit"], "{name}");
    }
}
#[test]
fn forced_grammar_and_budget() {
    let mut bytes = vec![None; 64];
    bytes.extend((0..=255u8).map(|b| Some(vec![b])));
    let v = Vocab::new(bytes);
    let cfg = TurnConfig {
        tools: toolbox().specs(&["current_time".into(), "calc".into()], 4),
        force_tool: "calc".into(),
        max_new_tokens: 90,
        ..Default::default()
    };
    let matcher = tool_matcher(&cfg.tools);
    let mut f = TurnFsm::new(&v, cfg, matcher, &[]).unwrap();
    for r in items(&F["fsm"]) {
        let mask = f.allowed();
        let mut digest = Sha256::new();
        for (i, _) in mask.iter().enumerate().filter(|(_, yes)| **yes) {
            digest.update((i as u32).to_le_bytes());
        }
        let hex: String = digest.finalize()[..8].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, r[1]);
        f.push(r[0].as_u64().unwrap() as u32, true, true, false).unwrap();
        assert_eq!(json!(f.spent()), r[2]);
        if f.waiting_tool() {
            f.feed_tool_result();
        }
    }
    assert!(f.done());
}
#[test]
fn durable_sessions() {
    let tmp = tempfile::tempdir().unwrap();
    let mut s = SessionStore::open(tmp.path().into()).unwrap();
    assert_eq!(safe_id("../x"), "");
    s.save_state("a", &json!({"allow":["calc"]})).unwrap();
    s.append("a", json!({"kind":"turn","reply":"好了"})).unwrap();
    s.append("a", json!({"kind":"command"})).unwrap();
    assert_eq!(s.list().unwrap()[0]["turns"], 1);
    assert!(s.fork("a", "b").unwrap());
    assert!(!s.fork("a", "b").unwrap());
    assert!(s.delete("a").unwrap());
    let s = SessionStore::open(tmp.path().into()).unwrap();
    assert_eq!(s.state("b")["allow"], json!(["calc"]));
    assert_eq!(s.read("b", 1).unwrap()[0]["kind"], "command");
}

struct Replay {
    ids: Vec<u32>,
    head: Vec<u32>,
    starts: Vec<Vec<u32>>,
    scripts: Vec<Vec<u32>>,
    vocab: usize,
}
impl Engine for Replay {
    fn max_len(&self) -> usize {
        8192
    }
    fn prefill_chunk(&self) -> usize {
        8192
    }
    fn pos(&self) -> usize {
        self.ids.len()
    }
    fn can_truncate(&self) -> bool {
        true
    }
    fn truncate(&mut self, n: usize) -> Result<(), EngineError> {
        self.ids.truncate(n);
        Ok(())
    }
    fn reset(&mut self) {
        self.ids.clear()
    }
    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.ids.extend_from_slice(ids);
        let mut logits = vec![-100.; self.vocab];
        if let Some(i) = self.ids.windows(self.head.len()).rposition(|w| w == self.head) {
            let key = &self.ids[..i];
            let seq = if let Some(j) = self.starts.iter().position(|p| p == key) {
                j
            } else {
                self.starts.push(key.to_vec());
                self.starts.len() - 1
            };
            let script = &self.scripts[seq];
            let got = &self.ids[i..];
            if got.len() < script.len() {
                assert_eq!(got, &script[..got.len()], "第 {} 段寫進引擎的 token", seq + 1);
                logits[script[got.len()] as usize] = 100.;
            }
        }
        Ok(logits)
    }
}
fn tokenizer() -> Tokenizer {
    Tokenizer::from_file(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../models/tokenizer/bbpe32k-zh3/tokenizer.json"),
    )
    .unwrap()
}
fn chat(c: &Value) -> LocalChat<Replay> {
    let tok = tokenizer();
    let scripts =
        items(&c["streams"]).iter().map(|r| items(r).iter().map(|n| n.as_u64().unwrap() as u32).collect()).collect();
    let engine = Replay {
        ids: vec![],
        head: tok.encode("<|im_start|>assistant\n"),
        starts: vec![],
        scripts,
        vocab: tok.vocab_size(),
    };
    let mut chat = LocalChat::new(engine, tok, "測試", false);
    chat.tools = items(&c["tools"]).iter().map(|n| text(n).to_owned()).collect();
    chat.tool_protocol = 4;
    chat.tool_think = true;
    chat.tool_reflect = true;
    chat
}
#[test]
fn replay_python_passes() {
    for c in items(&F["generations"]) {
        let mut chat = chat(c);
        let tmp = tempfile::tempdir().unwrap();
        chat.sessions = Arc::new(Mutex::new(SessionStore::open(tmp.path().into()).unwrap()));
        let body = json!({"conv_id":"c1","memory_files":c["memory_files"],"options":{"tools":true},"messages":[{"role":"user","content":c["message"]}],"temperature":0,"now":"2026-12-03 14:30","max_tokens":200,"max_think_tokens":128});
        let mut events = vec![];
        let out = chat
            .complete(&body, &Map::new(), &mut |d| {
                events.push(d);
                true
            })
            .unwrap();
        let msg = text(&c["message"]);
        let journal = chat.sessions.lock().unwrap().read("c1", 0).unwrap();
        let turn = journal.iter().find(|r| r["kind"] == "turn").unwrap();
        for (field, expected) in c["stats"].as_object().unwrap() {
            assert_eq!(&turn["stats"][field], expected, "{msg} {field}");
        }
        assert_eq!(out.content, c["reply"], "{msg}");
        assert_eq!(json!(out.passes), c["passes"], "{msg}");
        assert_eq!(json!(out.forced), c["forced"], "{msg}");
        assert_eq!(
            json!(out.tool_calls.iter().map(|t| json!([t["name"], t["result"]])).collect::<Vec<_>>()),
            c["calls"],
            "{msg}"
        );
        let visible: String =
            events.iter().filter_map(|d| if let Delta::Content(s) = d { Some(s.as_str()) } else { None }).collect();
        assert_eq!(visible, out.content);
        let prompt = chat.tok.decode(&chat.engine.ids);
        for scene in items(&c["scenes"]) {
            assert!(prompt.contains(text(scene)), "缺少這一輪的情境 {scene}");
        }
        let index = text(&c["index"]);
        assert_eq!(!index.is_empty() && prompt.contains(index), !index.is_empty(), "{msg} 的記憶檔索引");
        let changed: Vec<&Value> = out.tool_calls.iter().filter_map(|t| t.get("memfile")).collect();
        let mut titles: Vec<String> = strings(&json!(c["memory_files"].as_array().unwrap().iter().map(|f| &f["title"]).collect::<Vec<_>>()));
        for m in &changed {
            let title = text(&m["title"]).to_string();
            titles.retain(|t| *t != title);
            if !m["body"].is_null() {
                titles.push(title);
            }
        }
        titles.sort();
        assert_eq!(json!(titles), c["files_after"], "{msg} 之後的記憶檔");
    }
}
#[test]
fn compact_commands_across_window_and_restart() {
    let tmp = tempfile::tempdir().unwrap();
    let mut chat = chat(&F["generations"][0]);
    chat.sessions = Arc::new(Mutex::new(SessionStore::open(tmp.path().into()).unwrap()));
    let hist = items(&F["compact"]["history"])[..6].to_vec();
    let body = |text: &str, overflow: &[Value], messages: &[Value]| {
        let mut msgs = messages.to_vec();
        msgs.push(json!({"role":"user","content":text}));
        json!({"conv_id":"c1","messages":msgs,"overflow":overflow,"options":{"tools":true}})
    };
    let mut events = vec![];
    let out = chat
        .complete(&body("/壓縮 行程", &hist[..2], &hist[2..]), &Map::new(), &mut |d| {
            events.push(d.to_json());
            true
        })
        .unwrap();
    assert_eq!(out.summary_json()["nslm"]["slash"], "harness");
    assert_eq!(events[0]["nslm_compact"]["folded"], 4);
    let c = Conversation::new(chat.sessions.clone(), "c1", false);
    assert_eq!(c.compact["anchor"], compact::anchor_of(&hist, 4));
    assert_eq!(events[0]["nslm_compact"]["manual"], true);
    let mut t = toolbox();
    let req = body("收到", &hist[..2], &hist[2..]);
    let mut rest = req["messages"].as_array().unwrap().clone();
    let mut c = Conversation::new(chat.sessions.clone(), "c1", false);
    let h = nslm_core::harness::attach(&mut c, &mut t, &req, &mut rest, &mut |_| true).unwrap();
    assert_eq!(&h.all[..h.upto], &hist[..4]);
    assert_eq!(rest[0]["content"][0]["text"], c.compact["summary"]);
    assert_eq!(rest[1], hist[4]);
    let mut edited = hist.clone();
    edited[3]["content"] = "改過了".into();
    events.clear();
    chat.complete(&body("/autocompact 3k", &edited[..4], &edited[4..]), &Map::new(), &mut |d| {
        events.push(d.to_json());
        true
    })
    .unwrap();
    assert_eq!(events[0], json!({"nslm_compact":{"reset":true}}));
    assert_eq!(events[1], json!({"nslm_setting":{"key":"autocompact","value":3000}}));
    assert_eq!(chat.sessions.lock().unwrap().state("c1")["compact"], json!({}));
}

#[test]
fn master_switch_readonly_and_persistent_permission() {
    let c = items(&F["generations"]).iter().find(|c| c["forced"] == "current_time").unwrap();
    let mut chat = chat(c);
    for (msg, options, expect) in [
        ("/current_time", json!({"tools":false}), slash::ERR_MASTER_OFF),
        ("@記憶 花生", json!({"tools":false}), "工具的總開關是關的，到設定裡打開才能用 @來源"),
        ("/mem_save 花生", json!({"tools":true}), slash::ERR_DISABLED),
        (r#"/mem_write {"title":"飲食","content":"[stated] 花生"}"#, json!({"tools":true,"mode":"readonly"}), nslm_core::tools::ERR_READONLY),
    ] {
        let body = json!({"messages":[{"role":"user","content":msg}],"options":options,"memory_files":[]});
        let out = chat.complete(&body, &Map::new(), &mut |_| true).unwrap();
        assert_eq!(out.content, expect);
    }
    let body = json!({"conv_id":"a","options":{"tools":true,"rules":{"current_time":"ask"}},"messages":[{"role":"user","content":"幾點了"}],
        "max_tokens":200,"temperature":0,"max_think_tokens":128,"now":"2026-12-03 14:30"});
    for i in 0..2 {
        chat.complete_with_confirm(
            &body,
            &Map::new(),
            Some(Box::new(move |_, _, _, _, _| {
                assert_eq!(i, 0);
                Decision::Always
            })),
            &mut |_| true,
        )
        .unwrap();
    }
    assert_eq!(chat.sessions.lock().unwrap().state("a")["allow"], json!(["current_time"]));
}

#[test]
fn auto_compact_keeps_two_turns() {
    let c = items(&F["generations"]).iter().find(|c| c["message"] == "另外問個問題").unwrap();
    let mut chat = chat(c);
    let hist = items(&F["compact"]["history"])[..6].to_vec();
    let mut messages = vec![json!({"role":"system","content":"長 ".repeat(550)})];
    messages.extend(hist.clone());
    messages.push(json!({"role":"user","content":c["message"]}));
    let body = json!({"conv_id":"auto","tools":true,"options":{"autocompact":512},"messages":messages,"now":"2026-12-03 14:30",
        "temperature":0,"max_tokens":200,"max_think_tokens":128});
    let mut ev = vec![];
    chat.complete(&body, &Map::new(), &mut |d| {
        ev.push(d.to_json());
        true
    })
    .unwrap();
    let state = chat.sessions.lock().unwrap().state("auto");
    assert_eq!(state["compact"]["upto"], 4);
    assert_eq!(state["compact"]["anchor"], compact::anchor_of(&hist, 4));
    assert!(ev.iter().any(|e| e["nslm_compact"]["manual"] == false));
}

#[test]
fn micro_compaction_retains_recent_results() {
    let mut messages = vec![];
    for i in 0..4 {
        messages.push(json!({"role":"user","content":i.to_string()}));
        messages.push(
            json!({"role":"assistant","tool_calls":[{"raw":"now()","result":"長結果".repeat(40)}],"content":"好了"}),
        );
    }
    assert!(compact::micro_compact(&mut messages));
    for (i, m) in messages.iter().skip(1).step_by(2).enumerate() {
        assert_eq!(m["tool_calls"][0]["result"] == nslm_core::harness::OLD_RESULT, i < 2);
    }
}
