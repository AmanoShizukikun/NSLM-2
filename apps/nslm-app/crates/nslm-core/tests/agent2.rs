use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use nslm_core::grammar::{build_json_dfa, parse_call, CallSpec};
use nslm_core::kb::KnowledgeBase;
use nslm_core::mention;
use nslm_core::recall::{self, Recall};
use nslm_core::reminders::{self, Store as ReminderStore};
use nslm_core::tools::{self, DeviceHost, MemoryItem, Toolbox};
use serde_json::{json, Map, Value};

fn load_fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("agent2.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("讀不到 {}（先跑 scripts/gen_agent2_fixtures.py）：{e}", path.display()));
    serde_json::from_str(&text).expect("agent2.json 解析失敗")
}

struct SimDevice {
    battery: i64,
    charging: bool,
    volume_steps: i64,
    volume_index: i64,
    network: &'static str,
    dnd: bool,
    has_torch: bool,
    torch: bool,
    camera_busy: bool,
    volume_fixed: bool,
    volume_denied: bool,
}

impl Default for SimDevice {
    fn default() -> Self {
        Self {
            battery: 80,
            charging: false,
            volume_steps: 30,
            volume_index: 13,
            network: "wifi",
            dnd: false,
            has_torch: true,
            torch: false,
            camera_busy: false,
            volume_fixed: false,
            volume_denied: false,
        }
    }
}

fn parse_device_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64(),
        Value::String(s) if s.is_ascii() && s.len() <= 6 => {
            let d = s.trim_start_matches('-');
            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
                s.parse::<i64>().ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

impl SimDevice {
    fn volume_percent(&self) -> i64 {
        (self.volume_index as f64 / self.volume_steps as f64 * 100.0 + 0.5) as i64
    }

    fn status(&self, scope: &str) -> Option<String> {
        let bat = format!(
            "電量 {}%，{}",
            self.battery,
            if self.charging { "充電中" } else { "沒有在充電" }
        );
        let vol = format!("媒體音量 {}%", self.volume_percent());
        let net = match self.network {
            "wifi" => "網路：Wi-Fi",
            "cellular" => "網路：行動網路",
            "ethernet" => "網路：有線",
            "none" => "網路：沒有連線",
            _ => "網路：其他",
        };
        let dnd = format!("勿擾：{}", if self.dnd { "開" } else { "關" });
        Some(match scope {
            "all" => format!("{bat}｜{vol}｜{net}｜{dnd}"),
            "battery" => bat,
            "audio" => format!("{vol}｜{dnd}"),
            "network" => net.to_string(),
            _ => return None,
        })
    }

    fn run(&mut self, name: &str, args: &Map<String, Value>) -> String {
        match name {
            "device_status" => {
                let scope = match args.get("scope") {
                    None => "all",
                    Some(Value::String(s)) => s.as_str(),
                    Some(_) => return "錯誤：scope 只能是 all、battery、audio、network".into(),
                };
                self.status(scope)
                    .unwrap_or_else(|| "錯誤：scope 只能是 all、battery、audio、network".into())
            }
            "flashlight_set" => {
                let on = match args.get("on") {
                    Some(Value::Bool(b)) => *b,
                    Some(Value::String(s)) if s == "true" => true,
                    Some(Value::String(s)) if s == "false" => false,
                    _ => return "錯誤：on 要是 true 或 false".into(),
                };
                if !self.has_torch {
                    return "錯誤：這台裝置沒有手電筒".into();
                }
                if self.camera_busy {
                    return "錯誤：相機正在使用，手電筒現在不能控制".into();
                }
                if self.torch == on {
                    return if on { "手電筒本來就是開的" } else { "手電筒本來就是關的" }.into();
                }
                self.torch = on;
                if on { "手電筒已開啟" } else { "手電筒已關閉" }.into()
            }
            "volume_set" => {
                let has_level = args.get("level").is_some_and(|v| !v.is_null());
                let has_delta = args.get("delta").is_some_and(|v| !v.is_null());
                if has_level == has_delta {
                    return "錯誤：level 和 delta 要給一個，而且只能給一個".into();
                }
                let raw = if has_level { &args["level"] } else { &args["delta"] };
                let Some(v) = parse_device_int(raw) else {
                    return if has_level { "錯誤：level 要是整數" } else { "錯誤：delta 要是整數" }.into();
                };
                if has_level && !(0..=100).contains(&v) {
                    return "錯誤：level 要在 0 到 100 之間".into();
                }
                if has_delta && (v == 0 || !(-100..=100).contains(&v)) {
                    return "錯誤：delta 要在 -100 到 100 之間，而且不能是 0".into();
                }
                if self.volume_fixed {
                    return "錯誤：這台裝置的音量是固定的，不能調".into();
                }
                if self.volume_denied {
                    return "錯誤：系統不允許調音量（勿擾模式可能開著）".into();
                }
                if has_level {
                    self.volume_index = (v as f64 / 100.0 * self.volume_steps as f64 + 0.5) as i64;
                } else {
                    let target = (self.volume_percent() + v).clamp(0, 100);
                    let mut idx = (target as f64 / 100.0 * self.volume_steps as f64 + 0.5) as i64;
                    if idx == self.volume_index {
                        idx = if v > 0 { (idx + 1).min(self.volume_steps) } else { (idx - 1).max(0) };
                    }
                    self.volume_index = idx;
                }
                format!("音量已調到 {}%", self.volume_percent())
            }
            _ => format!("錯誤：沒有 {name} 這個工具"),
        }
    }
}

fn sim_device_host() -> DeviceHost {
    let dev = Arc::new(Mutex::new(SimDevice::default()));
    let supported: Vec<String> = tools::DEVICE_TOOLS.iter().map(|s| (*s).to_string()).collect();
    DeviceHost::fixed(
        supported,
        Arc::new(move |name, args_json| {
            let map = serde_json::from_str::<Value>(args_json)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            dev.lock().unwrap().run(name, &map)
        }),
    )
}

fn make_toolbox(f: &Value, device: bool, kb_docs: bool, web: bool, memory: bool) -> Toolbox {
    let mut tb = Toolbox::default();
    tb.reminders = Some(ReminderStore::default());
    tb.now = Some(reminders::parse_when(f["now"].as_str().unwrap()).unwrap());
    if memory {
        for n in f["recall"]["notes"].as_array().unwrap() {
            let a = n.as_array().unwrap();
            tb.memory.push(MemoryItem {
                id: a[0].as_str().unwrap().to_string(),
                text: a[1].as_str().unwrap().to_string(),
                tags: a[2].as_str().unwrap().to_string(),
                time: format!("{}T08:00:00", a[3].as_str().unwrap()),
            });
        }
    }
    if device {
        tb.device = Some(Arc::new(sim_device_host()));
    }
    if kb_docs {
        let mut kb = KnowledgeBase::new();
        kb.add("請假規定", "病假要在三天內補假單。事假要提前兩天申請。特休一年十天，用不完可以折現。", "");
        kb.add("報帳", "計程車資超過五百元要附收據。出差的住宿費一晚上限三千元。", "");
        kb.add("RK3399", "RK3399 是六核心的處理器：兩顆 A72 加四顆 A53。", "");
        tb.kb = Some(kb);
    }
    if web {
        let wiki_bytes = serde_json::to_vec(&f["wiki"]).unwrap();
        tb.set_web(Arc::new(move |_| Ok(wiki_bytes.clone())), Arc::new(|| 0.0));
    }
    tb
}

fn str_vec(val: &Value) -> Vec<String> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn names_of(specs: &[CallSpec]) -> Vec<String> {
    specs.iter().map(|s| s.name.clone()).collect()
}

#[test]
fn mention_parse_matches_python() {
    let f = load_fixture();
    let m = &f["mention"];
    let titles = str_vec(&f["titles"]);

    let got_sources: Vec<[&str; 2]> = mention::SOURCES.iter().map(|&(a, b)| [a, b]).collect();
    assert_eq!(json!(got_sources), m["sources"]);

    for (k, v) in m["tool_of"].as_object().unwrap() {
        assert_eq!(mention::tool_of(k), v.as_str(), "tool_of({k})");
    }
    for (k, v) in m["label"].as_object().unwrap() {
        assert_eq!(mention::label_of(k), v.as_str().unwrap(), "label_of({k})");
    }
    for (k, v) in m["desc"].as_object().unwrap() {
        assert_eq!(mention::desc_of(k), v.as_str().unwrap(), "desc_of({k})");
    }

    let errs = &m["errors"];
    assert_eq!(mention::ERR_TOO_MANY, errs["too_many"].as_str().unwrap());
    assert_eq!(mention::ERR_PAREN, errs["paren"].as_str().unwrap());
    assert_eq!(mention::ERR_NO_QUESTION, errs["no_question"].as_str().unwrap());
    assert_eq!(mention::ERR_WEB_QUERY, errs["web_query"].as_str().unwrap());
    assert_eq!(mention::ERR_NEED_QUERY, errs["need_query"].as_str().unwrap());
    assert_eq!(mention::err_off("網頁"), errs["off"].as_str().unwrap());
    assert_eq!(mention::err_missing("手機"), errs["missing"].as_str().unwrap());

    let cases = m["parse"].as_array().unwrap();
    assert!(cases.len() >= 50);
    for (i, c) in cases.iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let p = mention::parse(text, &titles);
        assert_eq!(p.rest, c["rest"].as_str().unwrap(), "parse[{i}] rest: {text:?}");
        assert_eq!(p.error, c["error"].as_str().unwrap(), "parse[{i}] error: {text:?}");
        assert_eq!(mention::strip(text, &titles), c["strip"].as_str().unwrap(), "parse[{i}] strip: {text:?}");
        assert_eq!(serde_json::to_value(&p.mentions).unwrap(), c["mentions"], "parse[{i}] mentions: {text:?}");
    }
}

#[test]
fn mention_resolve_matches_python() {
    let f = load_fixture();
    let overflow = f["recall"]["overflow"].as_array().unwrap();
    let archive = f["recall"]["archive"].as_array().unwrap();
    let cases = f["mention"]["resolve"].as_array().unwrap();
    assert!(cases.len() >= 70);

    let init_rem: Map<String, Value> = serde_json::from_value(json!({"text": "開會", "when": "2026-12-03 09:00"})).unwrap();

    for (i, c) in cases.iter().enumerate() {
        let setup = c["setup"].as_str().unwrap();
        let kw = c["kw"].as_object().unwrap();
        let device = kw.get("device").and_then(Value::as_bool).unwrap_or(true);
        let kb_docs = kw.get("kb_docs").and_then(Value::as_bool).unwrap_or(true);
        let web = kw.get("web").and_then(Value::as_bool).unwrap_or(true);
        let memory = kw.get("memory").and_then(Value::as_bool).unwrap_or(true);
        let enabled: Option<Vec<String>> = c["enabled"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect());
        let text = c["text"].as_str().unwrap();

        let mut tb = make_toolbox(&f, device, kb_docs, web, memory);
        tb.run_direct("remind_add", &init_rem);
        tb.take_log();
        tb.begin_turn(text);
        tb.recall = Some(Recall::new(overflow, archive, "", false, "cur"));
        let titles = tb.kb.as_ref().map_or_else(Vec::new, |k| k.titles());
        let p = mention::parse(text, &titles);
        let res = if p.error.is_empty() {
            mention::resolve(&p.mentions, &mut tb, &p.rest, enabled.as_deref())
        } else {
            mention::Resolved { error: p.error.clone(), ..Default::default() }
        };

        assert_eq!(p.rest, c["rest"].as_str().unwrap(), "resolve[{i}] ({setup}) rest: {text:?}");
        assert_eq!(Value::Array(res.items), c["items"], "resolve[{i}] ({setup}) items: {text:?}");
        assert_eq!(json!(res.scene), c["scene"], "resolve[{i}] ({setup}) scene: {text:?}");
        assert_eq!(res.error, c["error"].as_str().unwrap(), "resolve[{i}] ({setup}) error: {text:?}");
        assert_eq!(tb.tainted, c["tainted"].as_bool().unwrap(), "resolve[{i}] ({setup}) tainted: {text:?}");

        let got_log: Vec<Value> = tb
            .take_log()
            .into_iter()
            .map(|r| json!({ "name": r.name, "args": Value::Object(r.args), "result": r.result, "by_user": r.by_user }))
            .collect();
        assert_eq!(Value::Array(got_log), c["log"], "resolve[{i}] ({setup}) log: {text:?}");

        for (ai, st) in c["after"].as_array().unwrap().iter().enumerate() {
            let name = st["name"].as_str().unwrap();
            let args = st["args"].as_object().unwrap();
            let (out, _) = tb.run(name, args);
            assert_eq!(out, st["out"].as_str().unwrap(), "resolve[{i}] ({setup}) after[{ai}] ({name}): {text:?}");
        }

        let got_cat = serde_json::to_value(mention::catalog(&tb, enabled.as_deref(), &titles)).unwrap();
        assert_eq!(got_cat, c["catalog"], "resolve[{i}] ({setup}) catalog: {text:?}");
    }
}

#[test]
fn recall_matches_python() {
    let f = load_fixture();
    let rf = &f["recall"];
    assert_eq!(recall::NO_RESULT, rf["no_result"].as_str().unwrap());
    let today = rf["today"].as_str().unwrap();
    let overflow = rf["overflow"].as_array().unwrap();
    let archive = rf["archive"].as_array().unwrap();
    let notes_raw: Vec<(String, String, String, String)> = rf["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            let a = v.as_array().unwrap();
            (
                a[0].as_str().unwrap().to_string(),
                a[1].as_str().unwrap().to_string(),
                a[2].as_str().unwrap().to_string(),
                a[3].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let notes_ref: Vec<(&str, &str, &str, &str)> = notes_raw
        .iter()
        .map(|(a, b, c, d)| (a.as_str(), b.as_str(), c.as_str(), d.as_str()))
        .collect();

    let cases = rf["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 5);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let use_notes = c["notes"].as_bool().unwrap();
        let use_overflow = c["overflow"].as_bool().unwrap();
        let use_archive = c["archive"].as_bool().unwrap();
        let card = c["card"].as_str().unwrap();
        let adult = c["adult"].as_bool().unwrap();
        let current = c["current"].as_str().unwrap();

        let rc = Recall::new(
            if use_overflow { overflow } else { &[] },
            if use_archive { archive } else { &[] },
            card,
            adult,
            current,
        );
        assert_eq!(serde_json::to_value(&rc.turns).unwrap(), c["turns"], "recall({name}) turns");

        let notes: &[(&str, &str, &str, &str)] = if use_notes { &notes_ref } else { &[] };
        for (ri, run) in c["runs"].as_array().unwrap().iter().enumerate() {
            let query = run["query"].as_str().unwrap();
            let k = run["k"].as_u64().unwrap() as usize;
            let chat_only = run["chat_only"].as_bool().unwrap();
            let ctx = run["context"].as_str().unwrap();
            let hits = recall::search_default(notes, Some(&rc), query, k, ctx, today, chat_only);
            assert_eq!(
                recall::render(&hits),
                run["out"].as_str().unwrap(),
                "recall({name})[{ri}] out: q={query:?} k={k} chat_only={chat_only} ctx={ctx:?}"
            );
            assert_eq!(
                Value::Array(recall::items(&hits)),
                run["items"],
                "recall({name})[{ri}] items: q={query:?}"
            );
        }
    }
}

#[test]
fn remind_fields_matches_python() {
    let f = load_fixture();
    let cases = f["remind_fields"].as_array().unwrap();
    assert_eq!(cases.len(), 500);
    for (i, c) in cases.iter().enumerate() {
        let now = reminders::parse_when(c["now"].as_str().unwrap()).unwrap();
        let args = c["args"].as_object().unwrap();
        let mut store = ReminderStore::default();
        let r1 = store.add_fields(args, now);
        let r2 = store.add_fields(args, now);
        assert_eq!(json!([r1, r2]), c["out"], "remind_fields[{i}] now={} args={}", c["now"], c["args"]);
        assert_eq!(store.to_json(), c["store"], "remind_fields[{i}] store");
    }
}

#[test]
fn device_matches_python() {
    let f = load_fixture();
    let df = &f["device"];
    for (i, c) in df["volume"].as_array().unwrap().iter().enumerate() {
        let mut d = SimDevice {
            volume_steps: c["steps"].as_i64().unwrap(),
            volume_index: c["index"].as_i64().unwrap(),
            ..SimDevice::default()
        };
        let out = d.run("volume_set", c["args"].as_object().unwrap());
        assert_eq!(out, c["out"].as_str().unwrap(), "device.volume[{i}] args={}", c["args"]);
        assert_eq!(d.volume_index, c["after"].as_i64().unwrap(), "device.volume[{i}] after");
    }
    let mut d = SimDevice { battery: 78, charging: true, dnd: true, ..SimDevice::default() };
    for (i, c) in df["status"].as_array().unwrap().iter().enumerate() {
        let out = d.run("device_status", c["args"].as_object().unwrap());
        assert_eq!(out, c["out"].as_str().unwrap(), "device.status[{i}]");
    }
    for (i, c) in df["fixed"].as_array().unwrap().iter().enumerate() {
        let kind = c["kind"].as_str().unwrap();
        let mut d = SimDevice::default();
        if kind == "volume_fixed" {
            d.volume_fixed = true;
        } else if kind == "volume_denied" {
            d.volume_denied = true;
        }
        let out = d.run("volume_set", c["args"].as_object().unwrap());
        assert_eq!(out, c["out"].as_str().unwrap(), "device.fixed[{i}] kind={kind}");
    }
}

#[test]
fn modes_match_python() {
    let f = load_fixture();
    let mf = &f["modes"];
    assert_eq!(tools::ERR_DENIED, mf["err_denied"].as_str().unwrap());
    assert_eq!(tools::ERR_READONLY, mf["err_readonly"].as_str().unwrap());

    let all = str_vec(&f["tools"]);
    let direct_args: Map<String, Value> = serde_json::from_value(json!({"text": "斜線指令不受模式限制", "in_minutes": 7})).unwrap();

    for (ci, c) in mf["cases"].as_array().unwrap().iter().enumerate() {
        let mode = c["mode"].as_str().unwrap();
        let answers = c["answers"].as_str().unwrap_or("");
        let mut tb = make_toolbox(&f, true, true, true, true);
        tb.mode = mode.to_string();

        let asked: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        if answers != "none" && mode == "ask" {
            let asked_c = Arc::clone(&asked);
            let ans = answers.to_string();
            tb.confirm = Some(Box::new(move |name, args, risk, label, external| {
                let mut log = asked_c.lock().unwrap();
                let ok = ans == "yes" || (ans == "alternate" && log.len() % 2 == 0);
                log.push(json!({
                    "name": name,
                    "args": Value::Object(args.clone()),
                    "risk": risk,
                    "label": label,
                    "external": external,
                    "allow": ok,
                }));
                ok.into()
            }));
        }

        tb.begin_turn("");
        for (si, st) in c["steps"].as_array().unwrap().iter().enumerate() {
            let name = st["name"].as_str().unwrap();
            let args = st["args"].as_object().unwrap();
            let (out, _) = tb.run(name, args);
            assert_eq!(out, st["out"].as_str().unwrap(), "modes[{ci}] ({mode}/{answers}) step[{si}] ({name})");
        }
        assert_eq!(Value::Array(asked.lock().unwrap().clone()), c["asked"], "modes[{ci}] asked");

        let (direct_out, _) = tb.run_direct("remind_add", &direct_args);
        assert_eq!(direct_out, c["direct"].as_str().unwrap(), "modes[{ci}] direct");

        for v in [1u32, 2, 3, 4] {
            let got = names_of(&tb.exposed(&all, v, None, None));
            let want = str_vec(&c["tables"][v.to_string()]);
            assert_eq!(got, want, "modes[{ci}] tables[{v}]");
        }
        let got_ro = names_of(&tb.exposed(&all, 3, None, Some("readonly")));
        assert_eq!(got_ro, str_vec(&c["table_readonly"]), "modes[{ci}] table_readonly");
    }
}

#[test]
fn specs_and_protocol3_dfa_match_python() {
    let f = load_fixture();
    let sf = &f["specs"];
    let tb = make_toolbox(&f, true, true, true, true);
    let all = str_vec(&f["tools"]);

    for v in [2u32, 3, 4] {
        let got: Vec<String> = tb.exposed(&all, v, None, None).iter().map(tools::spec_line).collect();
        let want = str_vec(&sf[v.to_string()]);
        assert_eq!(got, want, "specs[{v}]");
    }
    let got_user: Vec<String> = tb.available(None).iter().map(tools::spec_line).collect();
    assert_eq!(got_user, str_vec(&sf["user"]), "specs[user]");
    assert_eq!(serde_json::to_value(tb.catalog()).unwrap(), sf["catalog"], "specs[catalog]");

    let v3_specs = tb.exposed(&all, 3, None, None);
    let dfa = build_json_dfa(&v3_specs);
    for (raw, expect_name) in [
        (r#"{"name":"remind_add","arguments":{"text":"開會","hour":2,"minute":30,"period":"下午","day":"下週三","repeat":"每週"}}"#, "remind_add"),
        (r#"{"name":"remind_add","arguments":{"text":"吃藥","hour":9,"days":3}}"#, "remind_add"),
        (r#"{"name":"device_status","arguments":{}}"#, "device_status"),
        (r#"{"name":"volume_set","arguments":{"delta":15}}"#, "volume_set"),
        (r#"{"name":"volume_set","arguments":{"level":40}}"#, "volume_set"),
    ] {
        let st = dfa.advance(dfa.initial(), raw.as_bytes()).unwrap_or_else(|| panic!("應接受：{raw}"));
        assert!(dfa.accepting(st), "應停在接受狀態：{raw}");
        let (name, _) = parse_call(raw, &v3_specs).expect(raw);
        assert_eq!(name, expect_name);
    }
}
