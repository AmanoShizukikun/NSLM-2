use std::path::PathBuf;

use nslm_core::grammar::{build_json_dfa, parse_call, CallSpec};
use nslm_core::tools::{self, Toolbox};
use nslm_core::{calc, datecalc, numerals, reminders};
use serde_json::{json, Map, Value};

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("agent_tools.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("讀不到 {}：{e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn names_of(specs: &[CallSpec]) -> Vec<String> {
    specs.iter().map(|s| s.name.clone()).collect()
}

fn str_vec(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn date_calc_matches_python() {
    let f = fixture();
    let cases = f["date_calc"].as_array().unwrap();
    assert!(cases.len() >= 900, "date_calc 案例太少：{}", cases.len());
    for (i, c) in cases.iter().enumerate() {
        let now = reminders::parse_when(c["now"].as_str().unwrap()).unwrap();
        let args = c["args"].as_object().unwrap();
        let want = c["out"].as_str().unwrap();
        assert_eq!(datecalc::date_calc(args, now), want, "date_calc 第 {i} 筆：now={} args={}", c["now"], c["args"]);
    }
}

#[test]
fn timer_matches_python() {
    let f = fixture();
    let groups = f["timer"].as_array().unwrap();
    assert!(groups.len() >= 60, "timer 組數太少：{}", groups.len());
    for (g, c) in groups.iter().enumerate() {
        let now = reminders::parse_when(c["now"].as_str().unwrap()).unwrap();
        let mut store = reminders::Store::default();
        for (s, step) in c["steps"].as_array().unwrap().iter().enumerate() {
            let label = step["label"].as_str().unwrap_or("");
            let got = store.timer(&step["minutes"], &step["hours"], label, now);
            assert_eq!(
                got,
                step["out"].as_str().unwrap(),
                "timer 第 {g} 組第 {s} 步：minutes={} hours={} label={label:?}",
                step["minutes"],
                step["hours"]
            );
        }
        assert_eq!(store.list_text(), c["list"].as_str().unwrap(), "timer 第 {g} 組最後清單");
        assert_eq!(store.to_json(), c["store"], "timer 第 {g} 組最後存檔");
    }

    let now = reminders::parse_when("2026-12-02 15:07").unwrap();
    let mut store = reminders::Store::default();
    for i in 0..reminders::MAX_ITEMS {
        let out = store.timer(&json!(5), &Value::Null, &format!("事{i}"), now);
        assert!(out.starts_with("已開始計時 r"), "第 {i} 筆應成功：{out}");
    }
    let seq_before = store.seq;
    assert_eq!(
        store.timer(&json!(5), &Value::Null, "多出來的", now),
        format!("錯誤：提醒太多了（最多 {} 個），先取消幾個", reminders::MAX_ITEMS)
    );
    assert_eq!(store.items.len(), reminders::MAX_ITEMS);
    assert_eq!(store.seq, seq_before);
}

#[test]
fn calc_matches_python() {
    let f = fixture();
    let cases = f["calc"].as_array().unwrap();
    assert!(cases.len() >= 84, "calc 案例太少：{}", cases.len());
    for (i, c) in cases.iter().enumerate() {
        let expr = c["expr"].as_str().unwrap();
        let want = c["out"].as_str().unwrap();
        assert_eq!(calc::calc(expr), want, "calc 第 {i} 筆：{expr:?}");
    }
}

#[test]
fn specs_match_python() {
    let f = fixture();
    let want_specs: Vec<&str> = f["specs"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let got_specs: Vec<String> = ["device_status", "flashlight_set", "volume_set"]
        .iter()
        .map(|n| tools::spec_line(&tools::spec(n, 4).unwrap()))
        .collect();
    assert_eq!(got_specs, want_specs);

    let calc_spec = tools::spec("calc", 2).unwrap();
    assert_eq!(tools::spec_line(&calc_spec), "calc(expr:str)：計算四則運算，例如 120*3+45");
    assert!(tools::spec("calc", 1).is_some_and(|s| !s.json));
    for name in ["timer_set", "date_calc", "todo_write", "todo_update", "skill_load", "agent", "now"] {
        for v in 1..=4 {
            assert!(tools::spec(name, v).is_none(), "協定 {v} 不應有 {name}");
        }
    }

    let new_specs: Vec<CallSpec> =
        ["remind_add", "current_time", "calc", "web_search", "mem_write"].iter().map(|n| tools::spec(n, 4).unwrap()).collect();
    let dfa = build_json_dfa(&new_specs);
    for (raw, expect_name, expect_args) in [
        (r#"{"name":"remind_add","arguments":{"text":"泡麵","in_minutes":5}}"#, "remind_add", json!({ "text": "泡麵", "in_minutes": 5 })),
        (
            r#"{"name":"remind_add","arguments":{"text":"開會","hour":2,"minute":30,"period":"下午","day":"明天"}}"#,
            "remind_add",
            json!({ "text": "開會", "hour": 2, "minute": 30, "period": "下午", "day": "明天" }),
        ),
        (r#"{"name":"current_time","arguments":{}}"#, "current_time", json!({})),
        (r#"{"name":"web_search","arguments":{"query":"台北101","mode":"extended"}}"#, "web_search", json!({ "query": "台北101", "mode": "extended" })),
        (
            r#"{"name":"mem_write","arguments":{"title":"飲食","content":"[stated] 對花生過敏"}}"#,
            "mem_write",
            json!({ "title": "飲食", "content": "[stated] 對花生過敏" }),
        ),
        (r#"{"name":"calc","arguments":{"expr":"120*3+45"}}"#, "calc", json!({ "expr": "120*3+45" })),
    ] {
        let st = dfa.advance(dfa.initial(), raw.as_bytes()).expect(raw);
        assert!(dfa.accepting(st), "{raw}");
        let (name, args) = parse_call(raw, &new_specs).expect(raw);
        assert_eq!(name, expect_name);
        assert_eq!(Value::Object(args), expect_args);
    }
    for raw in [
        r#"{"name":"web_search","arguments":{"query":"台北101","mode":"deep"}}"#,
        r#"{"name":"remind_add","arguments":{"text":"開會","hour":2,"day":"tomorrow"}}"#,
        r#"{"name":"remind_add","arguments":{"text":"開會","day":"明天","hour":2}}"#,
    ] {
        assert!(dfa.advance(dfa.initial(), raw.as_bytes()).is_none_or(|st| !dfa.accepting(st)), "{raw}");
    }
}

#[test]
fn toolbox_gating_and_run() {
    let f = fixture();
    let g = &f["gating"];
    let allowed = str_vec(&["mem_search", "remind_add", "current_time", "calc", "mem_write", "web_fetch"]);

    let full_body = json!({ "now": g["now"], "reminders": { "seq": 0, "items": [] }, "memory_files": [] });
    let mut tb_full = Toolbox::from_request(&full_body, &[]);
    assert_eq!(names_of(&tb_full.specs(&allowed, 4)), ["mem_search", "remind_add", "current_time", "calc", "mem_write"]);
    assert_eq!(names_of(&tb_full.specs(&allowed, 1)), ["mem_search", "calc"]);

    let mut tb_now_only = Toolbox::from_request(&json!({ "now": g["now"] }), &[]);
    assert_eq!(names_of(&tb_now_only.specs(&allowed, 4)), ["mem_search", "current_time", "calc"]);

    let tb_empty = Toolbox::from_request(&json!({}), &[]);
    assert_eq!(names_of(&tb_empty.specs(&allowed, 4)), ["mem_search", "current_time", "calc"]);

    for (i, r) in g["runs"].as_array().unwrap().iter().enumerate() {
        let name = r["name"].as_str().unwrap();
        let args: Map<String, Value> = r["args"].as_object().unwrap().clone();
        let (out, change) = tb_full.run(name, &args);
        assert_eq!(out, r["out"].as_str().unwrap(), "gating.runs[{i}] {name}");
        match name {
            "remind_add" if !out.starts_with("錯誤") => assert_eq!(change["reminders"], r["reminders"], "gating.runs[{i}] 提醒清單"),
            "mem_write" => assert_eq!(change["memfile"]["title"], "飲食"),
            _ => assert!(change.get("memfile").is_none()),
        }
    }

    let add: Map<String, Value> = serde_json::from_value(json!({ "text": "泡麵", "in_minutes": 5 })).unwrap();
    assert_eq!(tb_now_only.run("remind_add", &add), ("錯誤：沒有 remind_add 這個工具的處理程式".into(), Value::Null));
    let write: Map<String, Value> = serde_json::from_value(json!({ "title": "飲食", "content": "[stated] 對花生過敏" })).unwrap();
    assert_eq!(tb_now_only.run("mem_write", &write), ("錯誤：沒有 mem_write 這個工具".into(), Value::Null));
}

#[test]
fn numerals_match_python() {
    let f = fixture();
    let parse = f["numerals"]["parse"].as_array().unwrap();
    assert!(parse.len() >= 30, "parse 案例太少：{}", parse.len());
    for c in parse {
        let text = c["in"].as_str().unwrap();
        assert_eq!(numerals::parse_numeral(text), c["out"].as_i64(), "parse_numeral({text:?})");
    }
    let normalize = f["numerals"]["normalize"].as_array().unwrap();
    assert!(normalize.len() >= 250, "normalize 案例太少：{}", normalize.len());
    for c in normalize {
        let text = c["in"].as_str().unwrap();
        let got = numerals::normalize_numbers(text);
        assert_eq!(got, c["out"].as_str().unwrap(), "normalize_numbers({text:?})");
        assert_eq!(numerals::normalize_numbers(&got), got, "再做一次不該再變：{text:?}");
    }
}
