use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use nslm_core::fetch::{self, FetchError, Page, UrlLedger};
use nslm_core::kb::{self, KnowledgeBase, LoreEntry};
use nslm_core::memfiles::MemFiles;
use nslm_core::reminders::{parse_when, Store as ReminderStore};
use nslm_core::slash::{self, Slash};
use nslm_core::tools::{self, DeviceHost, Toolbox};
use nslm_core::web::{self, WebSearch};
use serde_json::{json, Map, Value};

const MANUAL: &str = "# 音量\n設定媒體音量時用 0 到 100 的數字；數字越大越大聲。把音量設成 0 就是靜音。\n\n# 提醒\n提醒要有內容和時間。時間寫成 YYYY-MM-DD HH:MM。\n重複的提醒可以選每天、每週或每月。\n\n取消提醒要用它的編號，例如 r3。\n## 小節 ##\n小節的內容。";

fn load_fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("agentic.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("讀不到 {}（先跑 scripts/gen_agentic_fixtures.py）：{e}", path.display()));
    serde_json::from_str(&text).expect("agentic.json 解析失敗")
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

impl SimDevice {
    fn volume_percent(&self) -> i64 {
        ((self.volume_index as f64 / self.volume_steps as f64) * 100.0 + 0.5) as i64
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
                let v = match raw {
                    Value::Number(n) => match n.as_i64() {
                        Some(i) => i,
                        None => return if has_level { "錯誤：level 要是整數" } else { "錯誤：delta 要是整數" }.into(),
                    },
                    Value::String(s) if s.is_ascii() && s.len() <= 6 => {
                        let d = s.trim_start_matches('-');
                        if d.is_empty() || !d.bytes().all(|b| b.is_ascii_digit()) {
                            return if has_level { "錯誤：level 要是整數" } else { "錯誤：delta 要是整數" }.into();
                        }
                        match s.parse::<i64>() {
                            Ok(i) => i,
                            Err(_) => return if has_level { "錯誤：level 要是整數" } else { "錯誤：delta 要是整數" }.into(),
                        }
                    }
                    _ => return if has_level { "錯誤：level 要是整數" } else { "錯誤：delta 要是整數" }.into(),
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

fn test_toolbox(wiki_body: String) -> Toolbox {
    let mut base = KnowledgeBase::new();
    base.add("手冊", MANUAL, "");
    let body_bytes = wiki_body.into_bytes();
    let mut tb = Toolbox::default();
    tb.reminders = Some(ReminderStore::default());
    tb.now = Some(parse_when("2026-12-02 15:00").unwrap());
    tb.device = Some(Arc::new(sim_device_host()));
    tb.kb = Some(base);
    tb.set_web(Arc::new(move |_| Ok(body_bytes.clone())), Arc::new(|| 0.0));
    tb.set_page(Arc::new(|url: &str| {
        if url.contains("offline.example") {
            return Err(FetchError::Offline);
        }
        Ok(Page {
            status: 200,
            content_type: "text/html; charset=utf-8".into(),
            body: PAGE_HTML.as_bytes().to_vec(),
            location: String::new(),
        })
    }));
    tb.memfiles = Some(MemFiles::default());
    tb
}

const PAGE_HTML: &str = "<html><head><title>臺北101 - 維基百科</title></head><body><nav>選單</nav><h1>臺北101</h1><p>臺北101樓高509.2公尺，地上101層。</p><script>alert(1)</script><footer>版權</footer></body></html>";

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("十六進位")).collect()
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
}

fn hit_rows(rows: &[web::Hit]) -> Value {
    json!(rows.iter().map(|h| [&h.title, &h.text, &h.url, &h.source]).collect::<Vec<_>>())
}

fn slash_to_json(s: Option<Slash>) -> Value {
    match s {
        None => Value::Null,
        Some(sl) => json!({
            "kind": sl.kind.as_str(),
            "name": sl.name,
            "args": Value::Object(sl.args),
            "text": sl.text,
        }),
    }
}

#[test]
fn specs_and_slash_match_python() {
    let f = load_fixture();
    for (version, table) in f["specs"].as_object().unwrap() {
        let v: u32 = version.parse().unwrap();
        for (name, want) in table.as_object().unwrap() {
            let got = tools::spec(name, v).map(|s| tools::spec_line(&s));
            assert_eq!(got.as_deref(), want.as_str(), "協定 {v} 的工具規格 {name} 不符");
        }
    }

    let wiki_body = f["web"]["bodies"]["wiki"].as_str().unwrap().to_string();
    let tb = test_toolbox(wiki_body);
    let sl = &f["slash"];

    let known = tb.known();
    let want_known: Vec<String> = sl["known"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(known, want_known, "known 清單不符：期望={want_known:?}，實際={known:?}");

    let got_aliases: Vec<[&str; 2]> = slash::ALIASES.iter().map(|&(a, n)| [a, n]).collect();
    assert_eq!(
        json!(got_aliases),
        sl["aliases"],
        "ALIASES 不符：期望={}，實際={}",
        sl["aliases"],
        json!(got_aliases)
    );
    assert_eq!(
        json!(slash::HELP_NAMES),
        sl["help_names"],
        "HELP_NAMES 不符：期望={}，實際={}",
        sl["help_names"],
        json!(slash::HELP_NAMES)
    );

    let all_specs = tb.available(None);
    let got_usage: Map<String, Value> = all_specs
        .iter()
        .map(|s| (s.name.clone(), Value::String(slash::usage(s))))
        .collect();
    assert_eq!(
        Value::Object(got_usage.clone()),
        sl["usage"],
        "usage 不符：期望={}，實際={}",
        sl["usage"],
        Value::Object(got_usage)
    );

    let got_catalog = serde_json::to_value(tb.catalog()).unwrap();
    assert_eq!(
        got_catalog, sl["catalog"],
        "catalog 不符：期望={}，實際={}",
        sl["catalog"], got_catalog
    );

    let cases = sl["cases"].as_array().unwrap();
    assert!(cases.len() >= 300, "slash 案例數過少：{}", cases.len());
    for (i, c) in cases.iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let enabled: Option<Vec<String>> = c["enabled"].as_array().map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect()
        });
        let specs = tb.available(enabled.as_deref());
        let parsed = slash::parse(text, &specs, &known);
        let got = slash_to_json(parsed.clone());
        let want = &c["out"];
        assert_eq!(
            got, *want,
            "slash 第 {i} 筆不符：text={text:?} enabled={enabled:?}，期望={want}，實際={got}"
        );
        if let (Some(sl_got), Some(want_args)) = (&parsed, want.get("args").and_then(Value::as_object)) {
            let got_keys: Vec<&String> = sl_got.args.keys().collect();
            let want_keys: Vec<&String> = want_args.keys().collect();
            assert_eq!(
                got_keys, want_keys,
                "slash 第 {i} 筆 args 鍵順序不符：text={text:?}，期望={want_keys:?}，實際={got_keys:?}"
            );
        }
    }
}

#[test]
fn kb_matches_python() {
    let f = load_fixture();
    let kbf = &f["kb"];
    assert_eq!(kb::NO_RESULT, kbf["no_result"].as_str().unwrap());

    let splits = kbf["split"].as_array().unwrap();
    assert!(!splits.is_empty());
    for (i, c) in splits.iter().enumerate() {
        let input = c["in"].as_str().unwrap();
        let limit = c["limit"].as_u64().unwrap() as usize;
        let got = kb::split_passages(input, limit);
        let want: Vec<String> = c["out"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            got, want,
            "kb.split 第 {i} 筆不符：limit={limit} in={input:?}，期望={want:?}，實際={got:?}"
        );
    }

    let builds = kbf["builds"].as_array().unwrap();
    assert!(!builds.is_empty());
    for (bi, b) in builds.iter().enumerate() {
        let mut base = KnowledgeBase::new();
        let mut added = Vec::new();
        for op in b["ops"].as_array().unwrap() {
            let n = match op["op"].as_str().unwrap() {
                "add" => base.add(
                    op["title"].as_str().unwrap(),
                    op["text"].as_str().unwrap(),
                    op["tags"].as_str().unwrap(),
                ),
                "add_lore" => {
                    let entries: Vec<LoreEntry> = op["entries"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|e| LoreEntry {
                            keys: e["keys"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|k| k.as_str().unwrap().to_string())
                                .collect(),
                            text: e["text"].as_str().unwrap().to_string(),
                        })
                        .collect();
                    base.add_lore(&entries, op["title"].as_str().unwrap())
                }
                other => panic!("不認得的 kb op：{other}"),
            };
            added.push(n);
        }
        let want_added: Vec<usize> = b["added"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(
            added, want_added,
            "kb.builds[{bi}] added 不符：期望={want_added:?}，實際={added:?}"
        );
        assert_eq!(base.len(), b["docs"].as_array().unwrap().len(), "kb.builds[{bi}] len 不符");
        let got_docs: Vec<Value> = base
            .docs()
            .iter()
            .map(|d| json!({ "id": d.id, "text": d.text, "tags": d.tags, "time": d.time, "title": d.title }))
            .collect();
        assert_eq!(
            Value::Array(got_docs.clone()),
            b["docs"],
            "kb.builds[{bi}] docs 不符：期望={}，實際={}",
            b["docs"],
            Value::Array(got_docs)
        );

        for (qi, q) in b["queries"].as_array().unwrap().iter().enumerate() {
            let query = q["query"].as_str().unwrap();
            let context = q["context"].as_str().unwrap();
            let want = q["out"].as_str().unwrap();
            let got = base.search(query, kb::MAX_HITS, context, "");
            assert_eq!(
                got, want,
                "kb.builds[{bi}].queries[{qi}] 不符：query={query:?} context={context:?}，期望={want:?}，實際={got:?}"
            );
        }
    }
}

#[test]
fn web_matches_python() {
    let f = load_fixture();
    let wf = &f["web"];
    assert_eq!(web::NO_RESULT, wf["no_result"].as_str().unwrap());
    assert_eq!(web::ERR_OFFLINE, wf["err_offline"].as_str().unwrap());
    assert_eq!(web::ERR_EMPTY, wf["err_empty"].as_str().unwrap());
    assert_eq!(web::USER_AGENT, wf["user_agent"].as_str().unwrap());

    for (i, u) in wf["urls"].as_array().unwrap().iter().enumerate() {
        let q = u["query"].as_str().unwrap();
        let lang = u["lang"].as_str().unwrap();
        let want = u["out"].as_str().unwrap();
        let got = web::wikipedia_url(q, lang, 5);
        assert_eq!(got, want, "web.urls[{i}] 不符：query={q:?} lang={lang:?}，期望={want:?}，實際={got:?}");
    }

    for (i, u) in wf["searx_urls"].as_array().unwrap().iter().enumerate() {
        let base = u["base"].as_str().unwrap();
        let q = u["query"].as_str().unwrap();
        let want = u["out"].as_str().unwrap();
        let got = web::searx_url(base, q);
        assert_eq!(got, want, "web.searx_urls[{i}] 不符：base={base:?} query={q:?}，期望={want:?}，實際={got:?}");
    }

    for (i, u) in wf["page_urls"].as_array().unwrap().iter().enumerate() {
        let got = web::wiki_page_url(u["lang"].as_str().unwrap(), u["title"].as_str().unwrap());
        assert_eq!(got, u["out"].as_str().unwrap(), "web.page_urls[{i}] 不符");
    }
    for (i, u) in wf["domains"].as_array().unwrap().iter().enumerate() {
        let got = web::domain(u["url"].as_str().unwrap());
        assert_eq!(got, u["out"].as_str().unwrap(), "web.domains[{i}] 不符：{}", u["url"]);
    }

    let bodies: BTreeMap<String, String> = wf["bodies"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
        .collect();
    let parse = |kind: &str, key: &str, lang: &str| -> Vec<web::Hit> {
        let raw = bodies[key].as_bytes();
        match kind {
            "wikipedia" => web::parse_wikipedia(raw, lang),
            "searx" => web::parse_searx(raw),
            other => panic!("不認得的 web kind：{other}"),
        }
    };

    for (i, r) in wf["renders"].as_array().unwrap().iter().enumerate() {
        let key = r["body"].as_str().unwrap();
        let kind = r["kind"].as_str().unwrap();
        let lang = r["lang"].as_str().unwrap();
        let query = r["query"].as_str().unwrap();
        let mode = r["mode"].as_str().unwrap();
        let rows = parse(kind, key, lang);
        assert_eq!(hit_rows(&rows), r["rows"], "web.renders[{i}] rows 不符：body={key:?} kind={kind:?} lang={lang:?}");
        let out = web::render(&rows, query, mode, None);
        let want = r["out"].as_str().unwrap();
        assert_eq!(out, want, "web.renders[{i}] out 不符：body={key:?} kind={kind:?} query={query:?} mode={mode}");
    }

    let mut ledger = UrlLedger::default();
    ledger.add_text("之前看過 https://news.example/a");
    for (i, r) in wf["ledger_renders"].as_array().unwrap().iter().enumerate() {
        let key = r["body"].as_str().unwrap();
        let rows = parse(if key == "wiki" { "wikipedia" } else { "searx" }, key, "zh");
        let out = web::render(&rows, r["query"].as_str().unwrap(), r["mode"].as_str().unwrap(), Some(&mut ledger));
        assert_eq!(out, r["out"].as_str().unwrap(), "web.ledger_renders[{i}] out 不符");
        assert_eq!(ledger.to_json(), r["ledger"], "web.ledger_renders[{i}] 網址紀錄不符");
    }

    for (si, s) in wf["sessions"].as_array().unwrap().iter().enumerate() {
        let searx = s["searx"].as_str();
        let plan = strs(&s["plan"]);
        let clock_val = Arc::new(Mutex::new(0.0f64));
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let bodies_c = bodies.clone();
        let log_c = log.clone();
        let fetch: web::WebFetch = Arc::new(move |url: &str| {
            let mut l = log_c.lock().unwrap();
            l.push(url.to_string());
            let mode = plan.get(l.len() - 1).map(String::as_str).unwrap_or("wiki");
            if mode == "fail" {
                return Err("沒有網路".into());
            }
            Ok(bodies_c[mode].as_bytes().to_vec())
        });
        let clock_c = clock_val.clone();
        let clock: web::WebClock = Arc::new(move || *clock_c.lock().unwrap());
        let mut ws = WebSearch::new("zh", searx, fetch, clock);
        let mut led = UrlLedger::default();
        for (ti, st) in s["steps"].as_array().unwrap().iter().enumerate() {
            *clock_val.lock().unwrap() = st["clock"].as_f64().unwrap();
            let n0 = log.lock().unwrap().len();
            let q = st["query"].as_str().unwrap();
            let mode = st["mode"].as_str().unwrap();
            let got = ws.search(q, mode, Some(&mut led));
            let want = st["out"].as_str().unwrap();
            assert_eq!(got, want, "web.sessions[{si}].steps[{ti}] out 不符：query={q:?} mode={mode}");
            let fetched = log.lock().unwrap()[n0..].to_vec();
            assert_eq!(fetched, strs(&st["fetched"]), "web.sessions[{si}].steps[{ti}] fetched 不符：query={q:?} mode={mode}");
        }
        assert_eq!(led.to_json(), s["ledger"], "web.sessions[{si}] 網址紀錄不符");
    }

    let calls = Arc::new(Mutex::new(0usize));
    let calls_c = calls.clone();
    let wiki_bytes = bodies["wiki"].as_bytes().to_vec();
    let mut ws = WebSearch::new(
        "zh",
        None,
        Arc::new(move |_| {
            *calls_c.lock().unwrap() += 1;
            Ok(wiki_bytes.clone())
        }),
        Arc::new(|| 0.0),
    );
    for i in 0..=web::CACHE_LIMIT {
        ws.search(&format!("查詢{i}"), "standard", None);
    }
    assert_eq!(*calls.lock().unwrap(), web::CACHE_LIMIT + 1);
    ws.search("查詢1", "standard", None);
    assert_eq!(*calls.lock().unwrap(), web::CACHE_LIMIT + 1);
    ws.search("查詢0", "standard", None);
    assert_eq!(*calls.lock().unwrap(), web::CACHE_LIMIT + 2);
    ws.search("查詢1", "extended", None);
    assert_eq!(*calls.lock().unwrap(), web::CACHE_LIMIT + 2 + web::WIKI_LANGS.len());
}

#[test]
fn fetch_matches_python() {
    let f = load_fixture();
    let ff = &f["fetch"];
    let c = &ff["consts"];
    for (got, key) in [
        (fetch::ERR_NOT_SEEN, "err_not_seen"),
        (fetch::ERR_SCHEME, "err_scheme"),
        (fetch::ERR_PRIVATE, "err_private"),
        (fetch::ERR_TYPE, "err_type"),
        (fetch::ERR_OFFLINE, "err_offline"),
        (fetch::ERR_STATUS, "err_status"),
        (fetch::ERR_REDIRECTS, "err_redirects"),
        (fetch::ERR_ENCODING, "err_encoding"),
        (fetch::NO_TEXT, "no_text"),
        (fetch::USER_AGENT, "user_agent"),
    ] {
        assert_eq!(got, c[key].as_str().unwrap(), "fetch 常數 {key} 不符");
    }
    assert_eq!(fetch::MAX_REFS as u64, c["max_refs"].as_u64().unwrap());
    assert_eq!(fetch::MAX_CHARS as u64, c["max_chars"].as_u64().unwrap());

    for (i, t) in ff["find_urls"].as_array().unwrap().iter().enumerate() {
        assert_eq!(fetch::find_urls(t["in"].as_str().unwrap()), strs(&t["out"]), "fetch.find_urls[{i}] 不符：{}", t["in"]);
    }
    for (i, t) in ff["canonical"].as_array().unwrap().iter().enumerate() {
        assert_eq!(fetch::canonical(t["in"].as_str().unwrap()).as_deref(), t["out"].as_str(), "fetch.canonical[{i}] 不符：{}", t["in"]);
    }
    for (i, t) in ff["html"].as_array().unwrap().iter().enumerate() {
        let (title, text) = fetch::html_to_text(t["in"].as_str().unwrap());
        assert_eq!(json!([title, text]), t["out"], "fetch.html[{i}] 不符：{}", t["in"]);
    }
    for (i, t) in ff["pages"].as_array().unwrap().iter().enumerate() {
        let page = Page {
            status: 200,
            content_type: t["type"].as_str().unwrap().into(),
            body: hex_bytes(t["body"].as_str().unwrap()),
            location: String::new(),
        };
        let (title, text) = fetch::page_text(&page);
        assert_eq!(json!([title, text]), t["out"], "fetch.pages[{i}] 不符：{}", t["type"]);
    }
    for (i, t) in ff["render_page"].as_array().unwrap().iter().enumerate() {
        let got = fetch::render_page(t["title"].as_str().unwrap(), t["text"].as_str().unwrap(), t["max"].as_u64().unwrap() as usize);
        assert_eq!(got, t["out"].as_str().unwrap(), "fetch.render_page[{i}] 不符");
    }
    for (i, t) in ff["sentences"].as_array().unwrap().iter().enumerate() {
        assert_eq!(json!(fetch::sentence_units(t["in"].as_str().unwrap())), t["out"], "fetch.sentences[{i}] 不符");
    }
    for (i, t) in ff["focus"].as_array().unwrap().iter().enumerate() {
        let (title, text, query) = (t["title"].as_str().unwrap(), t["text"].as_str().unwrap(), t["query"].as_str().unwrap());
        let got = fetch::focus_page(title, text, query, fetch::MAX_CHARS, fetch::FOCUS_CHARS);
        assert_eq!(got, t["out"].as_str().unwrap(), "fetch.focus[{i}] 不符：query={query:?}");
    }

    let site = ff["site"].as_object().unwrap().clone();
    let mut led = UrlLedger::default();
    led.add_text(&(site.keys().cloned().collect::<Vec<_>>().join(" ") + " 和 ftp://news.example/a"));
    led.add_ref("https://news.example/a");
    assert_eq!(led.to_json(), ff["ledger"], "fetch 網址紀錄不符");
    let ledger = UrlLedger::from_json(&ff["ledger"]);
    assert_eq!(ledger.to_json(), ff["ledger"], "fetch 網址紀錄來回轉換不符");
    for (i, t) in ff["resolve"].as_array().unwrap().iter().enumerate() {
        assert_eq!(ledger.resolve(t["in"].as_str().unwrap()).as_deref(), t["out"].as_str(), "fetch.resolve[{i}] 不符：{}", t["in"]);
    }

    let page_fetch: fetch::PageFetch = Arc::new(move |url: &str| {
        let Some(spec) = site.get(url) else { return Err(FetchError::Offline) };
        match spec["error"].as_str() {
            Some("private") => return Err(FetchError::Blocked(fetch::ERR_PRIVATE)),
            Some(_) => return Err(FetchError::Offline),
            None => {}
        }
        Ok(Page {
            status: spec["status"].as_u64().unwrap() as u16,
            content_type: spec["type"].as_str().unwrap_or("").into(),
            body: spec["body"].as_str().unwrap_or("").as_bytes().to_vec(),
            location: spec["location"].as_str().unwrap_or("").into(),
        })
    });
    let reader = fetch::WebFetch::new(page_fetch);
    for (i, t) in ff["opens"].as_array().unwrap().iter().enumerate() {
        let url = t["url"].as_str().unwrap();
        let got = reader.open(url, &|u| ledger.resolve(u), &|| 0.0, "");
        assert_eq!(got, t["out"].as_str().unwrap(), "fetch.opens[{i}] 不符：url={url:?}");
    }
}

#[test]
fn memfiles_match_python() {
    let f = load_fixture();
    let mf = &f["memfiles"];
    let mut files = MemFiles::default();
    for (i, st) in mf["steps"].as_array().unwrap().iter().enumerate() {
        let a = strs(&st["args"]);
        let op = st["op"].as_str().unwrap();
        let got = match op {
            "write" => files.write(&a[0], &a[1]).0,
            "read" => files.read(&a[0]),
            "edit" => files.edit(&a[0], &a[1], &a[2]).0,
            "delete" => files.delete(&a[0]).0,
            other => panic!("不認得的記憶檔操作：{other}"),
        };
        assert_eq!(got, st["out"].as_str().unwrap(), "memfiles.steps[{i}] 不符：{op} {a:?}");
    }
    let mut titles = files.titles();
    titles.sort();
    assert_eq!(titles, strs(&mf["titles"]));

    let mut full = MemFiles::default();
    for i in 0..mf["full"]["filled"].as_u64().unwrap() {
        full.write(&format!("主題{i}"), &format!("[stated] 第 {i} 條"));
    }
    assert_eq!(full.write("主題64", "[stated] 超過").0, mf["full"]["extra"].as_str().unwrap());
    assert_eq!(full.write("主題3", "[stated] 改寫").0, mf["full"]["rewrite"].as_str().unwrap());
    assert_eq!(full.titles()[0], "主題3");
}

#[test]
fn turn_rules_match_python() {
    let f = load_fixture();
    let wiki_body = f["web"]["bodies"]["wiki"].as_str().unwrap().to_string();
    let rules = f["turn_rules"].as_array().unwrap();
    assert!(!rules.is_empty());

    for (ri, steps) in rules.iter().enumerate() {
        let mut tb = test_toolbox(wiki_body.clone());
        for (si, st) in steps.as_array().unwrap().iter().enumerate() {
            if let Some(ctx) = st.get("begin").and_then(Value::as_str) {
                tb.begin_turn(ctx);
                continue;
            }
            let name = st["name"].as_str().unwrap();
            let args = st["args"].as_object().unwrap();
            let direct = st.get("direct").and_then(Value::as_bool).unwrap_or(false);
            let want = st["out"].as_str().unwrap();
            let (got, _) = if direct {
                tb.run_direct(name, args)
            } else {
                tb.run(name, args)
            };
            assert_eq!(
                got, want,
                "turn_rules[{ri}][{si}] 不符：name={name:?} args={args:?} direct={direct}，期望={want:?}，實際={got:?}"
            );
        }
    }
}

fn steam_page_html() -> String {
    let text = format!(
        "Steam 是 Valve 開發的數位發行平台，{}<br>平台每年舉辦多次季節特賣。2026 年冬季特賣從 12 月 18 日開始，到 2027 年 1 月 5 日結束。期間也有投票活動。<br>{}",
        "支援多種語言與作業系統。".repeat(60),
        "社群功能包含好友、群組與工作坊。".repeat(30)
    );
    format!("<html><head><title>Steam</title></head><body><p>{text}</p></body></html>")
}

#[test]
fn fetch_focuses_on_the_last_search_of_the_turn() {
    let url = "https://zh.wikipedia.org/wiki/Steam";
    let wiki = json!({"query": {"pages": {"1": {"index": 1, "title": "Steam", "extract": "Steam 是數位發行平台，每年有冬季特賣。"}}}});
    let wiki_bytes = serde_json::to_vec(&wiki).unwrap();
    let html = steam_page_html();
    let mut tb = Toolbox::default();
    tb.set_web(Arc::new(move |_| Ok(wiki_bytes.clone())), Arc::new(|| 0.0));
    tb.set_page(Arc::new(move |_: &str| {
        Ok(Page { status: 200, content_type: "text/html; charset=utf-8".into(), body: html.as_bytes().to_vec(), location: String::new() })
    }));
    let args = |k: &str, v: &str| json!({ k: v }).as_object().unwrap().clone();

    tb.begin_turn("台北101多高");
    let (hits, _) = tb.run("web_search", &args("query", "Steam 冬季特賣"));
    assert!(hits.starts_with("[w1] Steam｜"), "{hits}");
    assert_eq!(tb.last_query, "Steam 冬季特賣");
    let (page, _) = tb.run("web_fetch", &args("url", "w1"));
    assert!(page.split('\n').nth(1).unwrap().starts_with("2026 年冬季特賣"), "{page}");

    tb.begin_turn(&format!("那 Steam 冬季特賣呢 {url}"));
    assert_eq!(tb.last_query, "");
    let (page, _) = tb.run("web_fetch", &args("url", url));
    assert!(page.split('\n').nth(1).unwrap().contains("冬季特賣從 12 月 18 日"), "{page}");
}
