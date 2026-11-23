//! 裝置上的 ONNX 引擎對真的模型：和 Python 的 `OrtEngine`、`nslm_server.chat_completion` 比對。
//! 標準答案：`scripts/gen_fixtures.py --engine`（`tests/fixtures/engine.json`；用 CPU、2 個執行緒）。
//!
//! 需要模型檔與 ONNX Runtime 的動態函式庫，所以預設不跑：
//!
//!     $env:NSLM_ORT_DYLIB = "<專案>\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
//!     cargo test -p nslm-core --test engine -- --ignored --nocapture
#![cfg(feature = "onnx")]

use std::path::PathBuf;
use std::time::Instant;

use nslm_core::engine::{feed, Engine};
use nslm_core::local::{Delta, LocalChat};
use nslm_core::ort_engine::{environment, EngineOptions, OrtEngine};
use nslm_core::tokenizer::Tokenizer;
use serde_json::{json, Value};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..")
}

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/engine.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("先跑 scripts/gen_fixtures.py --engine")).unwrap()
}

fn dylib() -> PathBuf {
    PathBuf::from(std::env::var("NSLM_ORT_DYLIB").expect("設定 NSLM_ORT_DYLIB＝onnxruntime 動態函式庫的路徑"))
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

/// 分數最高的 8 個 token 與它們的分數、全部分數的和：和 Python 的結果比
fn check_top(logits: &[f32], want: &Value, at: &str) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let want_ids = ids(&want["ids"]);
    let got_ids: Vec<u32> = order[..want_ids.len()].iter().map(|&i| i as u32).collect();
    assert_eq!(got_ids, want_ids, "{at}：分數最高的 token");
    let mut worst = 0f64;
    for (i, w) in want_ids.iter().zip(want["values"].as_array().unwrap()) {
        worst = worst.max((f64::from(logits[*i as usize]) - w.as_f64().unwrap()).abs());
    }
    let sum: f64 = logits.iter().map(|&x| f64::from(x)).sum();
    let sum_diff = (sum - want["sum"].as_f64().unwrap()).abs();
    assert!(worst <= 1e-3, "{at}：分數差 {worst}");
    assert!(sum_diff <= 0.5, "{at}：全部分數的和差 {sum_diff}");
}

#[test]
#[ignore]
fn engine_matches_python() {
    let f = fixture();
    let env = environment(&dylib()).unwrap();
    let model_dir = repo().join(f["model_dir"].as_str().unwrap());
    let prompt = ids(&f["prompt_ids"]);
    for run in f["runs"].as_array().unwrap() {
        let decode_graph = run["decode_graph"].as_bool().unwrap();
        let name = format!("decode_graph={decode_graph}");
        let t0 = Instant::now();
        let mut eng = OrtEngine::load(env, &model_dir, &EngineOptions { threads: 2, decode_graph, ..EngineOptions::default() }).unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        assert_eq!(eng.has_decode_graph(), decode_graph);
        assert_eq!(eng.max_len() as u64, run["max_len"].as_u64().unwrap(), "{name}");
        assert_eq!(eng.can_truncate(), run["can_truncate"].as_bool().unwrap(), "{name}");
        assert_eq!(eng.vocab_size() as u64, run["vocab"].as_u64().unwrap(), "{name}");
        let steps = run["steps"].as_array().unwrap();
        let t1 = Instant::now();
        let mut logits = feed(&mut eng, &prompt).unwrap();
        let prefill_s = t1.elapsed().as_secs_f64();
        check_top(&logits, &steps[0], &format!("{name} prefill"));
        let generated = ids(&run["generated"]);
        let t2 = Instant::now();
        for (i, t) in generated.iter().enumerate() {
            logits = feed(&mut eng, &[*t]).unwrap();
            check_top(&logits, &steps[i + 1], &format!("{name} 第 {i} 步"));
        }
        let decode_s = t2.elapsed().as_secs_f64();
        assert_eq!(eng.pos(), prompt.len() + generated.len());
        eng.truncate(prompt.len()).unwrap();
        let alt = run["alt"].as_u64().unwrap() as u32;
        check_top(&feed(&mut eng, &[alt]).unwrap(), &run["after_truncate"], &format!("{name} 截斷後"));
        eng.reset();
        check_top(&feed(&mut eng, &prompt[..40]).unwrap(), &run["after_reset_40"], &format!("{name} 清空後"));
        eprintln!(
            "{name}：載入 {load_s:.1} 秒，prefill {} token {:.0} tok/s，decode {:.1} tok/s（2 個執行緒）",
            prompt.len(),
            prompt.len() as f64 / prefill_s,
            generated.len() as f64 / decode_s
        );
    }
}

#[test]
#[ignore]
fn chat_with_real_model_matches_python() {
    let f = fixture();
    let env = environment(&dylib()).unwrap();
    let model_dir = repo().join(f["model_dir"].as_str().unwrap());
    let mut eng = OrtEngine::load(env, &model_dir, &EngineOptions { threads: 2, spin: true, ..EngineOptions::default() }).unwrap();
    feed(&mut eng, &(10..42).collect::<Vec<u32>>()).unwrap(); // 和伺服器一樣先暖機
    eng.reset();
    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
    let mut chat = LocalChat::new(eng, tok, f["model"].as_str().unwrap(), false);
    for (i, t) in f["turns"].as_array().unwrap().iter().enumerate() {
        let mut deltas: Vec<Value> = Vec::new();
        let r = chat
            .complete(&t["body"], f["cards"].as_object().unwrap(), &mut |d: Delta| {
                deltas.push(d.to_json());
                true
            })
            .unwrap();
        eprintln!("第 {i} 輪：{}（{:?}，防護 {:?}，{:.1} tok/s）", r.content, r.usage, r.guard, r.usage.completion as f64 / (r.timings.predicted_ms / 1e3).max(1e-6));
        let got = json!({
            "content": r.content, "reasoning": r.reasoning, "finish": r.finish, "guard": r.guard, "model": r.model, "n_ctx": r.n_ctx,
            "ctx_parts": r.ctx_parts.map(|(system, memory)| json!({"system": system, "memory": memory})),
            "usage": {"prompt": r.usage.prompt, "reused": r.usage.reused, "completion": r.usage.completion},
        });
        assert_eq!(got, t["result"], "第 {i} 輪：結果");
        assert_eq!(Value::Array(deltas), t["deltas"], "第 {i} 輪：串流的片段");
    }
}
