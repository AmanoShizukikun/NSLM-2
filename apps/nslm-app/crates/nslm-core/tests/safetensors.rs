#![cfg(feature = "candle")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use nslm_core::candle_engine::{CandleEngine, CandleOptions};
use nslm_core::checkpoint::{Checkpoint, CheckpointError, Precision};
use nslm_core::engine::{feed, Engine};
use nslm_core::gguf_convert::{cached_gguf, write_gguf};
use serde_json::Value;
use sha2::{Digest, Sha256};

const TINY_TOLERANCE: f32 = 2e-4;
const REAL_TOLERANCE: f64 = 5e-3;
const CHUNKS: [usize; 6] = [5, 1, 7, 3, 2, 5];

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..")
}

fn fixture() -> Value {
    let text = std::fs::read_to_string(fixtures().join("safetensors.json")).expect("先跑 scripts/gen_fixtures.py --safetensors");
    serde_json::from_str(&text).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn sha256(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap();
    Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn options(max_len: usize) -> CandleOptions {
    CandleOptions { max_len, threads: 2, pin: None }
}

fn assert_close(got: &[f32], want: &[f32], at: &str) {
    assert_eq!(got.len(), want.len(), "{at}：logits 長度");
    let worst = got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
    assert!(worst < TINY_TOLERANCE, "{at}：和 PyTorch 差 {worst}");
}

fn check_gguf(dir: &Path, name: &str, want: &Value, out_dir: &Path) {
    let ckpt = Checkpoint::open(dir).unwrap();
    for precision in Precision::ALL {
        let expected = &want[precision.id()];
        let out = out_dir.join(format!("{name}-{}.gguf", precision.id()));
        write_gguf(&ckpt, dir, name, precision, &out).unwrap();
        assert_eq!(std::fs::metadata(&out).unwrap().len(), expected["size"].as_u64().unwrap(), "{name} {}：大小", precision.id());
        assert_eq!(sha256(&out), expected["sha256"].as_str().unwrap(), "{name} {}：和 Python 的 export_gguf 不同", precision.id());
    }
}

#[test]
fn tiny_checkpoints_convert_exactly_like_python() {
    let tmp = tempfile::tempdir().unwrap();
    for case in fixture()["tiny"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let dir = fixtures().join(name);
        if case["gguf"].as_object().unwrap().is_empty() {
            let ckpt = Checkpoint::open(&dir).unwrap();
            let refused = write_gguf(&ckpt, &dir, name, Precision::F16, &tmp.path().join("x.gguf"));
            assert!(matches!(refused, Err(CheckpointError::Unsupported(ref what)) if what.iter().any(|w| w.starts_with("nope_every"))), "{name}：{refused:?}");
            continue;
        }
        check_gguf(&dir, name, &case["gguf"], tmp.path());
    }
}

#[test]
fn candle_matches_pytorch_on_tiny_checkpoints() {
    for case in fixture()["tiny"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let seq = ids(&case["seq"]);
        let logits: Vec<Vec<f32>> = case["logits"].as_array().unwrap().iter().map(floats).collect();
        let mut engine = CandleEngine::load(&fixtures().join(name), &options(64)).unwrap();
        let mut pos = 0;
        for n in CHUNKS.iter().cycle() {
            if pos == seq.len() {
                break;
            }
            let end = (pos + n).min(seq.len());
            let got = engine.step(&seq[pos..end]).unwrap();
            assert_close(&got, &logits[end - 1], &format!("{name} 第 {end} 個位置"));
            pos = end;
        }
        assert_eq!(engine.pos(), seq.len());
        let cut = case["cut"].as_u64().unwrap() as usize;
        engine.truncate(cut).unwrap();
        for (i, (alt, want)) in ids(&case["alt"]).iter().zip(case["alt_logits"].as_array().unwrap()).enumerate() {
            assert_close(&engine.step(&[*alt]).unwrap(), &floats(want), &format!("{name} 截斷後第 {i} 步"));
        }
        engine.reset();
        assert_close(&feed(&mut engine, &seq[..8]).unwrap(), &logits[7], &format!("{name} 重設後"));
        assert!(engine.truncate(30).is_err());
    }
}

#[test]
fn context_limit_is_enforced() {
    let mut engine = CandleEngine::load(&fixtures().join("tiny-safetensors"), &options(6)).unwrap();
    engine.step(&[4, 5, 6, 7]).unwrap();
    assert!(engine.step(&[8, 9, 10]).is_err());
    assert!(engine.step(&[64]).is_err());
    engine.step(&[8, 9]).unwrap();
    assert_eq!(engine.pos(), 6);
}

#[test]
fn conversion_cache_follows_sources_and_precision() {
    let tmp = tempfile::tempdir().unwrap();
    let src = fixtures().join("tiny-safetensors");
    let dir = tmp.path().join("model");
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(&src).unwrap().flatten() {
        std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
    }
    let cache = tmp.path().join("cache");
    let f16 = cached_gguf(&dir, &cache, "tiny model", Precision::F16).unwrap();
    assert_eq!(f16.file_name().unwrap().to_str().unwrap(), "tiny_20model-F16.gguf");
    let first = std::fs::metadata(&f16).unwrap().modified().unwrap();
    assert_eq!(cached_gguf(&dir, &cache, "tiny model", Precision::F16).unwrap(), f16);
    assert_eq!(std::fs::metadata(&f16).unwrap().modified().unwrap(), first);
    let q8 = cached_gguf(&dir, &cache, "tiny model", Precision::Q8_0).unwrap();
    assert!(q8.is_file() && !f16.exists());
    let stamp = std::fs::read_to_string(q8.with_extension("json")).unwrap();
    let before = std::fs::read(&q8).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
    cached_gguf(&dir, &cache, "tiny model", Precision::Q8_0).unwrap();
    assert_ne!(std::fs::read_to_string(q8.with_extension("json")).unwrap(), stamp);
    assert_ne!(std::fs::read(&q8).unwrap(), before);
}

#[test]
fn rejects_foreign_configs() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::copy(fixtures().join("tiny-safetensors/model.safetensors"), dir.join("model.safetensors")).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
    assert!(!Checkpoint::looks_like(dir));
    assert!(matches!(Checkpoint::open(dir), Err(CheckpointError::Format(m)) if m.contains("llama")));
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(fixtures().join("tiny-safetensors/config.json")).unwrap()).unwrap();
    cfg["canon"] = "AC".into();
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    assert!(Checkpoint::looks_like(dir));
    assert!(matches!(CandleEngine::load(dir, &options(8)), Err(CheckpointError::Unsupported(what)) if what == ["canon=AC"]));
    cfg["canon"] = "".into();
    cfg["hidden_size"] = 48.into();
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    assert!(matches!(CandleEngine::load(dir, &options(8)), Err(CheckpointError::Format(m)) if m.contains("形狀")));
}

#[test]
#[ignore = "要有 models/ 裡的真模型；cargo test --test safetensors -- --ignored"]
fn real_checkpoint_matches_pytorch_and_python_gguf() {
    let real = fixture()["real"].clone();
    let dir = repo().join(real["checkpoint"].as_str().unwrap());
    let tok_dir = repo().join(real["tokenizer"].as_str().unwrap());
    let ckpt = Checkpoint::open(&dir).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    for precision in Precision::ALL {
        let out = tmp.path().join(format!("real-{}.gguf", precision.id()));
        let started = Instant::now();
        write_gguf(&ckpt, &tok_dir, real["name"].as_str().unwrap(), precision, &out).unwrap();
        println!("{}：轉檔 {:.1} 秒", precision.id(), started.elapsed().as_secs_f64());
        assert_eq!(sha256(&out), real["gguf"][precision.id()]["sha256"].as_str().unwrap(), "{}：和 Python 的 export_gguf 不同", precision.id());
        std::fs::remove_file(&out).unwrap();
    }
    let threads = std::env::var("NSLM_THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or(4);
    let mut engine = CandleEngine::from_checkpoint(&ckpt, &CandleOptions { max_len: 1024, threads, pin: None }).unwrap();
    let prompt = ids(&real["prompt_ids"]);
    let started = Instant::now();
    let mut logits = feed(&mut engine, &prompt).unwrap();
    println!("prefill {} token：{:.0} ms", prompt.len(), started.elapsed().as_secs_f64() * 1000.0);
    let generated = ids(&real["generated"]);
    let started = Instant::now();
    for (i, want) in real["steps"].as_array().unwrap().iter().enumerate() {
        let want_ids = ids(&want["ids"]);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        assert_eq!(order[0] as u32, want_ids[0], "第 {i} 步：最高分的 token");
        let worst = want_ids.iter().zip(want["values"].as_array().unwrap()).map(|(id, v)| (f64::from(logits[*id as usize]) - v.as_f64().unwrap()).abs()).fold(0f64, f64::max);
        assert!(worst < REAL_TOLERANCE, "第 {i} 步：前 8 名的分數差 {worst}");
        if let Some(t) = generated.get(i) {
            logits = engine.step(&[*t]).unwrap();
        }
    }
    println!("decode：每 token {:.1} ms", started.elapsed().as_secs_f64() * 1000.0 / generated.len() as f64);
}
