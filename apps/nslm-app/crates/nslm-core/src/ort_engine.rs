use std::path::Path;
use std::sync::OnceLock;

pub use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

use crate::engine::{Engine, EngineError};

fn other(e: impl std::fmt::Display) -> EngineError {
    EngineError::Other(e.to_string())
}

pub fn environment(dylib: &Path) -> Result<&'static Environment, EngineError> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let builder = ort::init_from(dylib).map_err(|e| format!("載入 ONNX Runtime 失敗（{}）：{e}", dylib.display()))?;
        builder.with_name("nslm").build().map_err(|e| format!("ONNX Runtime 初始化失敗：{e}"))
    })
    .as_ref()
    .map_err(|e| EngineError::Other(e.clone()))
}

#[derive(Debug, Clone, Deserialize)]
struct StateMeta {
    name: String,
    shape: Vec<i64>,
    #[serde(default)]
    dtype: String,
}

pub const KV_DIM: &str = "kv_buffer";

#[derive(Debug, Clone, Deserialize)]
struct DecodeMeta {
    file: String,
    max_len: usize,
    #[serde(default)]
    kv: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ExportMeta {
    kv: String,
    max_position_embeddings: usize,
    #[serde(default)]
    pad_token_id: i64,
    states: Vec<StateMeta>,
    decode: Option<DecodeMeta>,
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub threads: usize,
    pub max_len: Option<usize>,
    pub decode_graph: bool,
    pub spin: bool,
    pub prefill_chunk: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { threads: 2, max_len: None, decode_graph: true, spin: false, prefill_chunk: 64 }
    }
}

enum Small {
    F32([Tensor<f32>; 2]),
    I64([Tensor<i64>; 2]),
}

pub struct OrtEngine {
    kv: Vec<(String, Tensor<f32>)>,
    small: Vec<(String, Small)>,
    logits: Tensor<f32>,
    dec: Option<Session>,
    sess: Session,
    cur: usize,
    pos: usize,
    max_len: usize,
    prefill_chunk: usize,
    vocab: usize,
    pad_id: i64,
}

fn grows(s: &StateMeta) -> bool {
    s.shape.iter().any(|d| *d < 0)
}

fn session(env: &Environment, path: &Path, o: &EngineOptions, kv_len: Option<usize>) -> Result<Session, EngineError> {
    let mut builder = Session::builder(env)
        .map_err(other)?
        .with_intra_threads(o.threads.max(1))
        .map_err(other)?
        .with_inter_threads(1)
        .map_err(other)?
        .with_intra_op_spinning(o.spin)
        .map_err(other)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(other)?
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(other)?;
    if let Some(n) = kv_len {
        builder = builder.with_dimension_override(KV_DIM, n as i64).map_err(other)?;
    }
    builder.commit_from_file(path).map_err(|e| other(format!("載入 {} 失敗：{e}", path.display())))
}

impl OrtEngine {
    pub fn load(env: &'static Environment, model_dir: &Path, o: &EngineOptions) -> Result<Self, EngineError> {
        let meta_path = model_dir.join("ns_export.json");
        let meta: ExportMeta = serde_json::from_str(&std::fs::read_to_string(&meta_path).map_err(|e| other(format!("讀不到 {}：{e}", meta_path.display())))?)
            .map_err(|e| other(format!("{} 的格式不對：{e}", meta_path.display())))?;
        if meta.kv != "shared" {
            return Err(other(format!("這個匯出的 KV 格式是 {}；應用程式只支援 shared（用 scripts/deploy/export_onnx.py 重新匯出）", meta.kv)));
        }
        let mut max_len = o.max_len.unwrap_or_else(|| meta.max_position_embeddings.min(2048));
        let mut dec_meta = meta.decode.clone().filter(|d| o.decode_graph && model_dir.join(&d.file).exists());
        if let (Some(d), Some(want)) = (&dec_meta, o.max_len) {
            if want > d.max_len {
                dec_meta = None;
            }
        }
        let mut kv_len = max_len;
        let mut chosen = None;
        if let Some(d) = &dec_meta {
            if d.kv == "dynamic" {
                kv_len = o.max_len.unwrap_or_else(|| d.max_len.min(crate::models::DEFAULT_CTX));
                max_len = kv_len;
                chosen = Some(kv_len);
            } else {
                kv_len = d.max_len;
                max_len = o.max_len.map_or(kv_len, |m| m.min(kv_len));
            }
        }
        let sess = session(env, &model_dir.join("model.onnx"), o, chosen)?;
        let dec = match &dec_meta {
            Some(d) => Some(session(env, &model_dir.join(&d.file), o, chosen)?),
            None => None,
        };
        let vocab = sess
            .outputs()
            .first()
            .and_then(|out| out.dtype().tensor_shape())
            .and_then(|shape| shape.last().copied())
            .filter(|d| *d > 0)
            .ok_or_else(|| other("model.onnx 的 logits 沒有固定的詞表大小"))? as usize;

        let alloc = sess.allocator();
        let mut kv = Vec::new();
        let mut small = Vec::new();
        for s in &meta.states {
            if grows(s) {
                let shape: Vec<i64> = s.shape.iter().map(|d| if *d == -2 { kv_len as i64 } else { *d }).collect();
                let mut t = Tensor::<f32>::new(alloc, shape).map_err(other)?;
                t.extract_tensor_mut().1.fill(0.0);
                kv.push((s.name.clone(), t));
            } else if s.dtype == "int64" {
                let make = || Tensor::<i64>::new(alloc, s.shape.clone()).map_err(other);
                small.push((s.name.clone(), Small::I64([make()?, make()?])));
            } else {
                let make = || Tensor::<f32>::new(alloc, s.shape.clone()).map_err(other);
                small.push((s.name.clone(), Small::F32([make()?, make()?])));
            }
        }
        let mut logits = Tensor::<f32>::new(sess.allocator(), vec![1i64, vocab as i64]).map_err(other)?;
        logits.extract_tensor_mut().1.fill(0.0);
        let mut engine = Self {
            kv,
            small,
            logits,
            dec,
            sess,
            cur: 0,
            pos: 0,
            max_len,
            prefill_chunk: o.prefill_chunk.max(1),
            vocab,
            pad_id: meta.pad_token_id,
        };
        engine.reset();
        Ok(engine)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn has_decode_graph(&self) -> bool {
        self.dec.is_some()
    }

    fn run(&mut self, ids: &[u32]) -> Result<(), ort::Error> {
        let total = (self.pos + ids.len()) as i64;
        let input_ids = Tensor::<i64>::from_array((vec![1i64, ids.len() as i64], ids.iter().map(|t| i64::from(*t)).collect::<Vec<i64>>()))?;
        let total_len = Tensor::<i64>::from_array((vec![1i64], vec![total]))?;
        let use_dec = ids.len() == 1 && self.dec.is_some();
        let sess = if use_dec { self.dec.as_mut().expect("剛檢查過") } else { &mut self.sess };
        let mut io = sess.create_binding()?;
        io.bind_input("input_ids", &input_ids)?;
        io.bind_input("total_len", &total_len)?;
        for (name, buf) in &mut self.kv {
            io.bind_input(format!("in.{name}"), &*buf)?;
            io.bind_output(format!("out.{name}"), buf)?;
        }
        let (a, b) = (self.cur, 1 - self.cur);
        for (name, bufs) in &mut self.small {
            match bufs {
                Small::F32(t) => {
                    io.bind_input(format!("in.{name}"), &t[a])?;
                    io.bind_output(format!("out.{name}"), &mut t[b])?;
                }
                Small::I64(t) => {
                    io.bind_input(format!("in.{name}"), &t[a])?;
                    io.bind_output(format!("out.{name}"), &mut t[b])?;
                }
            }
        }
        io.bind_output("logits", &mut self.logits)?;
        drop(sess.run_binding(&io)?);
        self.cur = b;
        Ok(())
    }

    fn clear_small(&mut self) {
        let pad = self.pad_id;
        for (_, bufs) in &mut self.small {
            match bufs {
                Small::F32(t) => t[0].extract_tensor_mut().1.fill(0.0),
                Small::I64(t) => t[0].extract_tensor_mut().1.fill(pad),
            }
        }
    }
}

impl Engine for OrtEngine {
    fn max_len(&self) -> usize {
        self.max_len
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    fn can_truncate(&self) -> bool {
        self.small.is_empty()
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.cur = 0;
        self.clear_small();
    }

    fn truncate(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(other(format!("truncate 位置 {pos} 不在 0..{}", self.pos)));
        }
        if pos < self.pos && !self.can_truncate() {
            return Err(other("這個模型有 KV 以外的狀態，不能任意截斷"));
        }
        self.pos = pos;
        Ok(())
    }

    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        if ids.is_empty() {
            return Err(other("step 至少要一個 token"));
        }
        if self.pos + ids.len() > self.max_len {
            return Err(EngineError::ContextFull { pos: self.pos, add: ids.len(), max: self.max_len });
        }
        self.run(ids).map_err(|e| other(format!("ONNX Runtime 執行失敗：{e}")))?;
        self.pos += ids.len();
        Ok(self.logits.extract_tensor().1.to_vec())
    }
}
