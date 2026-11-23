//! 裝置上的 ONNX Runtime 引擎（`src/nslm/runtime/engine.py` 的 `OrtEngine` 的移植，只支援 `kv: "shared"` 的匯出）。
//!
//! - 每層一塊固定長度的 KV 緩衝，同時綁成輸入與輸出，GroupQueryAttention 就地寫入（不配置、不複製）。
//! - 匯出裡有 `decode.onnx`（單 token 的靜態圖）而且選項允許時，一次只餵一個 token 的步驟用它，prefill 用 `model.onnx`；
//!   兩個 session 共用同一組 KV 緩衝。
//! - 局部:全域注意力的匯出：形狀沒有 -2 的狀態（局部層的 KV、Canon／Engram）是「小狀態」，兩組緩衝輪流當輸入與輸出；
//!   這種模型不能任意截斷。
//!
//! 和 Python 版不同的地方：
//! - 每一步重新建立 IOBinding（Python 只綁一次）。綁定本身很便宜，換來的是不用長期持有綁定物件。
//! - 沒有做「兩個 session 共用查表權重」（`shared_initializers` 的記憶體映射）：同時用兩張圖時 embedding 會各載入一份。
//!   記憶體吃緊的裝置把 `decode_graph` 關掉（只用 `model.onnx`）。
//!
//! ONNX Runtime 的動態函式庫在執行時載入（[`environment`]）：Windows 是 `onnxruntime.dll`，Android 是 `libonnxruntime.so`。

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

use crate::engine::{Engine, EngineError};

fn other(e: impl std::fmt::Display) -> EngineError {
    EngineError::Other(e.to_string())
}

/// 載入 ONNX Runtime 的動態函式庫並建立環境（整個程式只做一次；之後再呼叫回同一個）。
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

#[derive(Debug, Clone, Deserialize)]
struct DecodeMeta {
    file: String,
    max_len: usize,
}

/// 模型資料夾的 `ns_export.json`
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
    /// ONNX Runtime 的運算執行緒數
    pub threads: usize,
    /// 上下文上限；None＝匯出的預設（有 decode 圖就是它的緩衝長度，否則 min(2048, 位置上限)）
    pub max_len: Option<usize>,
    /// 有 `decode.onnx` 時單 token 的步驟用它（比較快；多佔一份 embedding 的記憶體）
    pub decode_graph: bool,
    /// 執行緒在節點之間忙等不睡眠（生成時比較快、CPU 比較忙）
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
    sess: Session,
    dec: Option<Session>,
    /// 會隨上下文長大的全域 KV：（狀態名稱, 緩衝）
    kv: Vec<(String, Tensor<f32>)>,
    /// 小狀態：（狀態名稱, 兩組緩衝）
    small: Vec<(String, Small)>,
    logits: Tensor<f32>,
    /// 哪一組小狀態緩衝是目前的輸入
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

fn session(env: &Environment, path: &Path, o: &EngineOptions) -> Result<Session, EngineError> {
    Session::builder(env)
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
        .map_err(other)?
        .commit_from_file(path)
        .map_err(|e| other(format!("載入 {} 失敗：{e}", path.display())))
}

impl OrtEngine {
    /// 載入模型資料夾（`ns_export.json`、`model.onnx`＋外部資料，選配 `decode.onnx`）。
    pub fn load(env: &Environment, model_dir: &Path, o: &EngineOptions) -> Result<Self, EngineError> {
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
                dec_meta = None; // 靜態圖的 KV 緩衝不夠長
            }
        }
        let mut kv_len = max_len;
        if let Some(d) = &dec_meta {
            kv_len = d.max_len;
            max_len = o.max_len.map_or(kv_len, |m| m.min(kv_len));
        }
        let sess = session(env, &model_dir.join("model.onnx"), o)?;
        let dec = match &dec_meta {
            Some(d) => Some(session(env, &model_dir.join(&d.file), o)?),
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
                t.extract_tensor_mut().1.fill(0.0); // 真的寫一次：實體記憶體現在就配好，生成途中不會缺頁
                kv.push((s.name.clone(), t));
            } else if s.dtype == "int64" {
                let make = || Tensor::<i64>::new(alloc, s.shape.clone()).map_err(other);
                small.push((s.name.clone(), Small::I64([make()?, make()?])));
            } else {
                let make = || Tensor::<f32>::new(alloc, s.shape.clone()).map_err(other);
                small.push((s.name.clone(), Small::F32([make()?, make()?])));
            }
        }
        let mut logits = Tensor::<f32>::new(alloc, vec![1i64, vocab as i64]).map_err(other)?;
        logits.extract_tensor_mut().1.fill(0.0);
        let mut engine = Self { sess, dec, kv, small, logits, cur: 0, pos: 0, max_len, prefill_chunk: o.prefill_chunk.max(1), vocab, pad_id: meta.pad_token_id };
        engine.reset();
        Ok(engine)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// 有沒有用 decode 圖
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
            io.bind_output(format!("out.{name}"), buf)?; // 同一塊緩衝：就地更新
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
        self.small.is_empty() // 只有會長大的 KV：截到任意位置都精確
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.cur = 0;
        let pad = self.pad_id;
        for (_, bufs) in &mut self.small {
            match bufs {
                Small::F32(t) => t[0].extract_tensor_mut().1.fill(0.0),
                Small::I64(t) => t[0].extract_tensor_mut().1.fill(pad),
            }
        }
        // KV 緩衝不用清：GroupQueryAttention 只讀到 total_len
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
