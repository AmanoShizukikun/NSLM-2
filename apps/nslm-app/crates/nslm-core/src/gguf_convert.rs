use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde_json::{json, Value};

use crate::checkpoint::{io_at, layer_weight, Checkpoint, CheckpointError, Precision, CONFIG_FILE, MODEL_TYPE, WEIGHTS_FILE};

pub const CONVERTER_VERSION: u32 = 1;
pub const CONVERTED_DIR: &str = ".converted";
pub const TOKENIZER_FILE: &str = "tokenizer.json";
pub const TEMPLATE_FILE: &str = "chat_template.jinja";
const ALIGNMENT: u64 = 32;
const GGUF_VERSION: u32 = 3;
const QK8_0: usize = 32;
const TOKENIZER_MODEL: &str = "gpt2";
const TOKENIZER_PRE: &str = "qwen2";
const EMBEDDING: &str = "token_embd.weight";
const LAYER_TENSORS: [(&str, &str); 12] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("self_attn.gate_proj.weight", "attn_gate.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];
const V_LAMBDA: &str = "self_attn.v_lambda";
const SKIPPED: [&str; 2] = ["lm_head.weight", "model.rotary.inv_freq"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
}

impl GgmlType {
    fn nbytes(self, numel: usize) -> u64 {
        (match self {
            Self::F32 => numel * 4,
            Self::F16 => numel * 2,
            Self::Q8_0 => numel / QK8_0 * (2 + QK8_0),
        }) as u64
    }

    fn of(precision: Precision) -> Self {
        match precision {
            Precision::F32 => Self::F32,
            Precision::F16 => Self::F16,
            Precision::Q8_0 => Self::Q8_0,
        }
    }
}

fn file_type(precision: Precision) -> u32 {
    match precision {
        Precision::F32 => 0,
        Precision::F16 => 1,
        Precision::Q8_0 => 7,
    }
}

enum Kv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    Bools(Vec<bool>),
    Strs(Vec<String>),
    I32s(Vec<i32>),
}

const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STR: u32 = 8;
const T_ARRAY: u32 = 9;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn put_array_head(out: &mut Vec<u8>, elem: u32, len: usize) {
    out.extend(T_ARRAY.to_le_bytes());
    out.extend(elem.to_le_bytes());
    out.extend((len as u64).to_le_bytes());
}

impl Kv {
    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::U32(v) => {
                out.extend(T_U32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Self::F32(v) => {
                out.extend(T_F32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Self::Bool(v) => {
                out.extend(T_BOOL.to_le_bytes());
                out.push(u8::from(*v));
            }
            Self::Str(v) => {
                out.extend(T_STR.to_le_bytes());
                put_str(out, v);
            }
            Self::Bools(v) => {
                put_array_head(out, T_BOOL, v.len());
                out.extend(v.iter().map(|&b| u8::from(b)));
            }
            Self::Strs(v) => {
                put_array_head(out, T_STR, v.len());
                v.iter().for_each(|s| put_str(out, s));
            }
            Self::I32s(v) => {
                put_array_head(out, T_I32, v.len());
                v.iter().for_each(|i| out.extend(i.to_le_bytes()));
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenizerFields {
    pub tokens: Vec<String>,
    pub types: Vec<i32>,
    pub merges: Vec<String>,
    pub template: Option<String>,
}

const TOKEN_NORMAL: i32 = 1;
const TOKEN_CONTROL: i32 = 3;
const TOKEN_USER_DEFINED: i32 = 4;
const TOKEN_UNUSED: i32 = 5;

impl TokenizerFields {
    pub fn read(dir: &Path) -> Result<Self, CheckpointError> {
        let path = dir.join(TOKENIZER_FILE);
        let text = std::fs::read_to_string(&path).map_err(io_at(&path))?;
        let tok: Value = serde_json::from_str(&text).map_err(|e| CheckpointError::Format(format!("{} 讀不懂：{e}", path.display())))?;
        let bad = || CheckpointError::Format(format!("{} 不是 BPE 分詞器", path.display()));
        let vocab = tok["model"]["vocab"].as_object().ok_or_else(bad)?;
        let piece_ids: Vec<(&str, usize)> = vocab.iter().filter_map(|(piece, id)| id.as_u64().map(|id| (piece.as_str(), id as usize))).collect();
        let added: Vec<(usize, &str, bool)> = tok["added_tokens"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|a| Some((a["id"].as_u64()? as usize, a["content"].as_str()?, a["special"].as_bool().unwrap_or(false))))
            .collect();
        let size = piece_ids.iter().map(|p| p.1).chain(added.iter().map(|a| a.0)).max().ok_or_else(bad)? + 1;
        let mut tokens: Vec<String> = (0..size).map(|i| format!("[PAD{i}]")).collect();
        let mut types = vec![TOKEN_UNUSED; size];
        for (piece, id) in piece_ids {
            tokens[id] = piece.to_string();
            types[id] = TOKEN_NORMAL;
        }
        for (id, content, special) in added {
            tokens[id] = content.to_string();
            types[id] = if special { TOKEN_CONTROL } else { TOKEN_USER_DEFINED };
        }
        let merges = tok["model"]["merges"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| match m {
                Value::String(s) => Some(s.clone()),
                Value::Array(parts) => Some(parts.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" ")),
                _ => None,
            })
            .collect();
        let template_path = dir.join(TEMPLATE_FILE);
        let template = match std::fs::read_to_string(&template_path) {
            Ok(t) => Some(t.replace("\r\n", "\n").replace('\r', "\n")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(io_at(&template_path)(e)),
        };
        Ok(Self { tokens, types, merges, template })
    }
}

enum Source {
    Weight { name: String, scale: Option<f32> },
    Value(f32),
}

struct Planned {
    name: String,
    shape: Vec<usize>,
    kind: GgmlType,
    source: Source,
}

fn kind_for(name: &str, shape: &[usize], precision: Precision) -> GgmlType {
    if shape.len() != 2 {
        return GgmlType::F32;
    }
    let wanted = match (name, precision) {
        (EMBEDDING, Precision::Q8_0) => GgmlType::F16,
        _ => GgmlType::of(precision),
    };
    if wanted == GgmlType::Q8_0 && !shape[1].is_multiple_of(QK8_0) {
        GgmlType::F16
    } else {
        wanted
    }
}

struct Plan<'a> {
    ckpt: &'a Checkpoint,
    precision: Precision,
    used: Vec<String>,
    tensors: Vec<Planned>,
}

impl Plan<'_> {
    fn weight(&mut self, src: String, dst: String, scale: Option<f32>) {
        if let Some(info) = self.ckpt.weights.info(&src) {
            let kind = kind_for(&dst, &info.shape, self.precision);
            self.tensors.push(Planned { name: dst, shape: info.shape.clone(), kind, source: Source::Weight { name: src.clone(), scale } });
            self.used.push(src);
        }
    }
}

fn plan(ckpt: &Checkpoint, precision: Precision) -> Result<Vec<Planned>, CheckpointError> {
    let embed = "model.embed_tokens.weight";
    if !ckpt.has(embed) {
        return Err(CheckpointError::Format(format!("權重裡沒有 {embed}")));
    }
    let mut p = Plan { ckpt, precision, used: SKIPPED.iter().map(|s| s.to_string()).collect(), tensors: Vec::new() };
    p.weight(embed.into(), EMBEDDING.into(), None);
    let mut lambdas = Vec::new();
    for il in 0..ckpt.config.num_hidden_layers {
        let lambda_name = layer_weight(il, V_LAMBDA);
        let lambda = match (il, ckpt.has(&lambda_name)) {
            (1.., true) => Some(ckpt.tensor(&lambda_name, &[2])?),
            _ => None,
        };
        for (src, dst) in LAYER_TENSORS {
            let scale = lambda.as_ref().filter(|_| dst == "attn_v.weight").map(|l| l[0]);
            p.weight(layer_weight(il, src), format!("blk.{il}.{dst}"), scale);
        }
        if let Some(l) = lambda {
            lambdas.push(Planned { name: format!("blk.{il}.attn_vres_lambda.weight"), shape: vec![1], kind: GgmlType::F32, source: Source::Value(l[1]) });
        }
        p.used.push(lambda_name);
    }
    p.weight("model.norm.weight".into(), "output_norm.weight".into(), None);
    let Plan { used, mut tensors, .. } = p;
    tensors.extend(lambdas);
    let mut unknown: Vec<&str> = ckpt.weights.names().filter(|n| !used.iter().any(|u| u == n) && !n.ends_with("inv_freq")).collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(CheckpointError::Format(format!("不認得的權重：{}", unknown.join("、"))));
    }
    Ok(tensors)
}

fn metadata(ckpt: &Checkpoint, name: &str, precision: Precision, tok: TokenizerFields) -> Vec<(String, Kv)> {
    let cfg = &ckpt.config;
    let arch = |key: &str| format!("{MODEL_TYPE}.{key}");
    let u32_of = |n: usize| Kv::U32(n as u32);
    let mut kv = vec![
        ("general.architecture".to_string(), Kv::Str(MODEL_TYPE.into())),
        ("general.name".into(), Kv::Str(name.into())),
        ("general.file_type".into(), Kv::U32(file_type(precision))),
        (arch("context_length"), u32_of(cfg.max_position_embeddings)),
        (arch("embedding_length"), u32_of(cfg.hidden_size)),
        (arch("block_count"), u32_of(cfg.num_hidden_layers)),
        (arch("feed_forward_length"), u32_of(cfg.intermediate_size)),
        (arch("attention.head_count"), u32_of(cfg.num_attention_heads)),
        (arch("attention.head_count_kv"), u32_of(cfg.num_key_value_heads)),
        (arch("attention.key_length"), u32_of(cfg.head_dim)),
        (arch("attention.value_length"), u32_of(cfg.head_dim)),
        (arch("rope.dimension_count"), u32_of(cfg.head_dim)),
        (arch("rope.freq_base"), Kv::F32(cfg.rope_theta as f32)),
        (arch("attention.layer_norm_rms_epsilon"), Kv::F32(cfg.rms_norm_eps as f32)),
    ];
    if cfg.attn_window != 0 {
        kv.push((arch("attention.sliding_window"), u32_of(cfg.attn_window)));
        kv.push((arch("attention.sliding_window_pattern"), Kv::Bools((0..cfg.num_hidden_layers).map(|i| cfg.layer_window(i) > 0).collect())));
    }
    kv.extend([
        ("tokenizer.ggml.model".to_string(), Kv::Str(TOKENIZER_MODEL.into())),
        ("tokenizer.ggml.pre".into(), Kv::Str(TOKENIZER_PRE.into())),
        ("tokenizer.ggml.tokens".into(), Kv::Strs(tok.tokens)),
        ("tokenizer.ggml.token_type".into(), Kv::I32s(tok.types)),
        ("tokenizer.ggml.merges".into(), Kv::Strs(tok.merges)),
        ("tokenizer.ggml.eos_token_id".into(), Kv::U32(cfg.eos_token_id)),
        ("tokenizer.ggml.padding_token_id".into(), Kv::U32(cfg.pad_token_id)),
        ("tokenizer.ggml.add_bos_token".into(), Kv::Bool(false)),
    ]);
    if let Some(t) = tok.template {
        kv.push(("tokenizer.chat_template".into(), Kv::Str(t)));
    }
    kv
}

fn padding(pos: u64) -> usize {
    ((ALIGNMENT - pos % ALIGNMENT) % ALIGNMENT) as usize
}

fn encode_tensor(data: &[f32], kind: GgmlType) -> Vec<u8> {
    match kind {
        GgmlType::F32 => data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::F16 => data.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect(),
        GgmlType::Q8_0 => data.as_chunks::<QK8_0>().0.iter().flat_map(|b| quantize_q8_0_block(b)).collect(),
    }
}

fn quantize_q8_0_block(block: &[f32]) -> Vec<u8> {
    let amax = block.iter().fold(0f32, |m, x| m.max(x.abs()));
    let d = amax / 127.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let mut out = Vec::with_capacity(2 + QK8_0);
    out.extend(half::f16::from_f32(d).to_le_bytes());
    out.extend(block.iter().map(|x| ((x * id).round() as i8) as u8));
    out
}

pub fn write_gguf(ckpt: &Checkpoint, tokenizer_dir: &Path, name: &str, precision: Precision, out: &Path) -> Result<(), CheckpointError> {
    let blocked = ckpt.config.gguf_blockers();
    if !blocked.is_empty() {
        return Err(CheckpointError::Unsupported(blocked));
    }
    let tok = TokenizerFields::read(tokenizer_dir)?;
    let tensors = plan(ckpt, precision)?;
    let kv = metadata(ckpt, name, precision, tok);
    let mut head = Vec::new();
    head.extend(b"GGUF");
    head.extend(GGUF_VERSION.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend((kv.len() as u64).to_le_bytes());
    for (key, value) in &kv {
        put_str(&mut head, key);
        value.encode(&mut head);
    }
    let mut offset = 0u64;
    for t in &tensors {
        put_str(&mut head, &t.name);
        head.extend((t.shape.len() as u32).to_le_bytes());
        t.shape.iter().rev().for_each(|&d| head.extend((d as u64).to_le_bytes()));
        head.extend((t.kind as u32).to_le_bytes());
        head.extend(offset.to_le_bytes());
        let n = t.kind.nbytes(t.shape.iter().product());
        offset += n + padding(n) as u64;
    }
    head.resize(head.len() + padding(head.len() as u64), 0);
    let part = out.with_extension("gguf.part");
    let file = File::create(&part).map_err(io_at(&part))?;
    let mut w = BufWriter::new(file);
    let written = (|| -> Result<(), CheckpointError> {
        w.write_all(&head).map_err(io_at(&part))?;
        for t in &tensors {
            let data = match &t.source {
                Source::Weight { name, scale } => {
                    let mut data = ckpt.weights.read_f32(name)?;
                    if let Some(s) = scale {
                        data.iter_mut().for_each(|x| *x *= s);
                    }
                    data
                }
                Source::Value(v) => vec![*v],
            };
            let bytes = encode_tensor(&data, t.kind);
            w.write_all(&bytes).map_err(io_at(&part))?;
            w.write_all(&vec![0u8; padding(bytes.len() as u64)]).map_err(io_at(&part))?;
        }
        w.flush().map_err(io_at(&part))
    })();
    drop(w);
    if let Err(e) = written {
        let _ = std::fs::remove_file(&part);
        return Err(e);
    }
    std::fs::rename(&part, out).map_err(io_at(out))
}

pub fn path_segment(text: &str) -> String {
    text.bytes().map(|b| if b.is_ascii_alphanumeric() || b == b'-' { char::from(b).to_string() } else { format!("_{b:02x}") }).collect()
}

pub fn converted_dir(models_dir: &Path, name: &str) -> PathBuf {
    models_dir.join(CONVERTED_DIR).join(path_segment(name))
}

fn source_stamp(dir: &Path, precision: Precision) -> Value {
    let files: Vec<Value> = [CONFIG_FILE, WEIGHTS_FILE, TOKENIZER_FILE, TEMPLATE_FILE]
        .iter()
        .map(|f| {
            let meta = std::fs::metadata(dir.join(f)).ok();
            let modified = meta.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos().to_string());
            json!([f, meta.map(|m| m.len()), modified])
        })
        .collect();
    json!({ "converter": CONVERTER_VERSION, "precision": precision.id(), "files": files })
}

pub fn gguf_file_name(name: &str, precision: Precision) -> String {
    format!("{}-{}.gguf", path_segment(name), precision.id())
}

pub fn cached_gguf(ckpt_dir: &Path, cache_dir: &Path, name: &str, precision: Precision) -> Result<PathBuf, CheckpointError> {
    let out = cache_dir.join(gguf_file_name(name, precision));
    let stamp_path = out.with_extension("json");
    let stamp = source_stamp(ckpt_dir, precision);
    let current = std::fs::read_to_string(&stamp_path).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
    if out.is_file() && current.as_ref() == Some(&stamp) {
        return Ok(out);
    }
    std::fs::create_dir_all(cache_dir).map_err(io_at(cache_dir))?;
    for entry in std::fs::read_dir(cache_dir).map_err(io_at(cache_dir))?.flatten() {
        let path = entry.path();
        if path.is_file() {
            std::fs::remove_file(&path).map_err(io_at(&path))?;
        }
    }
    let ckpt = Checkpoint::open(ckpt_dir)?;
    write_gguf(&ckpt, ckpt_dir, name, precision, &out)?;
    std::fs::write(&stamp_path, stamp.to_string()).map_err(io_at(&stamp_path))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_fields_fill_gaps_and_accept_both_merge_forms() {
        let tmp = tempfile::tempdir().unwrap();
        let tok = json!({
            "added_tokens": [{"id": 0, "content": "<|pad|>", "special": true}, {"id": 4, "content": "<w>", "special": false}],
            "model": {"type": "BPE", "vocab": {"a": 1, "b": 2}, "merges": ["a b", ["ab", "c"]]},
        });
        std::fs::write(tmp.path().join(TOKENIZER_FILE), tok.to_string()).unwrap();
        std::fs::write(tmp.path().join(TEMPLATE_FILE), "x\r\ny\rz\n").unwrap();
        let fields = TokenizerFields::read(tmp.path()).unwrap();
        assert_eq!(fields.tokens, ["<|pad|>", "a", "b", "[PAD3]", "<w>"]);
        assert_eq!(fields.types, [TOKEN_CONTROL, TOKEN_NORMAL, TOKEN_NORMAL, TOKEN_UNUSED, TOKEN_USER_DEFINED]);
        assert_eq!(fields.merges, ["a b", "ab c"]);
        assert_eq!(fields.template.as_deref(), Some("x\ny\nz\n"));
    }

    #[test]
    fn q8_0_rounds_half_away_from_zero_like_ggml() {
        let mut block = [0f32; QK8_0];
        block[0] = 127.0;
        block[1] = -0.5;
        block[2] = 0.5;
        block[3] = 2.5;
        let out = quantize_q8_0_block(&block);
        assert_eq!(half::f16::from_le_bytes([out[0], out[1]]).to_f32(), 1.0);
        assert_eq!(&out[2..6], &[127u8, (-1i8) as u8, 1, 3]);
        assert!(quantize_q8_0_block(&[0f32; QK8_0])[2..].iter().all(|&b| b == 0));
    }

    #[test]
    fn padding_aligns_to_32() {
        assert_eq!((padding(0), padding(1), padding(31), padding(32), padding(33)), (0, 31, 1, 0, 31));
        assert_eq!(gguf_file_name("a b", Precision::Q8_0), "a_20b-Q8_0.gguf");
    }
}
