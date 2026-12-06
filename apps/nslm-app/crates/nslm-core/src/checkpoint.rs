use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "model.safetensors";
pub const MODEL_TYPE: &str = "nslm";
const MAX_HEADER_BYTES: u64 = 100 << 20;

#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    #[error("讀不到 {path}：{source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("{0}")]
    Format(String),
    #[error("這個模型用到還不支援的架構設定：{}", .0.join("、"))]
    Unsupported(Vec<String>),
}

pub(crate) fn io_at(path: &Path) -> impl FnOnce(std::io::Error) -> CheckpointError + '_ {
    move |source| CheckpointError::Io { path: path.to_path_buf(), source }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum Precision {
    #[serde(rename = "F32")]
    F32,
    #[default]
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "Q8_0")]
    Q8_0,
}

impl Precision {
    pub const ALL: [Precision; 3] = [Precision::F16, Precision::Q8_0, Precision::F32];

    pub fn id(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.id().eq_ignore_ascii_case(text.trim()))
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default)]
pub struct NsConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub nope_every: usize,
    pub rms_norm_eps: f64,
    pub qk_norm: bool,
    pub attn_gate: String,
    pub value_residual: bool,
    pub attn_window: usize,
    pub global_every: usize,
    pub canon: String,
    pub engram_layers: Vec<usize>,
    pub tie_word_embeddings: bool,
    pub pad_token_id: u32,
    pub eos_token_id: u32,
}

impl Default for NsConfig {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            vocab_size: 32768,
            hidden_size: 768,
            num_hidden_layers: 24,
            num_attention_heads: 12,
            num_key_value_heads: 4,
            head_dim: 64,
            intermediate_size: 2048,
            max_position_embeddings: 4096,
            rope_theta: 100000.0,
            partial_rotary_factor: 0.5,
            nope_every: 4,
            rms_norm_eps: 1e-6,
            qk_norm: true,
            attn_gate: "headwise".into(),
            value_residual: true,
            attn_window: 0,
            global_every: 4,
            canon: "AC".into(),
            engram_layers: vec![1, 12],
            tie_word_embeddings: true,
            pad_token_id: 0,
            eos_token_id: 3,
        }
    }
}

impl NsConfig {
    pub fn read(dir: &Path) -> Result<Self, CheckpointError> {
        let path = dir.join(CONFIG_FILE);
        let text = std::fs::read_to_string(&path).map_err(io_at(&path))?;
        let cfg: Self = serde_json::from_str(&text).map_err(|e| CheckpointError::Format(format!("{} 讀不懂：{e}", path.display())))?;
        if cfg.model_type != MODEL_TYPE {
            return Err(CheckpointError::Format(format!("{} 的 model_type 是 {:?}，不是 {MODEL_TYPE}", path.display(), cfg.model_type)));
        }
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), CheckpointError> {
        let bad = |what: String| Err(CheckpointError::Format(format!("config.json 的數值不合理：{what}")));
        if [self.vocab_size, self.hidden_size, self.num_hidden_layers, self.num_attention_heads, self.num_key_value_heads, self.head_dim, self.intermediate_size]
            .contains(&0)
        {
            return bad("有尺寸是 0".into());
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            return bad(format!("num_attention_heads {} 不是 num_key_value_heads {} 的倍數", self.num_attention_heads, self.num_key_value_heads));
        }
        if self.global_every == 0 {
            return bad("global_every 是 0".into());
        }
        if !matches!(self.attn_gate.as_str(), "none" | "headwise" | "elementwise") {
            return bad(format!("attn_gate {:?}", self.attn_gate));
        }
        Ok(())
    }

    pub fn rotary_dim(&self) -> usize {
        let r = (self.head_dim as f64 * self.partial_rotary_factor) as usize;
        r - r % 2
    }

    pub fn uses_rope(&self, layer: usize) -> bool {
        !(self.nope_every != 0 && (layer + 1).is_multiple_of(self.nope_every))
    }

    pub fn layer_window(&self, layer: usize) -> usize {
        if self.attn_window == 0 || (layer + 1).is_multiple_of(self.global_every) {
            0
        } else {
            self.attn_window
        }
    }

    pub fn engine_blockers(&self) -> Vec<String> {
        let mut found = Vec::new();
        if !self.engram_layers.is_empty() {
            found.push(format!("engram_layers={:?}", self.engram_layers));
        }
        if !self.canon.is_empty() {
            found.push(format!("canon={}", self.canon));
        }
        found
    }

    pub fn gguf_blockers(&self) -> Vec<String> {
        let mut found = self.engine_blockers();
        if self.nope_every != 0 {
            found.push(format!("nope_every={}", self.nope_every));
        }
        if self.partial_rotary_factor != 1.0 {
            found.push(format!("partial_rotary_factor={}", self.partial_rotary_factor));
        }
        if self.attn_gate == "elementwise" {
            found.push("attn_gate=elementwise".into());
        }
        if !self.tie_word_embeddings {
            found.push("tie_word_embeddings=false".into());
        }
        found
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    Other,
}

impl Dtype {
    fn parse(text: &str) -> Self {
        match text {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            _ => Self::Other,
        }
    }

    fn size(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::BF16 => Some(2),
            Self::Other => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    start: u64,
    end: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Clone)]
pub struct SafeTensors {
    path: PathBuf,
    data_start: u64,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self, CheckpointError> {
        let format = |what: String| CheckpointError::Format(format!("{} 不是正確的 safetensors：{what}", path.display()));
        let mut file = File::open(path).map_err(io_at(path))?;
        let file_len = file.metadata().map_err(io_at(path))?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len).map_err(io_at(path))?;
        let header_len = u64::from_le_bytes(len);
        if header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
            return Err(format(format!("標頭長度 {header_len}")));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header).map_err(io_at(path))?;
        let raw: serde_json::Map<String, Value> = serde_json::from_slice(&header).map_err(|e| format(e.to_string()))?;
        let data_start = 8 + header_len;
        let mut tensors = HashMap::new();
        for (name, entry) in raw.into_iter().filter(|(name, _)| name != "__metadata__") {
            let dtype = Dtype::parse(entry["dtype"].as_str().unwrap_or_default());
            let shape: Option<Vec<usize>> = entry["shape"].as_array().map(|a| a.iter().filter_map(|d| d.as_u64().map(|d| d as usize)).collect());
            let offsets: Option<Vec<u64>> = entry["data_offsets"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect());
            let (Some(shape), Some([start, end])) = (shape, offsets.as_deref().and_then(|o| <[u64; 2]>::try_from(o).ok())) else {
                return Err(format(format!("{name} 的欄位不完整")));
            };
            if start > end || data_start + end > file_len {
                return Err(format(format!("{name} 的位置超出檔案")));
            }
            let info = TensorInfo { dtype, shape, start, end };
            if let Some(size) = dtype.size() {
                if (info.numel() * size) as u64 != end - start {
                    return Err(format(format!("{name} 的大小和形狀對不上")));
                }
            }
            tensors.insert(name, info);
        }
        Ok(Self { path: path.to_path_buf(), data_start, tensors })
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, CheckpointError> {
        let info = self.info(name).ok_or_else(|| CheckpointError::Format(format!("{} 裡沒有 {name}", self.path.display())))?;
        let mut file = File::open(&self.path).map_err(io_at(&self.path))?;
        file.seek(SeekFrom::Start(self.data_start + info.start)).map_err(io_at(&self.path))?;
        let mut bytes = vec![0u8; (info.end - info.start) as usize];
        file.read_exact(&mut bytes).map_err(io_at(&self.path))?;
        let pairs = || bytes.as_chunks::<2>().0.iter().copied();
        Ok(match info.dtype {
            Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            Dtype::F16 => pairs().map(|b| half::f16::from_le_bytes(b).to_f32()).collect(),
            Dtype::BF16 => pairs().map(|b| half::bf16::from_le_bytes(b).to_f32()).collect(),
            Dtype::Other => return Err(CheckpointError::Format(format!("{name} 不是浮點數權重"))),
        })
    }
}

#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub dir: PathBuf,
    pub config: NsConfig,
    pub weights: SafeTensors,
}

impl Checkpoint {
    pub fn looks_like(dir: &Path) -> bool {
        dir.join(WEIGHTS_FILE).is_file()
            && std::fs::read_to_string(dir.join(CONFIG_FILE))
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .is_some_and(|v| v["model_type"] == MODEL_TYPE)
    }

    pub fn open(dir: &Path) -> Result<Self, CheckpointError> {
        let config = NsConfig::read(dir)?;
        let weights = SafeTensors::open(&dir.join(WEIGHTS_FILE))?;
        Ok(Self { dir: dir.to_path_buf(), config, weights })
    }

    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, CheckpointError> {
        let info = self.weights.info(name).ok_or_else(|| CheckpointError::Format(format!("權重裡沒有 {name}")))?;
        if info.shape != shape {
            return Err(CheckpointError::Format(format!("{name} 的形狀是 {:?}，應該是 {shape:?}", info.shape)));
        }
        self.weights.read_f32(name)
    }

    pub fn has(&self, name: &str) -> bool {
        self.weights.info(name).is_some()
    }
}

pub fn layer_weight(layer: usize, part: &str) -> String {
    format!("model.layers.{layer}.{part}")
}
