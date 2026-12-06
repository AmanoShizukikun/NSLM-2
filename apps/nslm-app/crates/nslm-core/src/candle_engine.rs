use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, Tensor, D};

use crate::checkpoint::{layer_weight, Checkpoint, CheckpointError, NsConfig};
use crate::engine::{Engine, EngineError};

const FIRST_CACHE: usize = 256;

#[derive(Debug, Clone)]
pub struct CandleOptions {
    pub max_len: usize,
    pub threads: usize,
    pub pin: Option<Vec<usize>>,
}

struct Attention {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    gate: Option<(Tensor, bool)>,
    lambda: Option<(f64, f64)>,
    window: usize,
    rope: bool,
}

struct Layer {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    attn: Attention,
    ffn_gate: Tensor,
    ffn_up: Tensor,
    ffn_down: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
}

pub struct CandleEngine {
    cfg: NsConfig,
    embed: Tensor,
    lm_head: Option<Tensor>,
    norm: Tensor,
    layers: Vec<Layer>,
    inv_freq: Vec<f32>,
    pos: usize,
    max_len: usize,
    cache_len: usize,
    pool: Arc<rayon::ThreadPool>,
}

fn err(e: candle_core::Error) -> EngineError {
    EngineError::Other(format!("candle：{e}"))
}

fn load_err(e: candle_core::Error) -> CheckpointError {
    CheckpointError::Format(format!("candle：{e}"))
}

struct Loader<'a> {
    ckpt: &'a Checkpoint,
}

impl Loader<'_> {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor, CheckpointError> {
        let data = self.ckpt.tensor(name, shape)?;
        Tensor::from_vec(data, shape, &Device::Cpu).map_err(load_err)
    }

    fn layer(&self, il: usize) -> Result<Layer, CheckpointError> {
        let c = &self.ckpt.config;
        let (d, hd, h, kv, ff) = (c.hidden_size, c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.intermediate_size);
        let w = |part: &str, shape: &[usize]| self.tensor(&layer_weight(il, part), shape);
        let qk_norm = |part: &str| if c.qk_norm { w(part, &[hd]).map(Some) } else { Ok(None) };
        let gate = match c.attn_gate.as_str() {
            "headwise" => Some((w("self_attn.gate_proj.weight", &[h, d])?, true)),
            "elementwise" => Some((w("self_attn.gate_proj.weight", &[h * hd, d])?, false)),
            _ => None,
        };
        let lambda = match (il, c.value_residual) {
            (1.., true) => {
                let l = self.ckpt.tensor(&layer_weight(il, "self_attn.v_lambda"), &[2])?;
                Some((f64::from(l[0]), f64::from(l[1])))
            }
            _ => None,
        };
        let cache = Tensor::zeros((kv, FIRST_CACHE, hd), DType::F32, &Device::Cpu).map_err(load_err)?;
        Ok(Layer {
            attn_norm: w("input_layernorm.weight", &[d])?,
            ffn_norm: w("post_attention_layernorm.weight", &[d])?,
            attn: Attention {
                q: w("self_attn.q_proj.weight", &[h * hd, d])?,
                k: w("self_attn.k_proj.weight", &[kv * hd, d])?,
                v: w("self_attn.v_proj.weight", &[kv * hd, d])?,
                o: w("self_attn.o_proj.weight", &[d, h * hd])?,
                q_norm: qk_norm("self_attn.q_norm.weight")?,
                k_norm: qk_norm("self_attn.k_norm.weight")?,
                gate,
                lambda,
                window: c.layer_window(il),
                rope: c.uses_rope(il) && c.rotary_dim() > 0,
            },
            ffn_gate: w("mlp.gate_proj.weight", &[ff, d])?,
            ffn_up: w("mlp.up_proj.weight", &[ff, d])?,
            ffn_down: w("mlp.down_proj.weight", &[d, ff])?,
            k_cache: cache.clone(),
            v_cache: cache.zeros_like().map_err(load_err)?,
        })
    }
}

fn inv_freq(ckpt: &Checkpoint) -> Result<Vec<f32>, CheckpointError> {
    let rot = ckpt.config.rotary_dim();
    let name = "model.rotary.inv_freq";
    if ckpt.weights.info(name).is_some_and(|i| i.shape == [rot / 2]) {
        return ckpt.weights.read_f32(name);
    }
    let theta = ckpt.config.rope_theta as f32;
    Ok((0..rot).step_by(2).map(|i| 1.0 / theta.powf(i as f32 / rot as f32)).collect())
}

fn linear(x: &Tensor, w: &Tensor) -> candle_core::Result<Tensor> {
    x.matmul(&w.t()?)
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> candle_core::Result<Tensor> {
    let scale = x.sqr()?.mean_keepdim(D::Minus1)?.affine(1.0, eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&scale)?.broadcast_mul(w)
}

fn sigmoid(x: &Tensor) -> candle_core::Result<Tensor> {
    x.neg()?.exp()?.affine(1.0, 1.0)?.recip()
}

fn softmax_last(x: &Tensor) -> candle_core::Result<Tensor> {
    let e = x.broadcast_sub(&x.max_keepdim(D::Minus1)?)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(D::Minus1)?)
}

struct Rope {
    cos: Tensor,
    sin: Tensor,
    rot: usize,
}

impl Rope {
    fn new(inv_freq: &[f32], start: usize, len: usize) -> candle_core::Result<Self> {
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(len * half * 2);
        let mut sin = Vec::with_capacity(len * half * 2);
        for p in start..start + len {
            let row: Vec<f32> = inv_freq.iter().map(|f| p as f32 * f).collect();
            for _ in 0..2 {
                cos.extend(row.iter().map(|a| a.cos()));
                sin.extend(row.iter().map(|a| a.sin()));
            }
        }
        let shape = (1, len, half * 2);
        Ok(Self { cos: Tensor::from_vec(cos, shape, &Device::Cpu)?, sin: Tensor::from_vec(sin, shape, &Device::Cpu)?, rot: half * 2 })
    }

    fn apply(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let hd = x.dim(D::Minus1)?;
        let xr = x.narrow(D::Minus1, 0, self.rot)?;
        let half = self.rot / 2;
        let rotated = Tensor::cat(&[&xr.narrow(D::Minus1, half, half)?.neg()?, &xr.narrow(D::Minus1, 0, half)?], D::Minus1)?;
        let out = xr.broadcast_mul(&self.cos)?.add(&rotated.broadcast_mul(&self.sin)?)?;
        if self.rot == hd {
            Ok(out)
        } else {
            Tensor::cat(&[&out, &x.narrow(D::Minus1, self.rot, hd - self.rot)?], D::Minus1)
        }
    }
}

fn window_mask(start: usize, len: usize, keys_from: usize, keys: usize, window: usize) -> candle_core::Result<Tensor> {
    let mut mask = Vec::with_capacity(len * keys);
    for qp in start..start + len {
        for kp in keys_from..keys_from + keys {
            let visible = kp <= qp && (window == 0 || qp - kp < window);
            mask.push(if visible { 0f32 } else { f32::NEG_INFINITY });
        }
    }
    Tensor::from_vec(mask, (len, keys), &Device::Cpu)
}

impl CandleEngine {
    pub fn load(dir: &Path, opts: &CandleOptions) -> Result<Self, CheckpointError> {
        let ckpt = Checkpoint::open(dir)?;
        Self::from_checkpoint(&ckpt, opts)
    }

    pub fn from_checkpoint(ckpt: &Checkpoint, opts: &CandleOptions) -> Result<Self, CheckpointError> {
        let cfg = ckpt.config.clone();
        let blocked = cfg.engine_blockers();
        if !blocked.is_empty() {
            return Err(CheckpointError::Unsupported(blocked));
        }
        let loader = Loader { ckpt };
        let (v, d) = (cfg.vocab_size, cfg.hidden_size);
        let embed = loader.tensor("model.embed_tokens.weight", &[v, d])?;
        let lm_head = if cfg.tie_word_embeddings { None } else { Some(loader.tensor("lm_head.weight", &[v, d])?) };
        let norm = loader.tensor("model.norm.weight", &[d])?;
        let layers = (0..cfg.num_hidden_layers).map(|il| loader.layer(il)).collect::<Result<Vec<_>, _>>()?;
        let pin = opts.pin.clone();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(opts.threads.max(1))
            .thread_name(|i| format!("nslm-candle-{i}"))
            .start_handler(move |_| {
                if let Some(cores) = &pin {
                    crate::cpu::pin_current_thread(cores);
                }
            })
            .build()
            .map_err(|e| CheckpointError::Format(format!("建立執行緒失敗：{e}")))?;
        Ok(Self { inv_freq: inv_freq(ckpt)?, cfg, embed, lm_head, norm, layers, pos: 0, max_len: opts.max_len.max(1), cache_len: FIRST_CACHE, pool: Arc::new(pool) })
    }

    fn reserve(&mut self, need: usize) -> candle_core::Result<()> {
        if need <= self.cache_len {
            return Ok(());
        }
        let mut cap = self.cache_len;
        while cap < need {
            cap *= 2;
        }
        let cap = cap.min(self.max_len.max(need));
        for layer in &mut self.layers {
            for cache in [&mut layer.k_cache, &mut layer.v_cache] {
                let (kv, _, hd) = cache.dims3()?;
                let extra = Tensor::zeros((kv, cap - self.cache_len, hd), DType::F32, &Device::Cpu)?;
                *cache = Tensor::cat(&[&*cache, &extra], 1)?;
            }
        }
        self.cache_len = cap;
        Ok(())
    }

    fn attention(&self, layer: &Layer, x: &Tensor, rope: &Rope, v_first: &mut Option<Tensor>) -> candle_core::Result<Tensor> {
        let c = &self.cfg;
        let a = &layer.attn;
        let (t, hd, h, kv) = (x.dim(0)?, c.head_dim, c.num_attention_heads, c.num_key_value_heads);
        let heads = |y: Tensor, n: usize| y.reshape((t, n, hd))?.transpose(0, 1)?.contiguous();
        let mut q = heads(linear(x, &a.q)?, h)?;
        let mut k = heads(linear(x, &a.k)?, kv)?;
        let mut v = heads(linear(x, &a.v)?, kv)?;
        if let (Some(qn), Some(kn)) = (&a.q_norm, &a.k_norm) {
            q = rms_norm(&q, qn, c.rms_norm_eps)?;
            k = rms_norm(&k, kn, c.rms_norm_eps)?;
        }
        if a.rope {
            q = rope.apply(&q)?.contiguous()?;
            k = rope.apply(&k)?.contiguous()?;
        }
        match (&*v_first, a.lambda) {
            (None, _) => *v_first = Some(v.clone()),
            (Some(first), Some((l0, l1))) => v = v.affine(l0, 0.0)?.add(&first.affine(l1, 0.0)?)?,
            (Some(_), None) => {}
        }
        layer.k_cache.slice_set(&k, 1, self.pos)?;
        layer.v_cache.slice_set(&v, 1, self.pos)?;
        let end = self.pos + t;
        let from = if a.window == 0 { 0 } else { (self.pos + 1).saturating_sub(a.window) };
        let keys = layer.k_cache.narrow(1, from, end - from)?;
        let values = layer.v_cache.narrow(1, from, end - from)?;
        let rep = h / kv;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut att = q.reshape((kv, rep * t, hd))?.matmul(&keys.t()?)?.affine(scale, 0.0)?;
        if t > 1 {
            let mask = window_mask(self.pos, t, from, end - from, a.window)?;
            att = att.reshape((kv, rep, t, end - from))?.broadcast_add(&mask)?.reshape((kv, rep * t, end - from))?;
        }
        let out = softmax_last(&att)?.matmul(&values)?.reshape((h, t, hd))?.transpose(0, 1)?;
        let out = match &a.gate {
            Some((g, true)) => out.broadcast_mul(&sigmoid(&linear(x, g)?)?.unsqueeze(2)?)?,
            Some((g, false)) => out.broadcast_mul(&sigmoid(&linear(x, g)?)?.reshape((t, h, hd))?)?,
            None => out,
        };
        linear(&out.reshape((t, h * hd))?, &a.o)
    }

    fn forward(&mut self, ids: &[u32]) -> candle_core::Result<Vec<f32>> {
        self.reserve(self.pos + ids.len())?;
        let rope = Rope::new(&self.inv_freq, self.pos, ids.len())?;
        let index = Tensor::from_vec(ids.to_vec(), ids.len(), &Device::Cpu)?;
        let mut h = self.embed.index_select(&index, 0)?;
        let mut v_first = None;
        let eps = self.cfg.rms_norm_eps;
        for layer in &self.layers {
            let a = self.attention(layer, &rms_norm(&h, &layer.attn_norm, eps)?, &rope, &mut v_first)?;
            h = h.add(&a)?;
            let y = rms_norm(&h, &layer.ffn_norm, eps)?;
            let m = linear(&linear(&y, &layer.ffn_gate)?.silu()?.mul(&linear(&y, &layer.ffn_up)?)?, &layer.ffn_down)?;
            h = h.add(&m)?;
        }
        let last = rms_norm(&h.narrow(0, ids.len() - 1, 1)?, &self.norm, eps)?;
        let logits = linear(&last, self.lm_head.as_ref().unwrap_or(&self.embed))?;
        self.pos += ids.len();
        logits.squeeze(0)?.to_vec1()
    }
}

impl Engine for CandleEngine {
    fn max_len(&self) -> usize {
        self.max_len
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn can_truncate(&self) -> bool {
        true
    }

    fn reset(&mut self) {
        self.pos = 0;
    }

    fn truncate(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Other(format!("不能截到 {pos}：目前只有 {}", self.pos)));
        }
        self.pos = pos;
        Ok(())
    }

    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        if ids.is_empty() {
            return Err(EngineError::Other("step 至少要一個 token".into()));
        }
        if self.pos + ids.len() > self.max_len {
            return Err(EngineError::ContextFull { pos: self.pos, add: ids.len(), max: self.max_len });
        }
        if let Some(bad) = ids.iter().find(|&&i| i as usize >= self.cfg.vocab_size) {
            return Err(EngineError::Other(format!("token {bad} 超出詞彙表（{}）", self.cfg.vocab_size)));
        }
        let pool = Arc::clone(&self.pool);
        pool.install(|| self.forward(ids)).map_err(err)
    }
}
