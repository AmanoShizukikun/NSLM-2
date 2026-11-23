//! 推論引擎的介面（`src/nslm/runtime/engine.py` 的 `Engine`）：給一段 token，回最後一個位置的分數。
//!
//! 實作：裝置上的 ONNX Runtime 引擎（之後接上）；測試用的假引擎在 `tests/parity.rs`。

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EngineError {
    /// 訊息和 Python 的 `ContextFull` 相同
    #[error("上下文已滿：{pos} + {add} > {max}")]
    ContextFull { pos: usize, add: usize, max: usize },
    #[error("{0}")]
    Other(String),
}

pub trait Engine {
    /// 上下文上限（token）
    fn max_len(&self) -> usize;
    /// 目前上下文裡有幾個 token
    fn pos(&self) -> usize;
    /// 一次 prefill 最多幾個 token
    fn prefill_chunk(&self) -> usize {
        64
    }
    /// 能不能截到任意位置（只有 KV 狀態的模型可以）
    fn can_truncate(&self) -> bool;
    /// 清空上下文
    fn reset(&mut self);
    /// 把上下文截短到前 `pos` 個 token（`can_truncate()` 才能用）
    fn truncate(&mut self, pos: usize) -> Result<(), EngineError>;
    /// 餵一段（不超過 `prefill_chunk()`、至少一個），回最後一個位置的分數 `[vocab]`；實作要把 `pos()` 往前推。
    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError>;
}

/// 餵一串 token（分段 prefill），回最後一個位置的分數。放不下就回 `ContextFull`，引擎的狀態不變。
pub fn feed(engine: &mut dyn Engine, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
    if ids.is_empty() {
        return Err(EngineError::Other("feed 至少要一個 token".into()));
    }
    if engine.pos() + ids.len() > engine.max_len() {
        return Err(EngineError::ContextFull { pos: engine.pos(), add: ids.len(), max: engine.max_len() });
    }
    let mut logits = Vec::new();
    for chunk in ids.chunks(engine.prefill_chunk().max(1)) {
        logits = engine.step(chunk)?;
    }
    Ok(logits)
}
