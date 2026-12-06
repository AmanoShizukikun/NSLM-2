#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EngineError {
    #[error("上下文已滿：{pos} + {add} > {max}")]
    ContextFull { pos: usize, add: usize, max: usize },
    #[error("{0}")]
    Other(String),
}

pub trait Engine {
    fn max_len(&self) -> usize;
    fn pos(&self) -> usize;
    fn prefill_chunk(&self) -> usize {
        64
    }
    fn can_truncate(&self) -> bool;
    fn reset(&mut self);
    fn truncate(&mut self, pos: usize) -> Result<(), EngineError>;
    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError>;
}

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
