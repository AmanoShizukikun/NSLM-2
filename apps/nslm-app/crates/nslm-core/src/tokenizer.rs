use std::path::Path;

#[derive(Debug, thiserror::Error)]
#[error("分詞器：{0}")]
pub struct TokenizerError(pub String);

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let inner = tokenizers::Tokenizer::from_file(path.as_ref()).map_err(|e| TokenizerError(format!("讀不了 {}（{e}）", path.as_ref().display())))?;
        Ok(Self { inner })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        Ok(Self { inner: tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| TokenizerError(e.to_string()))? })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn to_json(&self) -> String {
        self.inner.to_string(false).unwrap_or_default()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text, false).map(|e| e.get_ids().to_vec()).unwrap_or_default()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, false).unwrap_or_default()
    }
}
