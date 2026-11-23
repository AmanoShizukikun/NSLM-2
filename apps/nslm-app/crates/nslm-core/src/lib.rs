//! NS-LM 應用程式（桌面版與 Android）的核心，不依賴任何介面框架。
//!
//! 連伺服器（第一階段）：
//! - [`server`]：使用者填的伺服器網址 → 正規化、組出端點
//! - [`sse`]：Server-Sent Events 的增量解析
//! - [`client`]：連 NSLM 伺服器（`scripts/deploy/nslm_server.py`；OpenAI／llama.cpp 相容）的 `/props`、`/health`、
//!   `/v1/models` 與 `/v1/chat/completions` 串流
//! - [`store`]：對話、設定、角色卡、記憶的本機儲存（一個鍵一個檔，原子寫入，壞檔用備份救回）
//!
//! 在這台裝置上推理（第二階段；Python 執行端的移植，`tests/parity.rs` 和 Python 版逐字比對）：
//! - [`protocol`]：nslm-chat/1.1 的特殊 token、對話模板、串流解析
//! - [`tokenizer`]：分詞器（讀模型的 `tokenizer.json`）
//! - [`sampling`]：取樣與 NumPy 相容的亂數產生器
//! - [`guard`]：**推論端防護（未成年保護、自傷求助資源）——安全底線**
//! - [`engine`]：推論引擎的介面
//! - [`local`]：對話流程（和伺服器的 `/v1/chat/completions` 收同樣的請求、給同樣的結果）
//!
//! 連伺服器時防護由伺服器負責；在這台裝置上推理時由 [`local::LocalChat`] 負責，每一則回覆都經過 [`guard`]。

pub mod client;
pub mod engine;
pub mod error;
pub mod guard;
pub mod local;
#[cfg(feature = "onnx")]
pub mod ort_engine;
pub mod protocol;
pub mod sampling;
pub mod server;
pub mod sse;
pub mod store;
pub mod tokenizer;

pub use client::{Client, Delta, JsonResponse, StreamSummary};
pub use error::Error;
pub use server::ServerUrl;
pub use sse::{SseEvent, SseParser};
pub use store::{Loaded, Store};
