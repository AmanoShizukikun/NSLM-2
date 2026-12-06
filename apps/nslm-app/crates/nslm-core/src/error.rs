#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("伺服器網址不對：{0}")]
    BadUrl(String),
    #[error("連不到伺服器 {0}")]
    Connect(String),
    #[error("伺服器太久沒有回應")]
    Timeout,
    #[error("{message}")]
    Http { status: u16, message: String },
    #[error("{0}")]
    Server(String),
    #[error("伺服器回的資料看不懂：{0}")]
    Protocol(String),
    #[error("儲存失敗：{0}")]
    Store(String),
}

impl Error {
    pub fn status(&self) -> Option<u16> {
        match self {
            Error::Http { status, .. } => Some(*status),
            _ => None,
        }
    }
}
