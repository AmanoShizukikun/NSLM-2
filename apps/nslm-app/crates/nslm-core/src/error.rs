//! 錯誤：訊息直接顯示給使用者看，所以用繁體中文。

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// 使用者填的伺服器網址不能用
    #[error("伺服器網址不對：{0}")]
    BadUrl(String),
    /// 連不上（拒絕連線、找不到主機、TLS 失敗、中途斷線）
    #[error("連不到伺服器 {0}")]
    Connect(String),
    /// 連線或等待資料逾時
    #[error("伺服器太久沒有回應")]
    Timeout,
    /// 伺服器回了 2xx 以外的狀態；`message` 是伺服器給的說明（沒有就是「HTTP 500」這種）
    #[error("{message}")]
    Http { status: u16, message: String },
    /// 串流裡的 `{"error": {...}}` 事件
    #[error("{0}")]
    Server(String),
    /// 伺服器回的東西不是預期的格式
    #[error("伺服器回的資料看不懂：{0}")]
    Protocol(String),
    /// 本機儲存
    #[error("儲存失敗：{0}")]
    Store(String),
}

impl Error {
    /// HTTP 狀態碼（只有 [`Error::Http`] 有）
    pub fn status(&self) -> Option<u16> {
        match self {
            Error::Http { status, .. } => Some(*status),
            _ => None,
        }
    }
}
