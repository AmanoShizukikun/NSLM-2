//! 伺服器網址：使用者在設定裡填的字串 → 正規化成「scheme://host[:port][/前綴]」，再組出各個端點。

use url::Url;

use crate::error::Error;

/// 正規化過的伺服器網址（沒有結尾的 `/`、沒有 `/v1`、沒有帳號密碼、query、fragment）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerUrl {
    base: String,
}

impl ServerUrl {
    /// 寬鬆地讀使用者填的網址：
    /// - 沒寫 `http://` 就補上（區域網路的伺服器幾乎都是 http）
    /// - 全形的「：／。」換成半形（中文輸入法下很容易打成全形）
    /// - 貼了 OpenAI 用戶端的 base URL（結尾 `/v1`）或整個端點（`/v1/chat/completions`）也認得
    pub fn parse(input: &str) -> Result<Self, Error> {
        let cleaned: String = input
            .trim()
            .chars()
            .map(|c| match c {
                '：' => ':',
                '／' => '/',
                '。' | '．' => '.',
                c => c,
            })
            .collect();
        if cleaned.is_empty() {
            return Err(Error::BadUrl("還沒有填".into()));
        }
        if cleaned.chars().any(char::is_whitespace) {
            return Err(Error::BadUrl("網址裡不能有空白".into()));
        }
        let with_scheme = if cleaned.contains("://") { cleaned } else { format!("http://{cleaned}") };
        let mut url = Url::parse(&with_scheme).map_err(|e| Error::BadUrl(e.to_string()))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(Error::BadUrl("只支援 http:// 與 https://".into()));
        }
        if url.host_str().map_or(true, str::is_empty) {
            return Err(Error::BadUrl("沒有主機名稱".into()));
        }
        // 帳號密碼不放在網址裡（會跟著網址被顯示、被記錄）；API key 另外填
        let _ = url.set_username("");
        let _ = url.set_password(None);
        url.set_query(None);
        url.set_fragment(None);

        let mut path = url.path().trim_end_matches('/').to_string();
        for suffix in ["/chat/completions", "/completions", "/models"] {
            if ends_with_ignore_case(&path, &format!("/v1{suffix}")) {
                path.truncate(path.len() - suffix.len());
                break;
            }
        }
        if ends_with_ignore_case(&path, "/v1") {
            path.truncate(path.len() - "/v1".len());
        }
        let path = path.trim_end_matches('/');

        let mut base = format!("{}://{}", url.scheme(), url.host_str().unwrap_or_default());
        if let Some(port) = url.port() {
            base.push_str(&format!(":{port}"));
        }
        base.push_str(path);
        Ok(Self { base })
    }

    /// 正規化後的網址，例如 `http://192.168.0.10:8080`
    pub fn as_str(&self) -> &str {
        &self.base
    }

    /// 端點的完整網址；`path` 要以 `/` 開頭（例如 `/v1/models`）。
    pub fn endpoint(&self, path: &str) -> Result<Url, Error> {
        if !path.starts_with('/') || path.starts_with("//") || path.contains("://") {
            return Err(Error::BadUrl(format!("端點要以 / 開頭：{path}")));
        }
        Url::parse(&format!("{}{}", self.base, path)).map_err(|e| Error::BadUrl(e.to_string()))
    }
}

fn ends_with_ignore_case(s: &str, suffix: &str) -> bool {
    s.len() >= suffix.len() && s.is_char_boundary(s.len() - suffix.len()) && s[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

impl std::fmt::Display for ServerUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(s: &str) -> String {
        ServerUrl::parse(s).unwrap().as_str().to_string()
    }

    #[test]
    fn normalizes_what_people_type() {
        for (input, want) in [
            ("http://192.168.0.10:8080", "http://192.168.0.10:8080"),
            ("192.168.0.10:8080", "http://192.168.0.10:8080"),
            ("  http://192.168.0.10:8080/  ", "http://192.168.0.10:8080"),
            ("http://192.168.0.10:8080/v1", "http://192.168.0.10:8080"),
            ("http://192.168.0.10:8080/v1/", "http://192.168.0.10:8080"),
            ("http://192.168.0.10:8080/V1/chat/completions", "http://192.168.0.10:8080"),
            ("http://192.168.0.10:8080/v1/models", "http://192.168.0.10:8080"),
            ("http：／／192。168。0。10：8080", "http://192.168.0.10:8080"),
            ("localhost:8791", "http://localhost:8791"),
            ("HTTPS://Example.COM", "https://example.com"),
            ("https://example.com:443/nslm/", "https://example.com/nslm"),
            ("https://example.com/nslm/v1", "https://example.com/nslm"),
            ("http://user:secret@host:8080/?a=1#frag", "http://host:8080"),
            ("http://[::1]:8080", "http://[::1]:8080"),
            ("nslm.local", "http://nslm.local"),
        ] {
            assert_eq!(norm(input), want, "輸入：{input}");
        }
    }

    #[test]
    fn rejects_unusable_urls() {
        for input in ["", "   ", "ftp://host", "file:///etc/passwd", "javascript://x", "http://", "http://a b", "://x"] {
            assert!(matches!(ServerUrl::parse(input), Err(Error::BadUrl(_))), "應該拒絕：{input:?}");
        }
    }

    #[test]
    fn endpoints() {
        let s = ServerUrl::parse("192.168.0.10:8080").unwrap();
        assert_eq!(s.endpoint("/v1/chat/completions").unwrap().as_str(), "http://192.168.0.10:8080/v1/chat/completions");
        assert_eq!(s.endpoint("/health").unwrap().as_str(), "http://192.168.0.10:8080/health");
        let p = ServerUrl::parse("https://example.com/nslm/").unwrap();
        assert_eq!(p.endpoint("/props").unwrap().as_str(), "https://example.com/nslm/props");
        // 端點不能把請求帶到別的主機去
        for bad in ["props", "//evil.example/x", "/x?u=http://evil.example", "http://evil.example/"] {
            assert!(s.endpoint(bad).is_err(), "應該拒絕：{bad}");
        }
    }
}
