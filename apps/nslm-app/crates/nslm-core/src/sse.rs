//! Server-Sent Events 的增量解析（WHATWG HTML「Server-sent events」的解析規則）。
//!
//! 網路送來的位元組可以切在任何地方（一個中文字的中間、`\r\n` 的中間）；這裡只在換行處切，
//! 換行是 ASCII，所以不會把多位元組的字切壞。

/// 一個事件：`data:` 行用 `\n` 接起來，`event:` 是事件名稱（OpenAI 格式不用）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

#[derive(Debug, Default)]
struct Pending {
    event: Option<String>,
    data: Vec<String>,
    first_line_done: bool,
}

impl Pending {
    fn line(&mut self, mut line: &[u8], out: &mut Vec<SseEvent>) {
        if !self.first_line_done {
            self.first_line_done = true;
            if let Some(rest) = line.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
                line = rest; // 串流開頭的 BOM
            }
        }
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line[0] == b':' {
            return; // 註解（伺服器的心跳）
        }
        let (field, value) = match line.iter().position(|&b| b == b':') {
            Some(i) => {
                let v = &line[i + 1..];
                (&line[..i], v.strip_prefix(b" ").unwrap_or(v))
            }
            None => (line, &[][..]),
        };
        match field {
            b"data" => self.data.push(String::from_utf8_lossy(value).into_owned()),
            b"event" => self.event = Some(String::from_utf8_lossy(value).into_owned()),
            _ => {} // id、retry 與不認得的欄位：用不到
        }
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        let event = self.event.take();
        if self.data.is_empty() {
            return;
        }
        out.push(SseEvent { event, data: std::mem::take(&mut self.data).join("\n") });
    }
}

/// 增量解析器：收到一塊就 [`push`](SseParser::push)，串流結束時 [`finish`](SseParser::finish)。
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    cur: Pending,
    /// 上一塊以 `\r` 結尾：下一塊開頭的 `\n` 屬於同一個換行
    skip_lf: bool,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// 餵一塊位元組，回傳這一塊湊齊的事件。
    pub fn push(&mut self, mut chunk: &[u8]) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if self.skip_lf && !chunk.is_empty() {
            if chunk[0] == b'\n' {
                chunk = &chunk[1..];
            }
            self.skip_lf = false;
        }
        self.buf.extend_from_slice(chunk);
        let Self { buf, cur, skip_lf } = self;
        let mut start = 0;
        while let Some(rel) = buf[start..].iter().position(|&b| b == b'\n' || b == b'\r') {
            let end = start + rel;
            let mut next = end + 1;
            if buf[end] == b'\r' {
                if next < buf.len() {
                    if buf[next] == b'\n' {
                        next += 1;
                    }
                } else {
                    *skip_lf = true;
                }
            }
            cur.line(&buf[start..end], &mut out);
            start = next;
        }
        buf.drain(..start);
        out
    }

    /// 串流結束：最後一個事件後面沒有空行的也交出來（規格說丟掉；有些伺服器收尾不補空行，寬鬆一點）。
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let rest = std::mem::take(&mut self.buf);
            self.cur.line(&rest, &mut out);
        }
        self.cur.dispatch(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(input: &[u8]) -> Vec<SseEvent> {
        let mut p = SseParser::new();
        let mut out = p.push(input);
        out.extend(p.finish());
        out
    }

    fn datas(evs: &[SseEvent]) -> Vec<&str> {
        evs.iter().map(|e| e.data.as_str()).collect()
    }

    #[test]
    fn basic_events() {
        let evs = all(b"data: {\"a\":1}\n\ndata: [DONE]\n\n");
        assert_eq!(datas(&evs), ["{\"a\":1}", "[DONE]"]);
        assert!(evs.iter().all(|e| e.event.is_none()));
    }

    #[test]
    fn any_split_gives_same_events() {
        // 中文、CRLF、註解、多行 data、event 欄位混在一起；切在每一個位元組邊界（含中文字中間、\r\n 中間）
        let input = "\u{FEFF}: 心跳\r\ndata: {\"delta\":\"長門櫻在這裡\"}\r\n\r\nevent: note\ndata:第一行\ndata: 第二行\n\ndata: 😀尾巴\r\rdata: [DONE]\n\n";
        let bytes = input.as_bytes();
        let whole = all(bytes);
        assert_eq!(
            whole,
            vec![
                SseEvent { event: None, data: "{\"delta\":\"長門櫻在這裡\"}".into() },
                SseEvent { event: Some("note".into()), data: "第一行\n第二行".into() },
                SseEvent { event: None, data: "😀尾巴".into() },
                SseEvent { event: None, data: "[DONE]".into() },
            ]
        );
        for cut in 0..=bytes.len() {
            let mut p = SseParser::new();
            let mut out = p.push(&bytes[..cut]);
            out.extend(p.push(&bytes[cut..]));
            out.extend(p.finish());
            assert_eq!(out, whole, "切在第 {cut} 個位元組");
        }
        // 一次一個位元組
        let mut p = SseParser::new();
        let mut out = Vec::new();
        for b in bytes {
            out.extend(p.push(std::slice::from_ref(b)));
        }
        out.extend(p.finish());
        assert_eq!(out, whole);
    }

    #[test]
    fn field_rules() {
        // 只去掉冒號後面的一個空白；沒有冒號的行是「欄位名稱、值是空的」；不認得的欄位略過
        let evs = all(b"data:  two spaces\n\ndata\n\nid: 7\nretry: 100\nfoo: bar\ndata:x\n\n");
        assert_eq!(datas(&evs), [" two spaces", "", "x"]);
    }

    #[test]
    fn blank_lines_without_data_do_nothing() {
        let evs = all(b"\n\n\nevent: ping\n\n: c\n\ndata: a\n\n");
        assert_eq!(evs, vec![SseEvent { event: None, data: "a".into() }]);
    }

    #[test]
    fn finish_flushes_unterminated_event() {
        let mut p = SseParser::new();
        assert!(p.push(b"data: {\"a\":").is_empty());
        assert!(p.push(b"1}").is_empty());
        assert_eq!(datas(&p.finish()), ["{\"a\":1}"]);
        assert!(p.finish().is_empty());
    }

    #[test]
    fn cr_at_chunk_end_then_lf() {
        let mut p = SseParser::new();
        assert!(p.push(b"data: a\r").is_empty());
        assert_eq!(datas(&p.push(b"\n\r\n")), ["a"]);
        // \r 之後不是 \n：那個 \r 自己就是換行
        let mut p = SseParser::new();
        assert!(p.push(b"data: b\r").is_empty());
        assert_eq!(datas(&p.push(b"\rdata: c\n\n")), ["b", "c"]);
    }

    #[test]
    fn invalid_utf8_is_replaced_not_dropped() {
        let evs = all(b"data: ok\xFFend\n\n");
        assert_eq!(datas(&evs), ["ok\u{FFFD}end"]);
    }
}
