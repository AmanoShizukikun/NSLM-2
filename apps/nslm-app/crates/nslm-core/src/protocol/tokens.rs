//! nslm-chat/1.1 的特殊 token（`src/nslm/protocol/special_tokens.py`）。ID 0–63 永久保留給控制 token。

use std::sync::OnceLock;

pub const PROTOCOL_VERSION: &str = "nslm-chat/1.1";
pub const NUM_RESERVED_IDS: u32 = 64;
/// INVISIBLE SEPARATOR：把不受信任文字裡的 `<|` 改成 `<⁣|`，分詞器就比對不到控制 token
pub const ESCAPE_CHAR: char = '\u{2063}';

/// 抽象表情（順序＝ID 順序，14–25）
pub const EMOTIONS: [&str; 12] =
    ["neutral", "happy", "sad", "angry", "surprised", "relaxed", "shy", "worried", "playful", "sleepy", "serious", "love"];

pub const PAD: u32 = 0;
pub const ENDOFTEXT: u32 = 1;
pub const IM_START: u32 = 2;
pub const IM_END: u32 = 3;
pub const THINK_START: u32 = 4;
pub const THINK_END: u32 = 5;
pub const ACT_START: u32 = 6;
pub const ACT_END: u32 = 7;
pub const TOOL_CALL: u32 = 8;
pub const TOOL_RESULT: u32 = 9;
pub const IMAGE: u32 = 10;
pub const AUDIO: u32 = 11;
pub const VIDEO: u32 = 12;
pub const TOOL_END: u32 = 13;

/// 64 個控制 token 的文字，索引＝ID
pub fn control_tokens() -> &'static [String] {
    static TOKENS: OnceLock<Vec<String>> = OnceLock::new();
    TOKENS.get_or_init(|| {
        let mut v: Vec<String> = [
            "<|pad|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|think_start|>", "<|think_end|>", "<|act_start|>", "<|act_end|>",
            "<|tool_call|>", "<|tool_result|>", "<|image|>", "<|audio|>", "<|video|>", "<|tool_end|>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        v.extend(EMOTIONS.iter().map(|e| format!("<|emo_{e}|>")));
        for i in v.len()..NUM_RESERVED_IDS as usize {
            v.push(format!("<|reserved_{i}|>"));
        }
        v
    })
}

pub fn is_control(id: u32) -> bool {
    id < NUM_RESERVED_IDS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout() {
        let t = control_tokens();
        assert_eq!(t.len(), 64);
        assert_eq!(t[IM_END as usize], "<|im_end|>");
        assert_eq!(t[TOOL_END as usize], "<|tool_end|>");
        assert_eq!(t[14], "<|emo_neutral|>");
        assert_eq!(t[25], "<|emo_love|>");
        assert_eq!(t[26], "<|reserved_26|>");
        assert_eq!(t[63], "<|reserved_63|>");
    }
}
