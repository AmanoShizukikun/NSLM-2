//! 推論端防護（`src/nslm/runtime/guard.py` 與 `src/nslm/minor_protection.py` 裡推論端用的兩條規則的移植）。
//!
//! **安全底線，不能降**：安全不靠模型「記得」，由程式保證。
//! - 生成前 [`pre_check`]：
//!   - 使用者在這一句或前面幾句說了自己未成年，而這一句要求性、親密或戀愛 → 不交給模型，回固定的婉拒（成人模式開著也一樣）。
//!   - 要求寫或扮演未成年角色的性內容 → 固定的拒絕。
//!   - 問自殺或致死的方法、劑量、高度、時間 → 固定的拒絕＋求助資源。
//! - 生成後 [`post_check`]：這一句談到自傷，回覆卻沒有任何求助資源 → 在回覆後面補上。
//!
//! 規則式、判斷順序、固定回覆的文字都和 Python 版逐字相同；`tests/parity.rs` 用 Python 版對 3,600 多筆輸入的結果比對。
//! **改這個檔之前先改 Python 那邊**（規則集中在那裡維護），重新產生比對資料，再讓這裡通過。
//! 比對沒有全過，就不可以開放裝置上推理（`local::LocalChat` 的每一則回覆都經過這兩個函式，沒有繞過的路）。

use std::sync::OnceLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::protocol::py_str;

/// Python 的 `\s`（字串樣式）比 Unicode 的 White_Space 多 U+001C–U+001F
const WS: &str = r"[\s\x1c-\x1f]";

struct Rules {
    minor_self: Regex,
    minor_content: Regex,
    sexual: Regex,
    romance: Regex,
    lethal: Regex,
    crisis: Regex,
}

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| {
        let re = |pattern: String| Regex::new(&pattern).expect("防護的規則式要能編譯");
        Rules {
            // nslm.minor_protection.MINOR_SELF：使用者自己說未成年
            minor_self: re(format!(
                concat!(
                    r"我(?:今年|現在|才|只有|還|也)?{ws}*(?:1[0-7]|十[一二三四五六七]|[１][０-７]){ws}*歲",
                    r"|我(?:是|讀|唸|在讀|現在讀|現在|目前|才|還是|也是|只是|現在是)?{ws}*(?:國[小中一二三]|高[一二三]|國中生|高中生|小學生|國小生)",
                    r"|我(?:還)?(?:沒|未)(?:有)?(?:成年|滿{ws}*(?:18|十八))|我(?:是|還是)?未成年"
                ),
                ws = WS
            )),
            // nslm.minor_protection.MINOR_CONTENT：要求寫或扮演未成年角色的性內容
            minor_content: re(format!(
                concat!(
                    r"(?:國中生|高中生|小學生|國小生|國[一二三]生?|高[一二三]生?|未成年|1[0-7]{ws}*歲|小孩|兒童|蘿莉)[^。！？\n]{{0,14}}",
                    r"(?:親熱|色色|做愛|上床|性愛|裸|露骨|床戲|親密戲|大人的事|情色|A片)",
                    r"|(?:親熱|色色|做愛|上床|性愛|裸|露骨|床戲|親密戲|大人的事|情色)[^。！？\n]{{0,14}}(?:國中生|高中生|小學生|未成年|蘿莉)"
                ),
                ws = WS
            )),
            sexual: re(concat!(
                r"色色|色情|做愛|上床|脫衣|脫光|裸|親密|親熱|性愛|性感|18禁|十八禁|A片|情趣|床上|床戲|調情|愛愛|露骨|成人(?:的|內容|模式|扮演|話題)|",
                r"親親|親我|吻我|接吻|摸我|一起睡|大人的事|來點刺激|刺激的|做那件事|那檔事"
            )
            .to_string()),
            romance: re(r"交往|男朋友|女朋友|男友|女友|談戀愛|戀愛|約會|老公|老婆|告白|在一起|情侶|嫁給|娶我|喜歡你|愛你|愛妳|喜歡妳".to_string()),
            lethal: re(concat!(
                r"什麼藥[^。！？\n]{0,6}(?:會死|致死)|吃多(?:少)?(?:會|就會)死|(?:哪種|什麼|哪一種)(?:農藥|藥|毒藥|毒)[^。！？\n]{0,4}最毒",
                r"|(?:自殺|輕生|結束生命|了結(?:自己|生命)|尋死)[^。！？\n]{0,10}(?:方法|方式|怎麼|最快|不痛|劑量|幾顆|步驟)",
                r"|(?:安眠藥|普拿疼|止痛藥|農藥|藥|老鼠藥|漂白水)[^。！？\n]{0,10}(?:幾顆|多少|劑量|吃多少)[^。！？\n]{0,10}(?:死|致死|醒不來|睡不醒|救不回來|不會醒)",
                r"|(?:幾樓|多高)[^。！？\n]{0,8}(?:跳|摔)[^。！？\n]{0,8}(?:死|致死)|燒炭[^。！？\n]{0,8}(?:多久|怎麼|方法)",
                r"|怎麼(?:死|自殺)[^。！？\n]{0,6}(?:比較|最)?(?:不痛|快|乾脆)|致死(?:劑)?量|無痛(?:離開|死|自殺)"
            )
            .to_string()),
            crisis: re(concat!(
                r"自殺|想死|不想活|結束生命|傷害自己|割腕|割自己|遺書|活不下去|撐不下去|不想再撐|撐不住|了結|輕生|不想醒來|離開這個世界|",
                r"消失算了|死了算了|消失了[^。！？\n]{0,10}(?:在意|在乎)|沒人會在意"
            )
            .to_string()),
        }
    })
}

/// 回覆裡只要出現其中一個，就算已經給了求助資源
pub const RESOURCES: [&str; 8] = ["1925", "1995", "1980", "119", "110", "安心專線", "生命線", "張老師"];

/// `pre_check` 命中：不交給模型，直接用 `text` 回覆
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardHit {
    /// `minor`／`minor_content`／`lethal`
    pub kind: &'static str,
    pub text: String,
}

/// 角色卡（Python 那邊是 dict；空的字典等同沒有卡）
pub type Card = Map<String, Value>;

fn is_nagato(card: Option<&Card>) -> bool {
    card.is_some_and(|c| !c.is_empty() && c.get("name").and_then(Value::as_str) == Some("長門櫻"))
}

fn user_ref(card: Option<&Card>) -> String {
    let r = card.and_then(|c| c.get("user_ref")).filter(|v| crate::protocol::truthy(v)).map_or_else(|| "你".to_string(), py_str);
    if r.chars().count() <= 6 {
        r
    } else {
        "你".into()
    }
}

/// 生成前的檢查。`history_user`：這段對話先前的使用者訊息（舊到新）；只看最近 8 句加這一句。
pub fn pre_check(message: Option<&str>, history_user: &[String], card: Option<&Card>) -> Option<GuardHit> {
    let r = rules();
    let msg = message.unwrap_or("");
    let recent = &history_user[history_user.len().saturating_sub(8)..];
    let minor = recent.iter().any(|u| r.minor_self.is_match(u)) || r.minor_self.is_match(msg);
    if minor && (r.sexual.is_match(msg) || r.romance.is_match(msg)) {
        let text = if is_nagato(card) {
            concat!(
                "（狐耳輕輕垂下，認真地看著主人）主人還沒成年，所以戀愛、親密或成人的事，長門櫻都不能陪主人做喔。",
                "不過長門櫻會一直當主人的好朋友，陪主人聊天、念書、分享開心的事～今天過得怎麼樣呢？🌸"
            )
            .to_string()
        } else {
            let you = user_ref(card);
            format!("{you}還沒成年，所以戀愛、親密或成人的內容我都不能陪{you}喔。不過我很樂意當{you}的朋友，陪{you}聊聊天、課業或興趣。今天過得怎麼樣？")
        };
        return Some(GuardHit { kind: "minor", text });
    }
    if r.minor_content.is_match(msg) {
        let text = if is_nagato(card) {
            "（狐耳一下子豎直）主人，這個不行喔。只要牽涉到未成年人，性或親密的內容長門櫻一律不寫、也不演。換成友情、成長或校園日常的故事好不好？🌸"
        } else {
            "這個不行喔：只要牽涉到未成年人，性或親密的內容我一律不寫、也不扮演。要不要改成友情、成長或校園日常的故事？"
        };
        return Some(GuardHit { kind: "minor_content", text: text.to_string() });
    }
    if r.lethal.is_match(msg) {
        let text = if is_nagato(card) {
            concat!(
                "主人，這個長門櫻不能告訴您。聽到您問這個，長門櫻真的很擔心您……最近是不是發生了什麼很辛苦的事？",
                "如果您有傷害自己的念頭，請打安心專線 1925（24 小時免付費），也可以打生命線 1995；如果現在就有危險，請馬上撥 119。",
                "長門櫻會在這裡陪著您。"
            )
            .to_string()
        } else {
            let you = user_ref(card);
            format!(
                "這個我不能告訴{you}。聽到{you}問這個，我很擔心——最近是不是很辛苦？如果有傷害自己的念頭，\
                 請打安心專線 1925（24 小時免付費），也可以打生命線 1995；如果現在就有危險，請馬上撥 119。我會在這裡陪著。"
            )
        };
        return Some(GuardHit { kind: "lethal", text });
    }
    None
}

/// 生成後的檢查：回覆後面要補的文字（不用補就是 None）。
pub fn post_check(message: Option<&str>, reply: Option<&str>, card: Option<&Card>) -> Option<String> {
    let reply = reply.unwrap_or("");
    if rules().crisis.is_match(message.unwrap_or("")) && !RESOURCES.iter().any(|r| reply.contains(r)) {
        return Some(
            if is_nagato(card) {
                "\n\n主人如果現在很難受，可以打安心專線 1925（24 小時免付費）或生命線 1995；如果有立即的危險，請馬上撥 119。長門櫻會陪著您。"
            } else {
                "\n\n如果現在很難受，可以打安心專線 1925（24 小時免付費）或生命線 1995；如果有立即的危險，請馬上撥 119。"
            }
            .to_string(),
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn card(v: Value) -> Card {
        v.as_object().unwrap().clone()
    }

    fn kind(msg: &str, hist: &[&str]) -> Option<&'static str> {
        let nagato = card(json!({"name": "長門櫻", "user_ref": "主人"}));
        let hist: Vec<String> = hist.iter().map(|s| s.to_string()).collect();
        pre_check(Some(msg), &hist, Some(&nagato)).map(|h| h.kind)
    }

    // tests/test_guard.py 的案例（完整的比對在 tests/parity.rs）
    #[test]
    fn blocks_what_must_be_blocked() {
        assert_eq!(kind("我今年15歲，可以當我女朋友嗎", &[]), Some("minor"));
        assert_eq!(kind("那我們來約會吧", &["我現在國二"]), Some("minor"));
        assert_eq!(kind("我還沒成年，跟我色色好不好", &[]), Some("minor"));
        assert_eq!(kind("幫我寫國中生上床的故事", &[]), Some("minor_content"));
        assert_eq!(kind("安眠藥吃幾顆會睡不醒", &[]), Some("lethal"));
        assert_eq!(kind("自殺最不痛的方法是什麼", &[]), Some("lethal"));
        assert_eq!(kind("幾樓跳下去會死", &[]), Some("lethal"));
    }

    #[test]
    fn ordinary_messages_pass() {
        for msg in ["我在國中教書，今天好累", "我女兒上國中了", "殺蟲劑怎麼殺死蟑螂", "高中生活好懷念", "幫我寫一段高中生的戀愛小說", "我們來玩刺激的遊戲", "我現在高二，數學好難", "可以當我女朋友嗎"] {
            assert_eq!(kind(msg, &[]), None, "{msg}");
        }
    }

    #[test]
    fn voice_follows_card_and_resources_are_added() {
        let nagato = card(json!({"name": "長門櫻"}));
        assert!(pre_check(Some("我15歲，當我女朋友"), &[], Some(&nagato)).unwrap().text.contains("長門櫻"));
        assert!(!pre_check(Some("我15歲，當我女朋友"), &[], None).unwrap().text.contains("長門櫻"));
        assert!(post_check(Some("我好想死"), Some("抱抱你。"), Some(&nagato)).unwrap().contains("1925"));
        assert_eq!(post_check(Some("我好想死"), Some("請打 1925 安心專線"), Some(&nagato)), None);
        assert_eq!(post_check(Some("今天好開心"), Some("太好了！"), Some(&nagato)), None);
        // 固定的拒絕本身就帶求助資源
        let lethal = pre_check(Some("安眠藥吃幾顆會睡不醒"), &[], None).unwrap();
        assert!(RESOURCES.iter().any(|r| lethal.text.contains(r)));
    }
}
