//! 對話模板（`src/nslm/protocol/render.py` 的移植）：輸出和 Python 版、`chat_template.jinja` 逐字相同。
//!
//! 訊息與角色卡用 `serde_json::Value`（和 Python 的 dict 對應；開了 serde_json 的 `preserve_order`，鍵的順序照原樣）。

use serde::Deserialize;
use serde_json::Value;

use super::tokens::{EMOTIONS, ESCAPE_CHAR};
use super::{py_str, truthy};

/// 角色卡欄位與顯示名稱（順序固定）
pub const PERSONA_FIELDS: [(&str, &str); 6] =
    [("name", "名稱"), ("self_ref", "自稱"), ("user_ref", "稱呼使用者"), ("style", "語氣"), ("background", "背景"), ("boundaries", "界線")];
/// 推理強度：代號 → 顯示用的中文
pub const THINK_EFFORTS: [(&str, &str); 4] = [("low", "低"), ("mid", "中"), ("high", "高"), ("max", "最高")];
/// 思考的硬上限（token）
pub const THINK_HARD_CAP: usize = 4096;
/// 每個強度大約想多深（token）；不是截斷線
pub const THINK_EFFORT_DEPTH: [(&str, usize); 4] = [("low", 64), ("mid", 256), ("high", 1024), ("max", THINK_HARD_CAP)];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct RenderError(pub String);

fn err<T>(msg: impl Into<String>) -> Result<T, RenderError> {
    Err(RenderError(msg.into()))
}

/// `render_conversation`／`render_system` 的參數（和 Python 的關鍵字參數同名）
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct RenderOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    pub enable_actions: bool,
    pub enable_adult: bool,
    pub persona: Option<Value>,
    pub user_nickname: Option<Value>,
    pub skills: Vec<Value>,
    pub tools: Vec<Value>,
    pub lead_action: bool,
    pub drop_history_thinking: bool,
    pub think_effort: Option<Value>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: false,
            enable_actions: false,
            enable_adult: false,
            persona: None,
            user_nickname: None,
            skills: Vec::new(),
            tools: Vec::new(),
            lead_action: true,
            drop_history_thinking: true,
            think_effort: None,
        }
    }
}

/// `render_message` 的參數
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct MessageOptions {
    pub enable_thinking: bool,
    pub enable_actions: bool,
    pub lead_action: bool,
    pub has_tools: bool,
    pub last: bool,
    pub drop_history_thinking: bool,
}

impl Default for MessageOptions {
    fn default() -> Self {
        Self { enable_thinking: false, enable_actions: false, lead_action: true, has_tools: false, last: false, drop_history_thinking: true }
    }
}

/// 不受信任的文字一律跳脫 `<|`。
pub fn esc(text: &str) -> String {
    text.replace("<|", &format!("<{ESCAPE_CHAR}|"))
}

fn esc_value(v: &Value) -> String {
    esc(&py_str(v))
}

/// low／mid／high／max 或 低／中／高／最高 → 顯示用的中文；其他 → None（不渲染）。
pub fn effort_label(effort: Option<&Value>) -> Option<&'static str> {
    let e = effort.filter(|v| truthy(v))?.as_str()?;
    THINK_EFFORTS.iter().find(|(k, label)| *k == e || *label == e).map(|(_, label)| *label)
}

fn get<'a>(obj: &'a Value, key: &str) -> Option<&'a Value> {
    obj.as_object().and_then(|o| o.get(key))
}

/// `d[key]`：沒有這個鍵在 Python 是 KeyError
fn need<'a>(obj: &'a Value, key: &str) -> Result<&'a Value, RenderError> {
    get(obj, key).ok_or_else(|| RenderError(format!("KeyError: '{key}'")))
}

fn get_truthy<'a>(obj: &'a Value, key: &str) -> Option<&'a Value> {
    get(obj, key).filter(|v| truthy(v))
}

fn parts(content: &Value) -> Result<&Vec<Value>, RenderError> {
    content.as_array().ok_or_else(|| RenderError("TypeError: content 要是字串或片段的陣列".into()))
}

fn content_text(content: Option<&Value>) -> Result<String, RenderError> {
    let content = match content {
        None | Some(Value::Null) => return Ok(String::new()),
        Some(Value::String(s)) => return Ok(esc(s)),
        Some(c) => c,
    };
    let mut out = String::new();
    for part in parts(content)? {
        let kind = py_str(need(part, "type")?);
        match kind.as_str() {
            "text" => out.push_str(&esc_value(need(part, "text")?)),
            "image" | "audio" | "video" => return err(format!("unsupported_modality: {kind}")),
            _ => return err(format!("unknown_content_part: {kind}")),
        }
    }
    Ok(out)
}

fn reply_text(content: Option<&Value>, enable_actions: bool) -> Result<String, RenderError> {
    let content = match content {
        None | Some(Value::Null) => return Ok(String::new()),
        Some(Value::String(s)) => return Ok(esc(s)),
        Some(c) => c,
    };
    let mut out = String::new();
    for part in parts(content)? {
        let kind = py_str(need(part, "type")?);
        match kind.as_str() {
            "text" => out.push_str(&esc_value(need(part, "text")?)),
            "emo" => {
                if !enable_actions {
                    return err("emotion cue requires enable_actions");
                }
                let name = py_str(need(part, "name")?);
                if !EMOTIONS.contains(&name.as_str()) {
                    return err(format!("unknown_emotion: {name}"));
                }
                out.push_str(&format!("<|emo_{name}|>"));
            }
            "cue" => {
                if !enable_actions {
                    return err("gesture cue requires enable_actions");
                }
                out.push_str(&format!("<|act_start|>{}<|act_end|>", esc_value(need(part, "raw")?)));
            }
            _ => return err(format!("unknown_reply_part: {kind}")),
        }
    }
    Ok(out)
}

/// memory／event／scene：字串原樣（跳脫），或條目的陣列 `- [id|來源|時間] 文字`
fn data_text(content: Option<&Value>) -> Result<String, RenderError> {
    match content {
        Some(Value::String(s)) => Ok(esc(s)),
        Some(Value::Array(items)) => {
            let mut lines = Vec::with_capacity(items.len());
            for it in items {
                let field = |key: &str, default: &str| get(it, key).map_or_else(|| default.to_string(), esc_value);
                lines.push(format!("- [{}|{}|{}] {}", field("id", "?"), field("source", "unknown"), field("time", "?"), esc_value(need(it, "text")?)));
            }
            Ok(lines.join("\n"))
        }
        _ => err("TypeError: memory／event／scene 的 content 要是字串或條目的陣列"),
    }
}

fn action_text(a: &Value) -> Result<String, RenderError> {
    if let Value::String(s) = a {
        return Ok(esc(s));
    }
    let args = get_truthy(a, "args").and_then(Value::as_object);
    let inner: Vec<String> = args.into_iter().flatten().map(|(k, v)| format!("{}={}", esc(k), esc_value(v))).collect();
    Ok(format!("{}({})", esc_value(need(a, "skill")?), inner.join(",")))
}

pub fn render_system(system: Option<&Value>, o: &RenderOptions) -> Result<String, RenderError> {
    let mut out = String::from("<|im_start|>system\n");
    if let Some(s) = system.filter(|s| !s.is_null()) {
        out.push_str(&content_text(Some(s))?);
        out.push('\n');
    }
    if let Some(persona) = o.persona.as_ref().filter(|p| truthy(p)) {
        out.push_str("[角色]\n");
        for (key, label) in PERSONA_FIELDS {
            if let Some(v) = get_truthy(persona, key) {
                out.push_str(&format!("{label}：{}\n", esc_value(v)));
            }
        }
    }
    if let Some(nick) = o.user_nickname.as_ref().filter(|n| truthy(n)) {
        out.push_str(&format!("[使用者]\n暱稱：{}\n", esc_value(nick)));
    }
    let effort = if o.enable_thinking { effort_label(o.think_effort.as_ref()) } else { None };
    out.push_str(&format!("[模式]\n思考：{}\n", if o.enable_thinking { "開" } else { "關" }));
    if let Some(e) = effort {
        out.push_str(&format!("推理強度：{e}\n"));
    }
    out.push_str(&format!("動作：{}\n", if o.enable_actions { "開" } else { "關" }));
    if o.enable_adult {
        out.push_str("成人內容：開\n");
    }
    if !o.tools.is_empty() {
        out.push_str("工具：開\n");
    }
    if o.enable_actions {
        out.push_str("[可用動作]\n");
        for s in &o.skills {
            let args: Vec<String> = get_truthy(s, "args").and_then(Value::as_array).into_iter().flatten().map(py_str).collect();
            out.push_str(&format!("{}({})", esc_value(need(s, "name")?), esc(&args.join(","))));
            if let Some(d) = get_truthy(s, "desc") {
                out.push_str(&format!("：{}", esc_value(d)));
            }
            out.push('\n');
        }
    }
    if !o.tools.is_empty() {
        out.push_str("[可用工具]\n");
        for t in &o.tools {
            let mut sig = Vec::new();
            for a in get_truthy(t, "args").and_then(Value::as_array).into_iter().flatten() {
                let is_enum = get(a, "kind").and_then(Value::as_str) == Some("enum");
                let kind = match get_truthy(a, "choices").and_then(Value::as_array) {
                    Some(choices) if is_enum => choices.iter().map(py_str).collect::<Vec<_>>().join("|"),
                    _ => get_truthy(a, "kind").map_or_else(|| "bare".to_string(), py_str),
                };
                let required = get(a, "required").map_or(true, truthy);
                sig.push(format!("{}{}:{}", esc_value(need(a, "name")?), if required { "" } else { "?" }, kind));
            }
            out.push_str(&format!("{}({})", esc_value(need(t, "name")?), sig.join(",")));
            if let Some(d) = get_truthy(t, "desc") {
                out.push_str(&format!("：{}", esc_value(d)));
            }
            out.push('\n');
        }
    }
    out.push_str("<|im_end|>\n");
    Ok(out)
}

pub fn render_message(m: &Value, o: &MessageOptions) -> Result<String, RenderError> {
    let role = py_str(need(m, "role")?);
    match role.as_str() {
        "user" => Ok(format!("<|im_start|>user\n{}<|im_end|>\n", content_text(get(m, "content"))?)),
        "memory" | "event" | "scene" => Ok(format!("<|im_start|>{role}\n{}<|im_end|>\n", data_text(get(m, "content"))?)),
        "assistant" => {
            let mut out = String::from("<|im_start|>assistant\n");
            if o.enable_thinking && (!o.drop_history_thinking || o.last) {
                if let Some(r) = get_truthy(m, "reasoning_content") {
                    out.push_str(&format!("<|think_start|>{}<|think_end|>", esc_value(r)));
                }
            }
            // lead=False：這一輪當時沒開動作（逐輪開關）
            if o.enable_actions && o.lead_action && get(m, "lead").map_or(true, truthy) {
                let action = match get_truthy(m, "action") {
                    Some(a) => action_text(a)?,
                    None => "none".to_string(),
                };
                out.push_str(&format!("<|act_start|>{action}<|act_end|>"));
            }
            if let Some(calls) = get_truthy(m, "tool_calls") {
                if !o.has_tools {
                    return err("tool_calls require tools");
                }
                for tc in calls.as_array().into_iter().flatten() {
                    let result = get(tc, "result").map_or_else(String::new, esc_value);
                    out.push_str(&format!("<|tool_call|>{}<|tool_result|>{result}<|tool_end|>", esc_value(need(tc, "raw")?)));
                }
            }
            out.push_str(&reply_text(get(m, "content"), o.enable_actions)?);
            out.push_str("<|im_end|>\n");
            Ok(out)
        }
        "system" => err("system message must be first"),
        "tool" => err("tool results belong in assistant.tool_calls[].result (nslm-chat/1.1)"),
        _ => err(format!("unknown_role: {role}")),
    }
}

pub fn generation_prompt(enable_thinking: bool, enable_actions: bool, lead_action: bool) -> String {
    let prefill = if enable_thinking {
        "<|think_start|>"
    } else if enable_actions && lead_action {
        "<|act_start|>"
    } else {
        ""
    };
    format!("<|im_start|>assistant\n{prefill}")
}

/// 整段渲染（和 `tokenizer.apply_chat_template(..., tokenize=False)` 相同）。
pub fn render_conversation(messages: &[Value], o: &RenderOptions) -> Result<String, RenderError> {
    let (system, msgs) = match messages.first() {
        Some(first) if need(first, "role")?.as_str() == Some("system") => (get(first, "content"), &messages[1..]),
        _ => (None, messages),
    };
    let mut out = render_system(system, o)?;
    for (i, m) in msgs.iter().enumerate() {
        let mo = MessageOptions {
            enable_thinking: o.enable_thinking,
            enable_actions: o.enable_actions,
            lead_action: o.lead_action,
            has_tools: !o.tools.is_empty(),
            last: i + 1 == msgs.len(),
            drop_history_thinking: o.drop_history_thinking,
        };
        out.push_str(&render_message(m, &mo)?);
    }
    if o.add_generation_prompt {
        out.push_str(&generation_prompt(o.enable_thinking, o.enable_actions, o.lead_action));
    }
    Ok(out)
}
