//! nslm-chat/1.1 協定：特殊 token、對話模板、串流解析。
//!
//! 這裡是 Python 版（`src/nslm/protocol/`）的移植，輸出要逐字相同——`tests/parity.rs` 用
//! `scripts/gen_fixtures.py` 產生的標準答案比對。Python 那邊改了，這裡要跟著改並重新產生比對資料。

pub mod parser;
pub mod render;
pub mod tokens;

use serde_json::Value;

/// Python 的真假值（`if x:`）：None、False、0、空字串、空串列、空字典是假。
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map_or(true, |f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python 的 `str(x)`（JSON 來的值）：字串原樣、True／False、None、整數、浮點數。
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                py_float_repr(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        other => other.to_string(),
    }
}

/// Python 的 `repr(float)`：最短可還原的寫法；整數值帶「.0」，指數寫成 e+16、e-07。
fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{f:?}"); // Rust 的 Debug 也是最短可還原：1.0、1.5、1e16、1e-7
    match s.split_once('e') {
        Some((mantissa, exp)) => {
            let (sign, digits) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp),
            };
            let mantissa = mantissa.strip_suffix(".0").unwrap_or(mantissa);
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        None => s,
    }
}

/// Python 的 `str.strip()`：Unicode 空白，另外加上 U+001C–U+001F（Python 算空白，Unicode 的 White_Space 不算）。
pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn python_str_and_truthiness() {
        for (v, s, t) in [
            (json!("abc"), "abc", true),
            (json!(""), "", false),
            (json!(0), "0", false),
            (json!(12), "12", true),
            (json!(-3), "-3", true),
            (json!(1.5), "1.5", true),
            (json!(2.0), "2.0", true),
            (json!(0.0), "0.0", false),
            (json!(1e16), "1e+16", true),
            (json!(1e-7), "1e-07", true),
            (json!(true), "True", true),
            (json!(false), "False", false),
            (json!(null), "None", false),
        ] {
            assert_eq!(py_str(&v), s, "{v}");
            assert_eq!(truthy(&v), t, "{v}");
        }
        assert!(!truthy(&json!([])) && !truthy(&json!({})) && truthy(&json!([0])) && truthy(&json!({"a": 0})));
        assert_eq!(py_strip(" \u{1c}\u{3000}a b\n\u{1f}"), "a b");
    }
}
