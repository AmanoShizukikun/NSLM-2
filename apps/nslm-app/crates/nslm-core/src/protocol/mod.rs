pub mod parser;
pub mod render;
pub mod tokens;

use serde_json::Value;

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

fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{f:?}");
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
