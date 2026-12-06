use std::sync::OnceLock;

use regex::{Captures, Regex};

const NUMERAL: &str = "[零〇一二兩三四五六七八九十百千萬]+";
const SPACE: &str = r"[\s\x1c-\x1f]";
const HOURS: [&str; 2] = ["小時", "鐘頭"];
const MEASURES: [&str; 17] = [
    "分鐘", "小時", "鐘頭", "秒鐘", "秒", "元", "塊錢", "塊", "個人", "公里", "公尺", "公分", "公斤", "公克", "公升", "折", "成",
];
const NOT_AFTER_LONE_ONE: [&str; 2] = ["塊", "個人"];
const OPERATOR_SYMBOLS: [(&str, &str); 9] = [
    ("乘以", "*"),
    ("除以", "/"),
    ("加上", "+"),
    ("減掉", "-"),
    ("減去", "-"),
    ("乘", "*"),
    ("除", "/"),
    ("加", "+"),
    ("減", "-"),
];
const SMALLEST_SPOKEN_OPERAND: i64 = 10;
const MINUTES_PER_HOUR: i64 = 60;
const TEN_THOUSAND: i64 = 10_000;
const THOUSAND: i64 = 1_000;
const LONE_ONE: &str = "一";

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn digit(c: char) -> Option<i64> {
    match c {
        '零' | '〇' => Some(0),
        '一' => Some(1),
        '二' | '兩' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

fn small_unit(c: char) -> Option<i64> {
    match c {
        '十' => Some(10),
        '百' => Some(100),
        '千' => Some(1000),
        _ => None,
    }
}

fn below_ten_thousand(text: &str) -> Option<i64> {
    let chars: Vec<char> = text.chars().collect();
    let mut total = 0i64;
    let mut pending: Option<i64> = None;
    let mut last_unit = 0i64;
    for &c in &chars {
        if let Some(d) = digit(c) {
            if !matches!(pending, None | Some(0)) {
                return None;
            }
            pending = Some(d);
        } else if let Some(unit) = small_unit(c) {
            if (last_unit != 0 && unit >= last_unit) || pending == Some(0) {
                return None;
            }
            total += pending.unwrap_or(1) * unit;
            pending = None;
            last_unit = unit;
        } else {
            return None;
        }
    }
    let Some(d) = pending else {
        return Some(total);
    };
    let colloquial_tail = last_unit > 10 && chars.len() >= 2 && small_unit(chars[chars.len() - 2]).is_some();
    Some(total + if colloquial_tail { d * last_unit / 10 } else { d })
}

pub fn parse_numeral(text: &str) -> Option<i64> {
    if text.is_empty() || text.matches('萬').count() > 1 {
        return None;
    }
    let Some((head, tail)) = text.split_once('萬') else {
        return below_ten_thousand(text);
    };
    if head.is_empty() {
        return None;
    }
    let high = below_ten_thousand(head)?;
    let mut tail_chars = tail.chars();
    let first = tail_chars.next();
    let second = tail_chars.next();
    if let (Some(only), None) = (first, second) {
        if let Some(d) = digit(only) {
            return Some(high * TEN_THOUSAND + d * THOUSAND);
        }
    }
    let low = if tail.is_empty() { 0 } else { below_ten_thousand(tail)? };
    Some(high * TEN_THOUSAND + low)
}

fn compiled(cell: &'static OnceLock<Regex>, pattern: impl FnOnce() -> String) -> &'static Regex {
    cell.get_or_init(|| Regex::new(&pattern()).expect("numerals pattern"))
}

fn numeral_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, || NUMERAL.to_string())
}

fn half_hour_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, || format!("(?:({NUMERAL}|[0-9]{{1,9}}){SPACE}*個)?半個?(?:{})", HOURS.join("|")))
}

fn percent_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, || format!("百分之({NUMERAL})"))
}

fn measured_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, || format!("({NUMERAL})(?:個({})|{SPACE}*({}))", HOURS.join("|"), MEASURES.join("|")))
}

fn operator_words() -> String {
    OPERATOR_SYMBOLS.map(|(word, _)| word).join("|")
}

fn operator_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, operator_words)
}

fn arithmetic_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, || {
        let operand = format!(r"(?:{NUMERAL}|\d+(?:\.\d+)?)");
        format!("{operand}(?:{SPACE}*(?:{}){SPACE}*{operand})+", operator_words())
    })
}

fn any_digit_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, || r"\d".to_string())
}

fn space_run_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    compiled(&CELL, || format!("{SPACE}+"))
}

fn lead(source: &str, start: usize) -> &'static str {
    match source[..start].chars().next_back() {
        None => "",
        Some(c) if py_isspace(c) => "",
        Some(_) => " ",
    }
}

fn half_hours(text: &str) -> String {
    half_hour_re()
        .replace_all(text, |m: &Captures| {
            let whole = m.get(0).expect("match");
            let hours = match m.get(1) {
                None => Some(0),
                Some(g) if g.as_str().bytes().all(|b| b.is_ascii_digit()) => g.as_str().parse::<i64>().ok(),
                Some(g) => parse_numeral(g.as_str()),
            };
            match hours {
                None => whole.as_str().to_string(),
                Some(h) => format!("{}{} 分鐘", lead(text, whole.start()), h * MINUTES_PER_HOUR + MINUTES_PER_HOUR / 2),
            }
        })
        .into_owned()
}

fn percents(text: &str) -> String {
    percent_re()
        .replace_all(text, |m: &Captures| {
            let whole = m.get(0).expect("match");
            match parse_numeral(&m[1]) {
                None => whole.as_str().to_string(),
                Some(value) => format!("{}{}%", lead(text, whole.start()), value),
            }
        })
        .into_owned()
}

fn measures(text: &str) -> String {
    measured_re()
        .replace_all(text, |m: &Captures| {
            let whole = m.get(0).expect("match");
            let numeral = &m[1];
            let measure = m.get(2).or_else(|| m.get(3)).expect("measure").as_str();
            match parse_numeral(numeral) {
                Some(value) if !(numeral == LONE_ONE && NOT_AFTER_LONE_ONE.contains(&measure)) => {
                    format!("{}{} {}", lead(text, whole.start()), value, measure)
                }
                _ => whole.as_str().to_string(),
            }
        })
        .into_owned()
}

fn arithmetic(text: &str) -> String {
    arithmetic_re()
        .replace_all(text, |m: &Captures| {
            let whole = m.get(0).expect("match");
            let source = whole.as_str();
            let values: Vec<Option<i64>> = numeral_re().find_iter(source).map(|n| parse_numeral(n.as_str())).collect();
            let spoken_only = !any_digit_re().is_match(source);
            let largest = values.iter().flatten().max().copied();
            let unreadable = values.is_empty() || values.iter().any(Option::is_none);
            if unreadable || (spoken_only && largest < Some(SMALLEST_SPOKEN_OPERAND)) {
                return source.to_string();
            }
            let swapped = numeral_re().replace_all(source, |n: &Captures| {
                format!(" {} ", parse_numeral(&n[0]).expect("checked above"))
            });
            let collapsed = space_run_re().replace_all(&swapped, " ");
            let followed_by_text = text[whole.end()..].chars().next().is_some_and(|c| !py_isspace(c));
            format!(
                "{}{}{}",
                lead(text, whole.start()),
                collapsed.trim_matches(py_isspace),
                if followed_by_text { " " } else { "" }
            )
        })
        .into_owned()
}

pub fn spoken_to_symbols(expr: &str) -> String {
    let symbols = operator_re().replace_all(expr, |m: &Captures| {
        OPERATOR_SYMBOLS.iter().find(|(word, _)| *word == &m[0]).map_or_else(|| m[0].to_string(), |(_, symbol)| (*symbol).to_string())
    });
    numeral_re()
        .replace_all(&symbols, |m: &Captures| parse_numeral(&m[0]).map_or_else(|| m[0].to_string(), |value| value.to_string()))
        .into_owned()
}

pub fn normalize_numbers(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    arithmetic(&measures(&percents(&half_hours(text)))).trim_end_matches(py_isspace).to_string()
}
