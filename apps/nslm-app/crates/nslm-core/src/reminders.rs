use std::sync::OnceLock;

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::datecalc;
use crate::grammar::{ArgSpec, CallSpec, Kind};
use crate::protocol::{py_str, truthy};

pub const REPEATS: [&str; 4] = ["none", "daily", "weekdays", "weekly"];
pub const DAY_ZH: [&str; 17] = [
    "今天", "明天", "後天", "週一", "週二", "週三", "週四", "週五", "週六", "週日",
    "下週一", "下週二", "下週三", "下週四", "下週五", "下週六", "下週日",
];
pub const PERIOD_ZH: [&str; 2] = ["上午", "下午"];
pub const REPEAT_V3: [&str; 3] = ["每天", "平日", "每週"];
pub const ERR_NEED_HOUR: &str = "錯誤：要有 hour（幾點）";
pub const ERR_DAY_ZH: &str = "錯誤：day 只能是 今天、明天、後天、週一 到 週日、下週一 到 下週日";
pub const ERR_PERIOD_ZH: &str = "錯誤：period 只能是 上午 或 下午";
pub const ERR_REPEAT_ZH: &str = "錯誤：repeat 只能是 每天、平日、每週";
pub const ERR_MIXED: &str = "錯誤：in_minutes、in_hours（幾分鐘、幾小時後）和 hour、day 這些欄位只能用一種";
pub const ERR_AFTER_REPEAT: &str = "錯誤：幾分鐘、幾小時後的提醒只響一次，不能加 repeat";
pub const AFTER_RANGE: &str = "錯誤：幾分鐘、幾小時後要在 1 分鐘到 24 小時之間";
pub const AFTER_BAD: &str = "錯誤：in_minutes、in_hours 要是整數";
pub const MAX_ITEMS: usize = 50;
pub const MAX_TEXT: usize = 60;
pub const NO_REMINDERS: &str = "（沒有提醒）";
pub const DEFAULT_TEXT: &str = "時間到了";
const WK: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];
const SPACE: &str = " \t\r\n\u{3000}";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct When(i64);

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => 28 + i64::from((y % 4 == 0 && y % 100 != 0) || y % 400 == 0),
    }
}

impl When {
    pub fn new(y: i64, mo: i64, d: i64, h: i64, mi: i64) -> Option<When> {
        if !(1..=9999).contains(&y) || !(1..=12).contains(&mo) || d < 1 || d > days_in_month(y, mo) || !(0..=23).contains(&h) || !(0..=59).contains(&mi) {
            return None;
        }
        Some(When(days_from_civil(y, mo, d) * 1440 + h * 60 + mi))
    }
    pub fn parts(self) -> (i64, i64, i64, i64, i64) {
        let (y, m, d) = civil_from_days(self.0.div_euclid(1440));
        let r = self.0.rem_euclid(1440);
        (y, m, d, r / 60, r % 60)
    }
    pub fn weekday(self) -> usize {
        (self.0.div_euclid(1440) + 3).rem_euclid(7) as usize
    }
    pub fn plus_minutes(self, n: i64) -> When {
        When(self.0 + n)
    }
    pub fn plus_days(self, n: i64) -> When {
        When(self.0 + n * 1440)
    }
    pub fn minutes(self) -> i64 {
        self.0
    }
    pub fn midnight(self) -> When {
        When(self.0.div_euclid(1440) * 1440)
    }
}

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("提醒的正規表示式"))
}

pub fn parse_when(s: &str) -> Option<When> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let m = re(&RE, r"^([0-9]{4})-([0-9]{2})-([0-9]{2}) ([0-9]{2}):([0-9]{2})$").captures(s)?;
    let n = |k: usize| m[k].parse::<i64>().unwrap_or(-1);
    When::new(n(1), n(2), n(3), n(4), n(5))
}

pub fn iso(t: When) -> String {
    let (y, mo, d, h, mi) = t.parts();
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}")
}

pub fn fmt_when(t: When) -> String {
    let (_, mo, d, h, mi) = t.parts();
    format!("{mo}/{d}（{}）{h:02}:{mi:02}", WK[t.weekday()])
}

pub fn next_fire(when: When, repeat: &str, now: When) -> Option<When> {
    let step = match repeat {
        "daily" | "weekdays" => 1,
        "weekly" => 7,
        _ => return None,
    };
    let mut t = when;
    loop {
        t = t.plus_days(step);
        if repeat == "weekdays" && t.weekday() >= 5 {
            continue;
        }
        if t > now {
            return Some(t);
        }
    }
}

pub fn first_fire(when: When, repeat: &str, now: When) -> Option<When> {
    if when > now && !(repeat == "weekdays" && when.weekday() >= 5) {
        return Some(when);
    }
    next_fire(when, repeat, now)
}

pub const BAD_WHEN: &str = "錯誤：when 要寫成 YYYY-MM-DD HH:MM，例如 2026-11-25 08:30";
pub const LIST_LIMIT: usize = 5;
pub const TIMER_MIN: i64 = 1;
pub const TIMER_MAX: i64 = 1440;
pub const TIMER_BAD: &str = "錯誤：minutes、hours 要是整數";
pub const TIMER_RANGE: &str = "錯誤：計時要在 1 分鐘到 24 小時之間";
const MINUTES_PER_HOUR: i128 = 60;
const BEYOND_ANY_TIMER: i128 = i64::MAX as i128;

fn timer_amount(value: &Value) -> Result<i128, &'static str> {
    match value {
        Value::Number(num) => match (num.as_i64(), num.as_u64()) {
            (Some(n), _) => Ok(n as i128),
            (None, Some(_)) => Ok(BEYOND_ANY_TIMER),
            (None, None) => Err(TIMER_BAD),
        },
        Value::String(s) => match strip(s, SPACE).parse::<i64>() {
            Ok(n) => Ok(n as i128),
            Err(e) if matches!(e.kind(), std::num::IntErrorKind::PosOverflow) => Ok(BEYOND_ANY_TIMER),
            Err(e) if matches!(e.kind(), std::num::IntErrorKind::NegOverflow) => Ok(-1),
            Err(_) => Err(TIMER_BAD),
        },
        _ => Err(TIMER_BAD),
    }
}

pub fn clean_text(text: &str) -> String {
    let mut out = String::new();
    let mut gap = false;
    for ch in text.chars() {
        if SPACE.contains(ch) {
            gap = true;
            continue;
        }
        if gap && !out.is_empty() {
            out.push(' ');
        }
        gap = false;
        out.push(ch);
    }
    out.chars().take(MAX_TEXT).collect()
}

fn lower(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c }).collect()
}

fn strip<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c| chars.contains(c))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reminder {
    pub id: String,
    pub text: String,
    pub when: String,
    pub repeat: String,
}

impl Reminder {
    fn line(&self) -> String {
        let when = parse_when(&self.when).map(fmt_when).unwrap_or_else(|| self.when.clone());
        let tail = match self.repeat.as_str() {
            "daily" => "（每天）",
            "weekdays" => "（平日）",
            "weekly" => "（每週）",
            _ => "",
        };
        format!("{when} {}{tail}", self.text)
    }
    pub fn to_json(&self) -> Value {
        json!({ "id": self.id, "text": self.text, "when": self.when, "repeat": self.repeat })
    }
}

fn num(id: &str) -> u64 {
    match id.strip_prefix('r') {
        Some(d) if (1..=9).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit()) => d.parse().unwrap_or(0),
        _ => 0,
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Store {
    pub seq: u64,
    pub items: Vec<Reminder>,
}

impl Store {
    pub fn from_json(v: &Value) -> Store {
        let Some(obj) = v.as_object() else { return Store::default() };
        let mut items = Vec::new();
        for it in obj.get("items").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let Some(it) = it.as_object() else { continue };
            let (Some(id), Some(when)) = (it.get("id").and_then(Value::as_str), it.get("when").and_then(Value::as_str)) else { continue };
            if id.is_empty() || parse_when(when).is_none() {
                continue;
            }
            let text = clean_text(it.get("text").and_then(Value::as_str).unwrap_or(""));
            let repeat = it.get("repeat").and_then(Value::as_str).filter(|r| REPEATS.contains(r)).unwrap_or("none");
            items.push(Reminder { id: id.into(), text: if text.is_empty() { DEFAULT_TEXT.into() } else { text }, when: when.into(), repeat: repeat.into() });
        }
        let seq = obj.get("seq").filter(|s| s.is_u64() || s.is_i64()).and_then(Value::as_u64).filter(|&s| s > 0 && s < 1_000_000_000).unwrap_or(0);
        let seq = items.iter().map(|r| num(&r.id)).fold(seq, u64::max);
        Store { seq, items }
    }

    pub fn to_json(&self) -> Value {
        json!({ "seq": self.seq, "items": self.items.iter().map(Reminder::to_json).collect::<Vec<_>>() })
    }

    fn sorted(&self) -> Vec<&Reminder> {
        let mut v: Vec<&Reminder> = self.items.iter().collect();
        v.sort_by(|a, b| (a.when.as_str(), num(&a.id), a.id.as_str()).cmp(&(b.when.as_str(), num(&b.id), b.id.as_str())));
        v
    }

    pub fn add(&mut self, text: &str, when: &str, repeat: &str, now: When) -> String {
        let text = clean_text(text);
        if text.is_empty() {
            return "沒有內容，未設定".into();
        }
        let mut repeat = lower(strip(if repeat.is_empty() { "none" } else { repeat }, SPACE));
        if repeat.is_empty() {
            repeat = "none".into();
        }
        if !REPEATS.contains(&repeat.as_str()) {
            return "錯誤：repeat 只能是 none、daily、weekdays、weekly".into();
        }
        static SHAPE: OnceLock<Regex> = OnceLock::new();
        let w = strip(when, SPACE);
        if !re(&SHAPE, r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}$").is_match(w) {
            return BAD_WHEN.into();
        }
        let Some(t) = parse_when(w) else { return format!("錯誤：沒有 {} 這一天", &w[..10]) };
        let Some(t) = first_fire(t, &repeat, now) else { return format!("錯誤：這個時間已經過了（現在 {}）", fmt_when(now)) };
        let when = iso(t);
        if let Some(r) = self.items.iter().find(|r| r.text == text && r.when == when && r.repeat == repeat) {
            return format!("已經有這個提醒了 {}", r.id);
        }
        if self.items.len() >= MAX_ITEMS {
            return format!("錯誤：提醒太多了（最多 {MAX_ITEMS} 個），先取消幾個");
        }
        self.seq += 1;
        let r = Reminder { id: format!("r{}", self.seq), text, when, repeat };
        let out = format!("已設定 {}：{}", r.id, r.line());
        self.items.push(r);
        out
    }

    pub fn add_fields(&mut self, args: &Map<String, Value>, now: When) -> String {
        let has = |k: &str| match args.get(k) {
            None | Some(Value::Null) => false,
            Some(Value::String(s)) => !s.is_empty(),
            Some(_) => true,
        };
        let raw_text = match args.get("text") {
            Some(v) if truthy(v) => py_str(v),
            _ => String::new(),
        };
        if clean_text(&raw_text).is_empty() {
            return "沒有內容，未設定".into();
        }
        if has("in_minutes") || has("in_hours") {
            if ["hour", "minute", "period", "day", "days", "date"].iter().any(|k| has(k)) {
                return ERR_MIXED.into();
            }
            if has("repeat") {
                return ERR_AFTER_REPEAT.into();
            }
            let none = Value::Null;
            return self.add_after(&raw_text, args.get("in_minutes").unwrap_or(&none), args.get("in_hours").unwrap_or(&none), now);
        }
        if !has("hour") {
            return ERR_NEED_HOUR.into();
        }
        let mut a = Map::new();
        for k in ["days", "date", "hour", "minute"] {
            if has(k) {
                if let Some(v) = args.get(k) {
                    a.insert(k.to_string(), v.clone());
                }
            }
        }
        if has("day") {
            let day_s = py_str(&args["day"]);
            let Some(idx) = DAY_ZH.iter().position(|&d| d == day_s) else {
                return ERR_DAY_ZH.into();
            };
            a.insert("day".to_string(), Value::String(datecalc::DAYS[idx].to_string()));
        }
        if has("period") {
            let period_s = py_str(&args["period"]);
            let Some(idx) = PERIOD_ZH.iter().position(|&p| p == period_s) else {
                return ERR_PERIOD_ZH.into();
            };
            a.insert("period".to_string(), Value::String(datecalc::PERIODS[idx].to_string()));
        }
        let mut repeat = "none";
        if has("repeat") {
            let rep_s = py_str(&args["repeat"]);
            let Some(idx) = REPEAT_V3.iter().position(|&r| r == rep_s) else {
                return ERR_REPEAT_ZH.into();
            };
            repeat = REPEATS[1 + idx];
        }
        let when = datecalc::date_calc(&a, now);
        if when.starts_with("錯誤") {
            return when;
        }
        let when_iso: String = when.chars().take(16).collect();
        self.add(&raw_text, &when_iso, repeat, now)
    }

    pub fn add_after(&mut self, text: &str, minutes: &Value, hours: &Value, now: When) -> String {
        let mut total: i64 = 0;
        for (value, size) in [(hours, MINUTES_PER_HOUR as i64), (minutes, 1)] {
            let n = match value {
                Value::Null => continue,
                Value::String(s) if s.is_empty() => continue,
                Value::Number(n) => match n.as_i64() {
                    Some(n) => n,
                    None => return AFTER_BAD.into(),
                },
                Value::String(s) => match strip(s, SPACE).parse::<i64>() {
                    Ok(n) => n,
                    Err(_) => return AFTER_BAD.into(),
                },
                _ => return AFTER_BAD.into(),
            };
            if n < 0 {
                return AFTER_RANGE.into();
            }
            total = total.saturating_add(n.saturating_mul(size));
        }
        if !(TIMER_MIN..=TIMER_MAX).contains(&total) {
            return AFTER_RANGE.into();
        }
        let t = now.plus_minutes(total + 1);
        self.add(text, &iso(t), "none", now)
    }

    pub fn timer(&mut self, minutes: &Value, hours: &Value, label: &str, now: When) -> String {
        if minutes.is_null() && hours.is_null() {
            return TIMER_BAD.into();
        }
        let mut total: i128 = 0;
        let mut spans: Vec<String> = Vec::new();
        for (value, size, unit) in [(hours, MINUTES_PER_HOUR, "小時"), (minutes, 1, "分鐘")] {
            if value.is_null() {
                continue;
            }
            let n = match timer_amount(value) {
                Ok(n) => n,
                Err(message) => return message.into(),
            };
            if n < 0 {
                return TIMER_RANGE.into();
            }
            if n > 0 {
                spans.push(format!("{n} {unit}"));
            }
            total += n * size;
        }
        if !(TIMER_MIN as i128..=TIMER_MAX as i128).contains(&total) {
            return TIMER_RANGE.into();
        }
        let span = spans.join(" ");
        let name = clean_text(label);
        if self.items.len() >= MAX_ITEMS {
            return format!("錯誤：提醒太多了（最多 {MAX_ITEMS} 個），先取消幾個");
        }
        let t = now.plus_minutes(total as i64 + 1);
        let (_, _, _, h, mi) = t.parts();
        self.seq += 1;
        let id = format!("r{}", self.seq);
        let text = if name.is_empty() { format!("計時 {span}") } else { name.clone() };
        let r = Reminder { id: id.clone(), text, when: iso(t), repeat: "none".into() };
        self.items.push(r);
        if name.is_empty() {
            format!("已開始計時 {id}：{span}，{h:02}:{mi:02} 響")
        } else {
            format!("已開始計時 {id}：{span}（{name}），{h:02}:{mi:02} 響")
        }
    }

    pub fn list_text(&self) -> String {
        let items = self.sorted();
        if items.is_empty() {
            return NO_REMINDERS.into();
        }
        let mut out: Vec<String> = items.iter().take(LIST_LIMIT).map(|r| format!("{} {}", r.id, r.line())).collect();
        if items.len() > LIST_LIMIT {
            out.push(format!("（還有 {} 個）", items.len() - LIST_LIMIT));
        }
        out.join("
")
    }

    pub fn cancel(&mut self, id: &str) -> String {
        let rid = lower(strip(id, SPACE));
        if let Some(k) = self.items.iter().position(|r| r.id == rid) {
            let r = self.items.remove(k);
            return format!("已取消 {}：{}", r.id, r.text);
        }
        format!("錯誤：沒有 {} 這個提醒，先用 remind_list 查編號", if rid.is_empty() { "這個" } else { rid.as_str() })
    }

    pub fn fire(&mut self, now: When) -> Vec<Reminder> {
        let mut fired = Vec::new();
        let mut keep = Vec::new();
        for r in std::mem::take(&mut self.items) {
            match parse_when(&r.when) {
                Some(t) if t <= now => {
                    if let Some(next) = next_fire(t, &r.repeat, now) {
                        keep.push(Reminder { when: iso(next), ..r.clone() });
                    }
                    fired.push(r);
                }
                _ => keep.push(r),
            }
        }
        self.items = keep;
        fired.sort_by(|a, b| (a.when.as_str(), num(&a.id), a.id.as_str()).cmp(&(b.when.as_str(), num(&b.id), b.id.as_str())));
        fired
    }
}

pub fn add_spec_v3() -> CallSpec {
    CallSpec::new(
        "remind_add",
        vec![
            ArgSpec::new("text", Kind::Str).max_len(180),
            ArgSpec::new("hour", Kind::Int),
            ArgSpec::new("minute", Kind::Int).optional(),
            ArgSpec::new("period", Kind::Enum).choices(&PERIOD_ZH).optional(),
            ArgSpec::new("day", Kind::Enum).choices(&DAY_ZH).optional(),
            ArgSpec::new("days", Kind::Int).optional(),
            ArgSpec::new("date", Kind::Bare).max_len(5).optional(),
            ArgSpec::new("repeat", Kind::Enum).choices(&REPEAT_V3).optional(),
        ],
        "設定提醒：hour、minute、period 說幾點；day、days（幾天後）、date（MM-DD）選一個說哪一天",
    )
    .json()
}

pub fn add_spec_v4() -> CallSpec {
    CallSpec::new(
        "remind_add",
        vec![
            ArgSpec::new("text", Kind::Str).max_len(180),
            ArgSpec::new("hour", Kind::Int).optional(),
            ArgSpec::new("minute", Kind::Int).optional(),
            ArgSpec::new("period", Kind::Enum).choices(&PERIOD_ZH).optional(),
            ArgSpec::new("day", Kind::Enum).choices(&DAY_ZH).optional(),
            ArgSpec::new("days", Kind::Int).optional(),
            ArgSpec::new("date", Kind::Bare).max_len(5).optional(),
            ArgSpec::new("repeat", Kind::Enum).choices(&REPEAT_V3).optional(),
            ArgSpec::new("in_minutes", Kind::Int).optional(),
            ArgSpec::new("in_hours", Kind::Int).optional(),
        ],
        "設定提醒：幾點用 hour、minute、period，哪一天用 day、days（幾天後）、date（MM-DD）；幾分鐘、幾小時後用 in_minutes、in_hours",
    )
    .json()
    .one_of(&["hour", "in_minutes", "in_hours"])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &str) -> When {
        parse_when(s).unwrap()
    }

    #[test]
    fn dates_round_trip_and_weekdays() {
        assert_eq!(iso(at("2026-11-25 08:00")), "2026-11-25 08:00");
        assert_eq!(fmt_when(at("2026-11-25 08:00")), "11/25（三）08:00");
        assert_eq!(fmt_when(at("2027-01-03 21:30")), "1/3（日）21:30");
        assert_eq!(iso(at("2028-02-28 23:59").plus_minutes(1)), "2028-02-29 00:00");
        assert_eq!(iso(at("2026-12-31 23:59").plus_minutes(1)), "2027-01-01 00:00");
        assert!(parse_when("2027-02-29 00:00").is_none() && parse_when("2026-11-25 24:00").is_none() && parse_when("2026-11-25 08:00\n").is_none());
    }

    #[test]
    fn tools_speak_the_same_sentences() {
        let now = at("2026-11-24 15:00");
        let mut s = Store::default();
        assert_eq!(s.list_text(), "（沒有提醒）");
        assert_eq!(s.add("開會", "2026-11-25 08:30", "", now), "已設定 r1：11/25（三）08:30 開會");
        assert_eq!(s.add("吃藥", "2026-11-24 09:00", "daily", now), "已設定 r2：11/25（三）09:00 吃藥（每天）");
        assert_eq!(s.add("吃藥", "2026-11-25 09:00", "daily", now), "已經有這個提醒了 r2");
        assert_eq!(s.add("x", "2026-11-24 09:00", "none", now), "錯誤：這個時間已經過了（現在 11/24（二）15:00）");
        assert_eq!(s.add("x", "明天 08:00", "none", now), BAD_WHEN);
        assert_eq!(s.add("x", "2026-02-30 08:00", "none", now), "錯誤：沒有 2026-02-30 這一天");
        assert_eq!(s.cancel(" R1 "), "已取消 r1：開會");
        assert_eq!(s.cancel("r9"), "錯誤：沒有 r9 這個提醒，先用 remind_list 查編號");
        assert_eq!(s.cancel("開會"), "錯誤：沒有 開會 這個提醒，先用 remind_list 查編號");
        let fired = s.fire(at("2026-11-25 09:00"));
        assert_eq!(fired.len(), 1);
        assert_eq!(s.list_text(), "r2 11/26（四）09:00 吃藥（每天）");
        for k in 0..6 {
            s.add(&format!("事{k}"), &format!("2026-11-27 1{k}:00"), "", now);
        }
        assert!(s.list_text().ends_with("
（還有 2 個）"), "{}", s.list_text());
    }
}
