use serde_json::{Map, Value};

use crate::reminders::When;

const WK: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];
const WD: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];

pub const DAYS: [&str; 17] = [
    "today",
    "tomorrow",
    "after_tomorrow",
    "mon",
    "tue",
    "wed",
    "thu",
    "fri",
    "sat",
    "sun",
    "next_mon",
    "next_tue",
    "next_wed",
    "next_thu",
    "next_fri",
    "next_sat",
    "next_sun",
];

pub const PERIODS: [&str; 2] = ["am", "pm"];

pub const ERR_ONE_DAY: &str = "錯誤：day、days、date 只能給一個";
pub const ERR_DAY: &str = "錯誤：day 只能是 today、tomorrow、after_tomorrow、mon 到 sun、next_mon 到 next_sun";
pub const ERR_DAYS: &str = "錯誤：days 要是 1 到 366 的整數";
pub const ERR_DATE: &str = "錯誤：date 要寫成 MM-DD，例如 12-05";
pub const ERR_HOUR: &str = "錯誤：hour 要是 0 到 23 的整數";
pub const ERR_MINUTE: &str = "錯誤：minute 要是 0 到 59 的整數";
pub const ERR_PERIOD: &str = "錯誤：period 只能是 am 或 pm";
pub const ERR_PERIOD_HOUR: &str = "錯誤：有 period 的時候 hour 要在 1 到 12 之間";
pub const ERR_MINUTE_ONLY: &str = "錯誤：有 minute 就要有 hour";
pub const ERR_NOTHING: &str = "錯誤：至少要給 day、days、date 或 hour 其中一個";

fn has(args: &Map<String, Value>, key: &str) -> bool {
    match args.get(key) {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

fn parse_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64(),
        Value::String(s) if s.is_ascii() && s.len() <= 6 => {
            let digits = s.strip_prefix('-').unwrap_or(s.as_str());
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                s.parse::<i64>().ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn fmt(t: When, with_time: bool) -> String {
    let (y, mo, d, h, mi) = t.parts();
    let wk = WK[t.weekday()];
    if with_time {
        format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}（星期{wk}）")
    } else {
        format!("{y:04}-{mo:02}-{d:02}（星期{wk}）")
    }
}

fn at(day: When, hour: i64, minute: i64) -> When {
    day.plus_minutes(hour * 60 + minute)
}

pub fn date_calc(args: &Map<String, Value>, now: When) -> String {
    let today = now.midnight();
    let (now_year, _, _, now_hour, now_minute) = now.parts();

    let has_day = has(args, "day");
    let has_days = has(args, "days");
    let has_date = has(args, "date");
    let has_hour = has(args, "hour");
    let has_minute = has(args, "minute");
    let has_period = has(args, "period");

    let day_spec_count = usize::from(has_day) + usize::from(has_days) + usize::from(has_date);
    if day_spec_count > 1 {
        return ERR_ONE_DAY.into();
    }
    if day_spec_count == 0 && !has_hour {
        return if has_minute { ERR_MINUTE_ONLY } else { ERR_NOTHING }.into();
    }

    let mut hour: Option<i64> = None;
    let mut minute: i64 = 0;
    let mut amb = false;
    if has_hour {
        let Some(mut h) = args.get("hour").and_then(parse_int).filter(|h| (0..=23).contains(h)) else {
            return ERR_HOUR.into();
        };
        if has_minute {
            let Some(mi) = args.get("minute").and_then(parse_int).filter(|m| (0..=59).contains(m)) else {
                return ERR_MINUTE.into();
            };
            minute = mi;
        }
        if has_period {
            let p = args.get("period").and_then(Value::as_str).unwrap_or("");
            if !PERIODS.contains(&p) {
                return ERR_PERIOD.into();
            }
            if !(1..=12).contains(&h) {
                return ERR_PERIOD_HOUR.into();
            }
            h = h % 12 + if p == "pm" { 12 } else { 0 };
        } else {
            amb = (1..=12).contains(&h);
        }
        hour = Some(h);
    } else if has_minute {
        return ERR_MINUTE_ONLY.into();
    } else if has_period {
        return ERR_PERIOD_HOUR.into();
    }

    if day_spec_count == 0 {
        let h = hour.expect("前面已確認有 hour");
        let pair = [h % 12, h % 12 + 12];
        let single = [h];
        let hours: &[i64] = if amb { &pair } else { &single };
        let mut best: Option<When> = None;
        for d in [0i64, 1] {
            let base = today.plus_days(d);
            for &x in hours {
                let cand = at(base, x, minute);
                if cand > now && best.is_none_or(|cur| cand < cur) {
                    best = Some(cand);
                }
            }
        }
        let chosen = best.unwrap_or_else(|| at(today.plus_days(1), hours[0], minute));
        return fmt(chosen, true);
    }

    let mut fixed = true;
    let mut weekday_word = false;
    let day = if has_day {
        let word = args.get("day").and_then(Value::as_str).unwrap_or("");
        if !DAYS.contains(&word) {
            return ERR_DAY.into();
        }
        match word {
            "today" => today,
            "tomorrow" => today.plus_days(1),
            "after_tomorrow" => today.plus_days(2),
            _ => {
                if let Some(wd) = word.strip_prefix("next_") {
                    let idx = WD.iter().position(|&w| w == wd).expect("word 已在 DAYS 中") as i64;
                    today.plus_days(7 - today.weekday() as i64 + idx)
                } else {
                    let idx = WD.iter().position(|&w| w == word).expect("word 已在 DAYS 中") as i64;
                    fixed = false;
                    weekday_word = true;
                    today.plus_days((idx - today.weekday() as i64).rem_euclid(7))
                }
            }
        }
    } else if has_days {
        let Some(n) = args.get("days").and_then(parse_int).filter(|n| (1..=366).contains(n)) else {
            return ERR_DAYS.into();
        };
        today.plus_days(n)
    } else {
        let s = args.get("date").and_then(Value::as_str).unwrap_or("");
        let b = s.as_bytes();
        if b.len() != 5
            || b[2] != b'-'
            || !b[0].is_ascii_digit()
            || !b[1].is_ascii_digit()
            || !b[3].is_ascii_digit()
            || !b[4].is_ascii_digit()
        {
            return ERR_DATE.into();
        }
        let mo = i64::from(b[0] - b'0') * 10 + i64::from(b[1] - b'0');
        let d = i64::from(b[3] - b'0') * 10 + i64::from(b[4] - b'0');
        let mut cand = When::new(now_year, mo, d, 0, 0);
        if cand.is_some_and(|dt| dt < today) {
            cand = When::new(now_year + 1, mo, d, 0, 0);
        }
        if cand.is_none() {
            for y in now_year..now_year + 5 {
                if let Some(dt) = When::new(y, mo, d, 0, 0) {
                    if dt >= today {
                        cand = Some(dt);
                        break;
                    }
                }
            }
        }
        let Some(dt) = cand else {
            return format!("錯誤：沒有 {s} 這一天");
        };
        dt
    };

    let Some(mut h) = hour else {
        return fmt(day, false);
    };

    if amb && has_day && args.get("day").and_then(Value::as_str) == Some("today") {
        let later = [h % 12, h % 12 + 12].into_iter().find(|&x| at(today, x, minute) > now);
        let Some(x) = later else {
            return format!("錯誤：這個時間已經過了（現在 {now_hour:02}:{now_minute:02}）");
        };
        h = x;
        amb = false;
    }
    if amb && (1..=6).contains(&h) {
        h += 12;
    }
    let mut t = at(day, h, minute);
    if weekday_word && t <= now {
        t = t.plus_days(7);
    }
    if t <= now && fixed {
        return format!("錯誤：這個時間已經過了（現在 {now_hour:02}:{now_minute:02}）");
    }
    fmt(t, true)
}
pub fn date_calc_any(args: &Map<String, Value>, now: When) -> String {
    let mut args = args.clone();
    let mut zh = !["day", "period"].iter().any(|k| args.get(*k).is_some_and(crate::protocol::truthy));
    for (key, cn, en) in
        [("day", &crate::reminders::DAY_ZH[..], &DAYS[..]), ("period", &crate::reminders::PERIOD_ZH[..], &PERIODS[..])]
    {
        if let Some(i) = args.get(key).and_then(Value::as_str).and_then(|v| cn.iter().position(|s| *s == v)) {
            args.insert(key.into(), Value::String(en[i].into()));
            zh = true;
        }
    }
    let out = date_calc(&args, now);
    if !zh {
        return out;
    }
    let Some(day) = out.get(..10).and_then(|d| crate::reminders::parse_when(&format!("{d} 00:00"))) else { return out };
    let n = day.minutes().div_euclid(1440) - now.minutes().div_euclid(1440);
    match n {
        0 => out + "，就是今天",
        n if n > 0 => format!("{out}，還有 {n} 天"),
        _ => format!("{out}，已經過了 {} 天", -n),
    }
}
pub fn tool_spec_zh() -> crate::grammar::CallSpec {
    use crate::grammar::{ArgSpec, CallSpec, Kind};
    CallSpec::new(
        "date_calc",
        vec![
            ArgSpec::new("day", Kind::Enum).choices(&crate::reminders::DAY_ZH).optional(),
            ArgSpec::new("days", Kind::Int).optional(),
            ArgSpec::new("date", Kind::Bare).max_len(5).optional(),
            ArgSpec::new("hour", Kind::Int).optional(),
            ArgSpec::new("minute", Kind::Int).optional(),
            ArgSpec::new("period", Kind::Enum).choices(&crate::reminders::PERIOD_ZH).optional(),
        ],
        "算某一天是幾月幾日星期幾、還有幾天：day 或 days 或 date 選一個說哪一天，hour、minute、period 說幾點",
    )
    .json()
}
