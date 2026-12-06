from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, Optional

_WK = "一二三四五六日"
_WD = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
DAYS = ("today", "tomorrow", "after_tomorrow") + _WD + tuple("next_" + w for w in _WD)
PERIODS = ("am", "pm")
ERR_ONE_DAY = "錯誤：day、days、date 只能給一個"
ERR_DAY = "錯誤：day 只能是 today、tomorrow、after_tomorrow、mon 到 sun、next_mon 到 next_sun"
ERR_DAYS = "錯誤：days 要是 1 到 366 的整數"
ERR_DATE = "錯誤：date 要寫成 MM-DD，例如 12-05"
ERR_HOUR = "錯誤：hour 要是 0 到 23 的整數"
ERR_MINUTE = "錯誤：minute 要是 0 到 59 的整數"
ERR_PERIOD = "錯誤：period 只能是 am 或 pm"
ERR_PERIOD_HOUR = "錯誤：有 period 的時候 hour 要在 1 到 12 之間"
ERR_MINUTE_ONLY = "錯誤：有 minute 就要有 hour"
ERR_NOTHING = "錯誤：至少要給 day、days、date 或 hour 其中一個"


def _int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    s = str(v)
    if s.isascii() and s.lstrip("-").isdigit() and len(s) <= 6:
        return int(s)
    return None


def _fmt(t: _dt.datetime, with_time: bool) -> str:
    d = f"{t.year:04d}-{t.month:02d}-{t.day:02d}"
    return f"{d} {t.hour:02d}:{t.minute:02d}（星期{_WK[t.weekday()]}）" if with_time else f"{d}（星期{_WK[t.weekday()]}）"


def date_calc(args: Dict[str, Any], now: _dt.datetime) -> str:
    now = now.replace(second=0, microsecond=0)
    today = _dt.datetime(now.year, now.month, now.day)
    has = lambda k: args.get(k) is not None and args.get(k) != ""
    if sum(has(k) for k in ("day", "days", "date")) > 1:
        return ERR_ONE_DAY
    if not any(has(k) for k in ("day", "days", "date", "hour")):
        return ERR_MINUTE_ONLY if has("minute") else ERR_NOTHING

    h = mi = None
    amb = False
    if has("hour"):
        h = _int(args["hour"])
        if h is None or not 0 <= h <= 23:
            return ERR_HOUR
        mi = 0
        if has("minute"):
            mi = _int(args["minute"])
            if mi is None or not 0 <= mi <= 59:
                return ERR_MINUTE
        if has("period"):
            p = str(args["period"])
            if p not in PERIODS:
                return ERR_PERIOD
            if not 1 <= h <= 12:
                return ERR_PERIOD_HOUR
            h = h % 12 + (12 if p == "pm" else 0)
        else:
            amb = 1 <= h <= 12
    elif has("minute"):
        return ERR_MINUTE_ONLY
    elif has("period"):
        return ERR_PERIOD_HOUR

    def at(day: _dt.datetime, hour: int) -> _dt.datetime:
        return day + _dt.timedelta(hours=hour, minutes=mi or 0)

    if not any(has(k) for k in ("day", "days", "date")):
        hours = [h % 12, h % 12 + 12] if amb else [h]
        cands = [at(today + _dt.timedelta(days=d), x) for d in (0, 1) for x in hours]
        return _fmt(min(c for c in cands if c > now), True)

    fixed = True
    weekday_word = False
    if has("day"):
        word = str(args["day"])
        if word not in DAYS:
            return ERR_DAY
        if word in ("today", "tomorrow", "after_tomorrow"):
            day = today + _dt.timedelta(days=("today", "tomorrow", "after_tomorrow").index(word))
        elif word.startswith("next_"):
            day = today + _dt.timedelta(days=7 - today.weekday() + _WD.index(word[5:]))
        else:
            day = today + _dt.timedelta(days=(_WD.index(word) - today.weekday()) % 7)
            fixed, weekday_word = False, True
    elif has("days"):
        n = _int(args["days"])
        if n is None or not 1 <= n <= 366:
            return ERR_DAYS
        day = today + _dt.timedelta(days=n)
    else:
        s = str(args["date"])
        if len(s) != 5 or s[2] != "-" or not (s[:2] + s[3:]).isascii() or not (s[:2] + s[3:]).isdigit():
            return ERR_DATE
        mo, d = int(s[:2]), int(s[3:])
        try:
            day = _dt.datetime(now.year, mo, d)
        except ValueError:
            day = None
        if day is not None and day < today:
            try:
                day = _dt.datetime(now.year + 1, mo, d)
            except ValueError:
                day = None
        if day is None:
            for y in range(now.year, now.year + 5):
                try:
                    cand = _dt.datetime(y, mo, d)
                except ValueError:
                    continue
                if cand >= today:
                    day = cand
                    break
            if day is None:
                return f"錯誤：沒有 {s} 這一天"
    if h is None:
        return _fmt(day, False)

    if amb and has("day") and str(args["day"]) == "today":
        later = [x for x in (h % 12, h % 12 + 12) if at(today, x) > now]
        if not later:
            return f"錯誤：這個時間已經過了（現在 {now.hour:02d}:{now.minute:02d}）"
        h, amb = later[0], False
    if amb and 1 <= h <= 6:
        h += 12
    t = at(day, h)
    if weekday_word and t <= now:
        t = t + _dt.timedelta(days=7)
    if t <= now and fixed:
        return f"錯誤：這個時間已經過了（現在 {now.hour:02d}:{now.minute:02d}）"
    return _fmt(t, True)


DAY_ZH = ("今天", "明天", "後天", "週一", "週二", "週三", "週四", "週五", "週六", "週日",
          "下週一", "下週二", "下週三", "下週四", "下週五", "下週六", "下週日")
PERIOD_ZH = ("上午", "下午")


def date_calc_any(args: Dict[str, Any], now: _dt.datetime) -> str:
    a = dict(args)
    zh = False
    if str(a.get("day") or "") in DAY_ZH:
        a["day"], zh = DAYS[DAY_ZH.index(str(a["day"]))], True
    if str(a.get("period") or "") in PERIOD_ZH:
        a["period"], zh = PERIODS[PERIOD_ZH.index(str(a["period"]))], True
    zh = zh or not (a.get("day") or a.get("period"))
    out = date_calc(a, now)
    if not zh or out.startswith("錯誤"):
        return out
    try:
        target = _dt.date(int(out[0:4]), int(out[5:7]), int(out[8:10]))
    except ValueError:
        return out
    n = (target - now.date()).days
    return out + ("，就是今天" if n == 0 else f"，還有 {n} 天" if n > 0 else f"，已經過了 {-n} 天")


def tool_spec_zh():
    from nslm.protocol.calls import ArgSpec, CallSpec

    return CallSpec("date_calc", (ArgSpec("day", "enum", choices=DAY_ZH, required=False), ArgSpec("days", "int", required=False),
                                  ArgSpec("date", "bare", max_len=5, required=False), ArgSpec("hour", "int", required=False),
                                  ArgSpec("minute", "int", required=False), ArgSpec("period", "enum", choices=PERIOD_ZH, required=False)),
                    desc="算某一天是幾月幾日星期幾、還有幾天：day 或 days 或 date 選一個說哪一天，hour、minute、period 說幾點", json=True)


def tool_spec():
    from nslm.protocol.calls import ArgSpec, CallSpec

    return CallSpec("date_calc", (ArgSpec("day", "enum", choices=DAYS, required=False), ArgSpec("days", "int", required=False),
                                  ArgSpec("date", "bare", max_len=5, required=False), ArgSpec("hour", "int", required=False),
                                  ArgSpec("minute", "int", required=False), ArgSpec("period", "enum", choices=PERIODS, required=False)),
                    desc="算出日期與時間：day 或 days 或 date 選一個說哪一天，hour、minute、period 說幾點", json=True)
