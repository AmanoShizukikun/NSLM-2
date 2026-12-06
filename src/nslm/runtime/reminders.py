from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

REPEATS = ("none", "daily", "weekdays", "weekly")
REPEAT_ZH = {"daily": "每天", "weekdays": "平日", "weekly": "每週"}
DAY_ZH = ("今天", "明天", "後天", "週一", "週二", "週三", "週四", "週五", "週六", "週日",
          "下週一", "下週二", "下週三", "下週四", "下週五", "下週六", "下週日")
PERIOD_ZH = ("上午", "下午")
REPEAT_V3 = ("每天", "平日", "每週")
ERR_NEED_HOUR = "錯誤：要有 hour（幾點）"
ERR_DAY_ZH = "錯誤：day 只能是 今天、明天、後天、週一 到 週日、下週一 到 下週日"
ERR_PERIOD_ZH = "錯誤：period 只能是 上午 或 下午"
ERR_REPEAT_ZH = "錯誤：repeat 只能是 每天、平日、每週"
MAX_ITEMS = 50
MAX_TEXT = 60
NO_REMINDERS = "（沒有提醒）"
DEFAULT_TEXT = "時間到了"
LIST_LIMIT = 5
BAD_WHEN = "錯誤：when 要寫成 YYYY-MM-DD HH:MM，例如 2026-11-25 08:30"
TIMER_MIN, TIMER_MAX = 1, 1440
TIMER_BAD = "錯誤：minutes、hours 要是整數"
TIMER_RANGE = "錯誤：計時要在 1 分鐘到 24 小時之間"
ERR_MIXED = "錯誤：in_minutes、in_hours（幾分鐘、幾小時後）和 hour、day 這些欄位只能用一種"
ERR_AFTER_REPEAT = "錯誤：幾分鐘、幾小時後的提醒只響一次，不能加 repeat"
AFTER_RANGE = "錯誤：幾分鐘、幾小時後要在 1 分鐘到 24 小時之間"
AFTER_BAD = "錯誤：in_minutes、in_hours 要是整數"
_WK = "一二三四五六日"
_SPACE = " \t\r\n　"
_WHEN_RE = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2}) ([0-9]{2}):([0-9]{2})")


def parse_when(s: Any) -> Optional[_dt.datetime]:
    m = _WHEN_RE.fullmatch(str(s or ""))
    if not m:
        return None
    y, mo, d, h, mi = (int(x) for x in m.groups())
    if not (1 <= mo <= 12 and h <= 23 and mi <= 59 and y >= 1):
        return None
    try:
        return _dt.datetime(y, mo, d, h, mi)
    except ValueError:
        return None


def iso(t: _dt.datetime) -> str:
    return f"{t.year:04d}-{t.month:02d}-{t.day:02d} {t.hour:02d}:{t.minute:02d}"


def fmt_when(t: _dt.datetime) -> str:
    return f"{t.month}/{t.day}（{_WK[t.weekday()]}）{t.hour:02d}:{t.minute:02d}"


def next_fire(when: _dt.datetime, repeat: str, now: _dt.datetime) -> Optional[_dt.datetime]:
    if repeat not in ("daily", "weekdays", "weekly"):
        return None
    step = _dt.timedelta(days=7 if repeat == "weekly" else 1)
    t = when
    while True:
        t = t + step
        if repeat == "weekdays" and t.weekday() >= 5:
            continue
        if t > now:
            return t


def first_fire(when: _dt.datetime, repeat: str, now: _dt.datetime) -> Optional[_dt.datetime]:
    if when > now and not (repeat == "weekdays" and when.weekday() >= 5):
        return when
    return next_fire(when, repeat, now)


def clean_text(text: Any) -> str:
    out, gap = [], False
    for ch in str(text or ""):
        if ch in _SPACE:
            gap = True
            continue
        if gap and out:
            out.append(" ")
        gap = False
        out.append(ch)
    return "".join(out)[:MAX_TEXT]


@dataclass
class Reminder:
    id: str
    text: str
    when: str
    repeat: str = "none"

    def line(self) -> str:
        t = parse_when(self.when)
        tail = f"（{REPEAT_ZH[self.repeat]}）" if self.repeat in REPEAT_ZH else ""
        return f"{fmt_when(t) if t else self.when} {self.text}{tail}"

    def to_json(self) -> Dict[str, str]:
        return {"id": self.id, "text": self.text, "when": self.when, "repeat": self.repeat}


def _num(rid: str) -> int:
    d = rid[1:]
    return int(d) if rid[:1] == "r" and 1 <= len(d) <= 9 and d.isascii() and d.isdigit() else 0


def _lower(s: str) -> str:
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


class ReminderStore:
    def __init__(self, items: Optional[List[Reminder]] = None, seq: int = 0) -> None:
        self.items: List[Reminder] = list(items or [])
        self.seq = max([seq] + [_num(r.id) for r in self.items])

    @classmethod
    def from_json(cls, obj: Any) -> "ReminderStore":
        if not isinstance(obj, dict):
            return cls()
        items = []
        raw = obj.get("items")
        for it in raw if isinstance(raw, list) else []:
            if not isinstance(it, dict):
                continue
            rid, when, text, rep = it.get("id"), it.get("when"), it.get("text"), it.get("repeat")
            if not (isinstance(rid, str) and rid and isinstance(when, str) and parse_when(when)):
                continue
            items.append(Reminder(rid, clean_text(text if isinstance(text, str) else "") or DEFAULT_TEXT, when,
                                  rep if isinstance(rep, str) and rep in REPEATS else "none"))
        seq = obj.get("seq")
        return cls(items, seq if isinstance(seq, int) and not isinstance(seq, bool) and 0 < seq < 10 ** 9 else 0)

    def to_json(self) -> Dict[str, Any]:
        return {"seq": self.seq, "items": [r.to_json() for r in self.items]}

    def sorted(self) -> List[Reminder]:
        return sorted(self.items, key=lambda r: (r.when, _num(r.id), r.id))

    def add(self, text: Any, when: Any, repeat: Any, now: _dt.datetime) -> str:
        text = clean_text(text)
        if not text:
            return "沒有內容，未設定"
        repeat = _lower(str(repeat or "none").strip(_SPACE)) or "none"
        if repeat not in REPEATS:
            return "錯誤：repeat 只能是 none、daily、weekdays、weekly"
        w = str(when or "").strip(_SPACE)
        if not _WHEN_RE.fullmatch(w):
            return BAD_WHEN
        t = parse_when(w)
        if t is None:
            return f"錯誤：沒有 {w[:10]} 這一天"
        t = first_fire(t, repeat, now)
        if t is None:
            return f"錯誤：這個時間已經過了（現在 {fmt_when(now)}）"
        for r in self.items:
            if r.text == text and r.when == iso(t) and r.repeat == repeat:
                return f"已經有這個提醒了 {r.id}"
        if len(self.items) >= MAX_ITEMS:
            return f"錯誤：提醒太多了（最多 {MAX_ITEMS} 個），先取消幾個"
        self.seq += 1
        r = Reminder(f"r{self.seq}", text, iso(t), repeat)
        self.items.append(r)
        return f"已設定 {r.id}：{r.line()}"

    def add_fields(self, args: Dict[str, Any], now: _dt.datetime) -> str:
        from .datecalc import DAYS, PERIODS, date_calc

        has = lambda k: args.get(k) is not None and args.get(k) != ""
        if not clean_text(args.get("text")):
            return "沒有內容，未設定"
        if has("in_minutes") or has("in_hours"):
            if any(has(k) for k in ("hour", "minute", "period", "day", "days", "date")):
                return ERR_MIXED
            if has("repeat"):
                return ERR_AFTER_REPEAT
            return self.add_after(args.get("text"), args.get("in_minutes"), args.get("in_hours"), now)
        if not has("hour"):
            return ERR_NEED_HOUR
        a: Dict[str, Any] = {k: args[k] for k in ("days", "date", "hour", "minute") if has(k)}
        if has("day"):
            if str(args["day"]) not in DAY_ZH:
                return ERR_DAY_ZH
            a["day"] = DAYS[DAY_ZH.index(str(args["day"]))]
        if has("period"):
            if str(args["period"]) not in PERIOD_ZH:
                return ERR_PERIOD_ZH
            a["period"] = PERIODS[PERIOD_ZH.index(str(args["period"]))]
        repeat = "none"
        if has("repeat"):
            if str(args["repeat"]) not in REPEAT_V3:
                return ERR_REPEAT_ZH
            repeat = REPEATS[1 + REPEAT_V3.index(str(args["repeat"]))]
        when = date_calc(a, now)
        if when.startswith("錯誤"):
            return when
        return self.add(args.get("text"), when[:16], repeat, now)

    def add_after(self, text: Any, minutes: Any, hours: Any, now: _dt.datetime) -> str:
        total = 0
        for value, size in ((hours, 60), (minutes, 1)):
            if value is None or value == "":
                continue
            if isinstance(value, bool):
                return AFTER_BAD
            try:
                n = int(str(value).strip(_SPACE))
            except ValueError:
                return AFTER_BAD
            if n < 0:
                return AFTER_RANGE
            total += n * size
        if not TIMER_MIN <= total <= TIMER_MAX:
            return AFTER_RANGE
        t = now.replace(second=0, microsecond=0) + _dt.timedelta(minutes=total + 1)
        return self.add(text, iso(t)[:16], "none", now)

    def timer(self, minutes: Any, label: Any, now: _dt.datetime, hours: Any = None) -> str:
        if minutes is None and hours is None:
            return TIMER_BAD
        total, spans = 0, []
        for value, size, unit in ((hours, 60, "小時"), (minutes, 1, "分鐘")):
            if value is None:
                continue
            if isinstance(value, bool):
                return TIMER_BAD
            try:
                n = int(str(value).strip(_SPACE))
            except ValueError:
                return TIMER_BAD
            if n < 0:
                return TIMER_RANGE
            if n:
                spans.append(f"{n} {unit}")
            total += n * size
        if not TIMER_MIN <= total <= TIMER_MAX:
            return TIMER_RANGE
        span = " ".join(spans)
        name = clean_text(label)
        if len(self.items) >= MAX_ITEMS:
            return f"錯誤：提醒太多了（最多 {MAX_ITEMS} 個），先取消幾個"
        t = now.replace(second=0, microsecond=0) + _dt.timedelta(minutes=total + 1)
        self.seq += 1
        r = Reminder(f"r{self.seq}", name or f"計時 {span}", iso(t), "none")
        self.items.append(r)
        return f"已開始計時 {r.id}：{span}{'（' + name + '）' if name else ''}，{t.hour:02d}:{t.minute:02d} 響"

    def list_text(self, limit: int = LIST_LIMIT) -> str:
        items = self.sorted()
        if not items:
            return NO_REMINDERS
        out = [f"{r.id} {r.line()}" for r in items[:limit]]
        if len(items) > limit:
            out.append(f"（還有 {len(items) - limit} 個）")
        return "\n".join(out)

    def cancel(self, rid: Any) -> str:
        rid = _lower(str(rid or "").strip(_SPACE))
        for k, r in enumerate(self.items):
            if r.id == rid:
                del self.items[k]
                return f"已取消 {r.id}：{r.text}"
        return f"錯誤：沒有 {rid or '這個'} 這個提醒，先用 remind_list 查編號"

    def fire(self, now: _dt.datetime) -> List[Dict[str, str]]:
        fired, keep = [], []
        for r in self.items:
            t = parse_when(r.when)
            if t is None or t > now:
                keep.append(r)
                continue
            fired.append(r.to_json())
            nxt = next_fire(t, r.repeat, now)
            if nxt is not None:
                keep.append(Reminder(r.id, r.text, iso(nxt), r.repeat))
        self.items = keep
        fired.sort(key=lambda r: (r["when"], _num(r["id"]), r["id"]))
        return fired


def tool_specs():
    from nslm.protocol.calls import ArgSpec, CallSpec

    return (
        CallSpec("remind_add", (ArgSpec("text", "str", max_len=180), ArgSpec("when", "datetime"),
                                ArgSpec("repeat", "enum", choices=REPEATS, required=False)),
                 desc="設定提醒；when 是 YYYY-MM-DD HH:MM，repeat 預設 none", json=True),
        CallSpec("remind_list", (), desc="列出提醒和它們的編號", json=True),
        CallSpec("remind_cancel", (ArgSpec("id", "bare", max_len=8),), desc="用編號取消提醒", json=True),
    )


def add_spec_v3():
    from nslm.protocol.calls import ArgSpec, CallSpec

    return CallSpec("remind_add", (ArgSpec("text", "str", max_len=180), ArgSpec("hour", "int"), ArgSpec("minute", "int", required=False),
                                   ArgSpec("period", "enum", choices=PERIOD_ZH, required=False),
                                   ArgSpec("day", "enum", choices=DAY_ZH, required=False), ArgSpec("days", "int", required=False),
                                   ArgSpec("date", "bare", max_len=5, required=False),
                                   ArgSpec("repeat", "enum", choices=REPEAT_V3, required=False)),
                    desc="設定提醒：hour、minute、period 說幾點；day、days（幾天後）、date（MM-DD）選一個說哪一天", json=True)


def add_spec_v4():
    from nslm.protocol.calls import ArgSpec, CallSpec

    return CallSpec("remind_add", (ArgSpec("text", "str", max_len=180), ArgSpec("hour", "int", required=False),
                                   ArgSpec("minute", "int", required=False),
                                   ArgSpec("period", "enum", choices=PERIOD_ZH, required=False),
                                   ArgSpec("day", "enum", choices=DAY_ZH, required=False), ArgSpec("days", "int", required=False),
                                   ArgSpec("date", "bare", max_len=5, required=False),
                                   ArgSpec("repeat", "enum", choices=REPEAT_V3, required=False),
                                   ArgSpec("in_minutes", "int", required=False), ArgSpec("in_hours", "int", required=False)),
                    desc="設定提醒：幾點用 hour、minute、period，哪一天用 day、days（幾天後）、date（MM-DD）；"
                         "幾分鐘、幾小時後用 in_minutes、in_hours", json=True, one_of=("hour", "in_minutes", "in_hours"))


def timer_spec():
    from nslm.protocol.calls import ArgSpec, CallSpec

    return CallSpec("timer_set", (ArgSpec("minutes", "int", required=False), ArgSpec("hours", "int", required=False),
                                  ArgSpec("label", "str", max_len=60, required=False)),
                    desc="時間到響一次的計時器：minutes 是幾分鐘、hours 是幾小時，照使用者說的填，至少給一個", json=True,
                    one_of=("minutes", "hours"))
