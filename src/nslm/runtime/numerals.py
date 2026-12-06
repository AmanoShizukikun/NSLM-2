from __future__ import annotations

import re
from typing import Optional

DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
NUMERAL = "[零〇一二兩三四五六七八九十百千萬]+"
HOURS = ("小時", "鐘頭")
MEASURES = ("分鐘", *HOURS, "秒鐘", "秒", "元", "塊錢", "塊", "個人", "公里", "公尺", "公分", "公斤", "公克", "公升", "折", "成")
MEASURES_AFTER_LONE_ONE = tuple(m for m in MEASURES if m not in ("塊", "個人"))
OPERATOR_SYMBOLS = {"乘以": "*", "除以": "/", "加上": "+", "減掉": "-", "減去": "-", "乘": "*", "除": "/", "加": "+", "減": "-"}
OPERATORS = tuple(OPERATOR_SYMBOLS)
SMALLEST_SPOKEN_OPERAND = 10

_OPERAND = f"(?:{NUMERAL}|\\d+(?:\\.\\d+)?)"
_MEASURED = re.compile(f"({NUMERAL})(?!個半)(?:個(?={'|'.join(HOURS)}))?\\s*({'|'.join(MEASURES)})")
_PERCENT = re.compile(f"百分之({NUMERAL})")
_ARITHMETIC = re.compile(f"{_OPERAND}(?:\\s*(?:{'|'.join(OPERATORS)})\\s*{_OPERAND})+")
_NUMERAL = re.compile(NUMERAL)
_OPERATOR = re.compile("|".join(OPERATORS))
_HALF_HOUR = re.compile(f"(?:({NUMERAL}|[0-9]{{1,9}})\\s*個)?半個?(?:{'|'.join(HOURS)})")
MINUTES_PER_HOUR = 60


def _below_ten_thousand(text: str) -> Optional[int]:
    total, digit, last_unit = 0, None, 0
    for ch in text:
        if ch in DIGITS:
            if digit not in (None, 0):
                return None
            digit = DIGITS[ch]
        elif ch in SMALL_UNITS:
            unit = SMALL_UNITS[ch]
            if (last_unit and unit >= last_unit) or digit == 0:
                return None
            total += (1 if digit is None else digit) * unit
            digit, last_unit = None, unit
        else:
            return None
    if digit is None:
        return total
    colloquial_tail = last_unit > 10 and text[-2] in SMALL_UNITS
    return total + (digit * last_unit // 10 if colloquial_tail else digit)


def parse_numeral(text: str) -> Optional[int]:
    if not text or text.count("萬") > 1:
        return None
    head, has_wan, tail = text.partition("萬")
    if not has_wan:
        return _below_ten_thousand(head)
    high = _below_ten_thousand(head) if head else None
    if high is None:
        return None
    if len(tail) == 1 and tail in DIGITS:
        return high * 10000 + DIGITS[tail] * 1000
    low = _below_ten_thousand(tail) if tail else 0
    return None if low is None else high * 10000 + low


def _lead(source: str, start: int) -> str:
    return "" if start == 0 or source[start - 1].isspace() else " "


def _measures(text: str) -> str:
    def swap(m: re.Match) -> str:
        value = parse_numeral(m.group(1))
        if value is None or (m.group(1) == "一" and m.group(2) not in MEASURES_AFTER_LONE_ONE):
            return m.group(0)
        return f"{_lead(text, m.start())}{value} {m.group(2)}"

    return _MEASURED.sub(swap, text)


def _half_hours(text: str) -> str:
    def swap(m: re.Match) -> str:
        whole = m.group(1)
        hours = 0 if whole is None else int(whole) if whole.isdigit() else parse_numeral(whole)
        if hours is None:
            return m.group(0)
        return f"{_lead(text, m.start())}{hours * MINUTES_PER_HOUR + MINUTES_PER_HOUR // 2} 分鐘"

    return _HALF_HOUR.sub(swap, text)


def _percents(text: str) -> str:
    def swap(m: re.Match) -> str:
        value = parse_numeral(m.group(1))
        return m.group(0) if value is None else f"{_lead(text, m.start())}{value}%"

    return _PERCENT.sub(swap, text)


def _arithmetic(text: str) -> str:
    def swap(m: re.Match) -> str:
        values = [parse_numeral(n) for n in _NUMERAL.findall(m.group(0))]
        spoken_only = not re.search(r"\d", m.group(0))
        if not values or None in values or (spoken_only and max(values) < SMALLEST_SPOKEN_OPERAND):
            return m.group(0)
        swapped = _NUMERAL.sub(lambda n: f" {parse_numeral(n.group(0))} ", m.group(0))
        followed_by_text = m.end() < len(text) and not text[m.end()].isspace()
        return _lead(text, m.start()) + re.sub(r"\s+", " ", swapped).strip() + (" " if followed_by_text else "")

    return _ARITHMETIC.sub(swap, text)


def spoken_to_symbols(expr: str) -> str:
    def digits(m: re.Match) -> str:
        value = parse_numeral(m.group(0))
        return m.group(0) if value is None else str(value)

    return _NUMERAL.sub(digits, _OPERATOR.sub(lambda m: OPERATOR_SYMBOLS[m.group(0)], expr))


def normalize_numbers(text: str) -> str:
    return _arithmetic(_measures(_percents(_half_hours(text)))).rstrip() if text else text
