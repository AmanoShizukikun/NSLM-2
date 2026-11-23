"""單篇文件清理：正規化、台灣分數、選擇性在地化、PII 遮罩、品質過濾。

設計：每個函式都是純函式，給多行程工作者使用；昂貴的 OpenCC 只在需要時執行。
"""

from __future__ import annotations

import re
from collections import Counter
import unicodedata
from functools import lru_cache
from typing import Dict, Optional, Tuple

import opencc

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‍﻿]")
_MULTI_NL = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t　]{2,}")
_CJK = re.compile(r"[㐀-鿿]")

TW_MARKERS = ["影片", "軟體", "網路", "資訊", "品質", "記憶體", "預設", "螢幕", "簡訊", "計程車", "捷運", "機車", "便利商店",
              "悠遊卡", "健保", "統一發票", "臺北", "台北", "高雄", "臺中", "台中", "新竹", "鄉鎮", "里長", "立法院", "行政院",
              "新台幣", "新臺幣", "喔", "唷", "滿意度", "部落格", "宅配", "超商"]
CN_MARKERS = ["視頻", "軟件", "網絡", "信息", "質量", "內存", "默認", "屏幕", "短信", "出租車", "地鐵", "人民幣", "國務院",
              "自治區", "省委", "市委", "支付寶", "微信", "淘寶", "公眾號", "博主", "點贊", "小夥伴", "靠譜", "打卡",
              "全國人大", "黨中央", "區縣", "戶口"]

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_TW_MOBILE = re.compile(r"(?<!\d)09\d{2}[-\s]?\d{3}[-\s]?\d{3}(?!\d)")
_TW_LANDLINE = re.compile(r"(?<!\d)\(?0\d{1,2}\)?[-\s]?\d{3,4}[-\s]?\d{4}(?!\d)")
_TW_ID = re.compile(r"(?<![A-Za-z0-9])[A-Z][12]\d{8}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


@lru_cache(maxsize=1)
def _s2twp():
    return opencc.OpenCC("s2twp")


@lru_cache(maxsize=1)
def _t2s():
    return opencc.OpenCC("t2s")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _CTRL.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    return _MULTI_NL.sub("\n\n", text).strip()


def tw_score(text: str, url: str = "") -> Tuple[int, int, int]:
    """回傳（台灣用語數、中國用語數、是否 .tw 網域）。"""
    tw = sum(text.count(w) for w in TW_MARKERS)
    cn = sum(text.count(w) for w in CN_MARKERS)
    host = re.sub(r"^https?://", "", url or "").split("/")[0].lower()
    return tw, cn, int(host.endswith(".tw"))


_TAI = ""  # 「台」是台灣常用寫法，s2twp 會改成「臺」；轉換前先保護起來


def _s2twp_keep_tai(text: str) -> str:
    return _s2twp().convert(text.replace("台", _TAI)).replace(_TAI, "台")


def simplified_ratio(text: str, sample: int = 2000) -> float:
    """取前 sample 個 CJK 字，計算 s2twp 會改動的比例：簡體字形或中國用語越多越高；純台灣繁體接近 0。"""
    cjk = "".join(_CJK.findall(text[: sample * 3]))[:sample]
    if not cjk:
        return 0.0
    conv = _s2twp_keep_tai(cjk)
    return sum(1 for a, b in zip(cjk, conv) if a != b) / len(cjk)


def localize(text: str) -> str:
    return _s2twp_keep_tai(text)


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total, alt = total + n, not alt
    return total % 10 == 0


def mask_pii(text: str) -> Tuple[str, int]:
    n = 0

    def sub(pattern, repl, t):
        nonlocal n
        t, k = pattern.subn(repl, t)
        n += k
        return t

    text = sub(_EMAIL, "<EMAIL>", text)
    text = sub(_TW_ID, "<ID>", text)
    text = sub(_TW_MOBILE, "<PHONE>", text)

    def card(m):
        nonlocal n
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            n += 1
            return "<CARD>"
        return m.group(0)

    text = _CARD.sub(card, text)
    return text, n


def quality_ok(text: str, lang: str) -> Optional[str]:
    """回傳拒收原因或 None。"""
    if len(text) < 50:
        return "too_short"
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if lines:
        dup = 1 - len(set(lines)) / len(lines)
        if len(lines) >= 5 and dup > 0.3:
            return "dup_lines"
    if lang.startswith("zh"):
        cjk = len(_CJK.findall(text))
        if cjk / max(1, len(text)) < 0.3:
            return "low_cjk"
    if text.count("�") > 3:
        return "mojibake"
    window = text[:5000]
    if len(window) > 200:
        grams = [window[i:i + 2] for i in range(0, len(window) - 1)]
        top = Counter(grams).most_common(1)[0][1]
        if top / len(grams) > 0.2:
            return "repetitive"
    return None


def process(text: str, lang: str, url: str = "", localize_mode: str = "auto") -> Tuple[Optional[str], Dict]:
    """完整處理一篇；回傳（處理後文字或 None、資訊 dict）。"""
    t = normalize(text)
    info: Dict = {}
    if lang.startswith("zh"):
        tw, cn, dom = tw_score(t, url)
        info.update(tw=tw, cn=cn, tw_domain=dom)
        if localize_mode == "always" or (localize_mode == "auto" and (cn >= 2 or simplified_ratio(t) > 0.02)):
            t = localize(t)
            info["localized"] = 1
    reason = quality_ok(t, lang)
    if reason:
        return None, {**info, "reject": reason}
    t, n_pii = mask_pii(t)
    info["pii"] = n_pii
    return t, info


def tw_bucket(info: Dict) -> int:
    """0–3：越高越像台灣本地文本（給 decay 階段加權用）。"""
    score = info.get("tw", 0) - 2 * info.get("cn", 0) + 3 * info.get("tw_domain", 0)
    return 0 if score < 0 else 1 if score < 2 else 2 if score < 5 else 3
