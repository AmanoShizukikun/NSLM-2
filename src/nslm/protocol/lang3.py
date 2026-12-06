from __future__ import annotations

import re
from typing import Iterable, List

LANGS = ("zh", "en", "ja")
KANA = re.compile(r"[ぁ-ゖァ-ヺー]")
HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
URL = re.compile(r"https?://\S+|\bw\d+\b")
UNITS = {"km", "kg", "cm", "mm", "ml", "g", "m", "kb", "mb", "gb", "tb", "am", "pm", "ok", "wifi", "wi-fi", "usb", "pdf",
         "app", "ai", "pc", "cpu", "gpu", "ram", "tv", "dm", "line", "email", "youtube", "google", "iphone", "android",
         "windows", "mac", "nslm", "ns-lm", "s", "x"}


def _strip(text: str, allow: Iterable[str]) -> str:
    out = URL.sub(" ", text or "")
    for a in sorted((x for x in allow if x), key=len, reverse=True):
        if WORD.fullmatch(a):
            out = re.sub(r"(?<![A-Za-z])" + re.escape(a) + r"(?![A-Za-z])", " ", out, flags=re.I)
        else:
            out = out.replace(a, " ")
    return out


def counts(text: str, allow: Iterable[str] = ()) -> tuple:
    t = _strip(text, allow)
    words = [w for w in WORD.findall(t) if w.lower() not in UNITS]
    return len(KANA.findall(t)), len(HAN.findall(t)), words


def detect(text: str, allow: Iterable[str] = ()) -> str:
    kana, han, words = counts(text, allow)
    letters = sum(len(w) for w in words)
    if kana >= 2 or (kana and kana * 4 >= han):
        return "ja"
    if han and han * 2 >= letters:
        return "zh"
    if letters:
        return "en"
    return "none"


def faults(text: str, lang: str, allow: Iterable[str] = (), field: str = "text") -> List[str]:
    if not (text or "").strip():
        return []
    kana, han, words = counts(text, allow)
    got = detect(text, allow)
    out = []
    if got not in (lang, "none") and not (lang == "ja" and got == "zh"):
        out.append(f"lang:{field}:{got}")
    if lang == "zh":
        if kana:
            out.append(f"lang:{field}:kana")
        if words:
            out.append(f"lang:{field}:latin")
    elif lang == "en":
        if han or kana:
            out.append(f"lang:{field}:cjk")
    elif lang == "ja":
        if len(_strip(text, allow)) >= 8 and not kana:
            out.append(f"lang:{field}:no_kana")
        if words:
            out.append(f"lang:{field}:latin")
    return out
