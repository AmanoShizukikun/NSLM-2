from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

KEEP_TURNS = 2
KEEP_TURNS_MANUAL = 1
DEFAULT_RATIO = 0.75
MIN_LIMIT = 512
SUMMARY_CHARS = 300
SUMMARY_TOKENS = 160
HEAD_CHARS = 28
SOURCE = "對話摘要"
SYSTEM = "把下面的對話整理成之後還用得到的重點：使用者說過的事實與偏好、已經做了什麼、還沒做完什麼。只寫對話裡有的，不要補充。"
_DONE = re.compile(r"^(?:已設定|已記住|已取消|已開始計時|音量已|手電筒已)")
_WS = re.compile(r"\s+")


def limit_tokens(max_len: int, setting: Any) -> Optional[int]:
    try:
        n = int(setting or 0)
    except (TypeError, ValueError):
        n = 0
    if n < 0:
        return None
    if n == 0:
        return int(max_len * DEFAULT_RATIO)
    return max(MIN_LIMIT, min(n, int(max_len * 0.9)))


def parse_setting(text: str) -> Optional[int]:
    t = (text or "").strip().lower()
    if t in ("關", "關閉", "off", "no", "0"):
        return -1
    if t in ("預設", "自動", "default", "auto", "on", "開"):
        return 0
    m = re.fullmatch(r"([0-9]{1,6})\s*(k)?(?:\s*token[s]?)?", t)
    if not m:
        return None
    return int(m.group(1)) * (1000 if m.group(2) else 1)


def describe_setting(setting: Any, max_len: int = 0) -> str:
    lim = limit_tokens(max_len or 8192, setting)
    if lim is None:
        return "自動壓縮：關（上下文滿了會直接丟掉最舊的對話）"
    try:
        custom = int(setting or 0) > 0
    except (TypeError, ValueError):
        custom = False
    return f"自動壓縮：超過 {lim} token 時整理成摘要" + ("" if custom else "（預設：上下文的 75%）")


def _text(m: Dict[str, Any]) -> str:
    c = m.get("content")
    if isinstance(c, list):
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return _WS.sub(" ", str(c or "")).strip()


def anchor_of(messages: Sequence[Dict[str, Any]], upto: int) -> str:
    if upto <= 0 or upto > len(messages):
        return ""
    m = messages[upto - 1]
    return hashlib.sha256(f"{upto}|{m.get('role')}|{_text(m)}".encode("utf-8")).hexdigest()[:16]


def split(history: Sequence[Dict[str, Any]], state: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    hist = list(history)
    st = state or {}
    upto = st.get("upto") if isinstance(st.get("upto"), int) else 0
    if upto <= 0 or not st.get("summary") or anchor_of(hist, upto) != st.get("anchor"):
        return [], hist, ""
    return hist[:upto], hist[upto:], str(st["summary"])


def cut_point(live: Sequence[Dict[str, Any]], keep_turns: int) -> int:
    users = [i for i, m in enumerate(live) if m.get("role") == "user"]
    if len(users) <= keep_turns:
        return 0
    return users[-keep_turns] if keep_turns > 0 else len(live)


def _item(text: str, limit: int) -> str:
    t = _WS.sub(" ", str(text)).strip().replace("。", "，").replace("；", "，").rstrip("， ")
    return t if len(t) <= limit else t[:limit] + "…"


def extractive(folded: Sequence[Dict[str, Any]], prev: str = "", focus: str = "", tool_results: Sequence[str] = ()) -> str:
    said = []
    for m in folded:
        if m.get("role") == "user":
            t = _text(m)
            if t and not t.startswith(("/", "／")):
                said.append(_item(t, HEAD_CHARS))
    done = [_item(r, 48) for r in tool_results if _DONE.match(str(r).strip())]
    other, old_focus = [], ""
    for seg in [x.strip() for x in prev.split("。") if x.strip()]:
        if seg.startswith("使用者說過："):
            said = [x for x in seg[len("使用者說過："):].split("；") if x] + said
        elif seg.startswith("做過："):
            done = [x for x in seg[len("做過："):].split("；") if x] + done
        elif seg.startswith("重點："):
            old_focus = seg
        else:
            other.append(seg)
    head = ("重點：" + _item(focus, 60)) if focus.strip() else old_focus

    def build() -> str:
        parts = [head] + other + (["使用者說過：" + "；".join(said)] if said else []) + (["做過：" + "；".join(done)] if done else [])
        return "。".join(p for p in parts if p)

    text = build()
    while len(text) > SUMMARY_CHARS and (other or len(said) > 1 or len(done) > 1):
        (other if other else said if len(said) > 1 else done).pop(0)
        text = build()
    return text[:SUMMARY_CHARS]


def summary_messages(folded: Sequence[Dict[str, Any]], prev: str = "", focus: str = "", user_ref: str = "使用者",
                     self_ref: str = "角色", limit_chars: int = 2400) -> List[Dict[str, Any]]:
    lines = []
    if prev.strip():
        lines.append("之前的摘要：" + prev.strip())
    for m in folded:
        t = _text(m)
        if t and m.get("role") in ("user", "assistant"):
            lines.append(f"{user_ref if m['role'] == 'user' else self_ref}：{t[:200]}")
    body = "\n".join(lines)
    if len(body) > limit_chars:
        body = "…" + body[-limit_chars:]
    if focus.strip():
        body += "\n特別保留：" + _WS.sub(" ", focus).strip()[:60]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def new_state(history: Sequence[Dict[str, Any]], upto: int, summary: str) -> Dict[str, Any]:
    return {"upto": upto, "anchor": anchor_of(history, upto), "summary": summary}


def memory_item(summary: str, today: str) -> Dict[str, str]:
    return {"id": "s1", "source": SOURCE, "time": today, "text": summary}
