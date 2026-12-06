from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

SOURCES: Tuple[Tuple[str, str], ...] = (
    ("記憶", "mem"), ("mem", "mem"), ("對話", "chat"), ("chat", "chat"), ("知識庫", "kb"), ("kb", "kb"),
    ("網頁", "web"), ("web", "web"), ("提醒", "remind"), ("remind", "remind"), ("手機", "status"), ("status", "status"),
)
TOOL_OF = {"mem": "mem_search", "chat": "mem_search", "kb": "kb_search", "doc": "kb_search", "web": "web_search",
           "remind": "remind_list", "status": "device_status"}
LABEL = {"mem": "記憶", "chat": "對話", "kb": "知識庫", "doc": "知識庫", "web": "網頁", "remind": "提醒", "status": "手機"}
DESC = {"mem": "先查記住的事與以前說過的話", "chat": "只查以前的對話（包含其他對話）", "kb": "先查知識庫", "web": "先上網查（要寫關鍵詞）",
        "remind": "附上提醒清單", "status": "附上手機的電量、音量、網路"}
MAX_MENTIONS = 3
MAX_QUERY = 120
ERR_TOO_MANY = f"一則訊息最多 {MAX_MENTIONS} 個 @來源"
ERR_PAREN = "@來源 後面的括號沒有成對"
ERR_NO_QUESTION = "請在 @來源 之外寫上要問的事"
ERR_WEB_QUERY = "查網頁要自己寫關鍵詞，例如 @網頁(台北101 高度)；整句話不會送出去"
ERR_NEED_QUERY = "這個來源需要查詢詞：在 @來源 之外寫上要問的事，或寫成 @來源(關鍵詞)"
REMIND_HEAD = "提醒清單："
STATUS_HEAD = "手機狀態："


def err_off(name: str) -> str:
    return f"@{name} 用到的工具目前是關閉的，到設定裡打開才能用"


def err_missing(name: str) -> str:
    return f"這裡沒有 @{name} 可以用"


@dataclass
class Mention:
    kind: str
    name: str
    query: str = ""
    title: str = ""


@dataclass
class Parsed:
    rest: str
    mentions: List[Mention] = field(default_factory=list)
    error: str = ""


def _word(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "._-")


def _low(s: str) -> str:
    return "".join(c.lower() if c.isascii() else c for c in s)


def _clip(s: str, limit: int = MAX_QUERY) -> str:
    s = " ".join(s.split())
    while len(s.encode("utf-8")) > limit:
        s = s[:-1]
    return s


def parse(text: str, titles: Sequence[str] = ()) -> Parsed:
    text = text or ""
    names: List[Tuple[str, str, str]] = [(_low(n), k, "") for n, k in SOURCES]
    names += [(_low(t), "doc", t) for t in titles if t and not any(c.isspace() for c in t)]
    names.sort(key=lambda x: (-len(x[0]), x[0], x[1]))
    low = _low(text)
    out: List[str] = []
    mentions: List[Mention] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "@＠" and (i == 0 or not _word(text[i - 1])):
            hit = None
            for name, kind, title in names:
                j = i + 1 + len(name)
                if low.startswith(name, i + 1) and not (name.isascii() and j < n and _word(text[j]) and text[j] not in ".-"):
                    hit = (name, kind, title, j)
                    break
            if hit:
                name, kind, title, j = hit
                shown = text[i + 1:j]
                query = ""
                if j < n and text[j] in ":：":
                    e = j + 1
                    while e < n and not text[e].isspace():
                        e += 1
                    query, j = text[j + 1:e], e
                elif j < n and text[j] in "(（":
                    e = j + 1
                    while e < n and text[e] not in ")）":
                        e += 1
                    if e >= n:
                        return Parsed(" ".join(text.split()), [], ERR_PAREN)
                    query, j = text[j + 1:e], e + 1
                mentions.append(Mention(kind, shown, _clip(query), title))
                out.append(" ")
                i = j
                continue
        out.append(ch)
        i += 1
    if not mentions:
        return Parsed(text)
    rest = " ".join("".join(out).split())
    if len(mentions) > MAX_MENTIONS:
        return Parsed(rest, [], ERR_TOO_MANY)
    if not rest:
        return Parsed(rest, [], ERR_NO_QUESTION)
    return Parsed(rest, mentions)


def strip(text: str, titles: Sequence[str] = ()) -> str:
    p = parse(text, titles)
    return p.rest if p.mentions else (text or "")


def text_items(result: str, source: str) -> List[Dict[str, str]]:
    out = []
    for line in (result or "").splitlines():
        line = line.strip()
        if line.startswith("- "):
            line = line[2:]
        if line:
            out.append({"source": source, "text": line})
    return out


@dataclass
class Resolved:
    items: List[Dict[str, str]] = field(default_factory=list)
    scene: List[str] = field(default_factory=list)
    error: str = ""


def resolve(mentions: Sequence[Mention], registry: Any, rest: str, enabled: Optional[Sequence[str]] = None) -> Resolved:
    from . import recall as _recall

    plan = []
    for m in mentions:
        tool = TOOL_OF[m.kind]
        if tool not in registry.tools:
            return Resolved(error=err_missing(m.name))
        if enabled is not None and tool not in enabled:
            return Resolved(error=err_off(m.name))
        query = m.query
        if m.kind == "web" and not query:
            return Resolved(error=ERR_WEB_QUERY)
        if m.kind in ("mem", "chat", "kb", "doc") and not query:
            query = _clip(rest)
            if not query:
                return Resolved(error=ERR_NEED_QUERY)
        plan.append((m, tool, query))
    res = Resolved()
    for m, tool, query in plan:
        if m.kind in ("mem", "chat"):
            hits = registry.mem_lookup(query, m.kind == "chat")
            text = _recall.render(hits)
            registry.record_prefetch(tool, {"query": query}, text, cache=m.kind == "mem")
            res.items += _recall.items(hits) or [{"source": LABEL[m.kind], "text": text}]
        elif m.kind in ("kb", "doc"):
            text = registry.prefetch(tool, {"query": query}, {"_title": m.title} if m.title else None)
            res.items += text_items(text, LABEL[m.kind])
        elif m.kind == "web":
            res.items += text_items(registry.prefetch(tool, {"query": query}), LABEL[m.kind])
        elif m.kind == "remind":
            res.scene.append(REMIND_HEAD + "\n" + registry.prefetch(tool, {}))
        else:
            res.scene.append(STATUS_HEAD + registry.prefetch(tool, {}))
    return res


def catalog(registry: Any, enabled: Optional[Sequence[str]] = None, titles: Sequence[str] = ()) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for name, kind in SOURCES:
        tool = TOOL_OF[kind]
        if kind in seen or tool not in registry.tools or (enabled is not None and tool not in enabled):
            continue
        seen.add(kind)
        out.append({"name": name, "kind": kind, "tool": tool, "desc": DESC[kind],
                    "aliases": [n for n, k in SOURCES if k == kind and n != name], "needs_query": kind == "web"})
    if "kb_search" in registry.tools and (enabled is None or "kb_search" in enabled):
        out += [{"name": t, "kind": "doc", "tool": "kb_search", "desc": "只查這一份文件", "aliases": [], "needs_query": False}
                for t in titles if t and not any(c.isspace() for c in t)]
    return out
