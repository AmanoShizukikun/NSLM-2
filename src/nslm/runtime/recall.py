from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from .memdb import SENSITIVE
from .memory import age_label
from .retrieval import _SPLIT, MAX_SUBQUERIES, MIN_SCORE, Doc, Hit, Index, evidence, normalize, units

NO_RESULT = "（沒有相關記憶）"
NOTE_BOOST = 0.15
POOL = 8
MAX_CHARS = 400
MIN_CHARS = 4
EVIDENCE_CHARS = 48
MAX_ARCHIVE_TURNS = 4000
SPEAKER = {"user": "使用者說：", "assistant": "我說過："}
EARLIER = "稍早"
OTHER = "另一段對話"


@dataclass
class Turn:
    ex: int
    role: str
    text: str
    day: str = ""
    conv: str = ""


@dataclass
class MemHit:
    id: str
    kind: str
    when: str
    text: str
    day: str = ""

    def line(self) -> str:
        return f"- {self.id}{'（' + self.when + '）' if self.when else ''}{self.text}"


def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())[:MAX_CHARS]


def _usable(m: Any) -> bool:
    if not isinstance(m, dict) or m.get("role") not in ("user", "assistant") or m.get("slash"):
        return False
    t = _clean(m.get("content"))
    return len(t) >= MIN_CHARS and not SENSITIVE.search(t)


def _exchanges(messages: Sequence[Any]) -> List[List[Dict[str, str]]]:
    out: List[List[Dict[str, str]]] = []
    skip = False
    for m in messages if isinstance(messages, (list, tuple)) else ():
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        if m["role"] == "user":
            skip = bool(m.get("slash"))
            if not skip:
                out.append([])
        if skip or not out:
            continue
        if _usable(m):
            out[-1].append({"role": m["role"], "text": _clean(m.get("content"))})
    return out


def _chat_ok(q: FrozenSet[str], text: str, h: Hit) -> bool:
    if h.exact > 0:
        return True
    if not q:
        return False
    d = set(units(normalize(text)))
    hit = sum(1 for u in q if u in d) + h.alias
    return hit >= min(2, len(q)) and hit * 2 >= len(q)


class Recall:
    def __init__(self, overflow: Sequence[Any] = (), archive: Sequence[Any] = (), card: str = "", adult: bool = False,
                 current: str = "") -> None:
        self.turns: List[Turn] = []
        ex = 0
        convs = [c for c in (archive if isinstance(archive, (list, tuple)) else ())
                 if isinstance(c, dict) and not c.get("temp") and str(c.get("id") or "") != current
                 and str(c.get("card") or "") == card and bool(c.get("adult")) == bool(adult)]
        convs.sort(key=lambda c: (str(c.get("time") or ""), str(c.get("id") or "")))
        old: List[Turn] = []
        for c in convs:
            for group in _exchanges(c.get("messages") or ()):
                if not group:
                    continue
                ex += 1
                for m in group:
                    old.append(Turn(ex, m["role"], m["text"], str(c.get("time") or "")[:10], str(c.get("id") or "?")))
        self.turns = old[-MAX_ARCHIVE_TURNS:]
        for group in _exchanges(overflow):
            if not group:
                continue
            ex += 1
            for m in group:
                self.turns.append(Turn(ex, m["role"], m["text"]))

    def __len__(self) -> int:
        return len(self.turns)


def search(notes: Sequence[Tuple[str, str, str, str]], recall: Optional[Recall], query: str, k: int = 3, context: str = "",
           today: str = "", min_score: float = MIN_SCORE, chat_only: bool = False) -> List[MemHit]:
    turns = list(recall.turns) if recall is not None else []
    notes = [] if chat_only else list(notes)
    docs = [Doc(f"c{t.ex}", t.text, "", t.day or "?") for t in turns] + [Doc(n[0], n[1], n[2], n[3][:10]) for n in notes]
    subs = [s for s in (normalize(p) for p in _SPLIT.split(query or "")) if s][:MAX_SUBQUERIES]
    if not docs or not subs:
        return []
    index = Index(docs)
    nt = len(turns)

    def boosted(h: Hit) -> float:
        return h.score + (NOTE_BOOST if h.index >= nt else 0.0)

    per = []
    for s in subs:
        q = frozenset(u for u in units(s) if len(u) >= 2)
        hs = [h for h in index.search(s, POOL, context=context, min_score=min_score)
              if h.index >= nt or _chat_ok(q, turns[h.index].text, h)]
        hs.sort(key=lambda h: (-boosted(h), -h.index))
        per.append(hs)
    k = max(1, k)
    out: List[Hit] = []
    seen, used_ex, used_conv = set(), set(), set()

    def take(h: Hit) -> bool:
        if h.index in seen or len(out) >= k:
            return False
        if h.index < nt:
            t = turns[h.index]
            if t.ex in used_ex or (t.conv and t.conv in used_conv):
                return False
            used_ex.add(t.ex)
            if t.conv:
                used_conv.add(t.conv)
        seen.add(h.index)
        out.append(h)
        return True

    for hs in per:
        for h in hs:
            if h.index in seen:
                break
            if take(h):
                break
    rest = [h for hs in per for h in hs if h.index not in seen]
    rest.sort(key=lambda h: (-boosted(h), -h.index))
    for h in rest:
        take(h)
    full = " ".join(subs)
    res: List[MemHit] = []
    for h in out:
        if h.index >= nt:
            n = notes[h.index - nt]
            res.append(MemHit(n[0], "note", age_label(n[3][:10], today), n[1], n[3][:10]))
        else:
            t = turns[h.index]
            when = EARLIER if not t.conv else "・".join(x for x in (age_label(t.day, today), OTHER) if x)
            res.append(MemHit(f"c{t.ex}", "chat", when, SPEAKER[t.role] + evidence(t.text, full, EVIDENCE_CHARS), t.day or today))
    return res


def render(hits: Sequence[MemHit]) -> str:
    return "\n".join(h.line() for h in hits) or NO_RESULT


def items(hits: Sequence[MemHit]) -> List[Dict[str, str]]:
    return [{"source": "筆記" if h.kind == "note" else ("對話" if h.when == EARLIER else OTHER), "time": h.day, "text": h.text}
            for h in hits]
