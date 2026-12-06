from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

ALIASES_FILE = Path(__file__).with_name("aliases.json")
K1, B = 1.2, 0.75
RRF_K = 60
POOL = 16
RERANK = 10
MAX_SUBQUERIES = 3
MIN_SCORE = 0.12
TAG_WEIGHT = 2
TITLE_WEIGHT = 2
_SPLIT = re.compile(r"[；;｜|\n]+")
_SENT = re.compile(r"(?<=[。！？!?\n])")
_CODE = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*")
_VARIANTS = {"臺": "台", "裏": "裡", "綫": "線", "衞": "衛", "羣": "群", "牀": "床", "峯": "峰", "麪": "麵", "着": "著"}


def normalize(text: str) -> str:
    out = []
    for ch in text or "":
        o = ord(ch)
        if 0xFF01 <= o <= 0xFF5E:
            ch = chr(o - 0xFEE0)
        elif o == 0x3000:
            ch = " "
        ch = _VARIANTS.get(ch, ch)
        out.append(ch.lower() if ch.isascii() else ch)
    return " ".join("".join(out).split())


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF
            or 0xAC00 <= o <= 0xD7AF or 0x20000 <= o <= 0x2FFFF)


def codes(norm_text: str) -> List[str]:
    out = []
    for m in _CODE.finditer(norm_text):
        t = m.group(0).replace("-", "").replace("_", "").strip(".")
        if t:
            out.append(t)
    return out


def units(norm_text: str) -> List[str]:
    out: List[str] = []
    run: List[str] = []

    def flush() -> None:
        out.extend(run)
        out.extend(run[i] + run[i + 1] for i in range(len(run) - 1))
        run.clear()

    for ch in norm_text:
        if is_cjk(ch):
            run.append(ch)
        elif ch != " ":
            flush()
    flush()
    out.extend("#" + c for c in codes(norm_text))
    return out


class AliasTable:
    def __init__(self, groups: Sequence[Sequence[str]]):
        self.terms: List[Tuple[str, int]] = []
        for gid, g in enumerate(groups):
            for t in g:
                t = normalize(t)
                if t:
                    self.terms.append((t, gid))
        self.terms.sort(key=lambda x: (x[1], x[0]))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AliasTable":
        data = json.loads((path or ALIASES_FILE).read_text(encoding="utf-8"))
        return cls(data["groups"])

    def surface(self, norm_text: str) -> Dict[int, FrozenSet[str]]:
        out: Dict[int, set] = {}
        for t, gid in self.terms:
            if t in norm_text:
                out.setdefault(gid, set()).add(t)
        return {g: frozenset(v) for g, v in out.items()}


_DEFAULT_ALIASES: Optional[AliasTable] = None


def default_aliases() -> AliasTable:
    global _DEFAULT_ALIASES
    if _DEFAULT_ALIASES is None:
        _DEFAULT_ALIASES = AliasTable.load()
    return _DEFAULT_ALIASES


@dataclass
class Doc:
    id: str
    text: str
    tags: str = ""
    time: str = "?"
    title: str = ""


@dataclass
class Hit:
    doc: Doc
    index: int
    rel: float
    exact: int
    alias: int
    score: float
    evidence: str = ""


@dataclass
class _Entry:
    tf: Dict[str, int]
    length: int
    code_set: FrozenSet[str]
    surface: Dict[int, FrozenSet[str]]
    tags: Tuple[str, ...]


def _q(x: float) -> float:
    return math.floor(x * 1000.0 + 0.5) / 1000.0


def alias_hits(q: Dict[int, FrozenSet[str]], d: Dict[int, FrozenSet[str]]) -> List[int]:
    return [g for g in sorted(q) if g in d and not d[g] <= q[g]]


class Index:
    def __init__(self, docs: Sequence[Doc], aliases: Optional[AliasTable] = None):
        self.docs = list(docs)
        self.aliases = aliases if aliases is not None else default_aliases()
        self.entries: List[_Entry] = []
        df: Dict[str, int] = {}
        for d in self.docs:
            body, tags, title = normalize(d.text), normalize(d.tags), normalize(d.title)
            tf: Dict[str, int] = {}
            for part, w in ((body, 1), (tags, TAG_WEIGHT), (title, TITLE_WEIGHT)):
                for u in units(part):
                    tf[u] = tf.get(u, 0) + w
            full = " ".join(p for p in (title, body, tags) if p)
            self.entries.append(_Entry(tf, sum(tf.values()), frozenset(codes(full)), self.aliases.surface(full), tuple(tags.split())))
            for u in tf:
                df[u] = df.get(u, 0) + 1
        n = len(self.docs)
        self.avg = (sum(e.length for e in self.entries) / n) if n else 0.0
        self.idf = {u: _q(math.log(1.0 + (n - c + 0.5) / (c + 0.5))) for u, c in df.items()}
        self.max_idf = _q(math.log(1.0 + (n + 0.5) / 0.5)) if n else 0.0

    def _bm25(self, q_units: Sequence[str]) -> List[Tuple[float, int]]:
        qs = sorted(set(q_units))
        out = []
        for i, e in enumerate(self.entries):
            s = 0.0
            for u in qs:
                f = e.tf.get(u, 0)
                if f:
                    s += self.idf[u] * (f * (K1 + 1.0)) / (f + K1 * (1.0 - B + B * e.length / self.avg))
            if s > 0.0:
                out.append((s, i))
        out.sort(key=lambda x: (-x[0], -x[1]))
        return out[:POOL]

    def _exact(self, q_codes: Sequence[str], q_surface: Dict[int, FrozenSet[str]]) -> List[Tuple[float, int]]:
        out = []
        for i, e in enumerate(self.entries):
            s = 0.0
            for c in q_codes:
                if c in e.code_set:
                    s += 2.0 * self.idf.get("#" + c, self.max_idf)
            s += 1.0 * len(alias_hits(q_surface, e.surface))
            if s > 0.0:
                out.append((s, i))
        out.sort(key=lambda x: (-x[0], -x[1]))
        return out[:POOL]

    @staticmethod
    def _rel(q_set: FrozenSet[str], sub: str, e: _Entry) -> float:
        if not q_set or not e.tf:
            return 0.0
        hit = sum(1 for u in q_set if u in e.tf) + 2 * sum(1 for t in e.tags if t in sub)
        return _q(hit / (math.sqrt(len(q_set)) * math.sqrt(len(e.tf))))

    def _one(self, sub: str, extra_codes: Sequence[str]) -> List[Hit]:
        us = units(sub)
        q_set = frozenset(us)
        q_codes = sorted(set(codes(sub)) | set(extra_codes))
        q_surface = self.aliases.surface(sub)
        rrf: Dict[int, float] = {}
        for lst in (self._bm25(us), self._exact(q_codes, q_surface)):
            for r, (_, i) in enumerate(lst):
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
        cand = sorted(rrf.items(), key=lambda x: (-x[1], -x[0]))[:RERANK]
        hits = []
        for i, fused in cand:
            e = self.entries[i]
            rel = self._rel(q_set, sub, e)
            exact = sum(1 for c in q_codes if c in e.code_set)
            alias = len(alias_hits(q_surface, e.surface))
            hits.append(Hit(self.docs[i], i, rel, exact, alias, rel + 0.5 * min(exact, 2) + 0.1 * min(alias, 2) + fused))
        hits.sort(key=lambda h: (-h.score, -h.index))
        return hits

    def search(self, query: str, k: int = 3, context: str = "", min_score: float = MIN_SCORE) -> List[Hit]:
        subs = [s for s in (normalize(p) for p in _SPLIT.split(query or "")) if s][:MAX_SUBQUERIES]
        if not subs or not self.docs:
            return []
        ctx_codes = [c for c in codes(normalize(context)) if any(ch.isdigit() for ch in c)]
        per = [[h for h in self._one(s, ctx_codes) if h.rel >= min_score or h.exact > 0 or h.alias > 0] for s in subs]
        k = max(1, k)
        out: List[Hit] = []
        seen = set()
        for hs in per:
            if hs and hs[0].index not in seen and len(out) < k:
                out.append(hs[0])
                seen.add(hs[0].index)
        rest = [h for hs in per for h in hs if h.index not in seen]
        rest.sort(key=lambda h: (-h.score, -h.index))
        for h in rest:
            if len(out) >= k:
                break
            if h.index not in seen:
                out.append(h)
                seen.add(h.index)
        full = " ".join(subs)
        for h in out:
            h.evidence = evidence(h.doc.text, full)
        return out


def evidence(text: str, norm_query: str, max_chars: int = 90) -> str:
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    q = set(units(norm_query))
    best, best_s = "", -1
    for sent in _SENT.split(text):
        sent = sent.strip()
        if not sent:
            continue
        s = len(q & set(units(normalize(sent))))
        if s > best_s:
            best, best_s = sent, s
    best = best or text
    return best if len(best) <= max_chars else best[:max_chars - 1] + "…"
