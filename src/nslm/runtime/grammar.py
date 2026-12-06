from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from nslm.protocol.calls import BARE_CHARS, ArgSpec, CallSpec, usable_specs

ExplicitState = Tuple[str, int]
FreeTextState = Tuple[str, int, int, int]
State = Union[ExplicitState, FreeTextState]

U8_OK, U8_DEAD = 0, 8


def _utf8_table() -> np.ndarray:
    t = np.full((9, 256), U8_DEAD, dtype=np.int8)
    for b in range(256):
        if b <= 0x7F:
            t[0, b] = 0
        elif 0xC2 <= b <= 0xDF:
            t[0, b] = 1
        elif b == 0xE0:
            t[0, b] = 4
        elif b == 0xED:
            t[0, b] = 5
        elif 0xE1 <= b <= 0xEF:
            t[0, b] = 2
        elif b == 0xF0:
            t[0, b] = 6
        elif 0xF1 <= b <= 0xF3:
            t[0, b] = 3
        elif b == 0xF4:
            t[0, b] = 7
        if 0x80 <= b <= 0xBF:
            t[1, b], t[2, b], t[3, b] = 0, 1, 2
        if 0xA0 <= b <= 0xBF:
            t[4, b] = 1
        if 0x80 <= b <= 0x9F:
            t[5, b] = 1
        if 0x90 <= b <= 0xBF:
            t[6, b] = 2
        if 0x80 <= b <= 0x8F:
            t[7, b] = 2
    return t


U8 = _utf8_table()
U8_FILL = {1: 0x80, 2: 0x80, 3: 0x80, 4: 0xA0, 5: 0x80, 6: 0x90, 7: 0x80}
U8_PEND = (0, 1, 2, 3, 2, 2, 3, 3, 0)
_U8_PEND_ARR = np.array(U8_PEND, dtype=np.int32)
CONTROL_BYTES: FrozenSet[int] = frozenset(list(range(0x00, 0x09)) + list(range(0x0B, 0x20)) + [0x7F])
TEXT_BYTES: FrozenSet[int] = frozenset(range(256)) - CONTROL_BYTES - frozenset([0x0D])
STR_BYTES: FrozenSet[int] = frozenset(range(256)) - CONTROL_BYTES - frozenset([0x09, 0x0A, 0x0D, 0x22])
BARE_BYTES: FrozenSet[int] = frozenset(BARE_CHARS.encode("ascii"))


def _bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class VocabTables:
    def __init__(self, token_bytes: Sequence[Optional[bytes]]):
        self.token_bytes: List[Optional[bytes]] = list(token_bytes)
        self.V = len(self.token_bytes)
        self.nbytes = np.array([len(b) if b else 0 for b in self.token_bytes], dtype=np.int32)
        self.is_text = self.nbytes > 0
        self.lmax = int(self.nbytes.max()) if self.V else 0
        mat = np.zeros((self.V, max(self.lmax, 1)), dtype=np.uint8)
        for i, b in enumerate(self.token_bytes):
            if b:
                mat[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)
        self._mat = mat
        st = np.repeat(np.arange(8, dtype=np.int8)[:, None], self.V, axis=1)
        ext = np.vstack([U8[:8], np.full((1, 256), U8_DEAD, dtype=np.int8)])
        for j in range(self.lmax):
            live = self.nbytes > j
            nxt = ext[st[:, live].astype(np.int64), mat[live, j].astype(np.int64)[None, :]]
            st[:, live] = nxt
        st[:, ~self.is_text] = U8_DEAD
        self.utf8_next = st
        self._flags: Dict[FrozenSet[int], np.ndarray] = {}
        self._trie: Optional[Tuple[List[Dict[int, int]], List[int]]] = None
        self.byte_token = np.full(256, -1, dtype=np.int64)
        for i, b in enumerate(self.token_bytes):
            if b and len(b) == 1:
                self.byte_token[b[0]] = i

    @classmethod
    def from_tokenizer_json(cls, path) -> "VocabTables":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_tokenizer_dict(data)

    @classmethod
    def from_tokenizer_dict(cls, data: dict) -> "VocabTables":
        u2b = {c: b for b, c in _bytes_to_unicode().items()}
        vocab: Dict[str, int] = data["model"]["vocab"]
        special = {t["id"] for t in data.get("added_tokens", [])}
        size = max(max(vocab.values()), max(special) if special else 0) + 1
        out: List[Optional[bytes]] = [None] * size
        for s, i in vocab.items():
            if i in special:
                continue
            try:
                out[i] = bytes(u2b[c] for c in s)
            except KeyError:
                out[i] = None
        return cls(out)

    @classmethod
    def from_hf(cls, tok) -> "VocabTables":
        return cls.from_tokenizer_dict(json.loads(tok.backend_tokenizer.to_str()))

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for b in self.token_bytes:
            h.update(b"\x00" if b is None else b + b"\x01")
        return h.hexdigest()[:16]

    def flags(self, allowed: FrozenSet[int]) -> np.ndarray:
        f = self._flags.get(allowed)
        if f is None:
            table = np.zeros(256, dtype=bool)
            table[list(allowed)] = True
            ok = table[self._mat]
            ok |= np.arange(self._mat.shape[1])[None, :] >= self.nbytes[:, None]
            f = ok.all(axis=1) & self.is_text
            self._flags[allowed] = f
        return f

    @property
    def trie(self) -> Tuple[List[Dict[int, int]], List[int]]:
        if self._trie is None:
            children: List[Dict[int, int]] = [{}]
            term: List[int] = [-1]
            for tid, b in enumerate(self.token_bytes):
                if not b:
                    continue
                node = 0
                for byte in b:
                    nxt = children[node].get(byte)
                    if nxt is None:
                        nxt = len(children)
                        children[node][byte] = nxt
                        children.append({})
                        term.append(-1)
                    node = nxt
                term[node] = tid
            self._trie = (children, term)
        return self._trie

    def encode_bytes(self, data: bytes) -> List[int]:
        ids = [int(self.byte_token[b]) for b in data]
        if any(i < 0 for i in ids):
            raise ValueError("詞表缺少單位元組 token")
        return ids


@dataclass
class FreeGroup:
    allowed: FrozenSet[int]
    min_bytes: int
    max_bytes: int
    exits: Dict[int, int]
    filler: int = ord("0")


@dataclass
class Dfa:
    trans: List[Dict[int, int]] = field(default_factory=list)
    accept: List[bool] = field(default_factory=list)
    free_of: Dict[int, int] = field(default_factory=dict)
    groups: List[FreeGroup] = field(default_factory=list)
    start: int = 0

    def new(self, accept: bool = False) -> int:
        self.trans.append({})
        self.accept.append(accept)
        return len(self.trans) - 1

    def lit(self, s: int, data: bytes) -> int:
        for b in data:
            t = self.trans[s].get(b)
            if t is None:
                t = self.new()
                self.trans[s][b] = t
            s = t
        return s

    def edge(self, s: int, b: int, t: int) -> None:
        old = self.trans[s].get(b)
        if old is not None and old != t:
            raise ValueError(f"自動機不是決定性的：狀態 {s} 的位元組 {b!r} 已經指向 {old}")
        self.trans[s][b] = t

    def free(self, s: int, group: FreeGroup) -> None:
        if self.trans[s]:
            raise ValueError("自由文字區域的入口不能有其他轉移")
        if set(group.exits) & group.allowed:
            raise ValueError("結束位元組不能同時是內容位元組")
        self.groups.append(group)
        self.free_of[s] = len(self.groups) - 1

    def norm(self, s: int) -> State:
        g = self.free_of.get(s)
        return ("f", g, 0, 0) if g is not None else ("d", s)

    def initial(self) -> State:
        return self.norm(self.start)

    def step(self, st: State, b: int) -> Optional[State]:
        if st[0] == "d":
            t = self.trans[st[1]].get(b)
            return None if t is None else self.norm(t)
        _, g, used, u8 = st
        grp = self.groups[g]
        if u8 == 0 and used >= grp.min_bytes and b in grp.exits:
            return self.norm(grp.exits[b])
        if b in grp.allowed:
            n = int(U8[u8, b])
            if n != U8_DEAD and used + 1 + U8_PEND[n] <= grp.max_bytes:
                return ("f", g, used + 1, n)
        return None

    def advance(self, st: State, data: bytes) -> Optional[State]:
        for b in data:
            st = self.step(st, b)
            if st is None:
                return None
        return st

    def accepting(self, st: State) -> bool:
        return st[0] == "d" and self.accept[st[1]]

    def completion(self, st: State, _memo: Optional[Dict] = None) -> bytes:
        memo = _memo if _memo is not None else self.__dict__.setdefault("_completion_memo", {})
        if st[0] == "d":
            s = st[1]
            if s in memo:
                return memo[s]
            if self.accept[s]:
                memo[s] = b""
                return b""
            best: Optional[bytes] = None
            for b, t in self.trans[s].items():
                cand = bytes([b]) + self.completion(self.norm(t), memo)
                if best is None or len(cand) < len(best):
                    best = cand
            if best is None:
                raise ValueError(f"狀態 {s} 走不到接受狀態")
            memo[s] = best
            return best
        _, g, used, u8 = st
        grp = self.groups[g]
        head = b""
        while u8 != 0:
            fill = U8_FILL[u8]
            head += bytes([fill])
            u8 = int(U8[u8, fill])
            used += 1
        head += bytes([grp.filler]) * max(0, grp.min_bytes - used)
        best = None
        for b, t in grp.exits.items():
            cand = bytes([b]) + self.completion(self.norm(t), memo)
            if best is None or len(cand) < len(best):
                best = cand
        if best is None:
            raise ValueError("自由文字區域沒有出口")
        return head + best


class Allowed:
    __slots__ = ("ids", "mask")

    def __init__(self, ids: Optional[np.ndarray] = None, mask: Optional[np.ndarray] = None):
        self.ids, self.mask = ids, mask

    def to_mask(self, V: int) -> np.ndarray:
        if self.mask is not None:
            return self.mask
        m = np.zeros(V, dtype=bool)
        if self.ids is not None and self.ids.size:
            m[self.ids] = True
        return m

    def count(self) -> int:
        return int(self.mask.sum()) if self.mask is not None else (0 if self.ids is None else int(self.ids.size))


class Matcher:
    def __init__(self, dfa: Dfa, vocab: VocabTables):
        self.dfa, self.vocab = dfa, vocab
        self._cache: Dict[Tuple, np.ndarray] = {}

    def _walk(self, st: State, node: int, out: List[int]) -> None:
        children, term = self.vocab.trie
        stack = [(node, st)]
        step = self.dfa.step
        while stack:
            n, s = stack.pop()
            for b, c in children[n].items():
                s2 = step(s, b)
                if s2 is None:
                    continue
                if term[c] >= 0:
                    out.append(term[c])
                if children[c]:
                    stack.append((c, s2))

    def allowed(self, st: State) -> np.ndarray:
        V = self.vocab.V
        if st[0] == "d":
            key = st
            m = self._cache.get(key)
            if m is None:
                ids: List[int] = []
                self._walk(st, 0, ids)
                m = np.zeros(V, dtype=bool)
                if ids:
                    m[np.array(ids, dtype=np.int64)] = True
                self._cache[key] = m
            return m
        _, g, used, u8 = st
        grp = self.dfa.groups[g]
        remaining = grp.max_bytes - used
        can_exit = u8 == 0 and used >= grp.min_bytes
        key = ("f", g, u8, min(remaining, self.vocab.lmax + 3), can_exit)
        m = self._cache.get(key)
        if m is None:
            nxt = self.vocab.utf8_next[u8]
            need = self.vocab.nbytes + _U8_PEND_ARR[nxt]
            m = (nxt != U8_DEAD) & self.vocab.flags(grp.allowed) & (need <= remaining)
            if can_exit:
                children, term = self.vocab.trie
                ids: List[int] = []
                for b, t in grp.exits.items():
                    c = children[0].get(b)
                    if c is None:
                        continue
                    s2 = self.dfa.norm(t)
                    if term[c] >= 0:
                        ids.append(term[c])
                    if children[c]:
                        self._walk(s2, c, ids)
                if ids:
                    m = m.copy()
                    m[np.array(ids, dtype=np.int64)] = True
            self._cache[key] = m
        return m

    def advance(self, st: State, tid: int) -> Optional[State]:
        data = self.vocab.token_bytes[tid]
        return None if not data else self.dfa.advance(st, data)

    @property
    def max_completion(self) -> int:
        v = self.__dict__.get("_max_completion")
        if v is None:
            d = self.dfa
            v = max(len(d.completion(d.norm(s))) for s in range(len(d.trans))) + 3
            self.__dict__["_max_completion"] = v
        return v


def _value(d: Dfa, entry: int, a: ArgSpec, follow: Dict[int, int]) -> None:
    if a.kind in ("enum", "id", "bool"):
        choices = ("true", "false") if a.kind == "bool" else a.choices
        for c in choices:
            end = d.lit(entry, c.encode("ascii"))
            for b, t in follow.items():
                d.edge(end, b, t)
    elif a.kind in ("int", "float"):
        minus = d.new()
        d.edge(entry, ord("-"), minus)
        digits = [d.new() for _ in range(9)]
        for src in (entry, minus):
            for c in b"0123456789":
                d.edge(src, c, digits[0])
        for i in range(8):
            for c in b"0123456789":
                d.edge(digits[i], c, digits[i + 1])
        ends = list(digits)
        if a.kind == "float":
            dot = d.new()
            frac = [d.new() for _ in range(6)]
            for s in digits:
                d.edge(s, ord("."), dot)
            for c in b"0123456789":
                d.edge(dot, c, frac[0])
            for i in range(5):
                for c in b"0123456789":
                    d.edge(frac[i], c, frac[i + 1])
            ends += frac
        for s in ends:
            for b, t in follow.items():
                d.edge(s, b, t)
    elif a.kind == "bare":
        d.free(entry, FreeGroup(BARE_BYTES, 1, a.max_len, dict(follow), filler=ord("0")))
    elif a.kind == "str":
        body = d.new()
        d.edge(entry, 0x22, body)
        close = d.new()
        for b, t in follow.items():
            d.edge(close, b, t)
        d.free(body, FreeGroup(STR_BYTES, 0, a.max_len, {0x22: close}))
    else:
        raise ValueError(a.kind)


JSON_STR_BYTES: FrozenSet[int] = STR_BYTES - frozenset([0x5C])


def _json_value(d: Dfa, entry: int, a: ArgSpec, follow: Dict[int, int]) -> None:
    if a.kind in ("int", "float", "bool"):
        _value(d, entry, a, follow)
        return
    q = d.new()
    d.edge(entry, 0x22, q)
    if a.kind == "datetime":
        s = q
        for ch in "0000-00-00 00:00":
            t = d.new()
            for b in (b"0123456789" if ch == "0" else ch.encode("ascii")):
                d.edge(s, b, t)
            s = t
        end = d.new()
        d.edge(s, 0x22, end)
        for b, t in follow.items():
            d.edge(end, b, t)
        return
    if a.kind in ("enum", "id"):
        for c in a.choices:
            end = d.lit(q, c.encode("utf-8") + b'"')
            for b, t in follow.items():
                d.edge(end, b, t)
        return
    close = d.new()
    for b, t in follow.items():
        d.edge(close, b, t)
    if a.kind == "bare":
        d.free(q, FreeGroup(BARE_BYTES, 1, a.max_len, {0x22: close}, filler=ord("0")))
    elif a.kind == "str":
        d.free(q, FreeGroup(JSON_STR_BYTES, 0, a.max_len, {0x22: close}))
    else:
        raise ValueError(a.kind)


def _build_json_dfa(specs: Sequence[CallSpec]) -> Dfa:
    specs = usable_specs(specs)
    d = Dfa()
    d.start = d.new()
    acc = d.new(accept=True)
    close1 = d.new()
    d.edge(close1, ord("}"), acc)
    for spec in specs:
        args = list(spec.args)
        n = len(args)
        n_req = sum(1 for a in args if a.required)
        after_comma: Dict[int, int] = {}

        def slot(j: int, s: int) -> None:
            cands = [j] if j < n_req else list(range(j, n))
            for k in cands:
                entry = d.lit(s, b'"' + args[k].name.encode("ascii") + b'":')
                follow: Dict[int, int] = {}
                if k + 1 < n:
                    if k + 1 not in after_comma:
                        after_comma[k + 1] = d.new()
                        slot(k + 1, after_comma[k + 1])
                    follow[ord(",")] = after_comma[k + 1]
                if k + 1 >= n_req:
                    follow[ord("}")] = close1
                _json_value(d, entry, args[k], follow)

        open_ = d.lit(d.start, b'{"name":"' + spec.name.encode("ascii") + b'","arguments":{')
        if n_req == 0:
            d.edge(open_, ord("}"), close1)
        if n:
            slot(0, open_)
    if not d.trans[d.start]:
        raise ValueError("沒有任何可用的工具")
    return d


def build_call_dfa(specs: Sequence[CallSpec], allow_none: bool = False, json: bool = False) -> Dfa:
    if json:
        if allow_none:
            raise ValueError("JSON 寫法的工具呼叫沒有 none")
        return _build_json_dfa(specs)
    specs = usable_specs(specs)
    d = Dfa()
    d.start = d.new()
    acc = d.new(accept=True)
    if allow_none:
        d.edge(d.lit(d.start, b"non"), ord("e"), acc)
    for spec in specs:
        args = list(spec.args)
        n = len(args)
        n_req = sum(1 for a in args if a.required)
        after_comma: Dict[int, int] = {}

        def slot(j: int, s: int) -> None:
            cands = [j] if j < n_req else list(range(j, n))
            for k in cands:
                entry = d.lit(s, args[k].name.encode("ascii") + b"=")
                follow: Dict[int, int] = {}
                if k + 1 < n:
                    if k + 1 not in after_comma:
                        after_comma[k + 1] = d.new()
                        slot(k + 1, after_comma[k + 1])
                    follow[ord(",")] = after_comma[k + 1]
                if k + 1 >= n_req:
                    follow[ord(")")] = acc
                _value(d, entry, args[k], follow)

        open_ = d.lit(d.start, spec.name.encode("ascii") + b"(")
        if n_req == 0:
            d.edge(open_, ord(")"), acc)
        if n:
            slot(0, open_)
    if not d.trans[d.start]:
        raise ValueError("沒有任何可用的呼叫，也不允許 none")
    return d


def check_live(d: Dfa) -> None:
    seen: Set[int] = set()
    stack = [d.start]
    while stack:
        s = stack.pop()
        if s in seen:
            continue
        seen.add(s)
        d.completion(d.norm(s))
        g = d.free_of.get(s)
        stack.extend(d.groups[g].exits.values() if g is not None else d.trans[s].values())
