from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from nslm.protocol.calls import ArgSpec, CallSpec

_WS = re.compile(r"\s+")
KINDS = ("fact", "preference", "event", "promise")


@dataclass
class MemoryItem:
    id: str
    text: str
    source: str = "使用者自述"
    time: str = "?"
    kind: str = "fact"
    tags: str = ""


def _grams(text: str) -> set:
    t = _WS.sub("", text.lower())
    return {t[i:i + 2] for i in range(len(t) - 1)} | set(t)


def _parse_day(s: str) -> Optional[date]:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def age_label(then: str, now: str) -> str:
    a, b = _parse_day(then), _parse_day(now)
    if a is None or b is None or b < a:
        return ""
    d = (b - a).days
    if d == 0:
        return "今天"
    if d == 1:
        return "昨天"
    if d < 14:
        return f"{d} 天前"
    if d < 60:
        return f"{d // 7} 週前"
    if d < 730:
        return f"{d // 30} 個月前"
    return f"{d // 365} 年前"


NO_RESULT = "（沒有相關記憶）"
MIN_SCORE = 0.12


class MemoryStore:
    def __init__(self, path: Optional[Path] = None, clock: Optional[Callable[[], str]] = None, min_score: float = MIN_SCORE):
        self.path = Path(path) if path else None
        self.clock = clock or (lambda: "?")
        self.min_score = min_score
        self.items: List[MemoryItem] = []
        self.context = ""
        self._next = 1
        if self.path and self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.items = [MemoryItem(**d) for d in data["items"]]
            self._next = int(data.get("next", len(self.items) + 1))

    def _persist(self) -> None:
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"next": self._next, "items": [asdict(i) for i in self.items]}, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(self.path)

    def save(self, text: str, kind: str = "fact", source: str = "使用者自述", tags: str = "") -> MemoryItem:
        text = text.strip()
        for it in self.items:
            if it.text == text:
                if tags and tags not in it.tags:
                    it.tags = (it.tags + " " + tags).strip()
                    self._persist()
                return it
        item = MemoryItem(f"m{self._next}", text, source, self.clock(), kind if kind in KINDS else "fact", tags.strip())
        self._next += 1
        self.items.append(item)
        self._persist()
        return item

    def forget(self, item_id: str) -> bool:
        n = len(self.items)
        self.items = [i for i in self.items if i.id != item_id]
        if len(self.items) != n:
            self._persist()
        return len(self.items) != n

    def search(self, query: str, k: int = 3, context: str = "") -> List[MemoryItem]:
        from .retrieval import Doc, Index
        index = Index([Doc(i.id, i.text, i.tags, i.time) for i in self.items])
        return [self.items[h.index] for h in index.search(query, k, context=context, min_score=self.min_score)]

    @staticmethod
    def render(items: Sequence[MemoryItem]) -> str:
        return "\n".join(f"- [{i.id}|{i.source}|{i.time}] {i.text}" for i in items) or NO_RESULT

    def render_result(self, items: Sequence[MemoryItem]) -> str:
        now = self.clock()
        out = []
        for i in items:
            age = age_label(i.time, now)
            out.append(f"- {i.id}{'（' + age + '）' if age else ''}{i.text}")
        return "\n".join(out) or NO_RESULT

    def as_message(self, items: Sequence[MemoryItem]) -> Dict[str, Any]:
        return {"role": "memory", "content": [asdict(i) for i in items]}

    def tool_specs(self, max_query_bytes: int = 120, max_text_bytes: int = 180, version: int = 1) -> List[CallSpec]:
        if version >= 2:
            return [
                CallSpec("mem_search", (ArgSpec("query", "str", max_len=max_query_bytes),),
                         desc="搜尋以前記住、關於使用者的事", json=True),
                CallSpec("mem_save", (ArgSpec("text", "str", max_len=max_text_bytes), ArgSpec("tags", "str", max_len=40, required=False)),
                         desc="記住一件之後用得到、關於使用者的事；tags 寫一到三個關鍵詞", json=True),
            ]
        return [
            CallSpec("mem_search", (ArgSpec("q", "str", max_len=max_query_bytes), ArgSpec("k", "int", required=False)),
                     desc="搜尋關於使用者的記憶"),
            CallSpec("mem_save", (ArgSpec("text", "str", max_len=max_text_bytes), ArgSpec("kind", "enum", KINDS, required=False),
                                  ArgSpec("tags", "str", max_len=40, required=False)),
                     desc="記住一件關於使用者的事；tags 寫幾個關鍵詞（例如：工作 職業）"),
        ]

    def tool_handlers(self) -> Dict[str, Callable[[Dict[str, Any]], str]]:
        def mem_search(args: Dict[str, Any]) -> str:
            k = min(max(int(args.get("k", 3)), 1), 5)
            return self.render_result(self.search(args.get("query", args.get("q", "")), k, context=self.context))

        def mem_save(args: Dict[str, Any]) -> str:
            if not args["text"].strip():
                return "沒有內容，未儲存"
            item = self.save(args["text"], args.get("kind", "fact"), tags=args.get("tags", ""))
            return f"已記住 [{item.id}]"

        return {"mem_search": mem_search, "mem_save": mem_save}
