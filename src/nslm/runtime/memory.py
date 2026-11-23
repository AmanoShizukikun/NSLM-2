"""外部持久記憶（應用層）：使用者偏好、事件、約定。模型透過工具 mem_search／mem_save 使用，
也可以由應用層挑幾筆放進「常駐記憶」（跟著 system 區塊一起快取）。

檢索是決定性的字元 bigram 重疊（不需要額外模型、不需要網路，RK3399 上也只是幾毫秒），
足夠讓「之前說過的事」被找回來；之後要換成向量檢索時，介面不變。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    tags: str = ""                 # 關鍵詞（空白分隔）：存的時候順手寫下「這件事是關於什麼」，之後換個問法也找得到


def _grams(text: str) -> set:
    t = _WS.sub("", text.lower())
    return {t[i:i + 2] for i in range(len(t) - 1)} | set(t)


def _parse_day(s: str) -> Optional[date]:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def age_label(then: str, now: str) -> str:
    """兩個 ISO 日期 → 「今天／昨天／3 天前／2 週前／4 個月前」；看不懂就回空字串。"""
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
MIN_SCORE = 0.12   # 低於這個分數視為無關：壓力測試的 29 個正確查詢最低 0.25（沒有 tags 的換句話問法約 0.15），
                   # 無關配對 98% 在 0.12 以下


class MemoryStore:
    def __init__(self, path: Optional[Path] = None, clock: Optional[Callable[[], str]] = None, min_score: float = MIN_SCORE):
        self.path = Path(path) if path else None
        self.clock = clock or (lambda: "?")
        self.min_score = min_score
        self.items: List[MemoryItem] = []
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
            tmp.replace(self.path)                           # 原子替換：寫到一半斷電也不會留下壞檔

    def save(self, text: str, kind: str = "fact", source: str = "使用者自述", tags: str = "") -> MemoryItem:
        text = text.strip()
        for it in self.items:                                # 同一句話不重複存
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

    def search(self, query: str, k: int = 3) -> List[MemoryItem]:
        q = _grams(query)
        if not q:
            return []
        scored: List[Tuple[float, int, MemoryItem]] = []
        for idx, it in enumerate(self.items):
            g = _grams(it.text)
            for tag in it.tags.split():                      # 關鍵詞整個算、也拆成 bigram 算，而且加重
                g |= _grams(tag)
            hit = len(q & g) + 2 * sum(1 for tag in it.tags.split() if tag and tag in query)
            score = hit / (len(q) ** 0.5 * max(len(g), 1) ** 0.5)
            if hit and score >= self.min_score:              # 只回相關的：單字重疊（「我」「的」）不算數
                scored.append((score, idx, it))
        scored.sort(key=lambda x: (-x[0], -x[1]))            # 分數高的優先；同分時新的優先
        return [it for _, _, it in scored[:max(1, k)]]

    @staticmethod
    def render(items: Sequence[MemoryItem]) -> str:
        """完整格式（含來源與日期），除錯用。"""
        return "\n".join(f"- [{i.id}|{i.source}|{i.time}] {i.text}" for i in items) or NO_RESULT

    def render_result(self, items: Sequence[MemoryItem]) -> str:
        """mem_search 的工具結果（精簡格式）：`- m3（2 週前）使用者養了一隻叫麻糬的貓`。
        來源欄幾乎都是「使用者自述」，不放；日期換成相對時間，模型才說得出「你上個月說過」。"""
        now = self.clock()
        out = []
        for i in items:
            age = age_label(i.time, now)
            out.append(f"- {i.id}{'（' + age + '）' if age else ''}{i.text}")
        return "\n".join(out) or NO_RESULT

    def as_message(self, items: Sequence[MemoryItem]) -> Dict[str, Any]:
        """給 chat template 的 memory 訊息（[id|來源|時間] 內容）。"""
        return {"role": "memory", "content": [asdict(i) for i in items]}

    # ---------- 工具介面 ----------
    def tool_specs(self, max_query_bytes: int = 60, max_text_bytes: int = 120) -> List[CallSpec]:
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
            return self.render_result(self.search(args["q"], k))

        def mem_save(args: Dict[str, Any]) -> str:
            if not args["text"].strip():
                return "沒有內容，未儲存"
            item = self.save(args["text"], args.get("kind", "fact"), tags=args.get("tags", ""))
            return f"已記住 [{item.id}]"

        return {"mem_search": mem_search, "mem_save": mem_save}
