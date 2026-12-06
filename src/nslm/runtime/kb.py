from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from nslm.protocol.calls import ArgSpec, CallSpec

from .retrieval import Doc, Index

NO_RESULT = "（知識庫裡沒有相關資料）"
MAX_PASSAGE = 300
MAX_HITS = 2
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*(.+?)\s*#*\s*$")
_PARA = re.compile(r"\n\s*\n")


def split_passages(text: str, limit: int = MAX_PASSAGE) -> List[str]:
    out: List[str] = []
    for para in _PARA.split(text or ""):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= limit:
            out.append(para)
            continue
        cur = ""
        for sent in re.split(r"(?<=[。！？!?])", para):
            if cur and len(cur) + len(sent) > limit:
                out.append(cur)
                cur = ""
            while len(sent) > limit:
                out.append(sent[:limit])
                sent = sent[limit:]
            cur += sent
        if cur:
            out.append(cur)
    return out


class KnowledgeBase:
    def __init__(self, docs: Sequence[Doc] = ()):
        self.docs: List[Doc] = list(docs)
        self._index: Optional[Index] = None
        self._titles: List[str] = []

    def __len__(self) -> int:
        return len(self.docs)

    def add(self, title: str, text: str, tags: str = "") -> int:
        n0 = len(self.docs)
        cur_title, buf = title, []
        if title and title not in self._titles:
            self._titles.append(title)

        def flush() -> None:
            for p in split_passages("\n".join(buf)):
                self.docs.append(Doc(f"k{len(self.docs) + 1}", p, tags, "?", cur_title))
            buf.clear()

        for line in (text or "").splitlines():
            m = _HEADING.match(line)
            if m:
                flush()
                cur_title = m.group(1) if not title else f"{title}：{m.group(1)}"
            else:
                buf.append(line)
        flush()
        self._index = None
        return len(self.docs) - n0

    def add_lore(self, entries: Iterable[Dict[str, Any]], title: str = "") -> int:
        n0 = len(self.docs)
        for e in entries:
            text = " ".join(str(e.get("text") or "").split())
            if text:
                keys = [str(k) for k in (e.get("keys") or [])]
                self.docs.append(Doc(f"k{len(self.docs) + 1}", text, " ".join(keys), "?", title or (keys[0] if keys else "")))
        self._index = None
        return len(self.docs) - n0

    def add_dir(self, folder: Path) -> int:
        n = 0
        folder = Path(folder)
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in (".txt", ".md") and f.is_file():
                    n += self.add(f.stem, f.read_text(encoding="utf-8", errors="replace"))
        return n

    def titles(self) -> List[str]:
        return list(self._titles)

    def search(self, query: str, k: int = MAX_HITS, context: str = "", title: str = "") -> str:
        if not self.docs:
            return NO_RESULT
        if title:
            index = Index([d for d in self.docs if d.title == title or d.title.startswith(title + "：")])
        else:
            if self._index is None:
                self._index = Index(self.docs)
            index = self._index
        lines = [f"- [{h.doc.title}] {h.evidence}" if h.doc.title else f"- {h.evidence}"
                 for h in index.search(query, max(1, min(k, MAX_HITS)), context=context)]
        return "\n".join(lines) or NO_RESULT


def tool_spec() -> CallSpec:
    return CallSpec("kb_search", (ArgSpec("query", "str", max_len=120),), desc="查知識庫：設定、文件、說明這類不是使用者個人的資料", json=True)
