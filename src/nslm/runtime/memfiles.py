from __future__ import annotations

import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from nslm.protocol.calls import ArgSpec, CallSpec

from .memdb import SENSITIVE

FACT_PREFIX = "- [stated] "
MAX_TITLE = 40
MAX_CONTENT = 600
MAX_FILES = 64
MAX_READ = 4
INDEX_LIMIT = 24
TRASH = ".trash"
TITLE_SPLIT = re.compile(r"[、,，;；\n]+")
FACT_SPLIT = re.compile(r"[;\n]")
_BAD_TITLE = re.compile(r"[\\/:*?\"<>|#\[\]、,;\x00-\x1f\x7f]")
_PIECE = re.compile(r"^(?:- )?\[stated\] (\S.*)$")
_RESERVED = {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)}

ERR_TITLE = "錯誤：標題要 1 到 40 字，不能有 / \\ : * ? \" < > | # [ ] 、 , ; 這些符號"
ERR_EMPTY = "錯誤：沒有內容"
ERR_FORMAT = "錯誤：每一條都要寫成「[stated] 使用者說的事」，多條用；分開"
ERR_LONG = "錯誤：內容太長（一個記憶最多 600 字），拆成兩個主題或寫精簡一點"
ERR_SENSITIVE = "錯誤：密碼、卡號、身分證、電話這類資料不能記"
ERR_FULL = "錯誤：記憶已經有 64 個了，先刪掉用不到的"
ERR_NO_TITLES = "錯誤：沒有要讀的標題"
ERR_OLD_EMPTY = "錯誤：old 要寫檔案裡要改的那段原文"
ERR_OLD_MISSING = "錯誤：「{title}」裡找不到 old 這段文字，先用 mem_read 看原文"
ERR_OLD_MANY = "錯誤：old 這段文字在「{title}」裡出現不只一次，多寫一點前後文"
NOT_FOUND = "（沒有「{title}」這個記憶）"
SAVED = "已儲存記憶：{title}"
EDITED = "已修改記憶：{title}"
DELETED = "已刪除記憶：{title}"
INDEX_HEAD = "記憶檔："


def clean_title(title: str) -> Optional[str]:
    t = " ".join(unicodedata.normalize("NFKC", str(title or "")).split())
    if not t or len(t) > MAX_TITLE or _BAD_TITLE.search(t) or t.startswith(".") or t.endswith(".") \
            or t.casefold() in _RESERVED:
        return None
    return t


def title_key(title: str) -> str:
    return title.casefold()


def clean_content(content: str) -> Tuple[Optional[str], str]:
    text = unicodedata.normalize("NFKC", str(content or "")).replace("\r", "")
    pieces = [x for x in (" ".join(p.split()) for p in FACT_SPLIT.split(text)) if x]
    if not pieces:
        return None, ERR_EMPTY
    facts = []
    for piece in pieces:
        m = _PIECE.match(piece)
        if m is None:
            return None, ERR_FORMAT
        facts.append(FACT_PREFIX + m.group(1))
    body = "\n".join(facts)
    if len(body) > MAX_CONTENT:
        return None, ERR_LONG
    if sensitive(body):
        return None, ERR_SENSITIVE
    return body, ""


def sensitive(text: str) -> bool:
    return bool(SENSITIVE.search(text) or SENSITIVE.search(text.casefold()))


def render_file(title: str, body: str) -> str:
    return f"# {title}\n{body}\n"


def parse_file(text: str) -> Tuple[str, str]:
    lines = text.replace("\r", "").split("\n")
    title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else ""
    return title, "\n".join(x for x in lines[1:] if x.strip())


@dataclass
class Undo:
    title: str
    before: Optional[str]


class MemoryFiles:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._undo: Dict[str, Undo] = {}
        self.last_undo: Optional[str] = None

    def _files(self) -> Dict[str, Tuple[str, Path]]:
        out: Dict[str, Tuple[str, Path]] = {}
        if not self.root.is_dir():
            return out
        for p in self.root.glob("*.md"):
            title = clean_title(p.stem)
            if title is not None:
                out[title_key(title)] = (title, p)
        return out

    def titles(self) -> List[str]:
        files = self._files()
        ordered = sorted(files.values(), key=lambda tp: tp[1].stat().st_mtime, reverse=True)
        return [t for t, _ in ordered]

    def index_text(self, limit: int = INDEX_LIMIT) -> str:
        titles = self.titles()[:limit]
        return INDEX_HEAD + "、".join(titles) if titles else ""

    def body(self, title: str) -> Optional[str]:
        t = clean_title(title)
        hit = self._files().get(title_key(t)) if t else None
        if hit is None:
            return None
        return parse_file(hit[1].read_text(encoding="utf-8"))[1]

    def _remember(self, title: str, before: Optional[str]) -> None:
        uid = f"mf{int(time.time() * 1000):x}"
        self._undo[uid] = Undo(title, before)
        while len(self._undo) > 32:
            self._undo.pop(next(iter(self._undo)))
        self.last_undo = uid

    def _put(self, title: str, body: str, path: Optional[Path]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        target = path or self.root / f"{title}.md"
        tmp = target.with_suffix(".md.tmp")
        tmp.write_text(render_file(title, body), encoding="utf-8")
        os.replace(tmp, target)

    def _trash(self, path: Path) -> None:
        bin_ = self.root / TRASH
        bin_.mkdir(parents=True, exist_ok=True)
        os.replace(path, bin_ / f"{path.stem}.{int(time.time() * 1000)}.md")

    def write(self, title: str, content: str) -> str:
        t = clean_title(title)
        if t is None:
            return ERR_TITLE
        if sensitive(t):
            return ERR_SENSITIVE
        body, err = clean_content(content)
        if body is None:
            return err
        with self._lock:
            files = self._files()
            hit = files.get(title_key(t))
            if hit is None and len(files) >= MAX_FILES:
                return ERR_FULL
            before = parse_file(hit[1].read_text(encoding="utf-8"))[1] if hit else None
            self._put(hit[0] if hit else t, body, hit[1] if hit else None)
            self._remember(hit[0] if hit else t, before)
            return SAVED.format(title=hit[0] if hit else t)

    def read(self, titles: str) -> str:
        names = [x.strip() for x in TITLE_SPLIT.split(str(titles or "")) if x.strip()][:MAX_READ]
        if not names:
            return ERR_NO_TITLES
        files = self._files()
        out = []
        for name in names:
            t = clean_title(name)
            hit = files.get(title_key(t)) if t else None
            if hit is None:
                out.append(NOT_FOUND.format(title=name))
                continue
            out.append(f"## {hit[0]}\n{parse_file(hit[1].read_text(encoding='utf-8'))[1]}")
        return "\n".join(out)

    def edit(self, title: str, old: str, new: str) -> str:
        t = clean_title(title)
        if t is None:
            return ERR_TITLE
        old = unicodedata.normalize("NFKC", str(old or "")).strip()
        new = unicodedata.normalize("NFKC", str(new or "")).strip()
        if not old:
            return ERR_OLD_EMPTY
        with self._lock:
            hit = self._files().get(title_key(t))
            if hit is None:
                return NOT_FOUND.format(title=t)
            before = parse_file(hit[1].read_text(encoding="utf-8"))[1]
            count = before.count(old)
            if count == 0:
                return ERR_OLD_MISSING.format(title=hit[0])
            if count > 1:
                return ERR_OLD_MANY.format(title=hit[0])
            after = "\n".join(x for x in before.replace(old, new).split("\n") if x.strip())
            if not after:
                self._trash(hit[1])
                self._remember(hit[0], before)
                return DELETED.format(title=hit[0])
            body, err = clean_content(after)
            if body is None:
                return err
            self._put(hit[0], body, hit[1])
            self._remember(hit[0], before)
            return EDITED.format(title=hit[0])

    def delete(self, title: str) -> str:
        t = clean_title(title)
        if t is None:
            return ERR_TITLE
        with self._lock:
            hit = self._files().get(title_key(t))
            if hit is None:
                return NOT_FOUND.format(title=t)
            before = parse_file(hit[1].read_text(encoding="utf-8"))[1]
            self._trash(hit[1])
            self._remember(hit[0], before)
            return DELETED.format(title=hit[0])

    def undo(self, uid: str) -> bool:
        with self._lock:
            u = self._undo.pop(str(uid or ""), None)
            if u is None:
                return False
            hit = self._files().get(title_key(u.title))
            if u.before is None:
                if hit is not None:
                    self._trash(hit[1])
                return True
            self._put(hit[0] if hit else u.title, u.before, hit[1] if hit else None)
            return True

    def take_undo(self) -> Optional[str]:
        uid, self.last_undo = self.last_undo, None
        return uid


def tool_specs() -> Tuple[CallSpec, CallSpec, CallSpec, CallSpec]:
    return (
        CallSpec("mem_write", (ArgSpec("title", "str", max_len=120), ArgSpec("content", "str", max_len=512)),
                 desc="新增或整個重寫一個記憶：title 是主題，content 寫使用者親口說的事，每條寫成「[stated] …」，多條用；分開", json=True),
        CallSpec("mem_read", (ArgSpec("titles", "str", max_len=240),), desc="讀記憶的內容；titles 是記憶檔的標題，多個用、分開", json=True),
        CallSpec("mem_edit", (ArgSpec("title", "str", max_len=120), ArgSpec("old", "str", max_len=240), ArgSpec("new", "str", max_len=240)),
                 desc="改記憶裡的一段：old 是原文，new 是改好的（空的就是刪掉那段）", json=True),
        CallSpec("mem_delete", (ArgSpec("title", "str", max_len=120),), desc="刪掉整個記憶", json=True),
    )
