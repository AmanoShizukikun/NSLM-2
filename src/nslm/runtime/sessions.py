from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
MAX_RECORD_CHARS = 20000


def safe_id(conv_id: Any) -> str:
    s = str(conv_id or "")
    return s if _ID.match(s) else ""


class SessionStore:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else None
        self._mem: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)

    def _file(self, conv_id: str, suffix: str) -> Optional[Path]:
        cid = safe_id(conv_id)
        return self.root / f"{cid}{suffix}" if (cid and self.root is not None) else None

    def append(self, conv_id: str, record: Dict[str, Any]) -> None:
        f = self._file(conv_id, ".jsonl")
        if f is None:
            return
        line = json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **record}, ensure_ascii=False)
        if len(line) > MAX_RECORD_CHARS:
            line = json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": record.get("kind", "?"), "truncated": True,
                               "head": line[:4000]}, ensure_ascii=False)
        with self._lock:
            with open(f, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")

    def read(self, conv_id: str, limit: int = 0) -> List[Dict[str, Any]]:
        f = self._file(conv_id, ".jsonl")
        if f is None or not f.exists():
            return []
        out = []
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out[-limit:] if limit else out

    def export(self, conv_id: str) -> str:
        f = self._file(conv_id, ".jsonl")
        return f.read_text(encoding="utf-8") if (f is not None and f.exists()) else ""

    def state(self, conv_id: str) -> Dict[str, Any]:
        f = self._file(conv_id, ".state.json")
        if f is None:
            return self._mem.setdefault(str(conv_id or ""), {})
        try:
            obj = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except (OSError, ValueError):
            obj = {}
        return obj if isinstance(obj, dict) else {}

    def save_state(self, conv_id: str, state: Dict[str, Any]) -> None:
        f = self._file(conv_id, ".state.json")
        if f is None:
            self._mem[str(conv_id or "")] = state
            if len(self._mem) > 64:
                self._mem.pop(next(iter(self._mem)))
            return
        with self._lock:
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(f)

    def list(self) -> List[Dict[str, Any]]:
        if self.root is None:
            return []
        out = []
        for f in self.root.glob("*.jsonl"):
            try:
                turns = sum(1 for line in open(f, encoding="utf-8") if '"kind": "turn"' in line)
                out.append({"id": f.stem, "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)), "turns": turns})
            except OSError:
                continue
        return sorted(out, key=lambda x: x["updated"], reverse=True)

    def fork(self, src: str, dst: str) -> bool:
        ok = False
        for suffix in (".jsonl", ".state.json"):
            a, b = self._file(src, suffix), self._file(dst, suffix)
            if a is not None and b is not None and a.exists() and not b.exists():
                b.write_bytes(a.read_bytes())
                ok = True
        return ok

    def delete(self, conv_id: str) -> bool:
        ok = False
        for suffix in (".jsonl", ".state.json"):
            f = self._file(conv_id, suffix)
            if f is not None and f.exists():
                f.unlink()
                ok = True
        self._mem.pop(str(conv_id or ""), None)
        return ok
