from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from nslm.protocol.calls import ArgSpec, CallSpec

MAX_SKILLS, NAME_CHARS, DESC_CHARS, BODY_CHARS = 8, 12, 30, 600
RESULT_TOKENS = 160
_NAME = re.compile(r"^[A-Za-z0-9_\-぀-ヿ㐀-鿿]+$")
ERR_UNKNOWN = "錯誤：沒有這個技能"


@dataclass(frozen=True)
class Skill:
    name: str
    desc: str
    body: str


def _clean(text: Any, limit: int) -> str:
    s = "".join(" " if (ord(c) < 0x20 and c != "\n") or ord(c) == 0x7F else c for c in str(text or "")).strip()
    return s[:limit]


class SkillSet:
    def __init__(self, skills: Sequence[Skill] = ()):
        self.skills: List[Skill] = list(skills)[:MAX_SKILLS]

    @classmethod
    def from_json(cls, raw: Any) -> "SkillSet":
        out, seen = [], set()
        for it in raw if isinstance(raw, list) else []:
            if not isinstance(it, dict):
                continue
            name = str(it.get("name") or "").strip()
            body = _clean(it.get("body"), BODY_CHARS)
            if not name or len(name) > NAME_CHARS or not _NAME.match(name) or not body or name in seen:
                continue
            seen.add(name)
            out.append(Skill(name, _clean(it.get("desc"), DESC_CHARS).replace("\n", " "), body))
        return cls(out)

    def __len__(self) -> int:
        return len(self.skills)

    def names(self) -> List[str]:
        return [s.name for s in self.skills]

    def get(self, name: str) -> Optional[Skill]:
        return next((s for s in self.skills if s.name == name), None)

    def spec(self) -> CallSpec:
        listing = "；".join(f"{s.name}＝{s.desc}" if s.desc else s.name for s in self.skills)
        return CallSpec("skill_load", (ArgSpec("name", "enum", choices=tuple(self.names())),),
                        desc="需要照固定做法時先載入：" + listing, json=True)

    def load(self, args: Dict[str, Any]) -> str:
        sk = self.get(str(args.get("name") or ""))
        return f"〔{sk.name}的做法〕{sk.body}" if sk is not None else ERR_UNKNOWN

    def view(self) -> List[Dict[str, str]]:
        return [{"name": s.name, "desc": s.desc} for s in self.skills]
