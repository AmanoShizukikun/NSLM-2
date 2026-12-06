from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

_NAME = r"[a-z_][a-z0-9_]{0,31}"
_VALUE = r"[A-Za-z0-9_\-:.]{1,64}"
_ACTION_RE = re.compile(rf"^({_NAME})\((.*)\)$", re.S)
_ARG_RE = re.compile(rf"^({_NAME})=({_VALUE})$")
RESERVED_ARG_NAMES = {"session_id", "turn_id", "action_id", "user_id", "timestamp"}


class ActionError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code, self.detail = code, detail
        super().__init__(f"{code}{(': ' + detail) if detail else ''}")


@dataclass(frozen=True)
class SkillSpec:
    name: str
    args: List[str] = field(default_factory=list)
    target_args: Set[str] = field(default_factory=set)


@dataclass
class ActionIntent:
    skill: str
    args: Dict[str, str]

    def render(self) -> str:
        return f"{self.skill}(" + ",".join(f"{k}={v}" for k, v in self.args.items()) + ")"


def parse_action(raw: str) -> Optional[ActionIntent]:
    s = raw.strip()
    if s in ("none", "none()"):
        return None
    m = _ACTION_RE.match(s)
    if not m:
        raise ActionError("invalid_action", f"無法解析：{s[:40]!r}")
    skill, inner = m.group(1), m.group(2).strip()
    args: Dict[str, str] = {}
    if inner:
        for part in inner.split(","):
            am = _ARG_RE.match(part.strip())
            if not am:
                raise ActionError("invalid_action", f"參數格式錯誤：{part.strip()[:40]!r}")
            k, v = am.group(1), am.group(2)
            if k in args:
                raise ActionError("invalid_action", f"重複參數：{k}")
            if k in RESERVED_ARG_NAMES:
                raise ActionError("invalid_action", f"模型不得產生 metadata 參數：{k}")
            args[k] = v
    return ActionIntent(skill, args)


def validate_action(intent: Optional[ActionIntent], skills: Iterable[SkillSpec], scene_ids: Iterable[str]) -> Optional[ActionIntent]:
    if intent is None:
        return None
    table = {s.name: s for s in skills}
    if intent.skill not in table:
        raise ActionError("unknown_skill", intent.skill)
    spec = table[intent.skill]
    missing = [a for a in spec.args if a not in intent.args]
    if missing:
        raise ActionError("missing_arg", ",".join(missing))
    extra = [a for a in intent.args if a not in spec.args]
    if extra:
        raise ActionError("unexpected_arg", ",".join(extra))
    valid_targets = set(scene_ids) | {"user"}
    for a in spec.target_args:
        if intent.args.get(a) not in valid_targets:
            raise ActionError("invalid_target", f"{a}={intent.args.get(a)}")
    return intent
