from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .actions import RESERVED_ARG_NAMES, SkillSpec

NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,31}$")
BARE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-:."
_BARE_RE = re.compile(r"^[A-Za-z0-9_\-:.]+$")
_CHOICE_RE = re.compile(r"^[A-Za-z0-9_\-:.぀-ヿ㐀-鿿]+$")
_INT_RE = re.compile(r"^-?[0-9]{1,9}$")
_FLOAT_RE = re.compile(r"^-?[0-9]{1,9}(\.[0-9]{1,6})?$")
KINDS = ("bare", "int", "float", "bool", "enum", "id", "str", "datetime")
_DATETIME_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}$")


class CallError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code, self.detail = code, detail
        super().__init__(f"{code}{(': ' + detail) if detail else ''}")


@dataclass(frozen=True)
class ArgSpec:
    name: str
    kind: str = "bare"
    choices: Tuple[str, ...] = ()
    max_len: int = 64
    required: bool = True

    def __post_init__(self):
        if not NAME_RE.match(self.name) or self.name in RESERVED_ARG_NAMES:
            raise ValueError(f"參數名稱不合法：{self.name!r}")
        if self.kind not in KINDS:
            raise ValueError(f"未知的參數型別：{self.kind!r}")
        for c in self.choices:
            if not _CHOICE_RE.match(c) or len(c) > 64:
                raise ValueError(f"列舉值只能用 [A-Za-z0-9_-:.] 或中日文字，且不超過 64 字元：{c!r}")
        if not (1 <= self.max_len <= 512):
            raise ValueError("max_len 必須在 1–512 之間")

    def signature(self) -> str:
        kind = "|".join(self.choices) if self.kind == "enum" and self.choices else self.kind
        return f"{self.name}{'' if self.required else '?'}:{kind}"


@dataclass(frozen=True)
class CallSpec:
    name: str
    args: Tuple[ArgSpec, ...] = ()
    desc: str = ""
    cue: bool = False
    json: bool = False
    one_of: Tuple[str, ...] = ()

    def __post_init__(self):
        if not NAME_RE.match(self.name) or self.name == "none":
            raise ValueError(f"名稱不合法：{self.name!r}")
        names = [a.name for a in self.args]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}：參數名稱重複")
        if any(n not in names for n in self.one_of):
            raise ValueError(f"{self.name}：one_of 列了不存在的參數")
        seen_optional = False
        for a in self.args:
            if a.required and seen_optional:
                raise ValueError(f"{self.name}：必填參數必須排在選填參數之前")
            seen_optional = seen_optional or not a.required

    def signature(self) -> str:
        return f"{self.name}({','.join(a.signature() for a in self.args)})"

    @classmethod
    def from_skill(cls, skill: SkillSpec, scene_ids: Iterable[str] = (), cue: bool = False, desc: str = "") -> "CallSpec":
        ids = tuple(dict.fromkeys(list(scene_ids) + ["user"]))
        return cls(skill.name, tuple(ArgSpec(a, "id", ids) if a in skill.target_args else ArgSpec(a) for a in skill.args),
                   desc=desc, cue=cue)


@dataclass
class Call:
    name: str
    args: Dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        return render_call(self.name, self.args)


def _render_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    return s if _BARE_RE.match(s) else '"' + s + '"'


def render_call(name: str, args: Optional[Dict[str, Any]] = None, specs: Optional[Sequence[CallSpec]] = None) -> str:
    args = args or {}
    spec = {s.name: s for s in specs or ()}.get(name)
    parts = []
    for k, v in args.items():
        kind = {a.name: a.kind for a in spec.args}.get(k) if spec else None
        parts.append(f'{k}="{v}"' if kind == "str" else f"{k}={_render_value(v)}")
    return f"{name}(" + ",".join(parts) + ")"


JSON_HEAD = '{"name":"'
JSON_MID = '","arguments":{'
JSON_TAIL = "}}"
_JSON_LIT_RE = re.compile(r"-?[0-9]{1,9}(\.[0-9]{1,6})?|true|false")


def render_tool_call(name: str, args: Optional[Dict[str, Any]] = None, specs: Optional[Sequence[CallSpec]] = None) -> str:
    args = args or {}
    spec = {s.name: s for s in specs or ()}.get(name)
    if spec is not None:
        kinds = {a.name: a.kind for a in spec.args}
        keys = [a.name for a in spec.args if a.name in args] + [k for k in args if k not in kinds]
    else:
        kinds, keys = {}, list(args)
    parts = []
    for k in keys:
        v, kind = args[k], kinds.get(k)
        if kind in ("int", "float", "bool") or (kind is None and isinstance(v, (bool, int, float))):
            lit = ("true" if v else "false") if isinstance(v, bool) or kind == "bool" and isinstance(v, bool) else repr(v)
            if kind == "bool" and not isinstance(v, bool):
                lit = "true" if str(v) == "true" else "false"
            parts.append(f'"{k}":{lit}')
        else:
            parts.append(f'"{k}":"{v}"')
    return JSON_HEAD + name + JSON_MID + ",".join(parts) + JSON_TAIL


def _parse_json_call(s: str) -> Tuple[str, List[Tuple[str, str, Any]]]:
    if not (s.startswith(JSON_HEAD) and s.endswith(JSON_TAIL)):
        raise CallError("invalid_call", f"無法解析：{s[:40]!r}")
    i = s.find(JSON_MID, len(JSON_HEAD))
    if i < 0 or not NAME_RE.match(s[len(JSON_HEAD):i]):
        raise CallError("invalid_call", f"名稱格式錯誤：{s[:40]!r}")
    name, inner = s[len(JSON_HEAD):i], s[i + len(JSON_MID):-len(JSON_TAIL)]
    out: List[Tuple[str, str, Any]] = []
    pos, n = 0, len(inner)
    while pos < n:
        if inner[pos] != '"':
            raise CallError("invalid_call", f"參數格式錯誤：{inner[pos:pos + 40]!r}")
        end = inner.find('":', pos + 1)
        if end < 0 or not NAME_RE.match(inner[pos + 1:end]):
            raise CallError("invalid_call", f"參數名稱錯誤：{inner[pos:pos + 40]!r}")
        key, pos = inner[pos + 1:end], end + 2
        if pos < n and inner[pos] == '"':
            close = inner.find('"', pos + 1)
            if close < 0:
                raise CallError("invalid_call", "字串沒有結尾引號")
            val, flag, pos = inner[pos + 1:close], "j", close + 1
            if "\\" in val or any(ord(c) < 0x20 for c in val):
                raise CallError("invalid_call", "字串含 \\ 或控制字元")
        else:
            m = _JSON_LIT_RE.match(inner, pos)
            if not m:
                raise CallError("invalid_call", f"值的格式錯誤：{inner[pos:pos + 20]!r}")
            val, flag, pos = m.group(0), "jl", m.end()
        out.append((key, val, flag))
        if pos < n:
            if inner[pos] != "," or pos + 1 >= n:
                raise CallError("invalid_call", f"參數之間必須用逗號分隔：{inner[pos:pos + 10]!r}")
            pos += 1
    return name, out


def parse_call(raw: str) -> Optional[Tuple[str, List[Tuple[str, str, Any]]]]:
    s = raw
    if s == "none":
        return None
    if s.startswith("{"):
        return _parse_json_call(s)
    i = s.find("(")
    if i <= 0 or not s.endswith(")") or not NAME_RE.match(s[:i]):
        raise CallError("invalid_call", f"無法解析：{s[:40]!r}")
    name, inner = s[:i], s[i + 1:-1]
    out: List[Tuple[str, str, bool]] = []
    pos, n = 0, len(inner)
    while pos < n:
        eq = inner.find("=", pos)
        if eq < 0 or not NAME_RE.match(inner[pos:eq]):
            raise CallError("invalid_call", f"參數格式錯誤：{inner[pos:pos + 40]!r}")
        key = inner[pos:eq]
        pos = eq + 1
        if pos < n and inner[pos] == '"':
            end = inner.find('"', pos + 1)
            if end < 0:
                raise CallError("invalid_call", "字串沒有結尾引號")
            val, quoted, pos = inner[pos + 1:end], True, end + 1
            if any(ord(c) < 0x20 or ord(c) == 0x7F for c in val):
                raise CallError("invalid_call", "字串含控制字元")
        else:
            end = inner.find(",", pos)
            end = n if end < 0 else end
            val, quoted, pos = inner[pos:end], False, end
            if not _BARE_RE.match(val):
                raise CallError("invalid_call", f"值的格式錯誤：{val[:40]!r}")
        out.append((key, val, quoted))
        if pos < n:
            if inner[pos] != "," or pos + 1 >= n:
                raise CallError("invalid_call", f"參數之間必須用逗號分隔：{inner[pos:pos + 10]!r}")
            pos += 1
    return name, out


def validate_call(parsed: Optional[Tuple[str, List[Tuple[str, str, bool]]]], specs: Sequence[CallSpec],
                  require_one_of: bool = True) -> Optional[Call]:
    if parsed is None:
        return None
    name, items = parsed
    spec = {s.name: s for s in specs}.get(name)
    if spec is None:
        raise CallError("unknown_name", name)
    order = {a.name: i for i, a in enumerate(spec.args)}
    last = -1
    args: Dict[str, Any] = {}
    for key, val, quoted in items:
        if key not in order:
            raise CallError("unexpected_arg", key)
        if order[key] <= last:
            raise CallError("arg_order", key)
        last = order[key]
        a = spec.args[order[key]]
        if quoted == "j":
            if a.kind not in ("str", "enum", "id", "bare", "datetime"):
                raise CallError("arg_type", f"{key}：要寫成數字或 true／false，不加引號")
        elif quoted == "jl":
            if a.kind not in ("int", "float", "bool"):
                raise CallError("arg_type", f"{key}：要加引號")
        elif (a.kind == "str") != quoted:
            raise CallError("arg_type", f"{key}：{'需要' if a.kind == 'str' else '不可以'}加引號")
        if a.kind == "str":
            if len(val.encode("utf-8")) > a.max_len:
                raise CallError("arg_too_long", key)
            args[key] = val
        elif a.kind == "int":
            if not _INT_RE.match(val):
                raise CallError("arg_type", f"{key}={val}")
            args[key] = int(val)
        elif a.kind == "float":
            if not _FLOAT_RE.match(val):
                raise CallError("arg_type", f"{key}={val}")
            args[key] = float(val)
        elif a.kind == "bool":
            if val not in ("true", "false"):
                raise CallError("arg_type", f"{key}={val}")
            args[key] = val == "true"
        elif a.kind == "datetime":
            if not _DATETIME_RE.match(val):
                raise CallError("arg_type", f"{key}：要寫成 YYYY-MM-DD HH:MM")
            args[key] = val
        elif a.kind in ("enum", "id"):
            if val not in a.choices:
                raise CallError("invalid_choice", f"{key}={val}")
            args[key] = val
        else:
            if not _BARE_RE.match(val):
                raise CallError("arg_type", f"{key}={val[:20]}")
            if len(val) > a.max_len:
                raise CallError("arg_too_long", key)
            args[key] = val
    missing = [a.name for a in spec.args if a.required and a.name not in args]
    if missing:
        raise CallError("missing_arg", ",".join(missing))
    if require_one_of and spec.one_of and not any(n in args for n in spec.one_of):
        raise CallError("missing_arg", " 或 ".join(spec.one_of))
    return Call(name, args)


def usable_specs(specs: Sequence[CallSpec]) -> List[CallSpec]:
    out = []
    for s in specs:
        args, ok = [], True
        for a in s.args:
            if a.kind in ("enum", "id") and not a.choices:
                if a.required:
                    ok = False
                    break
                continue
            args.append(a)
        if ok:
            kept = tuple(n for n in s.one_of if any(a.name == n for a in args))
            out.append(s if len(args) == len(s.args) else CallSpec(s.name, tuple(args), s.desc, s.cue, s.json, kept))
    return out
