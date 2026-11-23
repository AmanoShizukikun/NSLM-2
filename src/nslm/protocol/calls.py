r"""呼叫 DSL（nslm-chat/1.1）：工具呼叫、意圖動作、手勢提示共用同一套文法與型別。

文法（正規語言、長度有上限，所以一定會結束）：
    call   := "none" | name "(" [arg ("," arg)*] ")"
    arg    := key "=" value
    name, key := [a-z_][a-z0-9_]{0,31}
    value  := bare | int | float | bool | enum | id | str
        bare  := [A-Za-z0-9_\-:.]{1,max_len}
        int   := -?[0-9]{1,9}
        float := -?[0-9]{1,9}(\.[0-9]{1,6})?
        bool  := true | false
        enum, id := 規格列出的其中一個值（id 例如目前場景裡的物件）
        str   := '"' 任意文字 '"'　　不含 "、換行與控制字元；UTF-8 位元組數 ≤ max_len；沒有跳脫序列
參數順序固定：必填參數依宣告順序，之後是選填參數（可省略，但順序不變）。不允許巢狀、重複參數，
也不允許 session_id／turn_id 這類 metadata（由程式填）。

這個檔只做「規格、渲染、解析、驗證」，是受限解碼（nslm.runtime.grammar）之外獨立的一份實作：
壓力測試用它來驗證 FSM 產生的每一個呼叫，兩邊寫法不同，可以互相檢查。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .actions import RESERVED_ARG_NAMES, SkillSpec

NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,31}$")
BARE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-:."
_BARE_RE = re.compile(r"^[A-Za-z0-9_\-:.]+$")
_INT_RE = re.compile(r"^-?[0-9]{1,9}$")
_FLOAT_RE = re.compile(r"^-?[0-9]{1,9}(\.[0-9]{1,6})?$")
KINDS = ("bare", "int", "float", "bool", "enum", "id", "str")


class CallError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code, self.detail = code, detail
        super().__init__(f"{code}{(': ' + detail) if detail else ''}")


@dataclass(frozen=True)
class ArgSpec:
    name: str
    kind: str = "bare"
    choices: Tuple[str, ...] = ()   # enum：列舉值；id：允許的識別字（例如場景物件）
    max_len: int = 64               # bare：字元數上限；str：UTF-8 位元組數上限
    required: bool = True

    def __post_init__(self):
        if not NAME_RE.match(self.name) or self.name in RESERVED_ARG_NAMES:
            raise ValueError(f"參數名稱不合法：{self.name!r}")
        if self.kind not in KINDS:
            raise ValueError(f"未知的參數型別：{self.kind!r}")
        for c in self.choices:
            if not _BARE_RE.match(c) or len(c) > 64:
                raise ValueError(f"列舉值只能用 [A-Za-z0-9_-:.]，且不超過 64 字元：{c!r}")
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
    cue: bool = False               # 手勢提示：可以夾在回覆文字中間（不指向場景物件、不回報結果）

    def __post_init__(self):
        if not NAME_RE.match(self.name) or self.name == "none":
            raise ValueError(f"名稱不合法：{self.name!r}")
        names = [a.name for a in self.args]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}：參數名稱重複")
        seen_optional = False
        for a in self.args:
            if a.required and seen_optional:
                raise ValueError(f"{self.name}：必填參數必須排在選填參數之前")
            seen_optional = seen_optional or not a.required

    def signature(self) -> str:
        return f"{self.name}({','.join(a.signature() for a in self.args)})"

    @classmethod
    def from_skill(cls, skill: SkillSpec, scene_ids: Iterable[str] = (), cue: bool = False, desc: str = "") -> "CallSpec":
        """1.0 的 SkillSpec → 1.1：指向場景的參數變成 id 型別（可選值＝目前場景物件＋user）。"""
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
    """有規格時依規格的型別渲染（str 一律加引號），沒有時依值的外觀決定。"""
    args = args or {}
    spec = {s.name: s for s in specs or ()}.get(name)
    parts = []
    for k, v in args.items():
        kind = {a.name: a.kind for a in spec.args}.get(k) if spec else None
        parts.append(f'{k}="{v}"' if kind == "str" else f"{k}={_render_value(v)}")
    return f"{name}(" + ",".join(parts) + ")"


def parse_call(raw: str) -> Optional[Tuple[str, List[Tuple[str, str, bool]]]]:
    """只看語法。回傳 (名稱, [(鍵, 值原文, 是否加引號)])；"none" 回傳 None；語法錯誤丟 CallError(invalid_call)。"""
    s = raw
    if s == "none":
        return None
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


def validate_call(parsed: Optional[Tuple[str, List[Tuple[str, str, bool]]]], specs: Sequence[CallSpec]) -> Optional[Call]:
    """依規格檢查名稱、參數順序與型別，並把值轉成對應的 Python 型別。"""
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
        if (a.kind == "str") != quoted:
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
        elif a.kind in ("enum", "id"):
            if val not in a.choices:
                raise CallError("invalid_choice", f"{key}={val}")
            args[key] = val
        else:
            if len(val) > a.max_len:
                raise CallError("arg_too_long", key)
            args[key] = val
    missing = [a.name for a in spec.args if a.required and a.name not in args]
    if missing:
        raise CallError("missing_arg", ",".join(missing))
    return Call(name, args)


def usable_specs(specs: Sequence[CallSpec]) -> List[CallSpec]:
    """拿掉目前不可能被呼叫的規格：必填的 enum／id 參數沒有任何可選值（例如場景裡沒有物件）。
    選填參數沒有可選值時只拿掉那個參數。"""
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
            out.append(s if len(args) == len(s.args) else CallSpec(s.name, tuple(args), s.desc, s.cue))
    return out
