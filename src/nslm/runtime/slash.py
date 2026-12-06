from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nslm.protocol.calls import CallError, CallSpec, validate_call

ALIASES: Tuple[Tuple[str, str], ...] = (
    ("記憶", "mem_read"), ("讀記憶", "mem_read"), ("記住", "mem_write"), ("改記憶", "mem_edit"), ("刪記憶", "mem_delete"),
    ("提醒", "remind_add"), ("提醒清單", "remind_list"),
    ("取消提醒", "remind_cancel"), ("時間", "current_time"), ("計算", "calc"), ("算", "calc"),
    ("裝置狀態", "device_status"), ("手機狀態", "device_status"), ("手電筒", "flashlight_set"), ("音量", "volume_set"),
    ("知識庫", "kb_search"), ("查資料", "kb_search"), ("查網頁", "web_search"), ("搜尋", "web_search"), ("讀網頁", "web_fetch"),
)
HELP_NAMES = ("help", "?", "指令", "工具", "說明")
TRUE_WORDS = ("true", "on", "1", "yes", "開", "是")
FALSE_WORDS = ("false", "off", "0", "no", "關", "否")
ERR_DISABLED = "這個工具目前是關閉的，到設定裡打開才能用"
ERR_QUOTE = "引號沒有成對"
ERR_JSON = "JSON 的格式不對，要寫成 {\"參數\":值}"
ERR_EXTRA = "參數太多了"
NO_COMMANDS = "目前沒有可以用的指令"


@dataclass
class Slash:
    kind: str
    name: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    text: str = ""


def usage(spec: CallSpec) -> str:
    parts = [f"<{a.name}>" if a.required else f"[{a.name}]" for a in spec.args]
    return " ".join(["/" + spec.name] + parts)


def help_text(specs: Sequence[CallSpec]) -> str:
    if not specs:
        return NO_COMMANDS
    lines = []
    for s in specs:
        al = [a for a, n in ALIASES if n == s.name]
        lines.append(usage(s) + (f"　{s.desc}" if s.desc else "") + (f"（也可以打 /{'、/'.join(al)}）" if al else ""))
    return "\n".join(lines)


def _tokens(s: str) -> Optional[List[Tuple[str, bool]]]:
    out: List[Tuple[str, bool]] = []
    i, n = 0, len(s)
    while i < n:
        if s[i].isspace():
            i += 1
            continue
        if s[i] == '"':
            j = s.find('"', i + 1)
            if j < 0:
                return None
            out.append((s[i + 1:j], True))
            i = j + 1
        else:
            j = i
            while j < n and not s[j].isspace():
                j += 1
            out.append((s[i:j], False))
            i = j
    return out


def _clean(v: str) -> str:
    return "".join(" " if ord(c) < 0x20 or ord(c) == 0x7F else c for c in v).strip()


def _item(spec: CallSpec, key: str, val: str) -> Tuple[str, str, str]:
    kind = {a.name: a.kind for a in spec.args}.get(key)
    if kind in ("int", "float"):
        return key, val.strip(), "jl"
    if kind == "bool":
        low = val.strip().lower()
        return key, "true" if low in TRUE_WORDS else "false" if low in FALSE_WORDS else low, "jl"
    return key, _clean(val), "j"


MAX_INT_DIGITS = 9


def _is_int(token: str) -> bool:
    digits = token[1:] if token.startswith("-") else token
    return 1 <= len(digits) <= MAX_INT_DIGITS and digits.isascii() and digits.isdigit()


def parse(text: str, specs: Sequence[CallSpec], known: Sequence[str] = ()) -> Optional[Slash]:
    t = (text or "").strip()
    if not t or t[0] not in "/／" or "\n" in t:
        return None
    body = t[1:]
    cut = next((i for i, ch in enumerate(body) if ch.isspace()), len(body))
    head, rest = body[:cut], body[cut:]
    name = head.lower()
    name = dict(ALIASES).get(name, name)
    if name in HELP_NAMES:
        return Slash("help", text=help_text(specs))
    spec = {s.name: s for s in specs}.get(name)
    if spec is None:
        return Slash("error", name, text=ERR_DISABLED) if name in known else None
    rest = rest.strip()
    names = [a.name for a in spec.args]
    items: List[Tuple[str, str, str]] = []

    def fail(msg: str) -> Slash:
        return Slash("error", name, text=f"{msg}\n用法：{usage(spec)}")

    if rest.startswith("{"):
        try:
            obj = json.loads(rest)
        except ValueError:
            return fail(ERR_JSON)
        if not isinstance(obj, dict):
            return fail(ERR_JSON)
        given = {}
        for k, v in obj.items():
            given[str(k)] = ("true" if v else "false") if isinstance(v, bool) else str(v)
        extra = [k for k in given if k not in names]
        if extra:
            return fail(f"沒有 {extra[0]} 這個參數")
        items = [_item(spec, k, given[k]) for k in names if k in given]
    else:
        toks = _tokens(rest)
        if toks is None:
            return fail(ERR_QUOTE)
        given: Dict[str, str] = {}
        rest_toks: List[Tuple[str, bool]] = []
        for tok, quoted in toks:
            k = tok.split("=", 1)[0]
            if not quoted and "=" in tok and k in names:
                if k in given:
                    return fail(f"{k} 寫了兩次")
                given[k] = tok.split("=", 1)[1]
            else:
                rest_toks.append((tok, quoted))
        toks = rest_toks
        pos = [a for a in spec.args if a.name not in given]
        ti = 0
        for ai, a in enumerate(pos):
            if ti >= len(toks):
                break
            later_required = any(b.required for b in pos[ai + 1:])
            later_text = any(b.kind == "str" for b in pos[ai + 1:])
            if a.kind == "int" and not a.required and later_text and not _is_int(toks[ti][0]):
                continue
            if a.kind == "str" and not later_required:
                given[a.name] = " ".join(tok for tok, _ in toks[ti:])
                ti = len(toks)
            elif a.kind == "datetime" and ti + 1 < len(toks):
                given[a.name] = toks[ti][0] + " " + toks[ti + 1][0]
                ti += 2
            else:
                given[a.name] = toks[ti][0]
                ti += 1
        if ti < len(toks):
            return fail(ERR_EXTRA)
        items = [_item(spec, k, given[k]) for k in names if k in given]
    try:
        call = validate_call((name, items), [spec])
    except CallError as e:
        return fail(_explain(e))
    return Slash("call", name, dict(call.args))


HARNESS = (("compact", "把較早的對話整理成摘要，後面可以加要保留的重點"), ("autocompact", "上下文超過多少 token 就自動整理：數字、關、預設"))
HARNESS_ALIASES: Tuple[Tuple[str, str], ...] = (("壓縮", "compact"), ("自動壓縮", "autocompact"))
ERR_MASTER_OFF = "工具的總開關是關的，到設定裡打開才能用工具指令"


@dataclass
class Route:
    kind: str
    name: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    rest: str = ""
    text: str = ""
    message: str = ""


def harness_help() -> str:
    lines = []
    for n, d in HARNESS:
        al = [a for a, x in HARNESS_ALIASES if x == n]
        lines.append(f"/{n}　{d}" + (f"（也可以打 /{'、/'.join(al)}）" if al else ""))
    return "\n".join(lines)


def _explicit(rest: str, spec: CallSpec) -> bool:
    r = rest.strip()
    if r.startswith("{"):
        return True
    toks = _tokens(r)
    names = [a.name for a in spec.args]
    return bool(toks) and all((not q) and "=" in t and t.split("=", 1)[0] in names for t, q in toks)


def route(text: str, specs: Sequence[CallSpec], known: Sequence[str] = (), model_specs: Sequence[CallSpec] = (),
          skills: Sequence[str] = (), tools_on: bool = True) -> Optional[Route]:
    t = (text or "").strip()
    if not t or t[0] not in "/／" or "\n" in t:
        return None
    body = t[1:]
    cut = next((i for i, ch in enumerate(body) if ch.isspace()), len(body))
    head, rest = body[:cut], body[cut:].strip()
    name = head.lower()
    name = dict(HARNESS_ALIASES).get(name, dict(ALIASES).get(name, name))
    if name in HELP_NAMES:
        tools = help_text(specs) if tools_on else ERR_MASTER_OFF
        return Route("help", text=tools + "\n" + harness_help())
    if name in dict(HARNESS):
        return Route("harness", name, rest=rest)
    if head in skills:
        if not tools_on:
            return Route("error", head, text=ERR_MASTER_OFF)
        return Route("skill", "skill_load", {"name": head}, rest, message=(f"/{head} {rest}").strip())
    spec = {s.name: s for s in specs}.get(name)
    if spec is None:
        return Route("error", name, text=ERR_DISABLED) if name in known else None
    if not tools_on:
        return Route("error", name, text=ERR_MASTER_OFF)
    mspec = {s.name: s for s in model_specs}.get(name)
    if mspec is None:
        sl = parse(t, specs, known)
        if sl is None or sl.kind != "call":
            return Route("error", name, text=sl.text if sl else ERR_DISABLED)
        return Route("direct", name, dict(sl.args), rest)
    message = (f"/{name} {rest}").strip()
    if rest and not _explicit(rest, mspec):
        return Route("force", name, rest=rest, message=message)
    sl = parse("/" + name + (" " + rest if rest else ""), [mspec], known)
    if sl is None or sl.kind != "call":
        return Route("error", name, text=sl.text if sl else ERR_DISABLED)
    return Route("call", name, dict(sl.args), rest, message=message)


def canonical(text: str, known: Sequence[str] = (), skills: Sequence[str] = ()) -> str:
    t = (text or "").strip()
    if not t or t[0] not in "/／" or "\n" in t:
        return text
    body = t[1:]
    cut = next((i for i, ch in enumerate(body) if ch.isspace()), len(body))
    head, rest = body[:cut], body[cut:].strip()
    if head in skills:
        return (f"/{head} {rest}").strip()
    name = dict(ALIASES).get(head.lower(), head.lower())
    return (f"/{name} {rest}").strip() if name in known else text


def _explain(e: CallError) -> str:
    code, detail = e.code, e.detail
    if code == "missing_arg":
        return f"少了 {detail}"
    if code == "arg_too_long":
        return f"{detail} 太長了"
    if code == "invalid_choice":
        return f"{detail} 不在可以選的值裡"
    if code == "arg_type":
        return f"{detail} 的格式不對"
    return detail or code
