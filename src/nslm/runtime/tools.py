from __future__ import annotations

import ast
import datetime as _dt
import json
import math
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from nslm.protocol.calls import ArgSpec, CallSpec
from nslm.runtime.fetch import UrlLedger
from nslm.runtime.numerals import spoken_to_symbols

GREEN, YELLOW, RED = "green", "yellow", "red"
TRAINED_TOOLS = ("mem_search", "mem_save")
LEGACY_MEMORY = ("mem_search", "mem_save")
MEMFILE_TOOLS = ("mem_write", "mem_read", "mem_edit", "mem_delete")
NO_RESULT = "（沒有相關記憶）"
REPEAT_NOTE = "（剛剛查過同樣的內容，結果一樣）"
ERR_TAINTED = "錯誤：這一輪讀過網頁的內容，不能再做會改變東西的操作；請使用者再說一次"
ERR_DENIED = "使用者沒有同意"
ERR_READONLY = "錯誤：現在是唯讀模式，不能做會改變東西的操作"
ERR_RULE_DENY = "錯誤：這個工具被設定成不允許"
ERR_LOOP = "錯誤：這一輪已經用太多次這個工具了，先把目前的結果告訴使用者"
MAX_SAME_TOOL = 6
RULES = ("allow", "ask", "deny")
ALWAYS = "always"
MODES = ("auto", "ask", "readonly")


@dataclass
class ToolDef:
    spec: CallSpec
    handler: Callable[[Dict[str, Any]], str]
    risk: str = GREEN
    label: str = ""
    spec_v1: Optional[CallSpec] = None
    spec_v2: Optional[CallSpec] = None
    spec_user: Optional[CallSpec] = None
    external: bool = False
    cache: bool = True
    spec_v3: Optional[CallSpec] = None
    result_tokens: int = 0
    take_undo: Optional[Callable[[], Optional[str]]] = None
    plain_results: frozenset = frozenset()


@dataclass
class ToolRecord:
    name: str
    args: Dict[str, Any]
    result: str
    risk: str
    label: str
    undo: Optional[str] = None
    by_user: bool = False
    ok: bool = True


def tool_enabled(enabled: Sequence[str], name: str) -> bool:
    return name in enabled or (name in LEGACY_MEMORY and any(m in enabled for m in MEMFILE_TOOLS))


def step_done(result: str) -> bool:
    return not result.startswith(("錯誤", "（")) and result != ERR_DENIED


class ToolRegistry:
    uncounted: tuple = ()

    def __init__(self) -> None:
        self.tools: Dict[str, ToolDef] = {}
        self.log: List[ToolRecord] = []
        self.on_write: Optional[Callable[[ToolRecord], None]] = None
        self.reminders = None
        self.context = ""
        self.tainted = False
        self._seen: Dict[str, str] = {}
        self._count: Dict[str, int] = {}
        self.mode = "auto"
        self.confirm: Optional[Callable[[str, Dict[str, Any], "ToolDef"], bool]] = None
        self.recall = None
        self.kb = None
        self.mem_lookup: Callable[[str, bool], list] = lambda query, chat_only=False: []
        self.rules: Dict[str, str] = {}
        self.session_allow: set = set()
        self.preauthorized: set = set()
        self.on_allow: Optional[Callable[[str], None]] = None
        self.hooks: Dict[str, List[Callable[..., None]]] = {}
        self.urls = UrlLedger()
        self.last_query = ""
        self.memfiles = None

    def on(self, event: str, fn: Callable[..., None]) -> None:
        self.hooks.setdefault(event, []).append(fn)

    def _emit(self, event: str, **data: Any) -> None:
        for fn in self.hooks.get(event, ()):
            try:
                fn(**data)
            except Exception:
                pass

    def set_rules(self, rules: Any) -> None:
        self.rules = {str(k): v for k, v in (rules.items() if isinstance(rules, dict) else ()) if v in RULES}

    def begin_turn(self, context: str = "") -> None:
        self.context, self.tainted, self._seen = context or "", False, {}
        self.last_query = ""
        self.preauthorized = set()
        self._count = {}
        self.urls.add_text(self.context)

    def result_limits(self) -> Dict[str, int]:
        return {n: t.result_tokens for n, t in self.tools.items() if t.result_tokens}

    def register(self, tool: ToolDef) -> None:
        if tool.risk not in (GREEN, YELLOW, RED):
            raise ValueError(f"風險等級不合法：{tool.risk}")
        self.tools[tool.spec.name] = tool

    def exposed(self, trained: Sequence[str] = TRAINED_TOOLS, version: int = 1, enabled: Optional[Sequence[str]] = None,
                mode: Optional[str] = None) -> List[CallSpec]:
        out = []
        readonly = (mode or self.mode) == "readonly"
        for n in trained:
            t = self.tools.get(n)
            if t is None or t.risk == RED or (enabled is not None and not tool_enabled(enabled, n)) or (readonly and t.risk != GREEN) \
                    or self.rules.get(n) == "deny":
                continue
            spec = (t.spec if version >= 4 else (t.spec_v3 or t.spec) if version == 3 else (t.spec_v2 or t.spec) if version == 2
                    else t.spec_v1)
            if spec is not None:
                out.append(spec)
        return out

    def specs(self, enabled: Optional[Sequence[str]] = None, legacy: bool = False) -> List[CallSpec]:
        return [t.spec_user or t.spec for n, t in self.tools.items()
                if t.risk != RED and t.spec.json and (legacy or n not in LEGACY_MEMORY) and (enabled is None or n in enabled)]

    def catalog(self) -> List[Dict[str, Any]]:
        from .slash import ALIASES, usage
        return [{"name": n, "desc": (t.spec_user or t.spec).desc, "risk": t.risk, "label": t.label, "usage": usage(t.spec_user or t.spec),
                 "aliases": [a for a, x in ALIASES if x == n], "external": t.external}
                for n, t in self.tools.items() if t.risk != RED and t.spec.json and n not in LEGACY_MEMORY]

    def handlers(self) -> Dict[str, Callable[[Dict[str, Any]], str]]:
        return {name: (lambda args, _n=name: self.run(_n, args)) for name in self.tools}

    def run(self, name: str, args: Dict[str, Any], direct: bool = False) -> str:
        self._emit("before_tool", name=name, args=dict(args))
        n0 = len(self.log)
        result = self._run(name, args, direct)
        ok = not (result.startswith("錯誤") or result == ERR_DENIED)
        if len(self.log) > n0:
            self.log[-1].ok = ok
        self._emit("after_tool", name=name, args=dict(args), result=result, ok=ok, record=self.log[-1] if len(self.log) > n0 else None)
        return result

    def _run(self, name: str, args: Dict[str, Any], direct: bool = False) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"錯誤：沒有 {name} 這個工具"
        if tool.risk == RED:
            return "錯誤：這個工具不能由模型呼叫"
        key = self._key(name, args)
        rule = self.rules.get(name)
        if rule == "deny":
            self.log.append(ToolRecord(name, dict(args), ERR_RULE_DENY, tool.risk, tool.label))
            return ERR_RULE_DENY
        if not direct and name not in self.uncounted:
            self._count[name] = self._count.get(name, 0) + 1
            if self._count[name] > MAX_SAME_TOOL:
                self.log.append(ToolRecord(name, dict(args), ERR_LOOP, tool.risk, tool.label))
                return ERR_LOOP
        if not direct:
            if self.mode == "readonly" and tool.risk != GREEN:
                self.log.append(ToolRecord(name, dict(args), ERR_READONLY, tool.risk, tool.label))
                return ERR_READONLY
            if self.tainted and tool.risk != GREEN:
                self.log.append(ToolRecord(name, dict(args), ERR_TAINTED, tool.risk, tool.label))
                return ERR_TAINTED
            if tool.risk == GREEN and tool.cache and key in self._seen:
                return REPEAT_NOTE + "\n" + self._seen[key]
            ask = rule == "ask" or (rule != "allow" and self.mode == "ask" and (tool.risk != GREEN or tool.external))
            if ask and key not in self.preauthorized and name not in self.session_allow and self.confirm is not None:
                answer = self.confirm(name, dict(args), tool)
                if answer == ALWAYS:
                    self.session_allow.add(name)
                    if self.on_allow:
                        self.on_allow(name)
                elif not answer:
                    self.log.append(ToolRecord(name, dict(args), ERR_DENIED, tool.risk, tool.label))
                    return ERR_DENIED
        result = str(tool.handler(dict(args)))
        if not direct:
            if tool.risk == GREEN:
                if tool.cache:
                    self._seen[key] = result
            else:
                self._seen.clear()
            if tool.external and result not in tool.plain_results:
                self.tainted = True
        rec = ToolRecord(name, dict(args), result, tool.risk, tool.label)
        if tool.take_undo is not None:
            rec.undo = tool.take_undo()
        if tool.risk == YELLOW and result.startswith("已記住 ["):
            rec.undo = result[len("已記住 ["):].rstrip("]")
        elif tool.risk == YELLOW and result.startswith("已設定 r"):
            rec.undo = result[len("已設定 "):].split("：", 1)[0]
        self.log.append(rec)
        if tool.risk == YELLOW and self.on_write:
            self.on_write(rec)
        return result

    @staticmethod
    def _key(name: str, args: Dict[str, Any]) -> str:
        return name + json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)

    def record_prefetch(self, name: str, args: Dict[str, Any], result: str, cache: bool = True) -> None:
        tool = self.tools[name]
        if cache and tool.risk == GREEN:
            self._seen[self._key(name, args)] = result
        if tool.external and result not in tool.plain_results:
            self.tainted = True
        self.log.append(ToolRecord(name, dict(args), result, tool.risk, tool.label, by_user=True))

    def prefetch(self, name: str, args: Dict[str, Any], hidden: Optional[Dict[str, Any]] = None) -> str:
        tool = self.tools[name]
        if tool.risk != GREEN:
            return "錯誤：這個工具不能用 @ 指定"
        result = str(tool.handler({**args, **(hidden or {})}))
        self.record_prefetch(name, args, result, cache=not hidden)
        return result

    def take_log(self) -> List[ToolRecord]:
        out, self.log = self.log, []
        return out


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_TRANS = str.maketrans({"×": "*", "＊": "*", "÷": "/", "／": "/", "＋": "+", "－": "-", "−": "-", "（": "(", "）": ")",
                        "％": "%", "，": "", ",": "", "＝": "", "=": "", "^": "**", " ": "", "　": ""})


def calc(expr: str) -> str:
    s = spoken_to_symbols(expr or "").translate(_TRANS)
    for d in "０１２３４５６７８９．":
        s = s.replace(d, "0123456789."["０１２３４５６７８９．".index(d)])
    if not s or len(s) > 80:
        return "錯誤：算式太長或是空的"
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return "錯誤：看不懂這個算式"

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 64:
                raise ValueError("指數太大")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        raise ValueError("不允許的寫法")

    try:
        v = ev(tree)
    except ZeroDivisionError:
        return "錯誤：不能除以 0"
    except (ValueError, OverflowError, TypeError):
        return "錯誤：不允許的算式"
    if isinstance(v, complex):
        return "錯誤：不允許的算式"
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v) or abs(v) > 1e15:
            return "錯誤：結果太大"
        text = f"{v:.6f}".rstrip("0").rstrip(".")
        return f"{expr.strip()} = {'0' if text in ('-0', '') else text}"
    if abs(v) > 10 ** 15:
        return "錯誤：結果太大"
    return f"{expr.strip()} = {v}"


_WK = "一二三四五六日"


def now_text(t: Optional[_dt.datetime] = None) -> str:
    t = t or _dt.datetime.now()
    h = t.hour
    part = "凌晨" if h < 5 else "早上" if h < 11 else "中午" if h < 13 else "下午" if h < 18 else "晚上"
    h12 = 12 if h % 12 == 0 else h % 12
    return f"現在是 {t.year} 年 {t.month} 月 {t.day} 日（星期{_WK[t.weekday()]}）{part} {h12}:{t.minute:02d}"


def tool_now_text(t: Optional[_dt.datetime] = None) -> str:
    t = t or _dt.datetime.now()
    return f"現在：{t.year:04d}-{t.month:02d}-{t.day:02d}（{_WK[t.weekday()]}）{t.hour:02d}:{t.minute:02d}"


def now_result_text(t: Optional[_dt.datetime] = None) -> str:
    t = t or _dt.datetime.now()
    return f"現在：{t.year:04d}-{t.month:02d}-{t.day:02d}（星期{_WK[t.weekday()]}）{t.hour:02d}:{t.minute:02d}"


_NOW_RE = re.compile(r"現在是 ([0-9]{4}) 年 ([0-9]{1,2}) 月 ([0-9]{1,2}) 日（星期.）(凌晨|早上|中午|下午|晚上) ([0-9]{1,2}):([0-9]{2})")


def parse_now_text(s: Optional[str]) -> Optional[_dt.datetime]:
    m = _NOW_RE.search(str(s or ""))
    if not m:
        return None
    y, mo, d, part, h, mi = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), int(m.group(5)), int(m.group(6))
    if part in ("下午", "晚上") and h < 12:
        h += 12
    elif part == "中午" and h < 11:
        h += 12
    elif part == "凌晨" and h == 12:
        h = 0
    try:
        return _dt.datetime(y, mo, d, h % 24, mi)
    except ValueError:
        return None


WEB_RESULT_TOKENS = 224
FETCH_RESULT_TOKENS = 384
MEM_READ_TOKENS = 192


def default_registry(memdb=None, clock: Callable[[], _dt.datetime] = _dt.datetime.now, reminders=None, device=None,
                     kb=None, web=None, fetch=None, memfiles=None, registry: Optional[ToolRegistry] = None) -> ToolRegistry:
    from nslm.runtime.memory import MemoryStore
    from nslm.runtime.reminders import ReminderStore, add_spec_v3, add_spec_v4, tool_specs as remind_specs

    reg = registry if registry is not None else ToolRegistry()

    def mem_lookup(query: str, chat_only: bool = False, k: int = 3) -> list:
        from nslm.runtime import recall as _recall
        notes = [(n.id, n.text, n.tags, n.time) for n in memdb.notes] if memdb is not None else []
        hits = _recall.search(notes, reg.recall, query, k, context=reg.context, today=clock().date().isoformat(), chat_only=chat_only)
        used = [h.id for h in hits if h.kind == "note"]
        if used and hasattr(memdb, "touch"):
            memdb.touch(used)
        return hits

    def mem_search(args: Dict[str, Any]) -> str:
        from nslm.runtime.recall import render as _render
        k = min(max(int(args.get("k", 3) or 3), 1), 5)
        return _render(mem_lookup(str(args.get("query", args.get("q", ""))), False, k))

    reg.mem_lookup = mem_lookup

    def mem_save(args: Dict[str, Any]) -> str:
        text = str(args.get("text", "")).strip()
        if not text:
            return "沒有內容，未儲存"
        if memdb is None:
            return "這段是臨時對話，沒有記下來"
        note = memdb.add_note(text, tags=str(args.get("tags", "")), source="模型記下")
        if note is None:
            return "已經記得了"
        return f"已記住 [{note.id}]"

    v1 = {sp.name: sp for sp in MemoryStore().tool_specs(version=1)}
    v2 = {sp.name: sp for sp in MemoryStore().tool_specs(version=2)}
    reg.register(ToolDef(v2["mem_search"], mem_search, GREEN, "想起了", spec_v1=v1["mem_search"]))
    reg.register(ToolDef(v2["mem_save"], mem_save, YELLOW, "記住了", spec_v1=v1["mem_save"]))
    reg.register(ToolDef(CallSpec("current_time", (), desc="查現在的日期、星期與時間", json=True),
                         lambda args: now_result_text(clock()), GREEN, "看了時間"))
    calc_v1 = CallSpec("calc", (ArgSpec("expr", "str", max_len=80),), desc="計算四則運算，例如 120*3+45")
    calc_v2 = CallSpec("calc", (ArgSpec("expr", "str", max_len=80),), desc="計算四則運算，例如 120*3+45", json=True)
    reg.register(ToolDef(calc_v2, lambda args: calc(str(args.get("expr", ""))), GREEN, "算了一下", spec_v1=calc_v1))
    rem = reminders if reminders is not None else ReminderStore()
    reg.reminders = rem
    rspec = {sp.name: sp for sp in remind_specs()}

    def remind_add(args: Dict[str, Any]) -> str:
        if "when" in args:
            return rem.add(args.get("text"), args.get("when"), args.get("repeat"), clock())
        return rem.add_fields(args, clock())

    reg.register(ToolDef(add_spec_v4(), remind_add, YELLOW, "設了提醒", spec_v2=rspec["remind_add"], spec_v3=add_spec_v3(),
                         spec_user=rspec["remind_add"]))
    reg.register(ToolDef(rspec["remind_list"], lambda args: rem.list_text(), GREEN, "看了提醒"))
    reg.register(ToolDef(rspec["remind_cancel"], lambda args: rem.cancel(args.get("id")), YELLOW, "取消了提醒"))
    if device is not None:
        from nslm.runtime import device as _device
        labels = {"device_status": (GREEN, "看了裝置狀態"), "flashlight_set": (YELLOW, "切換手電筒"), "volume_set": (YELLOW, "調了音量")}
        phone_status = CallSpec("device_status", (), desc="查手機的電量、音量、網路、勿擾狀態", json=True)
        for sp in _device.tool_specs():
            if sp.name in device.supported():
                risk, label = labels[sp.name]
                old = phone_status if sp.name == "device_status" else None
                reg.register(ToolDef(sp, (lambda args, _n=sp.name: device.run(_n, dict(args))), risk, label, spec_v2=old, spec_v3=old))
    reg.kb = kb
    if kb is not None:
        from .kb import tool_spec as kb_spec
        reg.register(ToolDef(kb_spec(), lambda args: kb.search(str(args.get("query", "")), context=reg.context,
                                                               title=str(args.get("_title") or "")), GREEN, "查了知識庫"))
    if web is not None:
        from .web import PLAIN_RESULTS as WEB_PLAIN, tool_spec as web_spec, tool_spec_v3 as web_spec_v3
        def search(args: Dict[str, Any]) -> str:
            reg.last_query = str(args.get("query", ""))
            return web.search(reg.last_query, str(args.get("mode") or "standard"), reg.urls)

        reg.register(ToolDef(web_spec(), search,
                             GREEN, "查了網頁", external=True, result_tokens=WEB_RESULT_TOKENS, plain_results=WEB_PLAIN,
                             spec_v2=web_spec_v3(), spec_v3=web_spec_v3()))
    if fetch is not None:
        from .fetch import PLAIN_RESULTS as FETCH_PLAIN, tool_spec as fetch_spec
        reg.register(ToolDef(fetch_spec(), lambda args: fetch.open(str(args.get("url", "")), reg.urls.resolve,
                                                                   focus=reg.last_query or reg.context), GREEN, "讀了網頁",
                             external=True, result_tokens=FETCH_RESULT_TOKENS, plain_results=FETCH_PLAIN))
    if memfiles is not None:
        from .memfiles import tool_specs as memfile_specs
        reg.memfiles = memfiles
        w, r, e, d = memfile_specs()
        reg.register(ToolDef(w, lambda args: memfiles.write(args.get("title"), args.get("content")), YELLOW, "已儲存記憶",
                             take_undo=memfiles.take_undo))
        reg.register(ToolDef(r, lambda args: memfiles.read(args.get("titles")), GREEN, "讀了記憶", result_tokens=MEM_READ_TOKENS))
        reg.register(ToolDef(e, lambda args: memfiles.edit(args.get("title"), args.get("old"), args.get("new")), YELLOW, "已修改記憶",
                             take_undo=memfiles.take_undo))
        reg.register(ToolDef(d, lambda args: memfiles.delete(args.get("title")), YELLOW, "已刪除記憶", take_undo=memfiles.take_undo))
    return reg
