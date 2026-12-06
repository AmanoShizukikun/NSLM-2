from __future__ import annotations

import datetime as _dt
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from nslm.protocol.render import think_budget

from . import compact as C
from . import harness, mention, slash
from .agent import get_agent, turn_now, turn_thinking
from .engine import ContextFull
from .guard import post_check, pre_check
from .kb import KnowledgeBase
from .memfiles import MAX_FILES, MemoryFiles, clean_title, render_file, title_key
from .reminders import ReminderStore, parse_when
from .service import CONFIRM_TIMEOUT, PENDING, ChatRequest, gen_config, memory_items, prepare_turn, tool_protocol_of, tools_of
from .sessions import SessionStore
from .tools import GREEN, ERR_READONLY, ToolRecord, ToolRegistry, default_registry, now_text

DIALOGUE = ("user", "assistant")
MEMFILE_WRITES = ("mem_write", "mem_edit", "mem_delete")
REMINDER_WRITES = ("remind_add", "remind_cancel")
REMINDER_OPS = ("add", "cancel", "list", "fire")
COMPACT_WINDOW = 12
CONTEXT_TURNS = 60
PING_S = 5.0
DEFAULT_MAX_TOKENS = 320
RAM_DIR = Path("/dev/shm")
TRUE_WORDS = ("1", "true", "yes", "on")

Emit = Callable[[Dict[str, Any]], None]


class AppChatError(ValueError):
    pass


@dataclass
class History:
    all: List[Dict[str, Any]]
    upto: int
    overflow: int


@dataclass
class Outcome:
    content: str = ""
    reasoning: str = ""
    finish: str = "stop"
    guard: Optional[str] = None
    slash: Optional[str] = None
    n_ctx: Optional[int] = None
    prompt: int = 0
    reused: int = 0
    completion: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0


def truthy(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in TRUE_WORDS
    return v is True or (type(v) in (int, float) and v != 0)


def text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return str(content)


def split_messages(body: Dict[str, Any]) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise AppChatError("messages 要是非空的陣列")
    system: Optional[str] = None
    rest: List[Dict[str, Any]] = []
    for i, m in enumerate(msgs):
        role = m.get("role") if isinstance(m, dict) else None
        if role == "system":
            system = (system + "\n" if system else "") + text_of(m.get("content"))
        elif role in ("memory", "scene", "event"):
            rest.append({"role": role, "content": m.get("content")})
        elif role in DIALOGUE:
            rest.append({"role": role, "content": text_of(m.get("content"))})
        else:
            raise AppChatError(f"messages[{i}] 的 role 不支援")
    if not rest or rest[-1]["role"] not in ("user", "event"):
        raise AppChatError("最後一則訊息要是 user")
    return system, rest


def harness_model(name: str, engine: Any, tokenizer: Any, caps: Dict[str, Any], think_effort: bool) -> Dict[str, Any]:
    return {"name": name, "engine": engine, "tok": tokenizer, "tools": tools_of(caps), **tool_protocol_of(caps),
            "think_effort": bool(think_effort), "agent": None, "owner": None}


def settle(model: Dict[str, Any]) -> None:
    ag = model.get("agent")
    if ag is None or model.get("owner") is not ag:
        return
    try:
        ag.session.idle()
    except BaseException:
        model["agent"] = None
        raise


def seed_memfiles(root: Path, files: Sequence[Any]) -> MemoryFiles:
    root.mkdir(parents=True, exist_ok=True)
    seen = set()
    items = []
    for f in files:
        title = clean_title(f.get("title")) if isinstance(f, dict) else None
        body = str(f.get("body") or "").strip() if isinstance(f, dict) else ""
        if title is None or not body or title_key(title) in seen:
            continue
        seen.add(title_key(title))
        items.append((title, body))
    base = time.time() - len(items)
    for i, (title, body) in enumerate(reversed(items[:MAX_FILES])):
        path = root / f"{title}.md"
        path.write_text(render_file(title, body), encoding="utf-8")
        os.utime(path, (base + i, base + i))
    return MemoryFiles(root)


def knowledge_of(body: Dict[str, Any]) -> Optional[KnowledgeBase]:
    docs = body.get("kb")
    if not isinstance(docs, list):
        return None
    kb = KnowledgeBase()
    for d in docs:
        if not isinstance(d, dict):
            continue
        title = str(d.get("title") or "")
        if isinstance(d.get("lore"), list):
            kb.add_lore([e for e in d["lore"] if isinstance(e, dict)], title=title)
        elif isinstance(d.get("text"), str):
            kb.add(title, d["text"], str(d.get("tags") or ""))
    return kb


def reminders_op(op: str, store: Any, args: Any, now: Any) -> Dict[str, Any]:
    t = parse_when(now)
    if t is None:
        raise AppChatError("now 要寫成 YYYY-MM-DD HH:MM")
    if op not in REMINDER_OPS:
        raise AppChatError(f"不認得的操作：{op}")
    rem = ReminderStore.from_json(store)
    a = args if isinstance(args, dict) else {}
    if op == "add":
        out: Any = rem.add(a.get("text"), a.get("when"), a.get("repeat"), t)
    elif op == "cancel":
        out = rem.cancel(a.get("id"))
    elif op == "list":
        out = rem.list_text()
    else:
        out = rem.fire(t)
    return {"store": rem.to_json(), "out": out}


class AppChat:
    def __init__(self, web: Any = None, fetch: Any = None, sessions: Optional[SessionStore] = None,
                 default_max: int = DEFAULT_MAX_TOKENS, scratch: Optional[Path] = None):
        self.web, self.fetch = web, fetch
        self.sessions = sessions or SessionStore(None)
        self.default_max = default_max
        self.scratch = scratch or (RAM_DIR if RAM_DIR.is_dir() else Path(tempfile.gettempdir()))

    def registry(self, body: Dict[str, Any], now: Optional[_dt.datetime], files: Optional[MemoryFiles],
                 kb: Optional[KnowledgeBase]) -> ToolRegistry:
        clock = (lambda: now) if now is not None else _dt.datetime.now
        rem = ReminderStore.from_json(body.get("reminders")) if (now is not None and isinstance(body.get("reminders"), dict)) else None
        return default_registry(None, clock=clock, reminders=rem, kb=kb, web=self.web, fetch=self.fetch, memfiles=files)

    def catalog(self, trained: Sequence[str] = ()) -> Dict[str, Any]:
        reg = self.registry({}, None, MemoryFiles(self.scratch / "nslm-catalog"), KnowledgeBase())
        return {"tools": reg.catalog(), "trained": list(trained),
                "commands": [{"name": n, "desc": d, "aliases": [a for a, x in slash.HARNESS_ALIASES if x == n]} for n, d in slash.HARNESS],
                "mentions": mention.catalog(reg, None, [])}

    def drop(self, conv_id: str) -> bool:
        return self.sessions.delete(str(conv_id or ""))

    def chat(self, body: Dict[str, Any], model: Dict[str, Any], card: Optional[Dict[str, str]], emit: Emit,
             ping: Callable[[], None] = lambda: None) -> Outcome:
        system, rest = split_messages(body)
        last = rest[-1]
        text = text_of(last["content"])
        t0 = time.perf_counter()
        hit = pre_check(text, [m["content"] for m in rest[:-1] if m["role"] == "user"], card)
        if hit:
            emit({"content": hit["text"]})
            return Outcome(content=hit["text"], guard=hit["kind"], prompt_ms=round((time.perf_counter() - t0) * 1e3, 1))
        self.scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.scratch, prefix="nslm-turn-") as tmp:
            files = seed_memfiles(Path(tmp), body["memory_files"]) if isinstance(body.get("memory_files"), list) else None
            turn = AppTurn(self, body, model, card, emit, ping, files)
            return turn.run(system, rest, text, t0)


class AppTurn:
    def __init__(self, app: AppChat, body: Dict[str, Any], model: Dict[str, Any], card: Optional[Dict[str, str]], emit: Emit,
                 ping: Callable[[], None], files: Optional[MemoryFiles]):
        self.app, self.body, self.model, self.card, self.emit, self.ping, self.files = app, body, model, card, emit, ping, files
        self.opts = body.get("options") if isinstance(body.get("options"), dict) else {}
        self.kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        self.temp = truthy(self.opts.get("temp")) or truthy(body.get("temp"))
        self.now = parse_when(body.get("now"))
        self.reg = app.registry(body, self.now, files, knowledge_of(body))
        self.reg.on("after_tool", self._after_tool)
        self.changes: Dict[int, Dict[str, Any]] = {}
        self.snapshot = self._file_bodies()
        self.conv = harness.Conversation(app.sessions, str(body.get("conv_id") or ""), self.temp)
        self.out = Outcome(n_ctx=model["engine"].max_len)
        self.t_first = 0.0

    def _flag(self, key: str) -> bool:
        return truthy(self.body.get(key, self.kw.get(key)))

    def _file_bodies(self) -> Dict[str, Optional[str]]:
        return {t: self.files.body(t) for t in self.files.titles()} if self.files is not None else {}

    def _after_tool(self, name: str, args: Dict[str, Any], result: str, ok: bool, record: Optional[ToolRecord]) -> None:
        change: Dict[str, Any] = {}
        if name in REMINDER_WRITES and self.reg.reminders is not None:
            change = {"reminders": self.reg.reminders.to_json()}
        elif name in MEMFILE_WRITES and self.files is not None:
            after = self._file_bodies()
            title = next((t for t in {**self.snapshot, **after} if self.snapshot.get(t) != after.get(t)), None)
            if title is not None:
                change = {"memfile": {"title": title, "body": after.get(title), "before": self.snapshot.get(title)}}
            self.snapshot = after
        if change and record is not None:
            self.changes[id(record)] = change

    def record(self, rec: ToolRecord, **extra: Any) -> Dict[str, Any]:
        out = {"name": rec.name, "args": rec.args, "result": rec.result, "label": rec.label, "risk": rec.risk, "ok": bool(rec.ok)}
        out.update(self.changes.pop(id(rec), {}))
        out.update(extra)
        return out

    def confirm(self, name: str, args: Dict[str, Any], tool: Any) -> Any:
        cid = uuid.uuid4().hex[:12]
        ent = {"ev": threading.Event(), "allow": False}
        PENDING[cid] = ent
        try:
            self.emit({"nslm_confirm": {"type": "confirm_tool", "id": cid, "name": name, "label": tool.label, "risk": tool.risk,
                                        "args": args, "always": True}})
            deadline = time.monotonic() + CONFIRM_TIMEOUT
            while not ent["ev"].wait(PING_S):
                if time.monotonic() > deadline:
                    break
                self.ping()
        finally:
            PENDING.pop(cid, None)
        return ent["allow"]

    def history(self, rest: List[Dict[str, Any]]) -> Tuple[History, List[Dict[str, Any]], str]:
        overflow = [{"role": m["role"], "content": text_of(m.get("content"))} for m in self.body.get("overflow") or []
                    if isinstance(m, dict) and m.get("role") in DIALOGUE]
        recent = [m for m in rest[:-1] if m["role"] in DIALOGUE]
        everything = overflow + recent
        folded, _, summary = C.split(everything, self.conv.compact)
        upto = len(folded)
        if upto == 0 and self.conv.compact:
            self.conv.compact = {}
            self.conv.save()
            self.emit({"nslm_compact": {"reset": True}})
        return History(everything, upto, len(overflow)), recent[max(0, upto - len(overflow)):], summary

    def request(self, system: Optional[str], rest: List[Dict[str, Any]], text: str, live: List[Dict[str, Any]], summary: str,
                tools_on: bool) -> ChatRequest:
        b, o = self.body, self.opts
        mem = [it for m in rest if m["role"] == "memory" for it in (m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}])]
        scene = next((text_of(m["content"]) for m in rest[:-1] if m["role"] == "scene"), None)
        temperature = b.get("temperature")
        gen = {"max_new_tokens": b.get("max_tokens", b.get("n_predict")), "temperature": temperature, "top_p": b.get("top_p"),
               "top_k": b.get("top_k"), "repetition_penalty": b.get("repeat_penalty", b.get("repetition_penalty")),
               "greedy": temperature == 0}
        req = ChatRequest.from_json({
            "message": text, "history": live, "model": self.model["name"], "card": self.card, "user_nickname": b.get("user_nickname"),
            "system": system, "memory": mem, "scene": scene, "history_turns": CONTEXT_TURNS,
            "now": now_text(self.now) if self.now is not None else None, "gen": {k: v for k, v in gen.items() if v is not None},
            "card_id": b.get("card_id"), "conv_id": b.get("conv_id"), "archive": [] if self.temp else b.get("archive"),
            "options": {"thinking": self._flag("enable_thinking"), "adult": self._flag("enable_adult") or truthy(o.get("adult")),
                        "temp": self.temp, "tools": tools_on, "effort": b.get("effort") or b.get("think_effort") or o.get("effort"),
                        "enabled_tools": o.get("enabled_tools"), "mode": o.get("mode"), "rules": o.get("rules"),
                        "autocompact": o.get("autocompact")}})
        if summary:
            req.memory = memory_items([C.memory_item(summary, self.today())] + req.memory)
        if tools_on and self.files is not None:
            req.memory_index = self.files.index_text()
        known = list(self.reg.tools)
        for m in req.history:
            if m["role"] == "user" and m["content"][:1] in "/／":
                m["content"] = slash.canonical(m["content"], known)
        return req

    def today(self) -> str:
        return (self.now or _dt.datetime.now()).date().isoformat()

    def model_specs(self, req: ChatRequest) -> list:
        ver = self.model.get("tool_protocol", 1)
        return self.reg.exposed(self.model.get("tools") or (), ver, req.enabled_tools, req.mode) if (req.tools and ver >= 2) else []

    def run(self, system: Optional[str], rest: List[Dict[str, Any]], text: str, t0: float) -> Outcome:
        tools_on = truthy(self.body.get("tools")) or truthy(self.opts.get("tools"))
        hist, live, summary = self.history(rest)
        req = self.request(system, rest, text, live, summary, tools_on)
        req.folded = hist.all[:max(hist.overflow, hist.upto)]
        self.reg.mode = req.mode
        self.reg.set_rules(req.perm_rules)
        self.reg.session_allow = set(self.conv.allow)
        self.reg.on_allow = self.conv.permit
        self.reg.urls = self.conv.urls
        self.reg.confirm = self.confirm
        if rest[-1]["role"] == "event":
            return self.event(req, text, t0)
        if req.message.lstrip()[:1] in ("/", "／"):
            mspecs = self.model_specs(req)
            rt = slash.route(req.message, self.reg.specs(req.enabled_tools), list(self.reg.tools), mspecs, (), req.tools)
            if rt is not None and rt.kind in ("force", "call"):
                harness.apply_route(req, rt, mspecs)
            elif rt is not None:
                return self.direct(rt, req, hist, t0)
        problem = prepare_turn(req, self.reg)
        if problem:
            self.emit({"content": problem})
            self.out.content, self.out.finish = problem, "mention"
            return self.out
        for rec in self.reg.take_log():
            if rec.by_user:
                self.emit({"nslm_tool": self.record(rec, by_user=True)})
        g = self.gen(req)
        try:
            out = harness.run(self.model, req, self.reg, g, self.on_event, req.tools)
        except ContextFull as e:
            raise AppChatError(f"這段對話太長了，請開新對話（{e}）") from None
        self.finish(req, text, out["result"], out["stats"], out["reused"], t0)
        self.after_turn(hist, text, out["stats"])
        return self.out

    def gen(self, req: ChatRequest):
        g = gen_config(req.gen, self.app.default_max)
        g.max_think_tokens = think_budget(req.think_effort)
        return g

    def on_event(self, ev: Any) -> None:
        if ev.type in ("think_delta", "text_delta") and not self.t_first:
            self.t_first = time.perf_counter()
        if ev.type == "think_delta":
            self.out.reasoning += ev.data["text"]
            self.emit({"reasoning_content": ev.data["text"]})
        elif ev.type == "text_delta":
            self.out.content += ev.data["text"]
            self.emit({"content": ev.data["text"]})
        elif ev.type == "tool_call":
            self.emit({"nslm_tool_start": {"name": ev.data.get("name"), "args": ev.data.get("args") or {}}})
        elif ev.type == "tool_result":
            name = str(ev.data.get("name") or "")
            rec = next((r for r in reversed(self.reg.log) if r.name == name), None)
            sub = {"sub": True} if ev.data.get("sub") else {}
            if rec is None:
                self.emit({"nslm_tool": {"name": name, "args": {}, "result": str(ev.data.get("result", "")), "ok": False, **sub}})
            else:
                self.emit({"nslm_tool": self.record(rec, **sub)})

    def finish(self, req: ChatRequest, text: str, res: Any, stats: Dict[str, Any], reused: int, t0: float) -> None:
        add = post_check(text, self.out.content, req.card)
        if add:
            self.out.content += add
            self.out.guard = "self_harm_resources"
            self.emit({"content": add})
        t1 = time.perf_counter()
        first = self.t_first or t1
        total = int(stats.get("context_tokens") or 0)
        self.out.completion = int(stats.get("gen_tokens") or getattr(res, "gen_tokens", 0) or 0)
        self.out.prompt, self.out.reused = max(0, total - self.out.completion), int(reused or 0)
        self.out.prompt_ms, self.out.predicted_ms = round((first - t0) * 1e3, 1), round((t1 - first) * 1e3, 1)
        self.out.finish = "length" if getattr(res, "stop_reason", "") in ("length", "context_full") else "stop"

    def event(self, req: ChatRequest, text: str, t0: float) -> Outcome:
        req.mode = "readonly"
        self.reg.mode = "readonly"
        self.reg.begin_turn("")
        g = self.gen(req)
        ag, _ = get_agent(self.model, req, self.reg, g, req.tools)
        sess = ag.session
        try:
            now = turn_now(self.model, req, req.tools, list(self.reg.tools))
            if now:
                sess.add("scene", now, volatile=True)
            sess.add("event", text)
            rep = sess.reply(None, thinking=turn_thinking(self.model, req, req.tools), tools=req.tools and bool(sess.tools),
                             on_event=self.on_event)
        except ContextFull as e:
            self.model["agent"] = None
            raise AppChatError(f"這段對話太長了，請開新對話（{e}）") from None
        except BaseException:
            self.model["agent"] = None
            raise
        self.finish(req, text, rep.result, rep.stats or {}, 0, t0)
        return self.out

    def direct(self, rt: Any, req: ChatRequest, hist: History, t0: float) -> Outcome:
        kind = rt.kind
        if kind == "harness":
            content = self.command(rt, req, hist)
        elif kind == "direct":
            tool = self.reg.tools[rt.name]
            if req.mode == "readonly" and tool.risk != GREEN and self.reg.rules.get(rt.name) != "deny":
                content, kind = ERR_READONLY, "error"
            else:
                self.reg.urls.add_text(req.message)
                content = self.reg.run(rt.name, rt.args, direct=True)
                rec = self.reg.log[-1] if self.reg.log else None
                if rec is not None:
                    self.emit({"nslm_tool": self.record(rec, direct=True)})
                self.conv.save()
                kind = "call"
        else:
            content = rt.text
        self.emit({"content": content})
        self.out.content, self.out.finish, self.out.slash = content, "slash", kind
        self.out.prompt_ms = round((time.perf_counter() - t0) * 1e3, 1)
        return self.out

    def command(self, rt: Any, req: ChatRequest, hist: History) -> str:
        max_len = self.model["engine"].max_len
        if rt.name == "compact":
            ev = self.compact(hist, C.KEEP_TURNS_MANUAL, rt.rest, True, ())
            if ev is None:
                return harness.COMPACT_NOTHING
            self.emit({"nslm_compact": ev})
            return f"已整理 {ev['folded']} 則較早的訊息。\n摘要：{ev['summary']}"
        text, events = harness.command(rt.name, rt.rest, req, self.conv, max_len)
        for ev in events:
            if ev.get("t") == "setting":
                self.emit({"nslm_setting": {"key": ev["key"], "value": ev["value"]}})
        return text

    def compact(self, hist: History, keep: int, focus: str, manual: bool, results: Sequence[str]) -> Optional[Dict[str, Any]]:
        live = hist.all[hist.upto:]
        n = C.cut_point(live, keep)
        if n <= 0:
            return None
        prev = str((self.conv.compact or {}).get("summary") or "")
        summary = C.extractive(live[:n], prev, focus, results)
        upto = hist.upto + n
        self.conv.compact = C.new_state(hist.all, upto, summary)
        self.conv.save()
        return {"folded": n, "upto": upto, "summary": summary, "manual": manual}

    def after_turn(self, hist: History, text: str, stats: Dict[str, Any]) -> None:
        results = [r.result for r in self.reg.log]
        hist.all = hist.all + [{"role": "user", "content": text}, {"role": "assistant", "content": self.out.content}]
        limit = C.limit_tokens(self.out.n_ctx or 0, self.opts.get("autocompact") or 0)
        if limit is None:
            return
        turns = sum(1 for m in hist.all[hist.upto:] if m["role"] == "user")
        window = int(self.opts.get("history_turns") or self.body.get("history_turns") or COMPACT_WINDOW)
        if int(stats.get("context_tokens") or 0) > limit:
            keep = C.KEEP_TURNS
        elif window and turns >= window:
            keep = max(C.KEEP_TURNS, window // 2)
        else:
            return
        ev = self.compact(hist, keep, "", False, results)
        if ev is not None:
            self.emit({"nslm_compact": ev})
            self.model["agent"] = None
