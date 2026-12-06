from __future__ import annotations

import datetime as _dt
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import compact as C
from .fetch import UrlLedger
from .sessions import SessionStore, safe_id

TOOL_ROUNDS = 6
HARNESS_CMDS = ("compact", "autocompact")
COMPACT_NOTHING = "對話還很短，沒有需要整理的。"


class Conversation:
    def __init__(self, store: Optional[SessionStore], conv_id: str = "", temp: bool = False):
        self.store = store or SessionStore(None)
        self.key = str(conv_id or "")
        self.id = "" if temp else safe_id(conv_id)
        st = self._load()
        self.urls = UrlLedger.from_json(st.get("urls"))
        self.compact: Dict[str, Any] = st.get("compact") if isinstance(st.get("compact"), dict) else {}
        self.allow = set(x for x in st.get("allow") or [] if isinstance(x, str))

    def _load(self) -> Dict[str, Any]:
        return self.store.state(self.id) if self.id else dict(self.store._mem.get("~" + self.key) or {})

    def save(self) -> None:
        st = {"compact": self.compact, "allow": sorted(self.allow), "urls": self.urls.to_json()}
        if self.id:
            self.store.save_state(self.id, st)
        elif self.key:
            self.store._mem["~" + self.key] = st

    def log(self, kind: str, **data: Any) -> None:
        if self.id:
            self.store.append(self.id, {"kind": kind, **data})

    def permit(self, name: str) -> None:
        self.allow.add(name)
        self.save()
        self.log("permit", tool=name)


def attach(req: Any, registry: Any, conv: Conversation) -> None:
    registry.set_rules(getattr(req, "perm_rules", None))
    registry.session_allow = set(conv.allow)
    registry.on_allow = conv.permit
    registry.urls = conv.urls
    req.raw_history = [dict(m) for m in req.history]
    folded, live, summary = C.split(req.history, conv.compact)
    if conv.compact and not summary:
        conv.compact = {}
        conv.save()
    req.folded, req.history, req.summary = folded, live, summary
    if summary:
        req.memory = list(req.memory) + [C.memory_item(summary, _dt.date.today().isoformat())]


def apply_route(req: Any, rt: Any, model_specs: Sequence[Any]) -> None:
    from nslm.protocol.calls import render_call, render_tool_call
    spec = {s.name: s for s in model_specs}.get(rt.name)
    req.message = rt.message
    if rt.kind == "force":
        req.force = (rt.name, None)
        return
    raw = (render_tool_call if spec.json else render_call)(rt.name, rt.args, [spec])
    req.force = (rt.name, raw)
    req.preauth = (rt.name, dict(rt.args))


def command(name: str, rest: str, req: Any, conv: Conversation, max_len: int = 0) -> Tuple[str, List[Dict[str, Any]]]:
    if name == "autocompact":
        if not rest.strip():
            return C.describe_setting(getattr(req, "autocompact", 0), max_len), []
        val = C.parse_setting(rest)
        if val is None:
            return "看不懂這個設定。用法：/autocompact 3000（超過 3000 token 就整理）、/autocompact 關、/autocompact 預設", []
        return C.describe_setting(val, max_len), [{"t": "setting", "key": "autocompact", "value": val}]
    if name == "compact":
        ev = do_compact(req, conv, None, None, keep_turns=C.KEEP_TURNS_MANUAL, focus=rest, manual=True)
        if ev is None:
            return COMPACT_NOTHING, []
        return f"已整理 {ev['folded']} 則較早的訊息。\n摘要：{ev['summary']}", [ev]
    raise ValueError(name)


def do_compact(req: Any, conv: Conversation, user_text: Optional[str], reply_text: Optional[str], keep_turns: int = C.KEEP_TURNS,
               focus: str = "", manual: bool = False, tool_results: Sequence[str] = (),
               summarize: Optional[Callable[[List[Dict[str, Any]], str, str], str]] = None) -> Optional[Dict[str, Any]]:
    live = list(req.history)
    raw = list(getattr(req, "raw_history", None) or (list(getattr(req, "folded", [])) + live))
    if user_text is not None:
        tail = [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply_text or ""}]
        live, raw = live + tail, raw + tail
    n = C.cut_point(live, keep_turns)
    if n <= 0:
        return None
    folded_now = live[:n]
    prev = getattr(req, "summary", "") or ""
    summary = ""
    if summarize is not None:
        try:
            summary = (summarize(folded_now, prev, focus) or "").strip()[:C.SUMMARY_CHARS]
        except Exception:
            summary = ""
    if not summary:
        summary = C.extractive(folded_now, prev, focus, tool_results)
    upto = len(getattr(req, "folded", [])) + n
    conv.compact = C.new_state(raw, upto, summary)
    conv.save()
    conv.log("compact", folded=n, upto=upto, summary=summary, manual=manual)
    return {"t": "compact", "folded": n, "upto": upto, "summary": summary, "manual": manual}


def should_compact(req: Any, context_tokens: int, max_len: int) -> Tuple[bool, int]:
    limit = C.limit_tokens(max_len, getattr(req, "autocompact", 0))
    if limit is None:
        return False, 0
    if context_tokens > limit:
        return True, C.KEEP_TURNS
    turns = sum(1 for m in req.history if m.get("role") == "user") + 1
    window = int(getattr(req, "history_turns", 0) or 0)
    if window and turns >= window:
        return True, max(C.KEEP_TURNS, window // 2)
    return False, 0


def model_summarizer(model: Dict[str, Any], card: Optional[Dict[str, str]] = None):
    if not model.get("compact"):
        return None

    def summarize(folded: List[Dict[str, Any]], prev: str, focus: str) -> str:
        from .sampling import GenConfig
        from .session import Session
        msgs = C.summary_messages(folded, prev, focus, (card or {}).get("user_ref") or "使用者", (card or {}).get("self_ref") or (card or {}).get("name") or "角色")
        if "vocab" not in model:
            model["vocab"] = Session._vocab_of(model["tok"])
        sess = Session(model["engine"], model["tok"], system=msgs[0]["content"], thinking=False,
                       gen=GenConfig(max_new_tokens=C.SUMMARY_TOKENS, temperature=0.3, top_p=0.9), vocab=model["vocab"])
        model["agent"], model["owner"] = None, sess
        return sess.reply(msgs[1]["content"]).text

    return summarize


def run(model: Dict[str, Any], req: Any, registry: Any, gen: Any, on_event: Callable, tools_on: bool = True) -> Dict[str, Any]:
    from .agent import run_turn
    out = run_turn(model, req, registry, gen, on_event, tools_on, force=getattr(req, "force", None))
    res = out["result"]
    stats = dict(out["stats"], passes=1)
    return {**out, "stats": stats, "texts": [res.final_text], "text": res.final_text, "tool_calls": list(res.tool_calls), "passes": 1,
            "reasoning": res.reasoning}


def finish(req: Any, conv: Conversation, stats: Dict[str, Any], reply_text: str, tool_log: Sequence[Any] = (), max_len: int = 0,
           reasoning: str = "", summarize: Optional[Callable] = None) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    tools = [{"name": r.name, "args": r.args, "result": str(r.result)[:400], "risk": r.risk, "ok": bool(getattr(r, "ok", True)),
              **({"by_user": True} if r.by_user else {})} for r in tool_log]
    st = stats or {}
    conv.log("turn", user=getattr(req, "message", ""), think=reasoning or "", tools=tools, reply=reply_text,
             stats={k: st.get(k) for k in ("gen_tokens", "think_tokens", "context_tokens", "stop_reason", "passes") if st.get(k) is not None},
             model=str(st.get("model") or getattr(req, "model", "")))
    conv.save()
    want, keep = should_compact(req, int(st.get("context_tokens") or 0), max_len) if max_len else (False, 0)
    if want:
        ev = do_compact(req, conv, getattr(req, "message", ""), reply_text, keep_turns=keep,
                        tool_results=[t["result"] for t in tools], summarize=summarize)
        if ev is not None:
            events.append(ev)
    return events
