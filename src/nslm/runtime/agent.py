from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tools import TRAINED_TOOLS


@dataclass
class Agent:
    key: str
    session: Any
    core: str = ""


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def chat_pairs(msgs: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for m in msgs:
        if m.get("role") not in ("user", "assistant"):
            continue
        text = _text(m.get("content")).strip()
        if m["role"] == "assistant" and out and out[-1][0] == "assistant":
            out[-1] = ("assistant", "\n".join(t for t in (out[-1][1], text) if t))
        else:
            out.append((m["role"], text))
    return out


def history_matches(session_msgs: Sequence[Dict[str, Any]], browser: Sequence[Dict[str, Any]]) -> bool:
    a, b = chat_pairs(session_msgs), chat_pairs(browser)
    if not a and not b:
        return True
    if not a or not b:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return long_[len(long_) - len(short):] == short


def agent_key(req, tools_on: bool) -> str:
    enabled = getattr(req, "enabled_tools", None)
    rules = getattr(req, "perm_rules", None) or {}
    return json.dumps([req.card, req.user_nickname, req.system, bool(req.thinking), bool(req.adult), tools_on,
                       getattr(req, "think_effort", "") or "", sorted(enabled) if enabled is not None else None,
                       getattr(req, "mode", "auto") == "readonly",
                       sorted(k for k, v in rules.items() if v == "deny")],
                      ensure_ascii=False, sort_keys=True)


def trimmed_history(req) -> List[Dict[str, Any]]:
    hist = req.history[-2 * req.history_turns:] if req.history_turns else []
    while hist and hist[0]["role"] != "user":
        hist = hist[1:]
    return [dict(m) for m in hist]


TIME_TOOLS = ("current_time", "now")
TOOL_THINK_TOKENS = 256


def turn_thinking(model: Dict[str, Any], req, tools_on: bool) -> bool:
    return bool(req.thinking) or bool(tools_on and model.get("tool_think"))


def turn_now(model: Dict[str, Any], req, tools_on: bool, registered: Optional[Sequence[str]] = None) -> Optional[str]:
    enabled = getattr(req, "enabled_tools", None)
    for name in TIME_TOOLS:
        usable = enabled is None or name in enabled
        if tools_on and usable and name in (model.get("tools") or ()) and (registered is None or name in registered):
            return None
    if tools_on and "remind_add" in (model.get("tools") or ()) and getattr(req, "now_text", None):
        from .tools import parse_now_text, tool_now_text
        t = parse_now_text(req.now_text)
        return tool_now_text(t) if (t and model.get("tool_protocol", 1) >= 2) else req.now_text
    return req.turn_now()


def core_memory(req) -> Optional[Dict[str, Any]]:
    index = getattr(req, "memory_index", "") or ""
    if req.memory and index:
        return {"role": "memory", "content": list(req.memory) + [{"id": "idx", "source": "記憶檔", "time": "", "text": index}]}
    if req.memory:
        return {"role": "memory", "content": req.memory}
    return {"role": "memory", "content": index} if index else None


def tool_rounds(model: Dict[str, Any]) -> int:
    from .harness import TOOL_ROUNDS
    ver = model.get("tool_protocol", 1)
    if ver >= 4:
        return TOOL_ROUNDS
    return (4 if model.get("tool_reflect") else 3) if ver >= 2 else 2


def get_agent(model: Dict[str, Any], req, registry, gen, tools_on: bool) -> Tuple[Agent, bool]:
    from .session import Session
    key = agent_key(req, tools_on)
    core_msg = core_memory(req)
    core = json.dumps(core_msg, ensure_ascii=False)
    hist = trimmed_history(req)
    ag: Optional[Agent] = model.get("agent")
    fresh = (ag is None or ag.key != key or model.get("owner") is not ag or getattr(ag.session, "broken", False)
             or not history_matches(ag.session.history(), hist))
    if fresh:
        if "vocab" not in model:
            model["vocab"] = Session._vocab_of(model["tok"])
        ver = model.get("tool_protocol", 1)
        specs = registry.exposed(model.get("tools") or TRAINED_TOOLS, ver, getattr(req, "enabled_tools", None),
                                 getattr(req, "mode", None)) if tools_on else ()
        limits = registry.result_limits() if hasattr(registry, "result_limits") else {}
        sess = Session(model["engine"], model["tok"], persona=req.card, user_nickname=req.user_nickname, system=req.system,
                       thinking=turn_thinking(model, req, tools_on), adult=bool(req.adult),
                       tools=specs,
                       max_tool_rounds=tool_rounds(model), max_result_tokens=96 if ver >= 2 else 64,
                       reflect=bool(model.get("tool_reflect")),
                       result_limits={k: v for k, v in limits.items() if any(s.name == k for s in specs)} or None,
                       tool_handlers=registry.handlers(), gen=gen, vocab=model["vocab"],
                       core_memory=core_msg,
                       think_effort=(getattr(req, "think_effort", "") or "mid") if (req.thinking and model.get("think_effort")) else None)
        sess.load_history(hist)
        ag = Agent(key, sess, core)
        model["agent"] = ag
    else:
        if ag.core != core:
            ag.session.set_core_memory(core_msg)
            ag.core = core
        ag.session.tool_handlers = registry.handlers()
        ag.session.gen = gen
    model["owner"] = ag
    ag.session.rng = np.random.default_rng()
    return ag, fresh


def run_turn(model: Dict[str, Any], req, registry, gen, on_event: Callable, tools_on: bool, force=None) -> Dict[str, Any]:
    if tools_on and model.get("tool_think") and model.get("tool_protocol", 1) == 2 and gen.max_think_tokens < TOOL_THINK_TOKENS:
        gen.max_think_tokens = TOOL_THINK_TOKENS
    ag, fresh = get_agent(model, req, registry, gen, tools_on)
    sess = ag.session
    if hasattr(registry, "begin_turn") and not getattr(req, "prepared", False):
        registry.begin_turn(req.message or "")
    try:
        recall, now = req.turn_recall(), turn_now(model, req, tools_on, list(getattr(registry, "tools", None) or ()) or None)
        if recall:
            sess.add("memory", recall, volatile=True)
        for extra in getattr(req, "scene_extra", ()):
            sess.add("scene", extra, volatile=True)
        if now:
            sess.add("scene", now, volatile=True)
        if force and not any(s.name == force[0] for s in sess.tools):
            force = None
        before = sess.fed
        rep = sess.reply(req.message, thinking=turn_thinking(model, req, tools_on), tools=tools_on and bool(sess.tools), on_event=on_event,
                         force=force if (tools_on and sess.tools) else None)
    except BaseException:
        model["agent"] = None
        raise
    return {"result": rep.result, "stats": rep.stats, "rebuilt": fresh, "reused": before, "session": sess}
