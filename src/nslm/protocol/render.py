from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .calls import CallSpec
from .special_tokens import EMOTIONS, ESCAPE_CHAR

PLAN_MARK = "〔計畫〕"
PLAN_CUE_HEAD = "\n" + PLAN_MARK
PLAN_CUE_CHARS = 96
PERSONA_FIELDS = (("name", "名稱"), ("self_ref", "自稱"), ("user_ref", "稱呼使用者"), ("style", "語氣"),
                  ("background", "背景"), ("boundaries", "界線"))

THINK_EFFORTS = {"low": "低", "mid": "中", "high": "高", "max": "最高"}
THINK_BUDGET = {"low": 64, "mid": 128, "high": 256, "max": 512}
THINK_HARD_CAP = THINK_BUDGET["max"]
THINK_EFFORT_DEPTH = THINK_BUDGET


def think_budget(effort: Optional[str]) -> int:
    key = effort if effort in THINK_BUDGET else next((k for k, lab in THINK_EFFORTS.items() if lab == effort), "mid")
    return THINK_BUDGET[key]


def effort_label(effort: Optional[str]) -> Optional[str]:
    if not effort:
        return None
    if effort in THINK_EFFORTS:
        return THINK_EFFORTS[effort]
    return effort if effort in THINK_EFFORTS.values() else None


class RenderError(ValueError):
    pass


def esc(t: Any) -> str:
    return str(t).replace("<|", "<" + ESCAPE_CHAR + "|")


def fit_tool_result(text: str, encode, max_tokens: int = 64) -> str:
    text = "".join(c if (c >= " " or c in "\n\t") and c != "\x7f" else " " for c in str(text)).replace("\r", " ")
    text, cue = split_plan_cue(text)
    out = text
    while out and len(encode(esc(out))) > max_tokens:
        text = text[:max(1, int(len(text) * 0.85)) - 1] if len(text) > 1 else ""
        out = (text + "…") if text else ""
    return out + cue


def split_plan_cue(text: str) -> Tuple[str, str]:
    at = text.rfind(PLAN_CUE_HEAD)
    if at < 0 or len(text) - at > PLAN_CUE_CHARS or "\n" in text[at + 1:]:
        return text, ""
    return text[:at], text[at:]


def tool_dict(spec: CallSpec) -> Dict[str, Any]:
    return {"name": spec.name, "desc": spec.desc,
            "args": [{"name": a.name, "kind": a.kind, "choices": list(a.choices), "required": a.required} for a in spec.args]}


def skill_dict(spec: CallSpec) -> Dict[str, Any]:
    return {"name": spec.name, "args": [a.name for a in spec.args], "desc": spec.desc}


def _content(content: Any) -> str:
    if isinstance(content, str):
        return esc(content)
    if content is None:
        return ""
    out = []
    for part in content:
        if part["type"] == "text":
            out.append(esc(part["text"]))
        elif part["type"] in ("image", "audio", "video"):
            raise RenderError(f"unsupported_modality: {part['type']}")
        else:
            raise RenderError(f"unknown_content_part: {part['type']}")
    return "".join(out)


def _reply(content: Any, enable_actions: bool) -> str:
    if isinstance(content, str):
        return esc(content)
    if content is None:
        return ""
    out = []
    for part in content:
        kind = part["type"]
        if kind == "text":
            out.append(esc(part["text"]))
        elif kind == "emo":
            if not enable_actions:
                raise RenderError("emotion cue requires enable_actions")
            if part["name"] not in EMOTIONS:
                raise RenderError(f"unknown_emotion: {part['name']}")
            out.append(f"<|emo_{part['name']}|>")
        elif kind == "cue":
            if not enable_actions:
                raise RenderError("gesture cue requires enable_actions")
            out.append("<|act_start|>" + esc(part["raw"]) + "<|act_end|>")
        else:
            raise RenderError(f"unknown_reply_part: {kind}")
    return "".join(out)


def _data(content: Any) -> str:
    if isinstance(content, str):
        return esc(content)
    return "\n".join(f"- [{esc(it.get('id', '?'))}|{esc(it.get('source', 'unknown'))}|{esc(it.get('time', '?'))}] {esc(it['text'])}"
                     for it in content)


def _action(a: Any) -> str:
    if isinstance(a, str):
        return esc(a)
    return esc(a["skill"]) + "(" + ",".join(f"{esc(k)}={esc(v)}" for k, v in (a.get("args") or {}).items()) + ")"


def render_system(system: Optional[str] = None, persona: Optional[Dict[str, str]] = None, user_nickname: Optional[str] = None,
                  enable_thinking: bool = False, enable_actions: bool = False, enable_adult: bool = False,
                  skills: Sequence[Dict[str, Any]] = (), tools: Sequence[Dict[str, Any]] = (),
                  think_effort: Optional[str] = None) -> str:
    out = ["<|im_start|>system\n"]
    if system is not None:
        out.append(_content(system) + "\n")
    if persona:
        out.append("[角色]\n")
        for key, label in PERSONA_FIELDS:
            if persona.get(key):
                out.append(f"{label}：{esc(persona[key])}\n")
    if user_nickname:
        out.append(f"[使用者]\n暱稱：{esc(user_nickname)}\n")
    effort = effort_label(think_effort) if enable_thinking else None
    out.append(f"[模式]\n思考：{'開' if enable_thinking else '關'}\n" + (f"推理強度：{effort}\n" if effort else "")
               + f"動作：{'開' if enable_actions else '關'}\n")
    if enable_adult:
        out.append("成人內容：開\n")
    if tools:
        out.append("工具：開\n")
    if enable_actions:
        out.append("[可用動作]\n")
        for s in skills:
            out.append(f"{esc(s['name'])}({esc(','.join(s.get('args') or []))})")
            if s.get("desc"):
                out.append("：" + esc(s["desc"]))
            out.append("\n")
    if tools:
        out.append("[可用工具]\n")
        for t in tools:
            sig = []
            for a in t.get("args") or []:
                kind = "|".join(a["choices"]) if (a.get("kind") == "enum" and a.get("choices")) else (a.get("kind") or "bare")
                sig.append(f"{esc(a['name'])}{'' if a.get('required', True) else '?'}:{kind}")
            out.append(f"{esc(t['name'])}({','.join(sig)})")
            if t.get("desc"):
                out.append("：" + esc(t["desc"]))
            out.append("\n")
    out.append("<|im_end|>\n")
    return "".join(out)


def render_message(m: Dict[str, Any], *, enable_thinking: bool = False, enable_actions: bool = False, lead_action: bool = True,
                   has_tools: bool = False, last: bool = False, drop_history_thinking: bool = True) -> str:
    role = m["role"]
    if role == "user":
        return "<|im_start|>user\n" + _content(m.get("content")) + "<|im_end|>\n"
    if role in ("memory", "event", "scene"):
        return f"<|im_start|>{role}\n" + _data(m.get("content")) + "<|im_end|>\n"
    if role == "assistant":
        out = ["<|im_start|>assistant\n"]
        show_think = enable_thinking and ((not drop_history_thinking) or last or bool(m.get("keep_thinking")))
        if show_think and m.get("reasoning_content"):
            out.append("<|think_start|>" + esc(m["reasoning_content"]) + "<|think_end|>")
        if enable_actions and lead_action and m.get("lead", True):
            out.append("<|act_start|>" + (_action(m["action"]) if m.get("action") else "none") + "<|act_end|>")
        if m.get("tool_calls"):
            if not has_tools:
                raise RenderError("tool_calls require tools")
            for tc in m["tool_calls"]:
                out.append("<|tool_call|>" + esc(tc["raw"]) + "<|tool_result|>" + esc(tc.get("result", "")) + "<|tool_end|>")
                if show_think and tc.get("think"):
                    out.append("<|think_start|>" + esc(tc["think"]) + "<|think_end|>")
        out.append(_reply(m.get("content"), enable_actions) + "<|im_end|>\n")
        return "".join(out)
    if role == "system":
        raise RenderError("system message must be first")
    if role == "tool":
        raise RenderError("tool results belong in assistant.tool_calls[].result (nslm-chat/1.1)")
    raise RenderError(f"unknown_role: {role}")


def generation_prompt(enable_thinking: bool = False, enable_actions: bool = False, lead_action: bool = True) -> str:
    return "<|im_start|>assistant\n" + ("<|think_start|>" if enable_thinking else
                                        "<|act_start|>" if (enable_actions and lead_action) else "")


def render_conversation(messages: Iterable[Dict[str, Any]], *, add_generation_prompt: bool = False, enable_thinking: bool = False,
                        enable_actions: bool = False, enable_adult: bool = False, persona: Optional[Dict[str, str]] = None,
                        user_nickname: Optional[str] = None, skills: Sequence[Dict[str, Any]] = (),
                        tools: Sequence[Dict[str, Any]] = (), lead_action: bool = True,
                        drop_history_thinking: bool = True, think_effort: Optional[str] = None) -> str:
    msgs: List[Dict[str, Any]] = list(messages)
    system = None
    if msgs and msgs[0]["role"] == "system":
        system, msgs = msgs[0].get("content"), msgs[1:]
    out = [render_system(system, persona, user_nickname, enable_thinking, enable_actions, enable_adult, skills, tools,
                         think_effort=think_effort)]
    for i, m in enumerate(msgs):
        out.append(render_message(m, enable_thinking=enable_thinking, enable_actions=enable_actions, lead_action=lead_action,
                                  has_tools=bool(tools), last=(i == len(msgs) - 1), drop_history_thinking=drop_history_thinking))
    if add_generation_prompt:
        out.append(generation_prompt(enable_thinking, enable_actions, lead_action))
    return "".join(out)
