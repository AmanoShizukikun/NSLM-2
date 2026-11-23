"""nslm-chat/1.1 的純 Python 渲染：輸出與 chat_template.jinja 逐字相同（tests/test_protocol_v11.py 會比對）。

為什麼要有兩份：
- Jinja 版是交付給 HF（`tokenizer.apply_chat_template`）與 SFT 打包用的。
- 這一份給執行端用，特別是 RK3399：不需要 transformers 與 jinja2（省記憶體、省啟動時間），
  而且可以「一段一段」渲染。每一段都在控制 token 的邊界上，所以分段 tokenize 的結果和整段一起 tokenize 相同，
  新的一輪只需要 tokenize 並餵入新增的那幾段，不用每輪把整個對話重新渲染一次。

分段：
    render_system(...)           '<|im_start|>system\\n…<|im_end|>\\n'（固定前綴，可存成 KV 快照）
    render_message(m, ...)       一則訊息，含結尾的 '\\n'
    generation_prompt(...)       '<|im_start|>assistant\\n' ＋預填的控制 token
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

from .calls import CallSpec
from .special_tokens import EMOTIONS, ESCAPE_CHAR

PERSONA_FIELDS = (("name", "名稱"), ("self_ref", "自稱"), ("user_ref", "稱呼使用者"), ("style", "語氣"),
                  ("background", "背景"), ("boundaries", "界線"))

# 推理強度（2026-11-23 使用者：自適應思考——強度是行為引導，影響思考深度，不是 token 截斷線；最高有硬上限 4096 token，
# 65536 的上下文取 1/16；思考簡潔乾淨、低於上限最好，不要為了思考而思考）。
# 思考開、而且呼叫端給了強度時，[模式] 多一行「推理強度：中」；沒給（舊模型、舊資料）時輸出和 1.1 逐字相同。
THINK_EFFORTS = {"low": "低", "mid": "中", "high": "高", "max": "最高"}
THINK_HARD_CAP = 4096
# 每個強度「大約可以想多深」（token）：訓練資料依這個配強度（nslm.data.views），WebUI 顯示給使用者看；
# 不是截斷線——執行端只有 THINK_HARD_CAP 這一個硬上限。使用者 11-23 定：低 64、中 256、高 1024、最高 4096。
THINK_EFFORT_DEPTH = {"low": 64, "mid": 256, "high": 1024, "max": THINK_HARD_CAP}


def effort_label(effort: Optional[str]) -> Optional[str]:
    """low／mid／high／max 或 低／中／高／最高 → 顯示用的中文；其他（None、空字串、不認得的）→ None（不渲染）。"""
    if not effort:
        return None
    if effort in THINK_EFFORTS:
        return THINK_EFFORTS[effort]
    return effort if effort in THINK_EFFORTS.values() else None


class RenderError(ValueError):
    pass


def esc(t: Any) -> str:
    """不受信任的文字一律跳脫 "<|"，tokenizer 就無法把它比對成控制 token。"""
    return str(t).replace("<|", "<" + ESCAPE_CHAR + "|")


def fit_tool_result(text: str, encode, max_tokens: int = 64) -> str:
    """工具結果在寫進上下文前的整理（執行端與 SFT 資料共用，兩邊的 token 才會一樣）：
    控制字元換成空白；超過 max_tokens 就從字元截短再補「…」（不從 token 截：會切到半個字）。
    回傳整理後的文字（還沒跳脫）；寫入時用 esc() 跳脫再 tokenize。encode：文字 → token ID 串。"""
    text = "".join(c if (c >= " " or c in "\n\t") and c != "\x7f" else " " for c in str(text)).replace("\r", " ")
    out = text
    while out and len(encode(esc(out))) > max_tokens:
        text = text[:max(1, int(len(text) * 0.85)) - 1] if len(text) > 1 else ""
        out = (text + "…") if text else ""
    return out


def tool_dict(spec: CallSpec) -> Dict[str, Any]:
    """CallSpec → 模板用的 dict（Jinja 與這裡共用同一種格式）。"""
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
        if enable_thinking and m.get("reasoning_content") and ((not drop_history_thinking) or last):
            out.append("<|think_start|>" + esc(m["reasoning_content"]) + "<|think_end|>")
        if enable_actions and lead_action and m.get("lead", True):     # lead=False：這一輪當時沒開動作（逐輪開關）
            out.append("<|act_start|>" + (_action(m["action"]) if m.get("action") else "none") + "<|act_end|>")
        if m.get("tool_calls"):
            if not has_tools:
                raise RenderError("tool_calls require tools")
            for tc in m["tool_calls"]:
                out.append("<|tool_call|>" + esc(tc["raw"]) + "<|tool_result|>" + esc(tc.get("result", "")) + "<|tool_end|>")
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
    """整段渲染，和 `tokenizer.apply_chat_template(..., tokenize=False)` 的輸出相同。"""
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
