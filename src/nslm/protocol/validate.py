from __future__ import annotations

from typing import Callable, List, Optional, Sequence

from .calls import CallError, CallSpec, parse_call, validate_call
from .special_tokens import CONTROL_TOKENS, EMOTIONS, ID_TO_EMOTION, TOKEN_TO_ID

_IM_END, _TS, _TE = TOKEN_TO_ID["<|im_end|>"], TOKEN_TO_ID["<|think_start|>"], TOKEN_TO_ID["<|think_end|>"]
_AS, _AE = TOKEN_TO_ID["<|act_start|>"], TOKEN_TO_ID["<|act_end|>"]
_TC, _TR, _TEND = TOKEN_TO_ID["<|tool_call|>"], TOKEN_TO_ID["<|tool_result|>"], TOKEN_TO_ID["<|tool_end|>"]
_NUM_CONTROL = len(CONTROL_TOKENS)


def _text(ids: Sequence[int], token_bytes: Callable[[int], Optional[bytes]], errors: List[str], where: str) -> str:
    data = b""
    for t in ids:
        b = token_bytes(t)
        if not b:
            errors.append(f"control_token_leak:{where}:{t}")
            continue
        data += b
    try:
        s = data.decode("utf-8")
    except UnicodeDecodeError:
        errors.append(f"invalid_utf8:{where}")
        return data.decode("utf-8", errors="replace")
    if any((ord(c) < 0x20 and c not in "\n\t") or ord(c) == 0x7F for c in s):
        errors.append(f"control_char:{where}")
    return s


def validate_turn(ids: Sequence[int], *, token_bytes: Callable[[int], Optional[bytes]], thinking: bool = False,
                  actions: bool = False, lead_action: bool = True, skills: Sequence[CallSpec] = (),
                  tools: Sequence[CallSpec] = (), emotions: Sequence[str] = tuple(EMOTIONS), max_think_tokens: int = 96,
                  max_tool_rounds: int = 2, max_cues: int = 8, min_text_tokens: int = 0, reflect: bool = False,
                  max_note_tokens: int = 64) -> List[str]:
    errors: List[str] = []
    ids = list(ids)
    if not ids or ids[-1] != _IM_END:
        errors.append("missing_im_end")
    else:
        ids = ids[:-1]
    if _IM_END in ids:
        errors.append("im_end_in_middle")
        ids = ids[:ids.index(_IM_END)]
    is_ctrl = lambda t: 0 <= t < _NUM_CONTROL
    pos, n = 0, len(ids)

    def take_until(stop: int, where: str) -> Optional[List[int]]:
        nonlocal pos
        out = []
        while pos < n and ids[pos] != stop:
            if is_ctrl(ids[pos]):
                errors.append(f"unexpected_control:{where}:{CONTROL_TOKENS[ids[pos]]}")
                return None
            out.append(ids[pos])
            pos += 1
        if pos >= n:
            errors.append(f"unclosed:{where}")
            return None
        pos += 1
        return out

    def call(body: List[int], specs: Sequence[CallSpec], where: str, allow_none: bool):
        raw = _text(body, token_bytes, errors, where)
        try:
            parsed = parse_call(raw)
            if parsed is None and not allow_none:
                raise CallError("none_not_allowed")
            return validate_call(parsed, specs)
        except CallError as e:
            errors.append(f"{where}:{e.code}:{raw[:40]}")
            return None

    if thinking:
        if pos < n and ids[pos] == _TS:
            pos += 1
            body = take_until(_TE, "think")
            if body is None:
                return errors
            _text(body, token_bytes, errors, "think")
            if len(body) > max_think_tokens:
                errors.append("think_budget_exceeded")
        else:
            errors.append("missing_think_block")
    notes = reflect and thinking
    if not notes and any(t in (_TS, _TE) for t in ids[pos:]):
        errors.append("unexpected_think_control")

    if actions and lead_action:
        if pos < n and ids[pos] == _AS:
            pos += 1
            body = take_until(_AE, "lead_action")
            if body is None:
                return errors
            call(body, skills, "lead_action", allow_none=True)
        else:
            errors.append("missing_lead_action")

    rounds = 0
    while pos < n and ids[pos] == _TC:
        pos += 1
        rounds += 1
        if not tools:
            errors.append("tools_not_enabled")
        body = take_until(_TR, "tool_call")
        if body is None:
            return errors
        call(body, tools, "tool_call", allow_none=False)
        result = take_until(_TEND, "tool_result")
        if result is None:
            return errors
        _text(result, token_bytes, errors, "tool_result")
        if notes and pos < n and ids[pos] == _TS:
            pos += 1
            note = take_until(_TE, "note")
            if note is None:
                return errors
            _text(note, token_bytes, errors, "note")
            if len(note) > max_note_tokens:
                errors.append("note_budget_exceeded")
    if rounds > max_tool_rounds:
        errors.append("too_many_tool_rounds")
    if notes and any(t in (_TS, _TE) for t in ids[pos:]):
        errors.append("unexpected_think_control")

    cues = text_tokens = 0
    seg: List[int] = []
    emo_since_text = gesture_since_text = False
    cue_specs = [s for s in skills if s.cue]

    def flush():
        nonlocal seg
        if seg:
            _text(seg, token_bytes, errors, "text")
        seg = []

    while pos < n:
        t = ids[pos]
        pos += 1
        if not is_ctrl(t):
            seg.append(t)
            text_tokens += 1
            emo_since_text = gesture_since_text = False
            continue
        flush()
        if t in ID_TO_EMOTION:
            cues += 1
            if not actions:
                errors.append("emotion_not_enabled")
            elif ID_TO_EMOTION[t] not in emotions:
                errors.append(f"emotion_not_in_rig:{ID_TO_EMOTION[t]}")
            if emo_since_text:
                errors.append("consecutive_emotions")
            emo_since_text = True
        elif t == _AS:
            cues += 1
            if not actions:
                errors.append("gesture_not_enabled")
            if gesture_since_text:
                errors.append("consecutive_gestures")
            gesture_since_text = True
            body = take_until(_AE, "gesture")
            if body is None:
                return errors
            call(body, cue_specs, "gesture", allow_none=False)
        elif t in (_TC, _TR, _TEND):
            errors.append(f"tool_control_after_text:{CONTROL_TOKENS[t]}")
        else:
            errors.append(f"unexpected_control:body:{CONTROL_TOKENS[t]}")
    flush()
    if cues > max_cues:
        errors.append("too_many_cues")
    if text_tokens < min_text_tokens:
        errors.append("empty_reply")
    return errors
