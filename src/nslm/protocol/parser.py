"""nslm-chat/1.0 輸出串流 parser 與 sampler 約束。

設計重點：
- 只用 token ID 判斷通道；使用者或模型以「一般文字」寫出的 "<|act_start|>" 等字串永遠只是文字，不會被當成指令。
- banned_ids()/forced_id() 給 runtime 做 logit 遮罩：關閉的通道在取樣層就不可能產生（不是事後隱藏）。
- 截斷、重複、未開啟通道、控制 token 外洩都會回報錯誤碼，且其內容不會混進 final_text。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

from .actions import ActionError, ActionIntent, SkillSpec, parse_action, validate_action
from .special_tokens import CH_ACT, CH_CONTROL, CH_PROMPT, CH_TEXT, CH_THINK, CONTROL_TOKENS

START, THINK, AFTER_THINK, ACT, TEXT, DONE, Q_THINK, Q_ACT = range(8)


@dataclass
class Event:
    type: str            # text_delta / think_delta / action / error / done
    data: Dict = field(default_factory=dict)


@dataclass
class ParseResult:
    final_text: str
    reasoning: Optional[str]
    action_raw: Optional[str]
    action: Optional[ActionIntent]
    errors: List[str]
    stop_reason: str
    think_tokens: int
    act_tokens: int


class StreamParser:
    def __init__(self, ids: Dict[str, int], decode: Callable[[List[int]], str], *, enable_thinking: bool,
                 enable_actions: bool, prefilled: Sequence[int] = (), max_think_tokens: int = 96,
                 max_action_tokens: int = 32, skills: Iterable[SkillSpec] = (), scene_ids: Iterable[str] = ()):
        self.ids = ids
        self.control_ids: Set[int] = {ids[t] for t in CONTROL_TOKENS if t in ids}
        self.decode = decode
        self.enable_thinking, self.enable_actions = enable_thinking, enable_actions
        self.max_think_tokens, self.max_action_tokens = max_think_tokens, max_action_tokens
        self.skills, self.scene_ids = list(skills), list(scene_ids)
        self.state = START
        self.prev_state = START
        self.buf: Dict[int, List[int]] = {CH_TEXT: [], CH_THINK: [], CH_ACT: []}
        self.emitted: Dict[int, str] = {CH_TEXT: "", CH_THINK: ""}
        self.seen_think = self.seen_act = self.think_closed = self.act_closed = False
        self.errors: List[str] = []
        self.stop_reason = ""
        for t in prefilled:  # add_generation_prompt 已預填的控制 token
            self._control(t, [])

    # ---------- runtime 約束 ----------
    def forced_id(self) -> Optional[int]:
        if self.state == THINK and len(self.buf[CH_THINK]) >= self.max_think_tokens:
            return self.ids["<|think_end|>"]  # thinking 預算用完：強制關閉
        if self.state == AFTER_THINK and self.enable_actions and not self.seen_act:
            return self.ids["<|act_start|>"]  # 動作開啟時，think 之後必須立刻進動作通道
        if self.state == ACT and len(self.buf[CH_ACT]) >= self.max_action_tokens:
            return self.ids["<|act_end|>"]
        return None

    def banned_ids(self) -> Set[int]:
        allowed: Set[int] = set()
        if self.state == START:
            if self.enable_thinking and not self.seen_think:
                allowed.add(self.ids["<|think_start|>"])
            if self.enable_actions and not self.seen_act and (not self.enable_thinking or self.seen_think):
                allowed.add(self.ids["<|act_start|>"])
            if not self.enable_actions:
                allowed.add(self.ids["<|im_end|>"])
        elif self.state == THINK:
            allowed.add(self.ids["<|think_end|>"])
        elif self.state == ACT:
            allowed.add(self.ids["<|act_end|>"])
        elif self.state in (TEXT, AFTER_THINK):
            allowed.add(self.ids["<|im_end|>"])
        return self.control_ids - allowed

    # ---------- 串流 ----------
    def feed(self, tid: int) -> List[Event]:
        ev: List[Event] = []
        if self.state == DONE:
            self._err("token_after_done", ev)
            return ev
        if tid in self.control_ids:
            self._control(tid, ev)
            return ev
        if self.state in (Q_THINK, Q_ACT):
            return ev  # 隔離區內容直接丟棄，不得進 final_text
        if self.state == THINK:
            self.buf[CH_THINK].append(tid)
            if len(self.buf[CH_THINK]) > self.max_think_tokens:
                self._err("think_budget_exceeded", ev)
            self._delta(CH_THINK, "think_delta", ev)
            return ev
        if self.state == ACT:
            self.buf[CH_ACT].append(tid)
            if len(self.buf[CH_ACT]) > self.max_action_tokens:
                self._err("action_too_long", ev)
            return ev
        if self.state in (START, AFTER_THINK):
            if self.enable_actions and not self.seen_act:
                self._err("missing_action_block", ev)  # 視為 no-action，繼續當一般文字
                self.seen_act = self.act_closed = True
            self.state = TEXT
        self.buf[CH_TEXT].append(tid)
        self._delta(CH_TEXT, "text_delta", ev)
        return ev

    def _control(self, tid: int, ev: List[Event]) -> None:
        name = CONTROL_TOKENS[tid] if tid < len(CONTROL_TOKENS) else str(tid)
        if name in ("<|im_end|>", "<|endoftext|>"):
            if self.state in (THINK, Q_THINK):
                self._err("truncated_channel:think", ev)
            elif self.state in (ACT, Q_ACT):
                self._err("truncated_channel:act", ev)
            self.state, self.stop_reason = DONE, "eos"
            ev.append(Event("done", {}))
        elif name == "<|think_start|>":
            if not self.enable_thinking:
                self._err("channel_not_enabled:think", ev)
                self.prev_state, self.state = self.state, Q_THINK
            elif self.seen_think or self.state != START:
                self._err("duplicate_or_misplaced:think", ev)
                self.prev_state, self.state = self.state, Q_THINK
            else:
                self.seen_think, self.state = True, THINK
        elif name == "<|think_end|>":
            if self.state == THINK:
                self.think_closed, self.state = True, AFTER_THINK
            elif self.state == Q_THINK:
                self.state = self.prev_state
            else:
                self._err("unexpected_control:think_end", ev)
        elif name == "<|act_start|>":
            if not self.enable_actions:
                self._err("channel_not_enabled:act", ev)
                self.prev_state, self.state = self.state, Q_ACT
            elif self.seen_act or self.state not in (START, AFTER_THINK) or (self.enable_thinking and not self.seen_think):
                self._err("duplicate_or_misplaced:act", ev)
                self.prev_state, self.state = self.state, Q_ACT
            else:
                self.seen_act, self.state = True, ACT
        elif name == "<|act_end|>":
            if self.state == ACT:
                self.act_closed, self.state = True, TEXT
                ev.append(Event("action", {"raw": self.decode(self.buf[CH_ACT])}))
            elif self.state == Q_ACT:
                self.state = self.prev_state if self.prev_state not in (START, AFTER_THINK) else TEXT
            else:
                self._err("unexpected_control:act_end", ev)
        else:  # im_start、tool、多模態、reserved、pad：任何一個出現在輸出都是外洩
            self._err(f"control_token_leak:{name}", ev)
            self.state, self.stop_reason = DONE, "control_leak"
            ev.append(Event("done", {}))

    def _delta(self, ch: int, etype: str, ev: List[Event]) -> None:
        text = self.decode(self.buf[ch])
        if text.endswith("�"):
            return  # UTF-8 尚未完整（BBPE 的半個中文字），先不送出
        prev = self.emitted[ch]
        if text.startswith(prev) and len(text) > len(prev):
            ev.append(Event(etype, {"text": text[len(prev):]}))
            self.emitted[ch] = text

    def _err(self, code: str, ev: List[Event]) -> None:
        self.errors.append(code)
        ev.append(Event("error", {"code": code}))

    def finish(self, reason: str = "eos") -> ParseResult:
        if self.state != DONE:
            if self.state in (THINK, Q_THINK):
                self.errors.append("truncated_channel:think")
            elif self.state in (ACT, Q_ACT):
                self.errors.append("truncated_channel:act")
            self.stop_reason = reason
            self.state = DONE
        reasoning = self.decode(self.buf[CH_THINK]) if (self.seen_think and self.think_closed) else None
        action_raw = self.decode(self.buf[CH_ACT]) if (self.seen_act and self.act_closed and self.buf[CH_ACT]) else None
        action: Optional[ActionIntent] = None
        if action_raw is not None:
            try:
                action = validate_action(parse_action(action_raw), self.skills, self.scene_ids) if self.skills else parse_action(action_raw)
            except ActionError as e:
                self.errors.append(e.code)
                action = None  # 無效動作 → 一律退回 no-action
        return ParseResult(self.decode(self.buf[CH_TEXT]), reasoning, action_raw, action, self.errors, self.stop_reason,
                           len(self.buf[CH_THINK]), len(self.buf[CH_ACT]))


def label_channels(ids: Sequence[int], assistant_mask: Sequence[int], id_map: Dict[str, int]) -> List[int]:
    """把完整序列的每個 token 標成 prompt/text/think/act/control，給 trainer 做分通道 loss 權重。"""
    control = {id_map[t] for t in CONTROL_TOKENS if t in id_map}
    ts, te = id_map["<|think_start|>"], id_map["<|think_end|>"]
    as_, ae = id_map["<|act_start|>"], id_map["<|act_end|>"]
    out: List[int] = []
    ch = CH_TEXT
    for tid, m in zip(ids, assistant_mask):
        if not m:
            out.append(CH_PROMPT)
            ch = CH_TEXT
            continue
        if tid in control:
            out.append(CH_CONTROL)
            ch = CH_THINK if tid == ts else CH_ACT if tid == as_ else CH_TEXT if tid in (te, ae) else ch
            continue
        out.append(ch)
    return out
