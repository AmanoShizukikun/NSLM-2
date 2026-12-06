from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nslm.protocol.calls import Call, CallSpec, parse_call, usable_specs, validate_call
from nslm.protocol.parser import Event
from nslm.protocol.special_tokens import EMOTIONS, ID_TO_EMOTION, TOKEN_TO_ID

from .grammar import TEXT_BYTES, U8_DEAD, Matcher, VocabTables, build_call_dfa

START, THINK, DSL, BODY, TOOLWAIT, DONE = range(6)
_PEND = {0: 0, 1: 1, 2: 2, 3: 3, 4: 2, 5: 2, 6: 3, 7: 3}

T_IM_END, T_THINK_S, T_THINK_E = TOKEN_TO_ID["<|im_end|>"], TOKEN_TO_ID["<|think_start|>"], TOKEN_TO_ID["<|think_end|>"]
T_ACT_S, T_ACT_E = TOKEN_TO_ID["<|act_start|>"], TOKEN_TO_ID["<|act_end|>"]
T_TOOL_C, T_TOOL_R, T_TOOL_E = TOKEN_TO_ID["<|tool_call|>"], TOKEN_TO_ID["<|tool_result|>"], TOKEN_TO_ID["<|tool_end|>"]


class FsmViolation(ValueError):
    def __init__(self, code: str, tid: int):
        self.code, self.tid = code, tid
        super().__init__(f"{code}（token {tid}）")


@dataclass
class TurnConfig:
    thinking: bool = False
    actions: bool = False
    skills: Sequence[CallSpec] = ()
    emotions: Sequence[str] = tuple(EMOTIONS)
    tools: Sequence[CallSpec] = ()
    lead_action: bool = True
    max_think_tokens: int = 96
    min_think_tokens: int = 1
    think_loop_window: int = 16
    think_loop_repeats: int = 3
    body_loop_window: int = 16
    body_loop_repeats: int = 3
    max_new_tokens: int = 256
    max_tool_rounds: int = 2
    reflect: bool = False
    reflect_tokens: int = 64
    force_tool: str = ""
    max_cues: int = 8
    min_text_tokens: int = 1


@dataclass
class TurnResult:
    final_text: str
    reasoning: Optional[str]
    action: Optional[Call]
    action_raw: Optional[str]
    cues: List[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
    stop_reason: str
    think_tokens: int
    gen_tokens: int
    forced_tokens: int
    think_looped: bool = False


class Grammars:
    def __init__(self, vocab: VocabTables, max_entries: int = 16):
        self.vocab, self.max_entries = vocab, max_entries
        self._cache: Dict[Tuple, Optional[Matcher]] = {}

    def get(self, specs: Sequence[CallSpec], allow_none: bool, json: bool = False) -> Optional[Matcher]:
        specs = tuple(usable_specs(specs))
        if not specs and not allow_none:
            return None
        key = (specs, allow_none, json)
        m = self._cache.get(key)
        if m is None:
            if len(self._cache) >= self.max_entries:
                self._cache.pop(next(iter(self._cache)))
            m = Matcher(build_call_dfa(specs, allow_none, json=json), self.vocab)
            self._cache[key] = m
        return m


class TurnFSM:
    def __init__(self, vocab: VocabTables, cfg: TurnConfig, prefilled: Sequence[int] = (),
                 grammars: Optional[Grammars] = None):
        self.vocab, self.cfg = vocab, cfg
        g = grammars or Grammars(vocab)
        skills = list(cfg.skills) if cfg.actions else []
        self.lead_specs = usable_specs(skills)
        self.cue_specs = [s for s in self.lead_specs if s.cue]
        self.tool_specs = usable_specs(cfg.tools)
        self.m_lead = g.get(self.lead_specs, True) if (cfg.actions and cfg.lead_action) else None
        self.m_cue = g.get(self.cue_specs, False) if cfg.actions else None
        self.m_tool = g.get(self.tool_specs, False, json=bool(self.tool_specs) and all(sp.json for sp in self.tool_specs))
        forced = [sp for sp in self.tool_specs if sp.name == cfg.force_tool] if cfg.force_tool else []
        if cfg.force_tool and not forced:
            raise ValueError(f"指定的工具不在這一輪的工具表裡：{cfg.force_tool}")
        self.m_force = g.get(forced, False, json=forced[0].json) if forced else None
        self.emo_ids = [TOKEN_TO_ID[f"<|emo_{e}|>"] for e in cfg.emotions] if cfg.actions else []
        self._lead_need = (self.m_lead.max_completion + 3) if self.m_lead else 0
        self._cue_need = (self.m_cue.max_completion + 2) if self.m_cue else 0
        self._tool_need = (self.m_tool.max_completion + 2) if self.m_tool else 0
        if cfg.max_new_tokens < self._lead_need + 8:
            raise ValueError(f"max_new_tokens 太小：至少要 {self._lead_need + 8}")
        if cfg.thinking and cfg.max_think_tokens < cfg.min_think_tokens + 4:
            raise ValueError("max_think_tokens 太小")
        self._text_masks: Dict[Tuple[int, str], np.ndarray] = {}
        self.phase = START
        self.u8 = 0
        self.think_done = not cfg.thinking
        self.lead_done = self.m_lead is None
        self.think_count = self.spent = self.gen_count = self.forced_count = 0
        self.think_ids: List[int] = []
        self.think_windows: Dict[int, int] = {}
        self.think_looped = False
        self.body_ids: List[int] = []
        self.body_windows: Dict[int, int] = {}
        self.body_looped = False
        self.note_at: Optional[int] = None
        self.note_count = 0
        self.noted_round = 0
        self.lead_think_len = 0
        self.text_tokens = self.tool_rounds = self.n_cues = 0
        self.tools_closed = False
        self.body_started = False
        self.emo_since_text = self.gesture_since_text = False
        self.dsl_kind = ""
        self.dsl_state = None
        self.dsl_matcher: Optional[Matcher] = None
        self.dsl_bytes = bytearray()
        self.text_bytes, self.think_bytes = bytearray(), bytearray()
        self.text_emitted = self.think_emitted = 0
        self.text_chars = 0
        self.action: Optional[Call] = None
        self.action_raw: Optional[str] = None
        self.cues: List[Dict[str, Any]] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self.stop_reason = ""
        self.budget_closed = False
        self.force_used = False
        for t in prefilled:
            self.push(t, count=False)

    @property
    def remaining(self) -> int:
        return self.cfg.max_new_tokens - self.spent

    @staticmethod
    def _repeats(ids: List[int], windows: Dict[int, int], tid: int, w: int, n: int) -> bool:
        if not n or w <= 0:
            return False
        ids.append(tid)
        if len(ids) < w:
            return False
        key = hash(tuple(ids[-w:]))
        windows[key] = windows.get(key, 0) + 1
        return windows[key] >= n

    def _watch_think_loop(self, tid: int) -> None:
        c = self.cfg
        if self._repeats(self.think_ids, self.think_windows, tid, c.think_loop_window, c.think_loop_repeats):
            self.think_looped = True

    def _watch_body_loop(self, tid: int) -> None:
        c = self.cfg
        if self._repeats(self.body_ids, self.body_windows, tid, c.body_loop_window, c.body_loop_repeats):
            self.body_looped = True

    def _text_mask(self, mode: str) -> np.ndarray:
        key = (self.u8, mode)
        m = self._text_masks.get(key)
        if m is None:
            nxt = self.vocab.utf8_next[self.u8]
            m = (nxt != U8_DEAD) & self.vocab.flags(TEXT_BYTES)
            if mode == "boundary":
                m = m & (nxt == 0)
            elif mode == "complete":
                m = m & (self.vocab.nbytes <= _PEND[self.u8])
            self._text_masks[key] = m
        return m

    def _free(self, tight: bool) -> np.ndarray:
        if not tight:
            return self._text_mask("normal")
        return self._text_mask("complete" if self.u8 else "boundary")

    def _only(self, tid: int) -> np.ndarray:
        m = np.zeros(self.vocab.V, dtype=bool)
        m[tid] = True
        return m

    def allowed(self) -> np.ndarray:
        c = self.cfg
        if self.phase == START:
            if not self.think_done:
                return self._only(T_THINK_S)
            if not self.lead_done:
                return self._only(T_ACT_S)
            self.phase = BODY
        if self.phase == THINK:
            if self.note_at is not None:
                left = c.reflect_tokens - self.note_count
            else:
                left = c.max_think_tokens - self.think_count
            if (left <= 0 or self.think_looped) and self.u8 == 0:
                return self._only(T_THINK_E)
            m = self._free(tight=left <= 3).copy()
            wrote = self.note_count >= 1 if self.note_at is not None else self.think_count >= c.min_think_tokens
            if self.u8 == 0 and wrote:
                m[T_THINK_E] = True
            return m
        if self.phase == DSL:
            dfa = self.dsl_matcher.dfa
            if dfa.accepting(self.dsl_state):
                return self._only(T_TOOL_R if self.dsl_kind == "tool" else T_ACT_E)
            if self.remaining <= self.dsl_matcher.max_completion + 2:
                self.budget_closed = True
                return self._only(int(self.vocab.byte_token[dfa.completion(self.dsl_state)[0]]))
            return self.dsl_matcher.allowed(self.dsl_state)
        if self.phase == BODY:
            rem = self.remaining
            if self.force_pending:
                return self._only(T_TOOL_C)
            if rem <= 1 and self.u8 == 0:
                self.budget_closed = True
                return self._only(T_IM_END)
            if self.body_looped and self.u8 == 0:
                return self._only(T_IM_END)
            m = self._free(tight=rem <= 4).copy()
            if self.u8 == 0:
                if self.text_tokens >= c.min_text_tokens:
                    m[T_IM_END] = True
                if self.n_cues < c.max_cues:
                    if self.emo_ids and not self.emo_since_text:
                        m[self.emo_ids] = True
                    if self.m_cue is not None and not self.gesture_since_text and rem > self._cue_need + 4:
                        m[T_ACT_S] = True
                if (self.m_tool is not None and not self.body_started and not self.tools_closed
                        and self.tool_rounds < c.max_tool_rounds and rem > self._tool_need + 4):
                    m[T_TOOL_C] = True
                if c.reflect and not self.body_started and self.tool_rounds > self.noted_round:
                    m[T_THINK_S] = True
            return m
        raise RuntimeError("TOOLWAIT／DONE 狀態沒有下一個 token：先呼叫 feed_tool_result() 或結束這一輪")

    def forced(self) -> Optional[int]:
        if self.phase in (TOOLWAIT, DONE):
            return None
        m = self.allowed()
        if int(np.count_nonzero(m)) == 1:
            return int(np.flatnonzero(m)[0])
        return None

    def forced_bytes(self) -> bytes:
        if self.phase != DSL:
            return b""
        d, st, out = self.dsl_matcher.dfa, self.dsl_state, bytearray()
        while st[0] == "d" and not d.accept[st[1]] and len(d.trans[st[1]]) == 1:
            (b, t), = d.trans[st[1]].items()
            out.append(b)
            st = d.norm(t)
        return bytes(out)

    def push(self, tid: int, check: bool = True, count: bool = True, forced: bool = False) -> List[Event]:
        if self.phase in (TOOLWAIT, DONE):
            raise FsmViolation("token_after_done" if self.phase == DONE else "token_while_waiting_tool", tid)
        if check and not bool(self.allowed()[tid]):
            raise FsmViolation(self._why(tid), tid)
        ev: List[Event] = []
        if count:
            self.gen_count += 1
            self.forced_count += int(forced)
            if self.phase == THINK or tid == T_THINK_S:
                pass
            elif tid in (T_TOOL_C, T_TOOL_R) or (self.phase == DSL and self.dsl_kind == "tool"):
                pass
            else:
                self.spent += 1
        if tid == T_THINK_S:
            self.think_ids, self.think_windows, self.think_looped = [], {}, False
            if self.think_done:
                self.note_at, self.note_count = len(self.think_bytes), 0
                ev.append(Event("think_delta", {"text": chr(10), "note": True}))
            self.phase = THINK
        elif tid == T_THINK_E:
            self._flush(ev, think=True)
            if self.note_at is not None:
                self.tool_calls[-1]["think"] = bytes(self.think_bytes[self.note_at:self.think_emitted]).decode("utf-8")
                self.note_at, self.noted_round = None, self.tool_rounds
            else:
                self.lead_think_len = self.think_emitted
            self.think_done, self.phase = True, START
        elif tid == T_ACT_S:
            lead = not self.lead_done
            self._open("lead" if lead else "cue", self.m_lead if lead else self.m_cue)
        elif tid == T_ACT_E:
            self._close_block(ev)
        elif tid == T_TOOL_C:
            self._open("tool", self.m_force if self.force_pending else self.m_tool)
            self.force_used = True
        elif tid == T_TOOL_R:
            self._close_block(ev)
        elif tid == T_IM_END:
            self._flush(ev, think=False)
            self.phase = DONE
            self.stop_reason = "loop" if self.body_looped else "length" if self.budget_closed else "eos"
            ev.append(Event("done", {"stop_reason": self.stop_reason}))
        elif tid in ID_TO_EMOTION:
            self.n_cues += 1
            self.emo_since_text = self.body_started = True
            cue = {"type": "emotion", "name": ID_TO_EMOTION[tid], "char": self.text_chars}
            self.cues.append(cue)
            ev.append(Event("emotion", dict(cue)))
        else:
            data = self.vocab.token_bytes[tid] if 0 <= tid < self.vocab.V else None
            if not data:
                raise FsmViolation("control_token_leak", tid)
            if self.phase == DSL:
                self.dsl_bytes += data
                self.dsl_state = self.dsl_matcher.advance(self.dsl_state, tid)
                if self.dsl_state is None:
                    raise FsmViolation("dsl_invalid", tid)
            else:
                self.u8 = int(self.vocab.utf8_next[self.u8, tid])
                if self.u8 == U8_DEAD:
                    raise FsmViolation("invalid_utf8", tid)
                if self.phase == THINK:
                    self.think_count += 1
                    self.note_count += self.note_at is not None
                    self.think_bytes += data
                    self._watch_think_loop(tid)
                    self._flush(ev, think=True)
                else:
                    self.phase = BODY
                    self.text_tokens += 1
                    self.body_started = True
                    self.emo_since_text = self.gesture_since_text = False
                    self.text_bytes += data
                    self._watch_body_loop(tid)
                    self._flush(ev, think=False)
        return ev

    def _open(self, kind: str, matcher: Optional[Matcher]) -> None:
        if matcher is None:
            raise FsmViolation(f"channel_not_enabled:{kind}", T_ACT_S if kind != "tool" else T_TOOL_C)
        self.phase, self.dsl_kind, self.dsl_matcher = DSL, kind, matcher
        self.dsl_state = matcher.dfa.initial()
        self.dsl_bytes = bytearray()

    def _close_block(self, ev: List[Event]) -> None:
        raw = bytes(self.dsl_bytes).decode("utf-8")
        specs = {"lead": self.lead_specs, "cue": self.cue_specs, "tool": self.tool_specs}[self.dsl_kind]
        call = validate_call(parse_call(raw), specs, require_one_of=self.dsl_kind != "tool")
        if self.dsl_kind == "lead":
            self.lead_done, self.action, self.action_raw = True, call, raw
            self.phase = START
            ev.append(Event("action", {"raw": raw, "name": call.name if call else None, "args": dict(call.args) if call else {}}))
        elif self.dsl_kind == "cue":
            self.n_cues += 1
            self.gesture_since_text = self.body_started = True
            cue = {"type": "gesture", "name": call.name, "args": dict(call.args), "char": self.text_chars}
            self.cues.append(cue)
            self.phase = BODY
            ev.append(Event("gesture", dict(cue)))
        else:
            rec = {"name": call.name, "args": dict(call.args), "raw": raw}
            self.tool_calls.append(rec)
            self.phase = TOOLWAIT
            ev.append(Event("tool_call", dict(rec)))

    def feed_tool_result(self) -> None:
        if self.phase != TOOLWAIT:
            raise RuntimeError("目前沒有在等工具結果")
        self.tool_rounds += 1
        self.phase = BODY

    def close_tools(self) -> None:
        self.tools_closed = True

    def _flush(self, ev: List[Event], think: bool) -> None:
        if self.u8 != 0:
            return
        buf, done = (self.think_bytes, self.think_emitted) if think else (self.text_bytes, self.text_emitted)
        if len(buf) > done:
            s = bytes(buf[done:]).decode("utf-8")
            if think:
                self.think_emitted = len(buf)
                ev.append(Event("think_delta", {"text": s}))
            else:
                self.text_emitted = len(buf)
                ev.append(Event("text_delta", {"text": s, "char": self.text_chars}))
                self.text_chars += len(s)

    def _why(self, tid: int) -> str:
        names = {T_THINK_S: "think_start", T_THINK_E: "think_end", T_ACT_S: "act_start", T_ACT_E: "act_end",
                 T_TOOL_C: "tool_call", T_TOOL_R: "tool_result", T_TOOL_E: "tool_end", T_IM_END: "im_end"}
        if tid in names:
            return f"unexpected_control:{names[tid]}"
        if tid in ID_TO_EMOTION:
            return "unexpected_emotion"
        if not (0 <= tid < self.vocab.V) or not self.vocab.is_text[tid]:
            return "control_token_leak"
        return {THINK: "invalid_think_token", DSL: f"invalid_{self.dsl_kind}_token", BODY: "invalid_text_token",
                START: "missing_required_block"}.get(self.phase, "invalid_token")

    @property
    def done(self) -> bool:
        return self.phase == DONE

    @property
    def force_pending(self) -> bool:
        return self.m_force is not None and not self.force_used

    @property
    def waiting_tool(self) -> bool:
        return self.phase == TOOLWAIT

    def result(self) -> TurnResult:
        return TurnResult(
            final_text=bytes(self.text_bytes[:self.text_emitted]).decode("utf-8"),
            reasoning=bytes(self.think_bytes[:self.lead_think_len]).decode("utf-8") if self.cfg.thinking else None,
            action=self.action, action_raw=self.action_raw, cues=list(self.cues), tool_calls=list(self.tool_calls),
            stop_reason=self.stop_reason or "incomplete", think_tokens=self.think_count, gen_tokens=self.gen_count,
            forced_tokens=self.forced_count, think_looped=self.think_looped)
