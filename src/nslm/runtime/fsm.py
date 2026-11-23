"""一輪 assistant 回覆的 token 層級狀態機（nslm-chat/1.1）：同一份規則同時是

1. 受限解碼：`allowed()` 回傳下一步允許的 token 遮罩，取樣前套上去，不合法的輸出在取樣層就不可能出現；
2. 語法制導翻譯：`push()` 每吃一個 token 就吐出事件（文字、思考、表情、手勢、意圖動作、工具呼叫），
   前端照事件驅動 3D／Live2D，不需要再解析文字；
3. 驗證器：`push(..., check=True)` 遇到不允許的 token 會丟 FsmViolation，可以拿來檢查沒有受限解碼的輸出。

一輪的文法（方括號＝依模式有或沒有）：

    turn := [THINK] [LEAD] TOOL* BODY <|im_end|>
    THINK := <|think_start|> 文字 <|think_end|>                 思考開：一定有；思考關：不可能出現
    LEAD  := <|act_start|> (none | 技能呼叫) <|act_end|>          動作開：回覆開頭的意圖動作，一輪一個
    TOOL  := <|tool_call|> 工具呼叫 <|tool_result|> 結果 <|tool_end|>   結果與 <|tool_end|> 由執行端寫入
    BODY  := (文字 | <|emo_*|> | <|act_start|> 手勢呼叫 <|act_end|>)*   表情與手勢只在動作開時允許

保證（對任何 logits 都成立，包含隨機權重的模型）：
- 控制 token 的順序永遠符合上面的文法；關閉的通道不會出現。
- 每個呼叫都符合規格（名稱、參數順序、型別、列舉值），不會有解析錯誤。
- 文字、思考與字串參數永遠是合法的 UTF-8，不會輸出半個字。
- 一定會結束：思考與整輪都有 token 上限，快用完時改走最短的合法結尾，不會留下沒關的區塊。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nslm.protocol.calls import Call, CallSpec, parse_call, usable_specs, validate_call
from nslm.protocol.parser import Event
from nslm.protocol.special_tokens import EMOTIONS, ID_TO_EMOTION, TOKEN_TO_ID

from .grammar import TEXT_BYTES, U8_DEAD, Matcher, VocabTables, build_call_dfa

START, THINK, DSL, BODY, TOOLWAIT, DONE = range(6)
_PEND = {0: 0, 1: 1, 2: 2, 3: 3, 4: 2, 5: 2, 6: 3, 7: 3}     # 各 UTF-8 狀態還差幾個位元組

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
    actions: bool = False                          # 動作模式：開頭的意圖動作＋夾在文字中間的表情／手勢
    skills: Sequence[CallSpec] = ()                # 動作模式可用的技能；cue=True 的可以當手勢夾在文字中間
    emotions: Sequence[str] = tuple(EMOTIONS)      # 這個角色的 rig 支援哪些表情
    tools: Sequence[CallSpec] = ()                 # 可用工具；空的＝工具關閉
    lead_action: bool = True                       # 動作開時，回覆開頭一定要有意圖動作區塊（可以是 none）
    max_think_tokens: int = 96                     # 硬上限（安全網）；用推理強度訓練的模型由執行端給 4096（protocol.render.THINK_HARD_CAP）
    min_think_tokens: int = 1
    think_loop_window: int = 16                    # 思考的迴圈看門狗：同一段 16 個 token 重複出現 think_loop_repeats 次就收尾
    think_loop_repeats: int = 3                    # （上限放到 4096 以後，失控的重複不能一路寫到上限；0＝關閉）
    max_new_tokens: int = 256                      # 思考以外，模型這一輪最多產生幾個 token（含動作與工具呼叫）
    max_tool_rounds: int = 2
    max_cues: int = 8
    min_text_tokens: int = 1


@dataclass
class TurnResult:
    final_text: str
    reasoning: Optional[str]
    action: Optional[Call]                         # 開頭的意圖動作（none 或沒開動作時是 None）
    action_raw: Optional[str]
    cues: List[Dict[str, Any]]                     # [{"type": "emotion"|"gesture", "char": 位置, ...}]
    tool_calls: List[Dict[str, Any]]               # [{"name", "args", "raw"}]
    stop_reason: str                               # eos／length
    think_tokens: int
    gen_tokens: int
    forced_tokens: int                             # 文法只剩一條路、不需要模型決定的 token 數
    think_looped: bool = False                     # 思考被迴圈看門狗收尾（重複的同一段）


class Grammars:
    """呼叫自動機與它們的 token 遮罩快取。技能、工具、場景沒變時，跨輪重用。"""

    def __init__(self, vocab: VocabTables, max_entries: int = 16):
        self.vocab, self.max_entries = vocab, max_entries
        self._cache: Dict[Tuple, Optional[Matcher]] = {}

    def get(self, specs: Sequence[CallSpec], allow_none: bool) -> Optional[Matcher]:
        specs = tuple(usable_specs(specs))
        if not specs and not allow_none:
            return None
        key = (specs, allow_none)
        m = self._cache.get(key)
        if m is None:
            if len(self._cache) >= self.max_entries:
                self._cache.pop(next(iter(self._cache)))
            m = Matcher(build_call_dfa(specs, allow_none), self.vocab)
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
        self.m_tool = g.get(self.tool_specs, False)
        self.emo_ids = [TOKEN_TO_ID[f"<|emo_{e}|>"] for e in cfg.emotions] if cfg.actions else []
        # 收尾需要的 token 數上限：區塊裡最短的合法結尾＋結束 token＋<|im_end|>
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
        self.think_ids: List[int] = []            # 思考的 token（迴圈看門狗用）
        self.think_windows: Dict[int, int] = {}
        self.think_looped = False
        self.text_tokens = self.tool_rounds = self.n_cues = 0
        self.body_started = False                 # 進入 BODY 後出現過文字或提示：之後不能再呼叫工具
        self.emo_since_text = self.gesture_since_text = False
        self.dsl_kind = ""
        self.dsl_state = None
        self.dsl_matcher: Optional[Matcher] = None
        self.dsl_bytes = bytearray()
        self.text_bytes, self.think_bytes = bytearray(), bytearray()
        self.text_emitted = self.think_emitted = 0        # 已經送出事件的位元組數
        self.text_chars = 0
        self.action: Optional[Call] = None
        self.action_raw: Optional[str] = None
        self.cues: List[Dict[str, Any]] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self.stop_reason = ""
        self.budget_closed = False
        for t in prefilled:                        # add_generation_prompt 已經寫進 prompt 的控制 token
            self.push(t, count=False)

    # ---------------------------------------------------------------- 預算
    @property
    def remaining(self) -> int:
        return self.cfg.max_new_tokens - self.spent

    def _watch_think_loop(self, tid: int) -> None:
        """同一段 W 個 token 在思考裡出現第 N 次＝重複迴圈：下一個合法位置強制 <|think_end|>（不是長度截斷，是失控保護）。"""
        c = self.cfg
        if not c.think_loop_repeats or c.think_loop_window <= 0:
            return
        self.think_ids.append(tid)
        w = c.think_loop_window
        if len(self.think_ids) >= w:
            key = hash(tuple(self.think_ids[-w:]))
            n = self.think_windows.get(key, 0) + 1
            self.think_windows[key] = n
            if n >= c.think_loop_repeats:
                self.think_looped = True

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
        """文字／思考通道允許的一般 token。tight：預算快用完，只能把字補完或停在字元邊界。"""
        if not tight:
            return self._text_mask("normal")
        return self._text_mask("complete" if self.u8 else "boundary")

    def _only(self, tid: int) -> np.ndarray:
        m = np.zeros(self.vocab.V, dtype=bool)
        m[tid] = True
        return m

    # ---------------------------------------------------------------- 允許的下一個 token
    def allowed(self) -> np.ndarray:
        c = self.cfg
        if self.phase == START:
            if not self.think_done:
                return self._only(T_THINK_S)
            if not self.lead_done:
                return self._only(T_ACT_S)
            self.phase = BODY
        if self.phase == THINK:
            left = c.max_think_tokens - self.think_count
            if (left <= 0 or self.think_looped) and self.u8 == 0:
                return self._only(T_THINK_E)
            m = self._free(tight=left <= 3).copy()
            if self.u8 == 0 and self.think_count >= c.min_think_tokens:
                m[T_THINK_E] = True
            return m
        if self.phase == DSL:
            dfa = self.dsl_matcher.dfa
            if dfa.accepting(self.dsl_state):
                return self._only(T_TOOL_R if self.dsl_kind == "tool" else T_ACT_E)
            if self.remaining <= self.dsl_matcher.max_completion + 2:   # 預算快用完：逐位元組走最短的合法結尾
                self.budget_closed = True
                return self._only(int(self.vocab.byte_token[dfa.completion(self.dsl_state)[0]]))
            return self.dsl_matcher.allowed(self.dsl_state)
        if self.phase == BODY:
            rem = self.remaining
            if rem <= 1 and self.u8 == 0:
                self.budget_closed = True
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
                if (self.m_tool is not None and not self.body_started and self.tool_rounds < c.max_tool_rounds
                        and rem > self._tool_need + 4):
                    m[T_TOOL_C] = True
            return m
        raise RuntimeError("TOOLWAIT／DONE 狀態沒有下一個 token：先呼叫 feed_tool_result() 或結束這一輪")

    def forced(self) -> Optional[int]:
        """文法只剩一條路時回傳那個 token（不需要模型算 logits 來決定）。"""
        if self.phase in (TOOLWAIT, DONE):
            return None
        m = self.allowed()
        if int(np.count_nonzero(m)) == 1:
            return int(np.flatnonzero(m)[0])
        return None

    def forced_bytes(self) -> bytes:
        """呼叫區塊裡「只有一種寫法」的那一段位元組（例如 `sit(` 之後的 `target=`，或唯一的列舉值）。
        這一段不需要模型決定：執行端用 tokenizer 切成 token（任何切法都合法），和上一個 token 一起批次前饋。"""
        if self.phase != DSL:
            return b""
        d, st, out = self.dsl_matcher.dfa, self.dsl_state, bytearray()
        while st[0] == "d" and not d.accept[st[1]] and len(d.trans[st[1]]) == 1:
            (b, t), = d.trans[st[1]].items()
            out.append(b)
            st = d.norm(t)
        return bytes(out)

    # ---------------------------------------------------------------- 吃一個 token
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
                pass                                       # 思考有自己的額度，不算進 max_new_tokens
            else:
                self.spent += 1
        if tid == T_THINK_S:
            self.phase = THINK
        elif tid == T_THINK_E:
            self.think_done, self.phase = True, START
            self._flush(ev, think=True)
        elif tid == T_ACT_S:
            lead = not self.lead_done
            self._open("lead" if lead else "cue", self.m_lead if lead else self.m_cue)
        elif tid == T_ACT_E:
            self._close_block(ev)
        elif tid == T_TOOL_C:
            self._open("tool", self.m_tool)
        elif tid == T_TOOL_R:
            self._close_block(ev)
        elif tid == T_IM_END:
            self._flush(ev, think=False)
            self.phase = DONE
            self.stop_reason = "length" if self.budget_closed else "eos"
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
                    self.think_bytes += data
                    self._watch_think_loop(tid)
                    self._flush(ev, think=True)
                else:
                    self.phase = BODY
                    self.text_tokens += 1
                    self.body_started = True
                    self.emo_since_text = self.gesture_since_text = False
                    self.text_bytes += data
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
        call = validate_call(parse_call(raw), specs)        # 受限解碼下一定合法；不合法代表自動機有 bug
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
        """執行端已經把工具結果與 <|tool_end|> 寫進上下文。"""
        if self.phase != TOOLWAIT:
            raise RuntimeError("目前沒有在等工具結果")
        self.tool_rounds += 1
        self.phase = BODY

    def _flush(self, ev: List[Event], think: bool) -> None:
        if self.u8 != 0:
            return                                          # 半個字先不送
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
    def waiting_tool(self) -> bool:
        return self.phase == TOOLWAIT

    def result(self) -> TurnResult:
        return TurnResult(
            final_text=bytes(self.text_bytes[:self.text_emitted]).decode("utf-8"),
            reasoning=bytes(self.think_bytes[:self.think_emitted]).decode("utf-8") if self.cfg.thinking else None,
            action=self.action, action_raw=self.action_raw, cues=list(self.cues), tool_calls=list(self.tool_calls),
            stop_reason=self.stop_reason or "incomplete", think_tokens=self.think_count, gen_tokens=self.gen_count,
            forced_tokens=self.forced_count, think_looped=self.think_looped)
