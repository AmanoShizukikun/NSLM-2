"""nslm-chat/1.1 的對話執行端：把上下文當成 RTOS 的記憶體來管，把生成當成有期限的工作來排。

和舊的 ChatSession 的差別：
- 逐段渲染：新的一輪只 tokenize 並餵入新增的那幾段（純 Python 渲染器，不需要 transformers／jinja2）。
- 受限解碼：每一步都套用 TurnFSM 的遮罩，思考開關、工具呼叫、表情與手勢的結構對任何 logits 都合法。
- 強制 token 不問模型：文法只剩一條路的 token 直接寫入，和下一個要模型決定的 token 一起批次前饋。
- 上下文是一張分段表（system、常駐記憶、每一輪的訊息）。KV 的內容永遠等於分段表串起來的 token：
    * 截斷／回滾：狀態只有 KV 的模型可以精確截到任意位置（Engine.truncate）。
    * 前綴快照：system＋常駐記憶算好的 KV 存成檔案，冷啟動或換角色時直接載入，不用重新 prefill。
    * 壓縮：超過高水位時，以「整輪」為單位丟掉最舊的對話，重建到低水位。
- 期限優先：回覆時只做非做不可的事。其餘的整理工作（餵完上一輪的結尾、拿掉上一輪的思考、壓縮、
  預先餵入下一輪的開頭）放在 `idle()`，由呼叫端在使用者閱讀或打字的空檔執行。
  空檔不夠時也不會出錯，只是那一輪的首字延遲會多出這些時間（統計裡會標出來）。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nslm.protocol.calls import CallSpec
from nslm.protocol.parser import Event
from nslm.protocol.render import (esc, fit_tool_result, generation_prompt, render_message, render_system, skill_dict,
                                  tool_dict)
from nslm.protocol.special_tokens import EMOTIONS, PROTOCOL_VERSION, TOKEN_TO_ID

from .engine import ContextFull, Engine
from .fsm import BODY, THINK, Grammars, TurnConfig, TurnFSM, TurnResult
from .grammar import VocabTables
from .sampling import GenConfig, sample_next

T_THINK_S, T_THINK_E, T_ACT_S, T_TOOL_E = (TOKEN_TO_ID[t] for t in ("<|think_start|>", "<|think_end|>", "<|act_start|>", "<|tool_end|>"))


@dataclass
class Seg:
    kind: str                           # system／memory／user／assistant／event／scene／header
    ids: List[int]
    msg: Optional[Dict[str, Any]] = None
    turn: int = -1                      # 第幾輪；壓縮時以整輪為單位丟棄
    pinned: bool = False                # system 與常駐記憶：不會被丟
    think: Optional[Tuple[int, int]] = None   # 這一段裡思考區塊的位置（idle 時拿掉）
    volatile: bool = False              # 只屬於這一輪的注入（現在時間、召回的記憶、設定集段落）：這一輪結束後拿掉


@dataclass
class Reply:
    result: TurnResult
    stats: Dict[str, Any]
    events: List[Event] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.result.final_text


class Session:
    def __init__(self, engine: Engine, tokenizer, *, persona: Optional[Dict[str, str]] = None, user_nickname: Optional[str] = None,
                 system: Optional[str] = None, thinking: bool = False, actions: bool = False, adult: bool = False,
                 skills: Sequence[CallSpec] = (), tools: Sequence[CallSpec] = (),
                 tool_handlers: Optional[Dict[str, Callable[[Dict[str, Any]], str]]] = None,
                 emotions: Sequence[str] = tuple(EMOTIONS), lead_action: bool = True, gen: Optional[GenConfig] = None,
                 core_memory: Optional[Dict[str, Any]] = None, vocab: Optional[VocabTables] = None,
                 prefix_cache_dir: Optional[Path] = None, cache_key: str = "", high_water: float = 0.75, low_water: float = 0.45,
                 max_tool_rounds: int = 2, max_result_tokens: int = 64, max_cues: int = 8, prefeed_header: bool = True,
                 think_effort: Optional[str] = None):
        """thinking／actions／tools 是這個 session「可以用」的能力（寫在 system 區塊，整個 session 固定，才能重用前綴快取）；
        每一輪實際要不要開，在 reply() 指定，由回覆開頭的控制 token 與遮罩決定，不需要改 system 區塊。"""
        self.engine, self.tok = engine, tokenizer
        self.vocab = vocab or self._vocab_of(tokenizer)
        self.grammars = Grammars(self.vocab)
        self.persona, self.user_nickname, self.system = persona, user_nickname, system
        self.thinking, self.actions, self.adult = thinking, actions, adult
        self.skills, self.tools = list(skills) if actions else [], list(tools)
        self.tool_handlers = dict(tool_handlers or {})
        self.emotions, self.lead_action = tuple(emotions), lead_action
        self.gen = gen or GenConfig()
        self.rng = np.random.default_rng(self.gen.seed)
        self.max_tool_rounds, self.max_result_tokens, self.max_cues = max_tool_rounds, max_result_tokens, max_cues
        self.high_water, self.low_water = high_water, low_water
        self.prefix_cache_dir = Path(prefix_cache_dir) if prefix_cache_dir else None
        self.cache_key = cache_key
        self.prefeed_header = prefeed_header
        self.segs: List[Seg] = []
        self.tokens: List[int] = []         # 分段表串起來的 token（KV 應有的內容）
        self.fed = 0                        # 其中已經餵進引擎的數量（＝engine.pos）
        self.turn = 0
        self.counters = {"compactions": 0, "forced_compactions": 0, "prefix_cache_hits": 0, "rollbacks": 0,
                         "volatile_dropped": 0, "tool_results_shrunk": 0}
        self.compact_failures = 0           # 壓縮連續失敗的次數；到 MAX_COMPACT_FAILURES 就熔斷（broken）
        self.broken = False
        self._nl = self._enc("\n")
        self._user_header = self._enc("<|im_start|>user\n")
        self.engine.reset()
        # think_effort：推理強度（只給用強度訓練的模型；None＝和舊版逐字相同）。寫在 system 區塊，整個 session 固定
        sys_text = render_system(system, persona, user_nickname, thinking, actions, adult,
                                 [skill_dict(s) for s in self.skills], [tool_dict(t) for t in self.tools],
                                 think_effort=think_effort if thinking else None)
        self._add(Seg("system", self._enc(sys_text), pinned=True))
        if core_memory:
            self._add(Seg("memory", self._enc(render_message(core_memory)), core_memory, pinned=True))
        self._prime_prefix()

    # ---------------------------------------------------------------- 小工具
    @staticmethod
    def _vocab_of(tok) -> VocabTables:
        backend = getattr(tok, "backend_tokenizer", tok)
        return VocabTables.from_tokenizer_dict(json.loads(backend.to_str()))

    def _enc(self, text: str) -> List[int]:
        out = self.tok.encode(text, add_special_tokens=False)
        return list(out if isinstance(out, list) else out.ids)

    def _add(self, seg: Seg) -> Seg:
        self.segs.append(seg)
        self.tokens += seg.ids
        return seg

    def _sync(self) -> np.ndarray:
        """把分段表裡還沒餵的 token 一次餵進去，回傳最後一個位置的 logits。"""
        logits = self.engine.feed(self.tokens[self.fed:])
        self.fed = len(self.tokens)
        return logits

    @property
    def prefix_len(self) -> int:
        return sum(len(s.ids) for s in self.segs if s.pinned)

    @property
    def context_tokens(self) -> int:
        return len(self.tokens)

    def history(self) -> List[Dict[str, Any]]:
        return [s.msg for s in self.segs if s.msg is not None and not s.pinned]

    # ---------------------------------------------------------------- 前綴快照
    def _prefix_file(self) -> Optional[Path]:
        if not self.prefix_cache_dir:
            return None
        h = hashlib.sha256()
        h.update(f"{PROTOCOL_VERSION}|{self.cache_key}|{self.vocab.fingerprint()}|{self.engine.max_len}|".encode())
        h.update(np.asarray(self.tokens[:self.prefix_len], dtype=np.int64).tobytes())
        return self.prefix_cache_dir / f"prefix-{h.hexdigest()[:20]}.npz"

    def _prime_prefix(self) -> Dict[str, float]:
        """system＋常駐記憶：有快照就直接載入，沒有就 prefill 一次並存檔。"""
        t0 = time.perf_counter()
        f = self._prefix_file()
        hit = False
        if f is not None and f.exists():
            try:
                self.engine.load_state(f)
                hit = self.engine.pos == self.prefix_len
            except Exception:                                   # noqa: BLE001  壞掉的快照：當作沒有
                hit = False
            if not hit:
                self.engine.reset()
        if hit:
            self.fed = self.prefix_len
            self.counters["prefix_cache_hits"] += 1
        else:
            self.fed = 0
            self._sync()
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                self.engine.save_state(f)
        self._prefix_snap, self._prefix_snap_len = None, 0
        if not self.engine.can_truncate:                         # 不能截斷的模型：在記憶體裡留一份前綴快照給回滾用
            self._prefix_snap, self._prefix_snap_len = self.engine.snapshot(), self.prefix_len
        self.prefix_stats = {"prefix_tokens": self.prefix_len, "prefix_ms": (time.perf_counter() - t0) * 1e3, "cache_hit": hit}
        return self.prefix_stats

    # ---------------------------------------------------------------- 上下文重建（回滾、壓縮）
    def _rebuild_from(self, seg_index: int) -> None:
        """讓 KV 重新等於分段表：前 seg_index 段保留，之後的重新餵。能截斷就截斷，不能就整個重來。"""
        keep = sum(len(s.ids) for s in self.segs[:seg_index])
        self.tokens = [t for s in self.segs for t in s.ids]
        self.counters["rollbacks"] += 1
        if self.engine.can_truncate and keep <= self.fed:
            self.engine.truncate(keep)
            self.fed = keep
        elif self._prefix_snap is not None and keep >= self._prefix_snap_len:
            self.engine.restore(self._prefix_snap)                # 不能截斷的模型（有 Canon／Engram 狀態）：回到前綴快照
            self.fed = self._prefix_snap_len
        else:
            self.engine.reset()
            self.fed = 0
        if self.fed < len(self.tokens):
            self._sync()

    def _compact(self, room_needed: int = 0, forced: bool = False) -> int:
        """以整輪為單位丟掉最舊的對話，直到上下文 ≤ 低水位，而且放得下 room_needed。回傳丟掉的 token 數。"""
        limit = min(max(int(self.low_water * self.engine.max_len), self.prefix_len), self.engine.max_len - room_needed)
        if limit < self.prefix_len:
            raise ContextFull(f"固定前綴 {self.prefix_len} token 加上這一輪需要的 {room_needed} 已經超過上下文上限 {self.engine.max_len}")
        total, drop = len(self.tokens), set()
        for t in sorted({s.turn for s in self.segs if not s.pinned}):
            if total <= limit or t >= self.turn:                 # 最新的一輪（含這一輪剛注入的記憶／事件）一定留著
                break
            total -= sum(len(s.ids) for s in self.segs if not s.pinned and s.turn == t)
            drop.add(t)
        if not drop:
            self._compact_failed()
            return 0
        before = len(self.tokens)
        first = next(i for i, s in enumerate(self.segs) if not s.pinned)
        self.segs = [s for s in self.segs if s.pinned or s.turn not in drop]
        for seg in self.segs:                                    # 微壓縮：反正要重建，順便把較舊輪次的工具結果縮成一行
            if seg.kind == "assistant" and seg.turn < self.turn - 1:
                self._shrink_tool_results(seg)
        self._rebuild_from(first)
        self.counters["forced_compactions" if forced else "compactions"] += 1
        self.compact_failures = 0
        return before - len(self.tokens)

    MAX_COMPACT_FAILURES = 3
    OLD_RESULT = "（之前查過，結果已省略）"

    def _compact_failed(self) -> None:
        """壓縮不出空間（只剩最新的一輪，或固定前綴太大）。連續 3 次就熔斷：之後的 reply() 直接丟 ContextFull，
        由呼叫端請使用者開新對話，不再每一輪重試（重試只會讓每一輪都很慢）。"""
        self.compact_failures += 1
        if self.compact_failures >= self.MAX_COMPACT_FAILURES:
            self.broken = True

    def _shrink_tool_results(self, seg: Seg) -> bool:
        msg = seg.msg or {}
        calls = msg.get("tool_calls") or []
        if not calls or all(len(c.get("result", "")) <= len(self.OLD_RESULT) for c in calls):
            return False
        msg = dict(msg, tool_calls=[dict(c, result=self.OLD_RESULT) if len(c.get("result", "")) > len(self.OLD_RESULT) else c
                                    for c in calls])
        seg.msg = msg
        seg.ids = self._enc(render_message(msg, has_tools=bool(self.tools)))
        seg.think = None
        self.counters["tool_results_shrunk"] += 1
        return True

    def _drop_header(self) -> None:
        """預先餵入的「下一輪開頭」用不上：回滾掉。"""
        if self.segs and self.segs[-1].kind == "header":
            i = len(self.segs) - 1
            self.segs.pop()
            self._rebuild_from(i)

    # ---------------------------------------------------------------- 空檔時的整理工作
    def idle(self) -> Dict[str, float]:
        """在使用者閱讀或打字的空檔呼叫。做完之後，下一輪到達時只剩「新訊息的 prefill」要做。"""
        t0 = time.perf_counter()
        out = {"think_dropped": 0, "compacted": 0, "volatile_dropped": 0}
        last = self.segs[-1] if self.segs else None
        rebuild_at = None
        if last is not None and last.kind == "assistant" and last.think is not None and self.engine.can_truncate:
            a, b = last.think                                    # 歷史裡不保留思考：和訓練時的渲染一致，也省上下文
            out["think_dropped"] = b - a
            last.ids = last.ids[:a] + last.ids[b:]
            last.think = None
            rebuild_at = len(self.segs) - 1
        vol = self._old_volatile()
        if vol and self.engine.can_truncate:
            out["volatile_dropped"] = len(vol)
            rebuild_at = min(vol)
            self._remove_segs(vol)
        if rebuild_at is not None:
            self._rebuild_from(rebuild_at)
        if self.fed < len(self.tokens):
            self._sync()
        if len(self.tokens) > self.high_water * self.engine.max_len:
            out["compacted"] = self._compact()
        if self.prefeed_header and self.engine.can_truncate and self.segs[-1].kind != "header" \
                and len(self.tokens) + len(self._user_header) < self.engine.max_len:
            self._add(Seg("header", list(self._user_header), turn=self.turn + 1))
            self._sync()
        out["idle_ms"] = (time.perf_counter() - t0) * 1e3
        return out

    def _old_volatile(self, upto: Optional[int] = None) -> List[int]:
        """已經回覆過的輪次（turn ≤ upto，預設 self.turn）的一次性注入：現在時間、召回的記憶。
        idle() 在回覆之後呼叫：self.turn 就是剛結束的那一輪。reply() 開頭 self.turn 已經加 1，要傳 self.turn - 1，
        否則會把這一輪剛加、模型還沒看到的注入一起拿掉。"""
        limit = self.turn if upto is None else upto
        return [i for i, s in enumerate(self.segs) if s.volatile and s.turn <= limit]

    def _remove_segs(self, idx: Sequence[int]) -> None:
        drop = set(idx)
        self.segs = [s for i, s in enumerate(self.segs) if i not in drop]
        self.tokens = [t for s in self.segs for t in s.ids]
        self.counters["volatile_dropped"] += len(drop)

    def load_history(self, messages: Sequence[Dict[str, Any]]) -> int:
        """用一段既有的對話（例如瀏覽器存的歷史）重建分段表與 KV：user／assistant／memory／scene／event。
        assistant 的工具呼叫照原樣渲染（沒有的就是純文字）；思考不放（和訓練時歷史的渲染一致）。回傳餵入的 token 數。"""
        self._drop_header()
        start = len(self.segs)
        for m in messages:
            role = m.get("role")
            if role == "user":
                self.turn += 1
                self._add(Seg("user", self._enc(render_message(m)), dict(m), self.turn))
            elif role == "assistant":
                msg = {k: v for k, v in m.items() if k != "reasoning_content" and (k != "tool_calls" or self.tools)}
                self._add(Seg("assistant", self._enc(render_message(msg, has_tools=bool(self.tools))), msg, self.turn))
            elif role in ("memory", "scene", "event"):
                self._add(Seg(role, self._enc(render_message(m)), dict(m), self.turn + 1))
        n = len(self.tokens) - self.fed
        if len(self.tokens) > self.high_water * self.engine.max_len:
            self._compact()
        elif len(self.segs) > start:
            self._sync()
        return n

    def set_core_memory(self, message: Optional[Dict[str, Any]]) -> None:
        """更新常駐記憶（跟著 system 一起固定在最前面）。會重算後面所有對話的 KV，所以只在空檔做。"""
        self._drop_header()
        self.segs = [s for s in self.segs if not (s.pinned and s.kind == "memory")]
        if message:
            self.segs.insert(1, Seg("memory", self._enc(render_message(message)), message, pinned=True))
        self._prefix_snap = None                                 # 舊的前綴快照不能用了
        self._rebuild_from(1)

    def add(self, role: str, content: Any, volatile: bool = False) -> None:
        """加入不需要模型回覆的訊息：memory／event／scene（應用層注入的上下文）。下一次 reply() 時一起餵入。
        volatile：只屬於這一輪（現在時間、這一句召回的記憶）；這一輪結束後在 idle()（或下一輪開頭）拿掉，
        歷史裡不會留著過期的時間和不相關的記憶。"""
        if role not in ("memory", "event", "scene"):
            raise ValueError(f"add() 不接受 role={role!r}")
        self._drop_header()
        msg = {"role": role, "content": content}
        self._add(Seg(role, self._enc(render_message(msg)), msg, turn=self.turn + 1, volatile=volatile))

    # ---------------------------------------------------------------- 一輪回覆
    def reply(self, user_text: str, *, thinking: Optional[bool] = None, actions: Optional[bool] = None,
              tools: Optional[bool] = None, on_event: Optional[Callable[[Event], None]] = None,
              scene_skills: Optional[Sequence[CallSpec]] = None) -> Reply:
        """thinking／actions／tools：這一輪要不要開（None＝照 session 的設定）。session 沒有的能力不能在這裡打開。
        scene_skills：這一輪可用的技能（場景物件變了，id 型別的可選值就不同）；None＝用 session 的技能表。"""
        t_arrive = time.perf_counter()
        if self.broken:
            raise ContextFull("上下文壓縮連續失敗，這段對話已經放不下了：請開新對話")
        th = self.thinking if thinking is None else thinking
        ac = self.actions if actions is None else actions
        use_tools = bool(self.tools) if tools is None else tools
        for name, want, have in (("thinking", th, self.thinking), ("actions", ac, self.actions), ("tools", use_tools, bool(self.tools))):
            if want and not have:
                raise ValueError(f"這個 session 沒有開放 {name}，不能在單一輪打開")
        self.turn += 1
        gen = self.gen
        skills = list(scene_skills) if scene_skills is not None else self.skills
        cfg = TurnConfig(thinking=th, actions=ac, skills=skills, emotions=self.emotions, tools=self.tools if use_tools else (),
                         lead_action=self.lead_action, max_think_tokens=gen.max_think_tokens, max_new_tokens=gen.max_new_tokens,
                         max_tool_rounds=self.max_tool_rounds, max_cues=self.max_cues)
        lead = ac and self.lead_action
        user_msg = {"role": "user", "content": user_text}
        user_ids = self._enc(render_message(user_msg))
        head_ids = self._enc(generation_prompt(th, ac, self.lead_action))
        prefilled = [t for t in head_ids[-1:] if t in (T_THINK_S, T_ACT_S)]
        stats: Dict[str, Any] = {"turn": self.turn, "thinking": th, "actions": ac, "tools": use_tools, "deadline_work_ms": 0.0}

        # 上一輪留下來、空檔沒做完的事算在這一輪頭上（期限優先：只做非做不可的）
        t_work = time.perf_counter()
        vol = self._old_volatile(self.turn - 1)
        if vol:                                                  # 空檔沒做：現在拿掉上一輪的一次性注入
            first = min(vol)
            self._remove_segs(vol)
            self._rebuild_from(first)
        if self.segs[-1].kind == "header":
            h = self.segs[-1]
            if user_ids[:len(h.ids)] == h.ids:
                self.segs.pop()                                  # 預先餵入的開頭用上了：併進這一輪的 user 段
            else:
                self._drop_header()
        reserve = (gen.max_think_tokens + 2 if th else 0) + gen.max_new_tokens \
            + (self.max_tool_rounds * (self.max_result_tokens + 1) if use_tools else 0) + len(self._nl) + 4
        room = len(user_ids) + len(head_ids) + reserve
        if len(self.tokens) + room > self.engine.max_len:        # 空檔沒來得及壓縮：只好現在做（這一輪的首字延遲會變長）
            try:
                stats["forced_compaction_tokens"] = self._compact(room_needed=room, forced=True)
            except ContextFull:
                self._compact_failed()
                self.turn -= 1
                raise
            if len(self.tokens) + room > self.engine.max_len:
                self._compact_failed()
                self.turn -= 1
                raise ContextFull(f"上下文放不下這一輪：目前 {len(self.tokens)}＋需要 {room} > {self.engine.max_len}")
        stats["deadline_work_ms"] = (time.perf_counter() - t_work) * 1e3

        user_seg = Seg("user", user_ids, user_msg, self.turn)
        # user 段可能有一部分已經在 KV 裡（預先餵入的開頭）：tokens 不重複加
        already = len(self.tokens) - sum(len(s.ids) for s in self.segs)
        self.segs.append(user_seg)
        self.tokens += user_ids[already:]
        a_seg = self._add(Seg("assistant", list(head_ids), turn=self.turn))
        stats["tokenize_ms"] = (time.perf_counter() - t_arrive) * 1e3 - stats["deadline_work_ms"]

        fsm = TurnFSM(self.vocab, cfg, prefilled=prefilled, grammars=self.grammars)
        events: List[Event] = []
        t0 = time.perf_counter()
        stats["prefill_tokens"] = len(self.tokens) - self.fed
        logits: Optional[np.ndarray] = self._sync()
        stats["prefill_ms"] = (time.perf_counter() - t0) * 1e3
        think_at: Optional[int] = len(a_seg.ids) - 1 if prefilled == [T_THINK_S] else None
        sampled = interventions = feeds = 0
        recent: List[int] = []
        t_first = t_visible = None
        t_gen = time.perf_counter()

        def emit(evs: List[Event]) -> None:
            nonlocal t_visible
            now = (time.perf_counter() - t_arrive) * 1e3
            for e in evs:
                e.data["t_ms"] = round(now, 2)                   # 給前端對時：這個事件在使用者送出訊息後多久產生
                if t_visible is None and e.type == "text_delta":
                    t_visible = now
                events.append(e)
                if on_event:
                    on_event(e)

        def put(tid: int, forced: bool) -> None:
            nonlocal think_at
            if tid == T_THINK_S:
                think_at = len(a_seg.ids)
            a_seg.ids.append(tid)
            self.tokens.append(tid)
            emit(fsm.push(tid, forced=forced))
            if tid == T_THINK_E and think_at is not None:
                a_seg.think = (think_at, len(a_seg.ids))

        while not fsm.done:
            if fsm.waiting_tool:
                call = fsm.tool_calls[-1]
                call["result"] = self._run_tool(call)
                ids = self._result_ids(call["result"]) + [T_TOOL_E]
                a_seg.ids += ids
                self.tokens += ids
                fsm.feed_tool_result()
                emit([Event("tool_result", {"name": call["name"], "result": call["result"]})])
                logits = None
                continue
            tid = fsm.forced()
            if tid is not None:                                  # 文法只剩一條路：不需要 logits
                put(tid, True)
                logits = None
                continue
            fb = fsm.forced_bytes()
            # 只寫到倒數第二個 token，最後一個交給模型在遮罩下選（2026-11-23）：唯一寫法的那段位元組結束在分岔點，
            # 最後一個 token 可能要和後面的位元組合起來才是訓練時的切法。例：mem_search／mem_save 的共同前綴 mem_s
            # 會切成 m|em|_s，但訓練時 mem_search 是 m|em|_|se|arch，`_s` 之後模型只學過 ave → mem_search 選不到
            # （r4 該查的題 200 輪 0 次）。只剩一個 token 時直接落到下面的取樣。
            ids = (self._enc(fb.decode("ascii")) if fb.isascii() else self.vocab.encode_bytes(fb))[:-1] if fb else []
            n_put = 0
            for t in ids:
                if not fsm.allowed()[t]:
                    break
                put(t, True)
                n_put += 1
            if ids and n_put < len(ids):                         # tokenizer 的切法跨出了這一段（理論上不會）：改成逐位元組
                for t in self.vocab.encode_bytes(fsm.forced_bytes())[:-1]:
                    put(t, True)
                    n_put += 1
            if n_put:
                logits = None
                continue
            if logits is None:
                logits = self._sync()
                feeds += 1
            mask = fsm.allowed()
            if not mask[int(np.argmax(logits))]:
                interventions += 1                               # 模型最想選的 token 不合法：遮罩介入了
            free_text = fsm.phase in (THINK, BODY)
            tid = sample_next(logits, self.rng, gen, recent=recent[-gen.repetition_window:] if free_text else (), allowed=mask)
            sampled += 1
            if t_first is None:
                t_first = (time.perf_counter() - t_arrive) * 1e3
            if free_text and tid >= 64:
                recent.append(tid)
            put(tid, False)
            logits = None
        gen_s = time.perf_counter() - t_gen

        a_seg.ids += self._nl                                    # 模板在 <|im_end|> 後面的換行；留到空檔或下一輪再餵
        self.tokens += self._nl
        res = fsm.result()
        a_seg.msg = self._assistant_msg(res, lead)
        stats.update({
            "ttft_ms": t_first, "ttfv_ms": t_visible, "gen_tokens": res.gen_tokens, "sampled_tokens": sampled,
            "forced_tokens": res.forced_tokens, "interventions": interventions, "model_feeds": feeds,
            "gen_ms": gen_s * 1e3, "tok_s": (res.gen_tokens / gen_s) if gen_s > 0 else 0.0,
            "think_tokens": res.think_tokens, "stop_reason": res.stop_reason, "context_tokens": len(self.tokens),
            "tool_calls": len(res.tool_calls), "cues": len(res.cues), "total_ms": (time.perf_counter() - t_arrive) * 1e3,
        })
        return Reply(res, stats, events)

    # ---------------------------------------------------------------- 工具
    def _run_tool(self, call: Dict[str, Any]) -> str:
        fn = self.tool_handlers.get(call["name"])
        if fn is None:
            return f"錯誤：沒有 {call['name']} 這個工具的處理程式"
        try:
            return str(fn(call["args"]))
        except Exception as e:                                   # noqa: BLE001  工具壞掉不能讓對話壞掉
            return f"錯誤：{type(e).__name__}"

    def _result_ids(self, text: str) -> List[int]:
        """工具結果 → token。太長就從字元截短（不從 token 截：會切到半個字）。控制字元換成空白。"""
        fitted = fit_tool_result(text, self._enc, self.max_result_tokens)
        return self._enc(esc(fitted)) if fitted else []

    @staticmethod
    def _assistant_msg(res: TurnResult, lead: bool) -> Dict[str, Any]:
        """把這一輪的結果寫成 chat template 認得的 assistant 訊息（存檔、之後重新渲染都用它）。"""
        parts: List[Dict[str, Any]] = []
        pos = 0
        for c in res.cues:
            if c["char"] > pos:
                parts.append({"type": "text", "text": res.final_text[pos:c["char"]]})
                pos = c["char"]
            if c["type"] == "emotion":
                parts.append({"type": "emo", "name": c["name"]})
            else:
                from nslm.protocol.calls import render_call
                parts.append({"type": "cue", "raw": render_call(c["name"], c["args"])})
        if pos < len(res.final_text):
            parts.append({"type": "text", "text": res.final_text[pos:]})
        msg: Dict[str, Any] = {"role": "assistant", "content": parts if res.cues else res.final_text, "lead": lead}
        if res.reasoning:
            msg["reasoning_content"] = res.reasoning
        if res.action_raw and res.action_raw != "none":
            msg["action"] = res.action_raw
        if res.tool_calls:
            msg["tool_calls"] = [{"raw": c["raw"], "result": c.get("result", "")} for c in res.tool_calls]
        return msg

    # ---------------------------------------------------------------- 自我檢查
    def verify(self, probe: int = 70) -> float:
        """KV 是否等於「把分段表的 token 從頭重新算一次」？回傳兩邊 logits 的最大差（應該接近 0）。
        用同一個引擎做（先快照、重算、再還原），所以不需要第二份模型；會花一次完整 prefill 的時間，只在測試或除錯時用。"""
        if self.fed < len(self.tokens):
            self._sync()
        snap = self.engine.snapshot()
        got = self.engine.feed([probe])
        self.engine.reset()
        want = self.engine.feed(self.tokens + [probe])
        self.engine.restore(snap)
        return float(np.abs(got - want).max())

    # ---------------------------------------------------------------- 整個 session 的存檔與還原
    def save(self, path) -> None:
        """把 KV 與分段表存成一個檔（行程重啟、換 session 時用）。"""
        if self.fed < len(self.tokens):
            self._sync()
        meta = {"turn": self.turn, "segs": [{"kind": s.kind, "ids": s.ids, "msg": s.msg, "turn": s.turn, "pinned": s.pinned,
                                             "think": list(s.think) if s.think else None, "volatile": s.volatile} for s in self.segs]}
        snap = self.engine.snapshot()
        snap["__meta__"] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        np.savez(str(path), **snap)

    def load(self, path) -> None:
        with np.load(str(path)) as z:
            meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
            self.engine.restore({k: z[k] for k in z.files if k != "__meta__"})
        self.turn = int(meta["turn"])
        self.segs = [Seg(s["kind"], list(s["ids"]), s["msg"], s["turn"], s["pinned"], tuple(s["think"]) if s["think"] else None,
                         bool(s.get("volatile"))) for s in meta["segs"]]
        self.tokens = [t for s in self.segs for t in s.ids]
        self.fed = self.engine.pos
        if self.fed != len(self.tokens):
            raise ValueError("存檔的 KV 長度和分段表不一致")
