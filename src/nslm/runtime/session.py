from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nslm.protocol.calls import CallSpec
from nslm.protocol.parser import Event
from nslm.protocol.render import (esc, fit_tool_result, generation_prompt, render_message, render_system, skill_dict,
                                  tool_dict)
from nslm.protocol.special_tokens import EMOTIONS, PROTOCOL_VERSION, TOKEN_TO_ID

from .engine import ContextFull, Engine
from .fsm import BODY, DSL, THINK, Grammars, TurnConfig, TurnFSM, TurnResult
from .grammar import VocabTables
from .numerals import normalize_numbers
from .sampling import GenConfig, sample_next
from .tools import REPEAT_NOTE

T_THINK_S, T_THINK_E, T_ACT_S, T_TOOL_E = (TOKEN_TO_ID[t] for t in ("<|think_start|>", "<|think_end|>", "<|act_start|>", "<|tool_end|>"))


@dataclass
class Seg:
    kind: str
    ids: List[int]
    msg: Optional[Dict[str, Any]] = None
    turn: int = -1
    pinned: bool = False
    think: Optional[Tuple[int, int]] = None
    volatile: bool = False
    notes: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class Reply:
    result: TurnResult
    stats: Dict[str, Any]
    events: List[Event] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.result.final_text


def complete_text(data: bytes) -> Optional[str]:
    for cut in range(min(4, len(data) + 1)):
        try:
            return data[:len(data) - cut].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return None


def forced_ids(fb: bytes, enc: Callable[[str], List[int]], vocab: VocabTables) -> List[int]:
    if not fb:
        return []
    text = complete_text(fb)
    return list(enc(text) if text is not None else vocab.encode_bytes(fb))[:-1]


class Session:
    def __init__(self, engine: Engine, tokenizer, *, persona: Optional[Dict[str, str]] = None, user_nickname: Optional[str] = None,
                 system: Optional[str] = None, thinking: bool = False, actions: bool = False, adult: bool = False,
                 skills: Sequence[CallSpec] = (), tools: Sequence[CallSpec] = (),
                 tool_handlers: Optional[Dict[str, Callable[[Dict[str, Any]], str]]] = None,
                 emotions: Sequence[str] = tuple(EMOTIONS), lead_action: bool = True, gen: Optional[GenConfig] = None,
                 core_memory: Optional[Dict[str, Any]] = None, vocab: Optional[VocabTables] = None,
                 prefix_cache_dir: Optional[Path] = None, cache_key: str = "", high_water: float = 0.75, low_water: float = 0.45,
                 max_tool_rounds: int = 2, max_result_tokens: int = 64, max_cues: int = 8, prefeed_header: bool = True,
                 think_effort: Optional[str] = None, reflect: bool = False, result_limits: Optional[Dict[str, int]] = None,
                 normalize_numbers: bool = True):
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
        self.reflect = reflect
        self.result_limits = dict(result_limits or {})
        self.normalize_numbers = normalize_numbers
        self.high_water, self.low_water = high_water, low_water
        self.prefix_cache_dir = Path(prefix_cache_dir) if prefix_cache_dir else None
        self.cache_key = cache_key
        self.prefeed_header = prefeed_header
        self.segs: List[Seg] = []
        self.tokens: List[int] = []
        self.fed = 0
        self.turn = 0
        self.counters = {"compactions": 0, "forced_compactions": 0, "prefix_cache_hits": 0, "rollbacks": 0,
                         "volatile_dropped": 0, "tool_results_shrunk": 0}
        self.compact_failures = 0
        self.broken = False
        self._nl = self._enc("\n")
        self._user_header = self._enc("<|im_start|>user\n")
        self.engine.reset()
        sys_text = render_system(system, persona, user_nickname, thinking, actions, adult,
                                 [skill_dict(s) for s in self.skills], [tool_dict(t) for t in self.tools],
                                 think_effort=think_effort if thinking else None)
        self._add(Seg("system", self._enc(sys_text), pinned=True))
        if core_memory:
            self._add(Seg("memory", self._enc(render_message(core_memory)), core_memory, pinned=True))
        self._prime_prefix()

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
        logits = self.engine.feed(self.tokens[self.fed:])
        self.fed = len(self.tokens)
        return logits

    @property
    def prefix_len(self) -> int:
        return sum(len(s.ids) for s in self.segs if s.pinned)

    @property
    def context_tokens(self) -> int:
        return len(self.tokens)

    def context_parts(self) -> Dict[str, int]:
        count = lambda kinds: sum(len(s.ids) for s in self.segs if s.kind in kinds)
        return {"system": count(("system",)), "memory": count(("memory", "scene", "event"))}

    def history(self) -> List[Dict[str, Any]]:
        return [s.msg for s in self.segs if s.msg is not None and not s.pinned]

    def _prefix_file(self) -> Optional[Path]:
        if not self.prefix_cache_dir:
            return None
        h = hashlib.sha256()
        h.update(f"{PROTOCOL_VERSION}|{self.cache_key}|{self.vocab.fingerprint()}|{self.engine.max_len}|".encode())
        h.update(np.asarray(self.tokens[:self.prefix_len], dtype=np.int64).tobytes())
        return self.prefix_cache_dir / f"prefix-{h.hexdigest()[:20]}.npz"

    def _prime_prefix(self) -> Dict[str, float]:
        t0 = time.perf_counter()
        f = self._prefix_file()
        hit = False
        if f is not None and f.exists():
            try:
                self.engine.load_state(f)
                hit = self.engine.pos == self.prefix_len
            except Exception:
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
        if not self.engine.can_truncate:
            self._prefix_snap, self._prefix_snap_len = self.engine.snapshot(), self.prefix_len
        self.prefix_stats = {"prefix_tokens": self.prefix_len, "prefix_ms": (time.perf_counter() - t0) * 1e3, "cache_hit": hit}
        return self.prefix_stats

    def _rebuild_from(self, seg_index: int) -> None:
        keep = sum(len(s.ids) for s in self.segs[:seg_index])
        self.tokens = [t for s in self.segs for t in s.ids]
        self.counters["rollbacks"] += 1
        if self.engine.can_truncate and keep <= self.fed:
            self.engine.truncate(keep)
            self.fed = keep
        elif self._prefix_snap is not None and keep >= self._prefix_snap_len:
            self.engine.restore(self._prefix_snap)
            self.fed = self._prefix_snap_len
        else:
            self.engine.reset()
            self.fed = 0
        if self.fed < len(self.tokens):
            self._sync()

    def _compact(self, room_needed: int = 0, forced: bool = False) -> int:
        limit = min(max(int(self.low_water * self.engine.max_len), self.prefix_len), self.engine.max_len - room_needed)
        if limit < self.prefix_len:
            raise ContextFull(f"固定前綴 {self.prefix_len} token 加上這一輪需要的 {room_needed} 已經超過上下文上限 {self.engine.max_len}")
        total, drop = len(self.tokens), set()
        for t in sorted({s.turn for s in self.segs if not s.pinned}):
            if total <= limit or t >= self.turn:
                break
            total -= sum(len(s.ids) for s in self.segs if not s.pinned and s.turn == t)
            drop.add(t)
        if not drop:
            self._compact_failed()
            return 0
        before = len(self.tokens)
        first = next(i for i, s in enumerate(self.segs) if not s.pinned)
        self.segs = [s for s in self.segs if s.pinned or s.turn not in drop]
        for seg in self.segs:
            if seg.kind == "assistant" and seg.turn < self.turn - 1:
                self._shrink_tool_results(seg)
        self._rebuild_from(first)
        self.counters["forced_compactions" if forced else "compactions"] += 1
        self.compact_failures = 0
        return before - len(self.tokens)

    MAX_COMPACT_FAILURES = 3
    OLD_RESULT = "（之前查過，結果已省略）"

    def _compact_failed(self) -> None:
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
        seg.think, seg.notes = None, []
        self.counters["tool_results_shrunk"] += 1
        return True

    MICRO_RATIO = 0.5

    def micro_compact(self) -> Optional[int]:
        if len(self.tokens) <= self.MICRO_RATIO * self.engine.max_len:
            return None
        first = None
        for i, seg in enumerate(self.segs):
            if seg.kind == "assistant" and seg.turn < self.turn - 1 and self._shrink_tool_results(seg) and first is None:
                first = i
        return first

    def _drop_header(self) -> None:
        if self.segs and self.segs[-1].kind == "header":
            i = len(self.segs) - 1
            self.segs.pop()
            self._rebuild_from(i)

    def idle(self) -> Dict[str, float]:
        t0 = time.perf_counter()
        out = {"think_dropped": 0, "compacted": 0, "volatile_dropped": 0}
        rebuild_at = None
        for i, seg in enumerate(self.segs if self.engine.can_truncate else ()):
            if seg.kind != "assistant" or (seg.think is None and not seg.notes):
                continue
            spans = sorted(list(seg.notes) + ([seg.think] if seg.think is not None else []), reverse=True)
            for a, b in spans:
                out["think_dropped"] += b - a
                seg.ids = seg.ids[:a] + seg.ids[b:]
            seg.think, seg.notes = None, []
            rebuild_at = i if rebuild_at is None else min(rebuild_at, i)
        vol = self._old_volatile()
        if vol and self.engine.can_truncate:
            out["volatile_dropped"] = len(vol)
            first = min(vol)
            below = sum(1 for i in vol if rebuild_at is not None and i < rebuild_at)
            rebuild_at = first if rebuild_at is None else min(first, rebuild_at - below)
            self._remove_segs(vol)
        micro = self.micro_compact() if self.engine.can_truncate else None
        if micro is not None:
            out["micro_compacted"] = 1
            rebuild_at = micro if rebuild_at is None else min(rebuild_at, micro)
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
        limit = self.turn if upto is None else upto
        return [i for i, s in enumerate(self.segs) if s.volatile and s.turn <= limit]

    def _remove_segs(self, idx: Sequence[int]) -> None:
        drop = set(idx)
        self.segs = [s for i, s in enumerate(self.segs) if i not in drop]
        self.tokens = [t for s in self.segs for t in s.ids]
        self.counters["volatile_dropped"] += len(drop)

    def load_history(self, messages: Sequence[Dict[str, Any]]) -> int:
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
        self._drop_header()
        self.segs = [s for s in self.segs if not (s.pinned and s.kind == "memory")]
        if message:
            self.segs.insert(1, Seg("memory", self._enc(render_message(message)), message, pinned=True))
        self._prefix_snap = None
        self._rebuild_from(1)

    def add(self, role: str, content: Any, volatile: bool = False, same_turn: bool = False) -> None:
        if role not in ("memory", "event", "scene"):
            raise ValueError(f"add() 不接受 role={role!r}")
        self._drop_header()
        msg = {"role": role, "content": content}
        self._add(Seg(role, self._enc(render_message(msg)), msg, turn=self.turn if same_turn else self.turn + 1, volatile=volatile))

    def reply(self, user_text: Optional[str], *, thinking: Optional[bool] = None, actions: Optional[bool] = None,
              tools: Optional[bool] = None, on_event: Optional[Callable[[Event], None]] = None,
              scene_skills: Optional[Sequence[CallSpec]] = None, force: Optional[Tuple[str, Optional[str]]] = None,
              same_turn: bool = False) -> Reply:
        t_arrive = time.perf_counter()
        if self.broken:
            raise ContextFull("上下文壓縮連續失敗，這段對話已經放不下了：請開新對話")
        th = self.thinking if thinking is None else thinking
        ac = self.actions if actions is None else actions
        use_tools = bool(self.tools) if tools is None else tools
        for name, want, have in (("thinking", th, self.thinking), ("actions", ac, self.actions), ("tools", use_tools, bool(self.tools))):
            if want and not have:
                raise ValueError(f"這個 session 沒有開放 {name}，不能在單一輪打開")
        if not same_turn:
            self.turn += 1
        if user_text is not None and use_tools and self.normalize_numbers:
            user_text = normalize_numbers(user_text)
        gen = self.gen
        decide_gen = replace(gen, temperature=gen.decide_temperature) if (use_tools and gen.decide_temperature is not None) else gen
        skills = list(scene_skills) if scene_skills is not None else self.skills
        if force and not use_tools:
            raise ValueError("指定工具需要這一輪開著工具")
        cfg = TurnConfig(thinking=th, actions=ac, skills=skills, emotions=self.emotions, tools=self.tools if use_tools else (),
                         lead_action=self.lead_action, max_think_tokens=gen.max_think_tokens, max_new_tokens=gen.max_new_tokens,
                         max_tool_rounds=self.max_tool_rounds, max_cues=self.max_cues, reflect=bool(self.reflect and th and use_tools),
                         force_tool=force[0] if force else "")
        force_raw = force[1] if force else None
        lead = ac and self.lead_action
        user_msg = {"role": "user", "content": user_text} if user_text is not None else None
        user_ids = self._enc(render_message(user_msg)) if user_msg is not None else []
        head_ids = self._enc(generation_prompt(th, ac, self.lead_action))
        prefilled = [t for t in head_ids[-1:] if t in (T_THINK_S, T_ACT_S)]
        stats: Dict[str, Any] = {"turn": self.turn, "thinking": th, "actions": ac, "tools": use_tools, "deadline_work_ms": 0.0}

        t_work = time.perf_counter()
        vol = self._old_volatile(self.turn - 1)
        if vol:
            first = min(vol)
            self._remove_segs(vol)
            self._rebuild_from(first)
        if self.segs[-1].kind == "header":
            h = self.segs[-1]
            if user_ids[:len(h.ids)] == h.ids:
                self.segs.pop()
            else:
                self._drop_header()
        per_round = self.max_result_tokens + 1 + (cfg.reflect_tokens + 2 if cfg.reflect else 0)
        extra = max([v - self.max_result_tokens for v in self.result_limits.values() if v > self.max_result_tokens] or [0])
        base = (gen.max_think_tokens + 2 if th else 0) + gen.max_new_tokens + len(self._nl) + 4
        rounds = self.max_tool_rounds if use_tools else 0
        if rounds > 4:
            fit = max(0, self.engine.max_len // 2 - base - extra) // per_round
            rounds = max(4, min(rounds, fit))
            cfg.max_tool_rounds = rounds

        def need(r: int) -> int:
            return len(user_ids) + len(head_ids) + base + (r * per_round + extra if use_tools else 0)

        def shrink(low: int) -> int:
            return max(low, min(rounds, (self.engine.max_len - len(self.tokens) - need(0)) // per_round))

        if use_tools and len(self.tokens) + need(rounds) > self.engine.max_len:
            rounds = shrink(min(rounds, 3))
        room = need(rounds)
        if len(self.tokens) + room > self.engine.max_len:
            try:
                stats["forced_compaction_tokens"] = self._compact(room_needed=room, forced=True)
            except ContextFull:
                pass
            if use_tools and len(self.tokens) + room > self.engine.max_len:
                rounds = shrink(1)
                room = need(rounds)
            if len(self.tokens) + room > self.engine.max_len:
                self._compact_failed()
                self.turn -= 0 if same_turn else 1
                raise ContextFull(f"上下文放不下這一輪：目前 {len(self.tokens)}＋需要 {room} > {self.engine.max_len}")
        if use_tools:
            cfg.max_tool_rounds = rounds
        stats["deadline_work_ms"] = (time.perf_counter() - t_work) * 1e3

        if user_msg is not None:
            user_seg = Seg("user", user_ids, user_msg, self.turn)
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
                e.data["t_ms"] = round(now, 2)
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
                if a_seg.think is None and not fsm.tool_calls:
                    a_seg.think = (think_at, len(a_seg.ids))
                else:
                    a_seg.notes.append((think_at, len(a_seg.ids)))

        while not fsm.done:
            if fsm.waiting_tool:
                call = fsm.tool_calls[-1]
                call["result"] = self._run_tool(call)
                ids = self._result_ids(call["result"], call["name"]) + [T_TOOL_E]
                if len(self.tokens) + len(ids) + 8 >= self.engine.max_len:
                    ids = self._enc(esc(self.OLD_RESULT)) + [T_TOOL_E]
                a_seg.ids += ids
                self.tokens += ids
                fsm.feed_tool_result()
                if call["result"].startswith(REPEAT_NOTE):
                    fsm.close_tools()
                emit([Event("tool_result", {"name": call["name"], "result": call["result"]})])
                logits = None
                continue
            if force_raw is not None and fsm.phase == DSL and fsm.dsl_kind == "tool" and not fsm.tool_calls and not fsm.dsl_bytes:
                for t in self._enc(force_raw):
                    put(t, True)
                force_raw = None
                logits = None
                continue
            tid = fsm.forced()
            if tid is not None:
                put(tid, True)
                logits = None
                continue
            fb = fsm.forced_bytes()
            ids = forced_ids(fb, self._enc, self.vocab)
            n_put = 0
            for t in ids:
                if not fsm.allowed()[t]:
                    break
                put(t, True)
                n_put += 1
            if ids and n_put < len(ids):
                for t in self.vocab.encode_bytes((complete_text(fsm.forced_bytes()) or "").encode("utf-8"))[:-1]:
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
                interventions += 1
            free_text = fsm.phase in (THINK, BODY)
            g = decide_gen if (fsm.phase != BODY or not fsm.body_started or fsm.tool_calls) else gen
            tid = sample_next(logits, self.rng, g, recent=recent[-gen.repetition_window:] if free_text else (), allowed=mask)
            sampled += 1
            if t_first is None:
                t_first = (time.perf_counter() - t_arrive) * 1e3
            if free_text and tid >= 64:
                recent.append(tid)
            put(tid, False)
            logits = None
        gen_s = time.perf_counter() - t_gen

        a_seg.ids += self._nl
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

    def _run_tool(self, call: Dict[str, Any]) -> str:
        fn = self.tool_handlers.get(call["name"])
        if fn is None:
            return f"錯誤：沒有 {call['name']} 這個工具的處理程式"
        try:
            return str(fn(call["args"]))
        except Exception as e:
            return f"錯誤：{type(e).__name__}"

    def _result_ids(self, text: str, name: str = "") -> List[int]:
        fitted = fit_tool_result(text, self._enc, self.result_limits.get(name, self.max_result_tokens))
        return self._enc(esc(fitted)) if fitted else []

    @staticmethod
    def _assistant_msg(res: TurnResult, lead: bool) -> Dict[str, Any]:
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
            msg["tool_calls"] = [{"raw": c["raw"], "result": c.get("result", ""), **({"think": c["think"]} if c.get("think") else {})}
                                 for c in res.tool_calls]
        return msg

    def verify(self, probe: int = 70) -> float:
        if self.fed < len(self.tokens):
            self._sync()
        snap = self.engine.snapshot()
        got = self.engine.feed([probe])
        self.engine.reset()
        want = self.engine.feed(self.tokens + [probe])
        self.engine.restore(snap)
        return float(np.abs(got - want).max())

    def save(self, path) -> None:
        if self.fed < len(self.tokens):
            self._sync()
        meta = {"turn": self.turn, "segs": [{"kind": s.kind, "ids": s.ids, "msg": s.msg, "turn": s.turn, "pinned": s.pinned,
                                             "think": list(s.think) if s.think else None, "volatile": s.volatile,
                                             "notes": [list(n) for n in s.notes]} for s in self.segs]}
        snap = self.engine.snapshot()
        snap["__meta__"] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        np.savez(str(path), **snap)

    def load(self, path) -> None:
        with np.load(str(path)) as z:
            meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
            self.engine.restore({k: z[k] for k in z.files if k != "__meta__"})
        self.turn = int(meta["turn"])
        self.segs = [Seg(s["kind"], list(s["ids"]), s["msg"], s["turn"], s["pinned"], tuple(s["think"]) if s["think"] else None,
                         bool(s.get("volatile")), [tuple(n) for n in s.get("notes") or []]) for s in meta["segs"]]
        self.tokens = [t for s in self.segs for t in s.ids]
        self.fed = self.engine.pos
        if self.fed != len(self.tokens):
            raise ValueError("存檔的 KV 長度和分段表不一致")
