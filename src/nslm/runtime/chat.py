"""多輪聊天：套用 nslm-chat/1.0 chat template → 推論引擎 → 串流 parser（通道約束）。

- 角色卡預設是長門櫻（nslm.datagen.personas.NAGATO_SAKURA），與 SFT 資料的序列化完全相同。
- 新的一輪會重用上一輪留在引擎裡的上下文：新 prompt 開頭和快取一致的部分不再重算。
  不一致時（例如歷史的思考內容被模板拿掉），就清空重算整段。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

from nslm.protocol import TOKEN_TO_ID, StreamParser
from nslm.protocol.parser import DONE, Event, ParseResult

from .engine import ContextFull, Engine
from .sampling import GenConfig, sample_next


class ChatSession:
    def __init__(self, engine: Engine, tokenizer, persona: Optional[Dict[str, str]] = None, user_nickname: Optional[str] = None,
                 system: Optional[str] = None, enable_thinking: bool = False, gen: Optional[GenConfig] = None,
                 enable_adult: bool = False):
        self.engine, self.tok = engine, tokenizer
        self.persona, self.user_nickname, self.system = persona, user_nickname, system
        self.enable_thinking = enable_thinking
        self.think_effort: Optional[str] = None   # 推理強度（只給用強度訓練的模型；None＝不寫那一行，和舊版一致）
        self.enable_adult = enable_adult   # D18：成人內容模式（例如只在 Discord 的年齡限制頻道開啟）
        self.gen = gen or GenConfig()
        self.rng = np.random.default_rng(self.gen.seed)
        self.messages: List[Dict[str, str]] = []
        self.cache: List[int] = []                 # 目前留在引擎裡的 token
        self.last_logits: Optional[np.ndarray] = None
        self.last_reused = 0                       # 上一次 _prime 重用了幾個 token（統計用）

    def reset(self) -> None:
        self.messages, self.cache = [], []
        self.engine.reset()

    def add(self, role: str, content) -> None:
        """加入不需要模型生成的訊息：memory／event／scene（應用層注入的上下文），或腳本固定的 assistant 回覆。"""
        if role not in ("memory", "event", "scene", "assistant"):
            raise ValueError(f"add() 不接受 role={role!r}；使用者訊息請用 reply()")
        self.messages.append({"role": role, "content": content})

    def _render(self) -> List[int]:
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + self.messages
        out = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           enable_thinking=self.enable_thinking, enable_actions=False,
                                           enable_adult=self.enable_adult, persona=self.persona, user_nickname=self.user_nickname, skills=[],
                                           **({"think_effort": self.think_effort} if self.think_effort else {}))
        return list(out["input_ids"])

    def _prime(self, ids: List[int]) -> np.ndarray:
        """把 ids 送進引擎，重用快取裡相同的開頭。只有 KV 狀態的模型可以截斷到分歧點，只重算後面的部分；
        以前只要有一點不同（例如上一輪的思考被省略、生成的 token 和重新分詞的不一樣）就整段重算，長對話的速度忽快忽慢。"""
        n = 0
        while n < min(len(ids), len(self.cache)) and ids[n] == self.cache[n]:
            n += 1
        if n == len(ids):              # 至少要送一個 token 才拿得到 logits
            n -= 1
        self.last_reused = 0
        if n < len(self.cache):
            if n > 0 and self.engine.can_truncate:
                self.engine.truncate(n)
                self.cache = self.cache[:n]
            else:
                self.engine.reset()
                self.cache, n = [], 0
        self.last_reused = n
        logits = self.engine.feed(ids[n:])
        self.cache = list(ids)
        return logits

    def reply(self, user_text: str, on_event: Optional[Callable[[Event], None]] = None) -> ParseResult:
        self.messages.append({"role": "user", "content": user_text})
        ids = self._render()
        try:
            logits = self._prime(ids)
        except ContextFull:
            self.messages = self.messages[-1:]          # 上下文滿了：只留這一句重新開始
            self.engine.reset()
            self.cache = []
            ids = self._render()
            logits = self._prime(ids)
        pre = [ids[-1]] if ids and ids[-1] in (TOKEN_TO_ID["<|think_start|>"], TOKEN_TO_ID["<|act_start|>"]) else []
        parser = StreamParser(TOKEN_TO_ID, lambda xs: self.tok.decode(xs), enable_thinking=self.enable_thinking,
                              enable_actions=False, prefilled=pre, max_think_tokens=self.gen.max_think_tokens)
        gen: List[int] = []
        reason = "length"
        for _ in range(self.gen.max_new_tokens):
            forced = parser.forced_id()
            tid = forced if forced is not None else sample_next(
                logits, self.rng, self.gen, recent=gen[-self.gen.repetition_window:], banned=parser.banned_ids())
            gen.append(tid)
            for ev in parser.feed(tid):
                if on_event:
                    on_event(ev)
            if parser.state == DONE:
                reason = parser.stop_reason or "eos"
                break
            try:
                logits = self.engine.feed([tid])
            except ContextFull:
                reason = "context_full"
                break
            self.cache.append(tid)
        res = parser.finish(reason)
        self.messages.append({"role": "assistant", "content": res.final_text})
        return res
