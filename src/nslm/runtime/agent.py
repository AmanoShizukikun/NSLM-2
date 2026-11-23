"""WebUI 的「工具模式」：每個載入的模型留一個 nslm.runtime.session.Session（上下文與工具引擎 v2）。

瀏覽器每次都送整段歷史（伺服器不存對話）。所以：
- 歷史和 Session 裡的一致（較短的一邊是較長一邊的結尾：瀏覽器只送最近幾輪、或 Session 壓縮掉了舊的）→ 直接接著做，
  只 prefill 這一句；不一致（換了對話、重新生成、編輯過）→ 重建 Session（system 前綴照樣 prefill 一次，GPU 上幾十毫秒）。
- 角色卡、暱稱、系統指示、思考、成人模式、工具開關寫在 system 區塊，任何一個變了就重建。
  檔案卡（常駐記憶）變了只更新前綴後面的部分（set_core_memory）。
- 這一句召回的記憶、設定集段落、現在時間以 volatile 加入：這一輪結束後拿掉，歷史裡不留過期的時間。
- 引擎和舊的 ChatSession 共用：誰最後用過引擎記在 model["owner"]，換人用就重建（KV 不能共用）。
- 工具：nslm.runtime.tools 的登錄；system 裡只放模型訓練過的（mem_search／mem_save）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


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
    return [(m["role"], _text(m.get("content")).strip()) for m in msgs if m.get("role") in ("user", "assistant")]


def history_matches(session_msgs: Sequence[Dict[str, Any]], browser: Sequence[Dict[str, Any]]) -> bool:
    a, b = chat_pairs(session_msgs), chat_pairs(browser)
    if not a and not b:
        return True
    if not a or not b:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return long_[len(long_) - len(short):] == short


def agent_key(req, tools_on: bool) -> str:
    return json.dumps([req.card, req.user_nickname, req.system, bool(req.thinking), bool(req.adult), tools_on,
                       getattr(req, "think_effort", "") or ""], ensure_ascii=False, sort_keys=True)   # 換強度＝system 變了，要重建


def trimmed_history(req) -> List[Dict[str, Any]]:
    hist = req.history[-2 * req.history_turns:] if req.history_turns else []
    while hist and hist[0]["role"] != "user":
        hist = hist[1:]
    return [dict(m) for m in hist]


def get_agent(model: Dict[str, Any], req, registry, gen, tools_on: bool) -> Tuple[Agent, bool]:
    """回傳 (agent, 是否重建)。呼叫端持有 GEN_LOCK。"""
    from .session import Session
    key = agent_key(req, tools_on)
    core = json.dumps(req.memory, ensure_ascii=False)
    hist = trimmed_history(req)
    ag: Optional[Agent] = model.get("agent")
    fresh = (ag is None or ag.key != key or model.get("owner") is not ag or getattr(ag.session, "broken", False)
             or not history_matches(ag.session.history(), hist))
    if fresh:
        if "vocab" not in model:
            model["vocab"] = Session._vocab_of(model["tok"])
        sess = Session(model["engine"], model["tok"], persona=req.card, user_nickname=req.user_nickname, system=req.system,
                       thinking=bool(req.thinking), adult=bool(req.adult), tools=registry.exposed() if tools_on else (),
                       tool_handlers=registry.handlers(), gen=gen, vocab=model["vocab"],
                       core_memory={"role": "memory", "content": req.memory} if req.memory else None,
                       think_effort=(getattr(req, "think_effort", "") or "mid") if (req.thinking and model.get("think_effort")) else None)
        sess.load_history(hist)
        ag = Agent(key, sess, core)
        model["agent"] = ag
    else:
        if ag.core != core:
            ag.session.set_core_memory({"role": "memory", "content": req.memory} if req.memory else None)
            ag.core = core
        ag.session.tool_handlers = registry.handlers()
        ag.session.gen = gen
    model["owner"] = ag
    ag.session.rng = np.random.default_rng()
    return ag, fresh


def run_turn(model: Dict[str, Any], req, registry, gen, on_event: Callable, tools_on: bool) -> Dict[str, Any]:
    """一輪：注入這一輪的記憶／設定集／時間（volatile）→ reply → 回傳結果摘要。例外（含 _Stop）往外丟，agent 會被作廢。"""
    ag, fresh = get_agent(model, req, registry, gen, tools_on)
    sess = ag.session
    try:
        recall, now = req.turn_recall(), req.turn_now()      # 時間只在問到時才附；問「剛剛說了什麼」時加對話紀錄（service.ChatRequest）
        if recall:
            sess.add("memory", recall, volatile=True)
        if now:
            sess.add("scene", now, volatile=True)
        before = sess.fed
        rep = sess.reply(req.message, thinking=bool(req.thinking), tools=tools_on and bool(sess.tools), on_event=on_event)
    except BaseException:
        model["agent"] = None                       # 中途停止或出錯：分段表和 KV 可能不一致，下一次重建
        raise
    return {"result": rep.result, "stats": rep.stats, "rebuilt": fresh, "reused": before, "session": sess}
