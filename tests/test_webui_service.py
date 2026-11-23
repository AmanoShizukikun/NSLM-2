"""網頁介面的服務層（nslm.runtime.service）：請求整理、角色卡、記憶、串流合併與中途停止（用假的模型，不載入權重）。"""

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_card_memory_and_request_normalization():
    from nslm.runtime.service import ChatRequest, gen_config, memory_items, normalize_card
    assert normalize_card({"name": "白石老師", "style": "溫和", "unknown": "x", "user_ref": "  同學 "}) == \
        {"name": "白石老師", "user_ref": "同學", "style": "溫和"}
    assert normalize_card({"type": "nslm-card", "card": {"name": "A"}}) == {"name": "A"}       # 匯出檔格式
    assert normalize_card({"style": "沒有名稱"}) is None and normalize_card(None) is None
    mem = memory_items(["喜歡綠茶", {"text": "住台中", "source": "對話", "time": "2026-11-01"}, ""])
    assert [m["id"] for m in mem] == ["m1", "m2"] and mem[1]["source"] == "對話" and mem[0]["source"] == "使用者自述"
    req = ChatRequest.from_json({
        "message": " 嗨 ", "card": None, "memory": ["喜歡綠茶"], "scene": "深夜", "history_turns": 2,
        "history": [{"role": "assistant", "content": "a0"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}, {"role": "system", "content": "x"}],
        "options": {"thinking": True}, "gen": {"greedy": True, "max_new_tokens": 99999}})
    msgs = req.context_messages()
    assert req.message == "嗨" and req.thinking and not req.adult and req.card is None
    assert [m["role"] for m in msgs] == ["memory", "scene", "user", "assistant", "user", "assistant"]      # 最近 2 輪、從使用者開頭
    g = gen_config(req.gen)
    assert g.temperature == 0.0 and g.max_new_tokens == 1024


class _FakeSession:
    def __init__(self, n, delay):
        self.n, self.delay, self.messages = n, delay, []

    def reply(self, text, on_event=None):
        for i in range(self.n):
            time.sleep(self.delay)
            on_event(SimpleNamespace(type="text_delta", data={"text": f"字{i}"}))
        return SimpleNamespace(final_text="".join(f"字{i}" for i in range(self.n)), think_tokens=0, stop_reason="eos", errors=[])


class _FakeReg:
    def __init__(self, n=20, delay=0.005):
        self.sess = _FakeSession(n, delay)
        self.engine = SimpleNamespace(pos=50, max_len=4096)

    def get(self, name):
        return {"name": "fake", "engine": self.engine, "session": self.sess,
                "tok": SimpleNamespace(encode=lambda s, add_special_tokens=False: list(s))}


def test_stream_batches_deltas_and_stops():
    from nslm.runtime.service import ChatRequest, stream_reply
    evs = list(stream_reply(_FakeReg(), ChatRequest(message="hi"), threading.Event(), batch_seconds=0.05))
    texts = [e for e in evs if e["t"] == "text"]
    assert evs[-1]["t"] == "done" and evs[-1]["stats"]["ctx"] == [50, 4096]
    assert "".join(e["d"] for e in texts) == evs[-1]["text"] and len(texts) < 20      # 20 個片段被合併送出
    stop = threading.Event()
    reg = _FakeReg(n=200, delay=0.01)
    t0, got = time.time(), []
    for e in stream_reply(reg, ChatRequest(message="hi"), stop, batch_seconds=0.02):
        got.append(e)
        stop.set()                                         # 收到第一批就按停止
    assert time.time() - t0 < 1.0 and all(e["t"] != "done" for e in got)


def test_card_store_roundtrip(tmp_path):
    from nslm.runtime.service import CardStore
    store = CardStore(tmp_path)
    cid = store.save("", {"name": "白石老師", "style": "溫和"})                # v1 六欄也收：轉成 v2、編譯時補上安全底線
    [e] = store.list()
    assert cid == "白石老師" and e["id"] == cid and e["card"]["name"] == "白石老師" and e["card"]["style"] == "溫和"
    assert "不進行性或成人內容" in e["card"]["boundaries"]
    assert store.save("../../evil", {"name": "x"}) == "evil" and (tmp_path / "evil.yaml").exists()   # 檔名不能跳出資料夾
    assert store.delete("白石老師") and not store.delete("白石老師")


def test_context_usage_breakdown():
    """輸入框下方的上下文圓環：角色卡＋系統指示、記憶、對話三塊加起來等於整段 prompt 的 token 數。"""
    from nslm.protocol.render import render_conversation
    from nslm.runtime.service import ChatRequest, context_usage
    tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: list(s))        # 一個字元算一個 token
    req = ChatRequest.from_json({"message": "今天好累", "card": {"name": "長門櫻", "user_ref": "主人"}, "system": "回答簡短",
                                 "memory": ["喜歡綠茶"], "user_nickname": "小晴", "options": {"thinking": True},
                                 "history": [{"role": "user", "content": "嗨"}, {"role": "assistant", "content": "主人好"}]})
    u = context_usage(tok, req, 4096)
    full = render_conversation([{"role": "system", "content": "回答簡短"}] + req.context_messages() + [{"role": "user", "content": "今天好累"}],
                               add_generation_prompt=True, enable_thinking=True, persona=req.card, user_nickname="小晴")
    assert u["total"] == len(full) and u["max"] == 4096
    assert u["system"] > 0 and u["memory"] > 0 and u["chat"] > 0 and u["system"] + u["memory"] + u["chat"] == u["total"]
    assert context_usage(tok, ChatRequest(message=""), None)["memory"] == 0


def test_prime_reuses_common_prefix():
    """上下文快取：只重算分歧點之後（KV 模型可以截斷），不再整段重算；完全相同時至少重送最後一個 token。"""
    import numpy as np
    from nslm.runtime.chat import ChatSession

    class Eng:
        can_truncate = True

        def __init__(self):
            self.pos, self.fed = 0, []

        def reset(self):
            self.pos = 0
            self.fed.append("reset")

        def truncate(self, n):
            self.pos = n

        def feed(self, ids):
            self.fed.append(len(ids))
            self.pos += len(ids)
            return np.zeros(4)

    eng = Eng()
    s = ChatSession(eng, None)
    s._prime(list(range(100)))
    assert eng.fed == [100] and s.last_reused == 0
    s._prime(list(range(60)) + [999] * 50)            # 第 60 個 token 開始不同：只送後面 50 個
    assert eng.fed[-1] == 50 and eng.pos == 110 and s.last_reused == 60 and "reset" not in eng.fed
    s._prime(list(range(60)) + [999] * 50)            # 完全相同：重送最後一個
    assert eng.fed[-1] == 1 and eng.pos == 110
    eng.can_truncate = False
    s._prime(list(range(10)))                         # 不能截斷的模型：退回整段重算
    assert eng.fed[-2:] == ["reset", 10]


def test_graph_engine_matches_eager():
    """CUDA Graph 解碼（固定 KV 緩衝）和逐步執行的 TorchEngine 數值一致，截斷後也一致。沒有 GPU 或模型就跳過。"""
    import numpy as np
    import pytest
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("沒有 CUDA")
    from nslm.paths import resolve_checkpoint
    from nslm.runtime.engine import GraphTorchEngine, TorchEngine
    try:
        ck = resolve_checkpoint(ROOT / "models" / "NSLM-2-90M-r2")
    except Exception:  # noqa: BLE001
        pytest.skip("沒有 NSLM-2-90M-r2")
    if not Path(ck).exists():
        pytest.skip("沒有 NSLM-2-90M-r2")
    g, t = GraphTorchEngine(ck, max_len=512), TorchEngine(ck, max_len=512)
    assert g.graph is not None
    ids = list(np.random.default_rng(0).integers(10, 30000, 120))
    a, b = g.feed(ids), t.feed(ids)
    assert np.abs(a - b).max() < 1e-3
    for _ in range(10):
        tok = int(np.argmax(a))
        a, b = g.feed([tok]), t.feed([tok])
        assert np.abs(a - b).max() < 1e-3
    g.truncate(100)
    t.truncate(100)
    assert np.abs(g.feed([5, 6, 7]) - t.feed([5, 6, 7])).max() < 1e-3
