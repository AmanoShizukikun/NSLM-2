"""遠端引擎（nslm.runtime.remote＋scripts/deploy/board_serve.py）：結果要和直接用本機引擎一樣；斷線重連後狀態不亂。"""

import collections
import importlib.util
import sys
import threading
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.runtime.engine import Engine  # noqa: E402
from nslm.runtime.remote import RemoteEngine  # noqa: E402

_spec = importlib.util.spec_from_file_location("board_serve", ROOT / "scripts" / "deploy" / "board_serve.py")
bs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bs)
KEY = b"test-key-0123456789abcdef"


class FakeEngine(Engine):
    """logits 由目前上下文的 token 決定（像真的模型一樣只看歷史），可截斷、可快照。"""
    max_len, prefill_chunk, can_truncate = 64, 8, True

    def __init__(self):
        self.toks = []

    def _reset(self):
        self.toks = []

    def _step(self, ids):
        self.toks.extend(int(t) for t in ids.reshape(-1))
        rng = np.random.default_rng(sum((i + 1) * t for i, t in enumerate(self.toks)) % (2 ** 32))
        return rng.standard_normal(100).astype(np.float32)

    def _truncate(self, pos):
        self.toks = self.toks[:pos]

    def _get_state(self):
        return {"toks": np.asarray(self.toks, dtype=np.int64)}

    def _set_state(self, state, pos):
        self.toks = [int(t) for t in state["toks"]]


def start_server():
    lst = Listener(("127.0.0.1", 0), authkey=KEY)
    eng = FakeEngine()
    stop = {"conns": []}

    def loop():
        while True:
            try:
                conn = lst.accept()
            except OSError:
                return
            except Exception:  # noqa: BLE001  金鑰不對（AuthenticationError）：和 board_serve 一樣繼續等
                continue
            stop["conns"].append(conn)
            eng.reset()
            with conn:
                bs.serve_conn(conn, eng, "fake", collections.OrderedDict(), 3, [0])

    threading.Thread(target=loop, daemon=True).start()
    host, port = lst.address
    return f"{host}:{port}", lst, stop


def test_remote_matches_local_and_survives_reconnect():
    addr, lst, srv = start_server()
    remote, local = RemoteEngine(addr, authkey=KEY, timeout=10), FakeEngine()
    assert remote.max_len == 64 and remote.can_truncate
    a = list(range(1, 20))
    np.testing.assert_allclose(remote.feed(a), local.feed(a), atol=0)
    np.testing.assert_allclose(remote.feed([7]), local.feed([7]), atol=0)
    remote.truncate(10)
    local.truncate(10)
    np.testing.assert_allclose(remote.feed([3, 4]), local.feed([3, 4]), atol=0)
    snap = remote.snapshot()
    lsnap = local.snapshot()
    remote.feed([9, 9, 9])
    local.feed([9, 9, 9])
    remote.restore(snap)
    local.restore(lsnap)
    assert remote.pos == local.pos == 12
    np.testing.assert_allclose(remote.feed([5]), local.feed([5]), atol=0)
    # 伺服端那條連線斷掉（像板子重開服務）：重連後把上下文重送，快照編號失效就用 token 重算
    for c in srv["conns"]:
        c.close()
    np.testing.assert_allclose(remote.feed([6]), local.feed([6]), atol=0)
    assert remote.stats["reconnects"] == 1 and remote.stats["replayed_tokens"] == 13
    remote.restore(snap)
    local.restore(lsnap)
    np.testing.assert_allclose(remote.feed([8]), local.feed([8]), atol=0)
    remote.reset()
    local.reset()
    np.testing.assert_allclose(remote.feed([1, 2]), local.feed([1, 2]), atol=0)
    remote.close()
    lst.close()


def test_wrong_key_rejected():
    addr, lst, _ = start_server()
    import multiprocessing.connection as mc
    try:
        RemoteEngine(addr, authkey=b"wrong-key-xxxxxxxxxxxxxx", timeout=5)
        raise AssertionError("金鑰不對應該連不上")
    except (mc.AuthenticationError, OSError, EOFError):
        pass
    lst.close()


def test_context_full_checked_locally():
    from nslm.runtime.engine import ContextFull
    addr, lst, _ = start_server()
    remote = RemoteEngine(addr, authkey=KEY, timeout=10)
    remote.feed(list(range(60)))
    try:
        remote.feed(list(range(10)))
        raise AssertionError("應該 ContextFull")
    except ContextFull:
        pass
    remote.close()
    lst.close()
