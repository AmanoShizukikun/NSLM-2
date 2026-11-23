#!/usr/bin/env python3
"""開發板（RK3399）的引擎服務：載入 ONNX 匯出，讓另一台電腦的 WebUI 用 nslm.runtime.remote.RemoteEngine 連進來。

    python board_serve.py --model ~/nslm-serve/NSLM-2-90M-r3/onnx-int8 --authkey-file ~/nslm-serve/authkey --port 7861

只需要 numpy＋onnxruntime：engine.py 直接用檔案路徑載入（不經過 nslm 套件的 __init__，板子上不用裝 transformers）。
板子上的檔案：board_serve.py、engine.py 放在同一個資料夾。建議用 `taskset -c 4,5` 綁在兩顆 A72、--threads 2。

協定（和 remote.py 相同）：收 (指令, 參數…)，回 ("ok", 結果) 或 ("err", 訊息)。一次服務一條連線（引擎只有一份狀態）；
連線斷了就等下一條。快照留在這裡（最多 --max-snapshots 份，最舊的先丟）。
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import sys
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_engine_module():
    for p in (HERE / "engine.py", HERE.parents[1] / "src" / "nslm" / "runtime" / "engine.py"):
        if p.exists():
            spec = importlib.util.spec_from_file_location("nslm_engine", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("找不到 engine.py（和 board_serve.py 放同一個資料夾）")


def log(msg: str) -> None:
    print(time.strftime("%m-%d %H:%M:%S ") + msg, flush=True)


def serve_conn(conn, eng, name: str, snaps: "collections.OrderedDict", max_snaps: int, next_id: list) -> None:
    n_tok, t0 = 0, time.time()
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        cmd, args = msg[0], msg[1:]
        try:
            if cmd == "info":
                out = {"max_len": eng.max_len, "prefill_chunk": eng.prefill_chunk, "can_truncate": bool(eng.can_truncate),
                       "model": name, "vocab": None}
            elif cmd == "reset":
                eng.reset()
                out = None
            elif cmd == "feed":
                ids = list(args[0])
                out = np.asarray(eng.feed(ids), dtype=np.float32)   # 32k 個 float32＝128 KB；float16 會讓 greedy 在接近的候選間選錯
                n_tok += len(ids)
            elif cmd == "truncate":
                eng.truncate(int(args[0]))
                out = None
            elif cmd == "snapshot":
                next_id[0] += 1
                snaps[next_id[0]] = eng.snapshot()
                while len(snaps) > max_snaps:
                    snaps.popitem(last=False)
                out = next_id[0]
            elif cmd == "restore":
                hid = int(args[0])
                if hid not in snaps:
                    raise KeyError(f"快照 {hid} 已經不在（伺服端重開過或被擠掉）")
                eng.restore(snaps[hid])
                snaps.move_to_end(hid)
                out = eng.pos
            elif cmd == "ping":
                out = {"pos": eng.pos, "uptime": time.time() - t0}
            else:
                raise ValueError(f"不認得的指令 {cmd!r}")
            conn.send(("ok", out))
        except Exception as e:  # noqa: BLE001
            try:
                conn.send(("err", f"{type(e).__name__}: {e}"))
            except (EOFError, OSError):
                break
    log(f"連線結束：送進 {n_tok:,} token、{time.time() - t0:.0f} 秒")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="ONNX 匯出資料夾（scripts/deploy/export_onnx.py 的 onnx-int8）")
    ap.add_argument("--name", default=None, help="回報給用戶端的模型名稱（預設：資料夾名稱）")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--authkey-file", required=True, help="共用金鑰檔（用戶端要用同一份）")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--max-snapshots", type=int, default=3)
    a = ap.parse_args()
    key = Path(a.authkey_file).expanduser().read_bytes().strip()
    if len(key) < 16:
        raise SystemExit("authkey 太短（至少 16 bytes）")
    mod = load_engine_module()
    model = Path(a.model).expanduser()
    name = a.name or (model.parent.name if model.name.startswith("onnx-") else model.name)
    t0 = time.time()
    eng = mod.OrtEngine(model, threads=a.threads, max_len=a.max_len, prefill_chunk=64, spin=True, decode_graph=True)
    eng.feed(list(range(10, 42)))                           # 暖機
    eng.reset()
    log(f"載入 {name}（{time.time() - t0:.1f} 秒，上下文 {eng.max_len}，可截斷 {eng.can_truncate}）；聽 {a.host}:{a.port}")
    snaps: "collections.OrderedDict" = collections.OrderedDict()
    next_id = [0]
    with Listener((a.host, a.port), authkey=key) as lst:
        while True:
            try:
                conn = lst.accept()
            except Exception as e:  # noqa: BLE001  驗證失敗（金鑰不對）之類：記下來繼續等
                log(f"拒絕連線：{type(e).__name__}: {e}")
                continue
            log(f"連線：{lst.last_accepted}")
            eng.reset()                                     # 新的用戶端從空的上下文開始
            snaps.clear()
            with conn:
                serve_conn(conn, eng, name, snaps, a.max_snapshots, next_id)


if __name__ == "__main__":
    raise SystemExit(main())
