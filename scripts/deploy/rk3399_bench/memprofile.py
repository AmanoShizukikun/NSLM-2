#!/usr/bin/env python3
"""板上記憶體剖析：每個階段後的 RSS，以及 ORT 設定（prepack、arena）對峰值與速度的影響。
只支援 concat KV 的模型；shared KV 與分段 prefill 的記憶體用 measure.py 的 peak_rss_mb 看。
局部:全域注意力（attn_window>0）的 concat 圖多一個 total_len 輸入（這一步結束後的上下文長度），這裡會照位置餵；
局部層的 KV 狀態大小固定（W−1 個位置），初始全 0 就對。

    taskset -c 4,5 python3 memprofile.py --model ns-s-q4 --threads 2
    taskset -c 4,5 python3 memprofile.py --model ns-s-q4 --threads 2 --config session.disable_prepacking=1
    MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 taskset -c 4,5 python3 memprofile.py --model ns-s-q4

輸出一行 JSON（各階段 RSS、峰值、decode 速度），方便比較。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def _kb(field: str) -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--config", nargs="*", default=[], help="ORT session config，例如 session.disable_prepacking=1")
    ap.add_argument("--arena", action="store_true", help="開啟 ORT CPU memory arena（預設關）")
    ap.add_argument("--decode", type=int, default=32)
    args = ap.parse_args()
    import numpy as np
    import onnxruntime as ort
    phases = {"start": _kb("VmRSS")}
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = args.arena
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    for kv in args.config:
        k, _, v = kv.partition("=")
        so.add_session_config_entry(k, v)
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(Path(args.dir) / args.model / "model.onnx"), so, providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0
    phases["load"] = _kb("VmRSS")
    names = [o.name for o in sess.get_outputs()]
    rng = np.random.default_rng(0)

    def fresh():
        st = {"_pos": 0} if "total_len" in {i.name for i in sess.get_inputs()} else {}
        for i in sess.get_inputs():
            if i.name in ("input_ids", "total_len"):
                continue
            shape = [0 if isinstance(d, str) else d for d in i.shape]
            st[i.name] = np.zeros(shape, dtype=np.int64 if "int64" in i.type else np.float32)
        return st

    def run(ids, st):
        feed = {k: v for k, v in st.items() if k != "_pos"}
        if "_pos" in st:                                     # 局部:全域：total_len＝這一步結束後的上下文長度
            st["_pos"] += ids.shape[1]
            feed["total_len"] = np.array([st["_pos"]], dtype=np.int64)
        outs = sess.run(None, {"input_ids": ids, **feed})
        for n, v in zip(names[1:], outs[1:]):
            st["in." + n[len("out."):]] = v
        return outs[0]

    run(rng.integers(64, 30000, (1, 8), dtype=np.int64), fresh())
    phases["first_run_8"] = _kb("VmRSS")
    st = fresh()
    run(rng.integers(64, 30000, (1, 512), dtype=np.int64), st)
    phases["prefill_512"] = _kb("VmRSS")
    st = fresh()
    logits = None
    for s in range(0, 1024, 256):
        logits = run(rng.integers(64, 30000, (1, 256), dtype=np.int64), st)
    phases["ctx_1024"] = _kb("VmRSS")
    t = time.perf_counter()
    for _ in range(args.decode):
        logits = run(np.array([[int(logits.reshape(-1).argmax())]], dtype=np.int64), st)
    tps = args.decode / (time.perf_counter() - t)
    phases["decode"] = _kb("VmRSS")
    out = {"model": args.model, "config": args.config, "arena": args.arena,
           "malloc": {k: v for k, v in os.environ.items() if k.startswith("MALLOC_")},
           "load_s": round(load_s, 2), "rss_mb": {k: round(v, 1) for k, v in phases.items()},
           "peak_mb": round(_kb("VmHWM"), 1), "decode_ctx1024_tok_s": round(tps, 2)}
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
