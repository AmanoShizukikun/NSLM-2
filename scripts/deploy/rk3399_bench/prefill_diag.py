#!/usr/bin/env python3
"""decode 靜態圖會不會拖慢 prefill（板子上只需要 numpy＋onnxruntime）。

    taskset -c 4,5 python3 prefill_diag.py A0-int8-shared

先把模型的 .data 檔讀過一次（page cache 是熱的），每種設定在獨立子程序量 prefill 64／512，取 3 次中最好的一次：
  single          ：只有 prefill session（＝measure.py 的 +nodecode）
  single+memmap   ：只有 prefill session，embedding／Engram 表用共用的 np.memmap
  two             ：prefill＋decode 兩個 session，查表權重各自載入
  two+memmap      ：兩個 session＋共用查表權重（＝OrtEngine 與 measure.py 的 decode 圖模式）
以上都開 spinning（同 measure.py --spin）；另外量 single nospin 與 two+memmap nospin。
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = [("single", False, False, True), ("single+memmap", False, True, True), ("two", True, False, True),
           ("two+memmap", True, True, True), ("single nospin", False, False, False), ("two+memmap nospin", True, True, False)]


def one(model_dir: Path, two: bool, memmap: bool, spin: bool) -> dict:
    import numpy as np
    import onnxruntime as ort
    sys.path.insert(0, str(HERE))
    from measure import Runner, read_meta, shared_initializers
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    meta = read_meta(model_dir)
    keep, shared = shared_initializers(model_dir, meta) if memmap else ([], {})
    for k, v in shared.items():
        so.add_initializer(k, v)
    s1 = ort.InferenceSession(str(model_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(model_dir / "decode.onnx"), so, providers=["CPUExecutionProvider"]) if two else None
    r = Runner(s1, model_dir, 2048, 64, s2)
    rng = np.random.default_rng(0)
    r.feed(rng.integers(64, 30000, (1, 8), dtype=np.int64))
    out = {}
    for p in (64, 512):
        best = []
        for _ in range(3):
            r.reset()
            ids = rng.integers(64, 30000, (1, p), dtype=np.int64)
            t = time.perf_counter()
            r.feed(ids)
            best.append(p / (time.perf_counter() - t))
        out[f"prefill_{p}"] = round(max(best), 1)
        out[f"prefill_{p}_median"] = round(statistics.median(best), 1)
    return out


def main() -> int:
    if sys.argv[1] == "--one":
        _, _, d, two, memmap, spin = sys.argv
        print(json.dumps(one(Path(d), two == "1", memmap == "1", spin == "1")))
        return 0
    d = HERE / sys.argv[1]
    for f in sorted(d.glob("*.data")):                        # page cache 預熱
        with open(f, "rb") as fh:
            while fh.read(1 << 24):
                pass
    for name, two, memmap, spin in CONFIGS:
        r = subprocess.run([sys.executable, __file__, "--one", str(d), str(int(two)), str(int(memmap)), str(int(spin))],
                           capture_output=True, text=True)
        lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
        print(name, lines[-1] if lines else r.stderr[-500:], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
