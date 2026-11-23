#!/usr/bin/env python3
"""RK3399 板上量測（只需要 python3、numpy、onnxruntime；不需要 torch 或本專案程式）。

    taskset -c 4,5 python3 measure.py --threads 2                       # 兩顆 A72；量 manifest 裡的所有模型
    taskset -c 4,5 python3 measure.py --only A0-int8-shared A6-int8-shared
    taskset -c 4,5 python3 measure.py --prefill-chunk 0                 # 0＝prefill 一次餵整段（舊行為，看峰值記憶體）

- 每個模型在獨立子程序中量測，避免前一個模型的記憶體影響後一個。
- KV 格式讀模型資料夾的 ns_export.json：shared＝IOBinding 綁同一塊預配置緩衝（就地更新）；沒有這個檔＝concat（舊匯出）。
- 有 decode.onnx（單 token 靜態圖）時 decode 用它（--decode-graph auto）；--decode-graph both 每個模型兩種都量。
- decode 速度用「每步延遲的中位數」換算，比總時間平均更不受偶發排程影響；另外記 p95。
- --rounds 2：第二輪反向順序，取每個模型較好的一輪，降低溫度與順序造成的偏差；每個模型開始前等 CPU 降溫。
結果寫到 results_<host>_t<threads>.json 與 .md。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

THERMAL = "/sys/class/thermal/thermal_zone0/temp"


def _status_kb(field: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return 0


def _rss_mb() -> float:
    if os.path.exists("/proc/self/status"):
        return _status_kb("VmRSS") / 1024
    try:  # Windows／macOS 測試用
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return 0.0


def _temp_c() -> float:
    try:
        return int(open(THERMAL).read()) / 1000
    except OSError:
        return 0.0


def read_meta(model_dir: Path) -> dict:
    meta_path = Path(model_dir) / "ns_export.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else {"kv": "concat"}


def shared_initializers(model_dir: Path, meta: dict):
    """ns_export.json 的 shared_initializers（embedding、Engram 表）：唯讀 memmap 一份，給 prefill 與 decode 兩個 session
    共用（與 nslm.runtime.OrtEngine 相同；查到的列才載入）。"""
    import numpy as np
    import onnxruntime as ort
    arrays, ovs = [], {}
    for e in meta.get("shared_initializers", []):
        arr = np.memmap(str(Path(model_dir) / e["file"]), dtype=np.dtype(e["dtype"]), mode="r", offset=int(e["offset"]),
                        shape=tuple(e["shape"]))
        arrays.append(arr)
        ovs[e["name"]] = ort.OrtValue.ortvalue_from_numpy(arr)
    return arrays, ovs


class Runner:
    """concat：整份狀態當輸入、取回新的一份。shared：KV 緩衝同時綁成輸入與輸出（GroupQueryAttention 就地寫入）。
    dec_sess（decode.onnx，單 token 靜態圖）：T＝1 的步驟改用它；綁定預先建好，每步只改 input_ids／total_len 的內容。"""

    def __init__(self, sess, model_dir: Path, max_len: int, chunk: int, dec_sess=None):
        import numpy as np
        import onnxruntime as ort
        self.np, self.sess, self.chunk, self.dec_sess = np, sess, chunk, dec_sess
        self.meta = read_meta(model_dir)
        self.kv = self.meta["kv"]
        self.inputs = [i for i in sess.get_inputs() if i.name.startswith("in.")]
        self.feed_total = any(i.name == "total_len" for i in sess.get_inputs())   # 有局部層的 concat 圖也要位置
        self.vocab = sess.get_outputs()[0].shape[-1]
        if dec_sess is not None:
            max_len = int(self.meta["decode"]["max_len"])          # 靜態圖的 KV 緩衝長度是固定的
        if self.kv == "shared":
            self.io = sess.io_binding()
            self.logits = np.zeros((1, self.vocab), dtype=np.float32)
            self.ov_logits = ort.OrtValue.ortvalue_from_numpy(self.logits)
            self.kv_ov, self.small = {}, []
            self._keep = []
            for i in self.inputs:
                name = i.name[3:]
                shape = [max_len if isinstance(d, str) else d for d in i.shape]
                dt = np.int64 if "int64" in i.type else np.float32
                # 有動態維度的才是會長大的全域 KV（就地更新）；局部層（attn_window）的 KV 固定 W−1 個位置，當小狀態輪流
                if name.startswith("past_") and any(isinstance(d, str) or d is None for d in i.shape):
                    arr = np.zeros(shape, dtype=dt)
                    self._keep.append(arr)
                    self.kv_ov[name] = ort.OrtValue.ortvalue_from_numpy(arr)
                else:
                    bufs = [np.zeros(shape, dtype=dt) for _ in range(2)]
                    self._keep += bufs
                    self.small.append((name, bufs, [ort.OrtValue.ortvalue_from_numpy(b) for b in bufs]))
            if dec_sess is not None:
                self.dec_ids = np.zeros((1, 1), dtype=np.int64)
                self.dec_total = np.zeros((1,), dtype=np.int64)
                ov_ids, ov_total = ort.OrtValue.ortvalue_from_numpy(self.dec_ids), ort.OrtValue.ortvalue_from_numpy(self.dec_total)
                self._keep += [ov_ids, ov_total]
                self.dec_io = []
                for a in (0, 1):
                    io = dec_sess.io_binding()
                    io.bind_ortvalue_input("input_ids", ov_ids)
                    io.bind_ortvalue_input("total_len", ov_total)
                    for name, ov in self.kv_ov.items():
                        io.bind_ortvalue_input("in." + name, ov)
                        io.bind_ortvalue_output("out." + name, ov)
                    for name, _, ovs in self.small:
                        io.bind_ortvalue_input("in." + name, ovs[a])
                        io.bind_ortvalue_output("out." + name, ovs[1 - a])
                    io.bind_ortvalue_output("logits", self.ov_logits)
                    self.dec_io.append(io)
        self.reset()

    def reset(self):
        np = self.np
        self.pos = 0
        if self.kv == "shared":
            self.cur = 0
            for _, bufs, _ in self.small:
                bufs[0][...] = 0
            return
        self.st = {}
        for i in self.inputs:
            shape = [0 if isinstance(d, str) or d is None else d for d in i.shape]
            self.st[i.name] = np.zeros(shape, dtype=np.int64 if "int64" in i.type else np.float32)

    def _step(self, ids):
        np = self.np
        if self.kv == "concat":
            extra = {"total_len": np.array([self.pos + ids.shape[1]], dtype=np.int64)} if self.feed_total else {}
            outs = self.sess.run(None, {"input_ids": ids, **self.st, **extra})
            for i, o in zip(self.inputs, outs[1:]):
                self.st[i.name] = o
            self.pos += ids.shape[1]
            return outs[0]
        if ids.shape[1] == 1 and self.dec_sess is not None:
            self.dec_ids[0, 0] = ids[0, 0]
            self.dec_total[0] = self.pos + 1
            self.dec_sess.run_with_iobinding(self.dec_io[self.cur])
            self.cur = 1 - self.cur
            self.pos += 1
            return self.logits
        io, a, b = self.io, self.cur, 1 - self.cur
        io.bind_cpu_input("input_ids", ids)
        io.bind_cpu_input("total_len", np.array([self.pos + ids.shape[1]], dtype=np.int64))
        for name, ov in self.kv_ov.items():
            io.bind_ortvalue_input("in." + name, ov)
            io.bind_ortvalue_output("out." + name, ov)
        for name, _, ovs in self.small:
            io.bind_ortvalue_input("in." + name, ovs[a])
            io.bind_ortvalue_output("out." + name, ovs[b])
        io.bind_ortvalue_output("logits", self.ov_logits)
        self.sess.run_with_iobinding(io)
        self.cur = b
        self.pos += ids.shape[1]
        return self.logits

    def feed(self, ids):
        step = self.chunk if self.chunk > 0 else ids.shape[1]
        out = None
        for s in range(0, ids.shape[1], step):
            out = self._step(ids[:, s:s + step])
        return out


def measure_one(model_dir: str, threads: int, prefills, contexts, decode: int, chunk: int, max_len: int,
                spin: bool = False, use_decode_graph: bool = True) -> dict:
    import numpy as np
    import onnxruntime as ort
    rss0 = _rss_mb()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    meta = read_meta(Path(model_dir))
    dec = meta.get("decode") if use_decode_graph and meta.get("kv") == "shared" else None
    if dec and not (Path(model_dir) / dec["file"]).exists():
        dec = None
    t0 = time.perf_counter()
    keep, shared = shared_initializers(Path(model_dir), meta) if dec else ([], {})
    for name, ov in shared.items():
        so.add_initializer(name, ov)
    sess = ort.InferenceSession(str(Path(model_dir) / "model.onnx"), so, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(Path(model_dir) / dec["file"]), so, providers=["CPUExecutionProvider"]) \
        if dec else None
    out = {"load_s": round(time.perf_counter() - t0, 2), "rss_after_load_mb": round(_rss_mb() - rss0, 1),
           "temp_start_c": _temp_c(), "prefill_chunk": chunk, "decode_graph": bool(dec),
           "shared_initializers": len(shared)}
    r = Runner(sess, Path(model_dir), max_len, chunk, dec_sess)
    out["kv"] = r.kv
    rng = np.random.default_rng(0)
    r.feed(rng.integers(64, 30000, (1, 8), dtype=np.int64))  # 暖機
    for p in prefills:
        r.reset()
        ids = rng.integers(64, 30000, (1, p), dtype=np.int64)
        t = time.perf_counter()
        r.feed(ids)
        out[f"prefill_{p}_tok_s"] = round(p / (time.perf_counter() - t), 1)
    for ctx in contexts:
        r.reset()
        logits = r.feed(rng.integers(64, 30000, (1, ctx), dtype=np.int64))
        lat = []
        for _ in range(decode):
            t1 = time.perf_counter()
            logits = r.feed(np.array([[int(logits.argmax())]], dtype=np.int64))
            lat.append(time.perf_counter() - t1)
        med = statistics.median(lat)
        out[f"decode_ctx{ctx}_tok_s"] = round(1.0 / med, 2)
        out[f"decode_ctx{ctx}_mean_tok_s"] = round(len(lat) / sum(lat), 2)
        lat.sort()
        out[f"decode_ctx{ctx}_p95_ms"] = round(1000 * lat[int(0.95 * (len(lat) - 1))], 1)
    if os.path.exists("/proc/self/status"):
        out["peak_rss_mb"] = round(_status_kb("VmHWM") / 1024, 1)
    else:
        try:
            import psutil
            out["peak_rss_mb"] = round(psutil.Process().memory_info().peak_wset / 2**20, 1)
        except (ImportError, AttributeError):
            out["peak_rss_mb"] = round(_rss_mb(), 1)
    out["rss_now_mb"] = round(_rss_mb(), 1)
    out["temp_end_c"] = _temp_c()
    return out


def _cooldown(target_c: float, max_wait: float) -> float:
    t0 = time.time()
    while _temp_c() > target_c and time.time() - t0 < max_wait:
        time.sleep(5)
    return _temp_c()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--prefills", type=int, nargs="*", default=[64, 512])
    ap.add_argument("--contexts", type=int, nargs="*", default=[128, 1024])
    ap.add_argument("--decode", type=int, default=96)
    ap.add_argument("--prefill-chunk", type=int, default=64, help="分段 prefill 的段長；0＝一次餵整段")
    ap.add_argument("--max-len", type=int, default=2048, help="shared KV 緩衝長度")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--cool-to", type=float, default=55.0, help="每個模型開始前等 CPU 降到這個溫度（°C）")
    ap.add_argument("--cool-max-wait", type=float, default=120.0)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tag", default="", help="結果檔名後綴")
    ap.add_argument("--spin", action="store_true",
                    help="ORT 執行緒在節點之間忙等（實際推論的預設；decode 快 11–13%%）。預設關閉，數字才能和 2026-11-08 的結果比")
    ap.add_argument("--decode-graph", default="auto", choices=["auto", "off", "both"],
                    help="decode.onnx（單 token 靜態圖）：auto＝有就用；off＝不用；both＝每個模型兩種都量（+nodecode 是不用），"
                         "同一輪內交錯，前後比較不受溫度影響")
    ap.add_argument("--_one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_no_decode_graph", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._one:
        print(json.dumps(measure_one(args._one, args.threads, args.prefills, args.contexts, args.decode,
                                     args.prefill_chunk, args.max_len, args.spin, not args._no_decode_graph)))
        return 0
    root = Path(args.dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    models = [n for n in manifest if (not args.only or n in args.only) and (root / n / "model.onnx").exists()]
    names, entries = [], {}           # 量測名稱 → (模型資料夾, 是否用 decode 圖)
    for n in models:
        has_dec = "decode" in read_meta(root / n)
        modes = [(n, args.decode_graph != "off")]
        if args.decode_graph == "both" and has_dec:
            modes.append((n + "+nodecode", False))
        for label, use in modes:
            names.append(label)
            entries[label] = (n, use)
    host = platform.node()
    info = {"host": host, "machine": platform.machine(), "python": platform.python_version(), "threads": args.threads,
            "prefill_chunk": args.prefill_chunk, "decode": args.decode, "rounds": args.rounds, "spin": args.spin,
            "decode_graph": args.decode_graph}
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
    except ImportError:
        print("請先安裝：pip3 install onnxruntime numpy")
        return 1
    for path in ("/sys/devices/system/cpu/cpu4/cpufreq/scaling_governor", "/sys/devices/system/cpu/cpu4/cpufreq/scaling_max_freq",
                 "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "/sys/class/devfreq/dmc/governor"):
        if os.path.exists(path):
            info[path] = open(path).read().strip()
    stem = f"results_{host}_t{args.threads}{('_' + args.tag) if args.tag else ''}"
    partial = root / f"{stem}.partial.jsonl"  # 每量完一組就寫一行；板子中途重開也留得下已完成的部分
    partial.write_text(json.dumps({"env": info}, ensure_ascii=False) + "\n")
    runs = {n: [] for n in names}
    for rnd in range(args.rounds):
        order = names if rnd % 2 == 0 else list(reversed(names))
        for name in order:
            temp = _cooldown(args.cool_to, args.cool_max_wait)
            folder, use_dec = entries[name]
            cmd = [sys.executable, __file__, "--_one", str(root / folder), "--threads", str(args.threads),
                   "--decode", str(args.decode), "--prefill-chunk", str(args.prefill_chunk), "--max-len", str(args.max_len),
                   "--prefills", *map(str, args.prefills), "--contexts", *map(str, args.contexts)]
            cmd += (["--spin"] if args.spin else []) + ([] if use_dec else ["--_no_decode_graph"])
            print(f"[measure] round {rnd + 1} {name}（{temp:.0f}°C）...", flush=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
            lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
            res = json.loads(lines[-1]) if lines else {"error": r.stderr[-800:]}
            runs[name].append(res)
            line = json.dumps({"model": name, "round": rnd + 1, **res}, ensure_ascii=False)
            print(line, flush=True)
            with partial.open("a") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
    speed_keys = [f"prefill_{p}_tok_s" for p in args.prefills] + \
                 [k for c in args.contexts for k in (f"decode_ctx{c}_tok_s", f"decode_ctx{c}_mean_tok_s")]
    results = {}
    for name, rs in runs.items():
        ok = [x for x in rs if "error" not in x]
        if not ok:
            results[name] = {**manifest[entries[name][0]], **rs[-1]}
            continue
        best = dict(ok[0])
        for k in speed_keys:
            best[k] = max(x[k] for x in ok)
        for c in args.contexts:
            best[f"decode_ctx{c}_p95_ms"] = min(x[f"decode_ctx{c}_p95_ms"] for x in ok)
        best["peak_rss_mb"] = max(x["peak_rss_mb"] for x in ok)
        best["rounds"] = rs
        results[name] = {**manifest[entries[name][0]], **best}
    (root / f"{stem}.json").write_text(json.dumps({"env": info, "results": results}, ensure_ascii=False, indent=2))
    cols = ["file_mb", "kv", "decode_graph", "rss_after_load_mb", "peak_rss_mb"] + [f"prefill_{p}_tok_s" for p in args.prefills] + \
           [k for c in args.contexts for k in (f"decode_ctx{c}_tok_s", f"decode_ctx{c}_p95_ms")]
    md = [f"# RK3399 量測（{host}，{args.threads} 執行緒，ORT {info['onnxruntime']}，prefill 分段 {args.prefill_chunk}，"
          f"{args.rounds} 輪取較佳）", "", "| 模型 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, r in results.items():
        md.append(f"| {name} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    (root / f"{stem}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
