#!/usr/bin/env python3
"""把板上的 measure.py 結果整理成 Markdown 報告：逐元件 decode 成本（A1–A6 對 A0）、KV 格式比較、分段 prefill 的記憶體。

    python scripts/deploy/rk3399_bench/report.py --dir <從板子取回的資料夾> --out docs/experiments/rk3399_components.md

需要 `results_*_t2_chunk64.json`；有 `results_*_t2_oneshot.json` 時會多一張峰值記憶體比較表。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NAMES = {"A0": "對照組（plain，保留 QK-Norm）", "A1": "＋head-wise 閘門", "A2": "＋value residual", "A3": "＋partial RoPE／NoPE",
         "A4": "＋Canon A／C", "A5": "＋Engram 記憶", "A6": "全部元件"}
KV_ROWS = [("old-A0-int8-concat-repeat", "A0", "舊匯出：concat＋複製 K/V"), ("A0-int8-concat", "A0", "concat（不複製 K/V）"),
           ("A0-int8-shared", "A0", "shared（GroupQueryAttention＋預配置緩衝）"),
           ("old-A6-int8-concat-repeat", "A6", "舊匯出：concat＋複製 K/V"), ("A6-int8-shared", "A6", "shared")]


def pct(a: float, b: float) -> str:
    return f"{(a / b - 1) * 100:+.1f}%"


def build(main: dict, one: dict | None) -> str:
    R = main["results"]
    env = main["env"]
    fmax = env.get("/sys/devices/system/cpu/cpu4/cpufreq/scaling_max_freq")
    out = [f"環境：{env.get('host')}、{env.get('machine')}、Python {env.get('python')}、onnxruntime {env.get('onnxruntime')}、"
           f"{env.get('threads')} 執行緒（taskset 到 2 顆 A72{f'，上限 {int(fmax) / 1e6:.1f} GHz' if fmax else ''}）、"
           f"prefill 每段 {env.get('prefill_chunk')} token、"
           f"decode {env.get('decode')} 步取延遲中位數、{env.get('rounds')} 輪（順序相反）取較好的一輪。", ""]
    a0 = R.get("A0-int8-shared")
    if a0 and "decode_ctx128_tok_s" in a0:
        out += ["### 逐元件 decode 成本（int8、shared KV）", "",
                "| 組 | 內容 | 檔案 MB | decode @128 tok/s | 相對 A0 | decode @1024 tok/s | 相對 A0 | prefill 512 tok/s | 峰值 RSS MB |",
                "|---|---|---|---|---|---|---|---|---|"]
        for g in NAMES:
            r = R.get(f"{g}-int8-shared")
            if not r or "decode_ctx128_tok_s" not in r:
                continue
            same = g == "A0"
            out.append(f"| {g} | {NAMES[g]} | {r['file_mb']:.0f} | {r['decode_ctx128_tok_s']:.2f} | "
                       f"{'—' if same else pct(r['decode_ctx128_tok_s'], a0['decode_ctx128_tok_s'])} | {r['decode_ctx1024_tok_s']:.2f} | "
                       f"{'—' if same else pct(r['decode_ctx1024_tok_s'], a0['decode_ctx1024_tok_s'])} | "
                       f"{r['prefill_512_tok_s']:.1f} | {r['peak_rss_mb']:.0f} |")
        out += ["", "每輪原始數字（decode @128／@1024 tok/s，開始時 CPU 溫度）："]
        for g in NAMES:
            rs = R.get(f"{g}-int8-shared", {}).get("rounds", [])
            if rs:
                out.append(f"- {g}：" + "；".join(f"{x.get('decode_ctx128_tok_s')}／{x.get('decode_ctx1024_tok_s')}（{x.get('temp_start_c', 0):.0f}°C）"
                                                for x in rs))
    out += ["", "### KV 快取格式", "",
            "| 組 | 格式 | decode @128 tok/s | p95 ms | decode @1024 tok/s | p95 ms | prefill 512 tok/s | 峰值 RSS MB |",
            "|---|---|---|---|---|---|---|---|"]
    for key, g, label in KV_ROWS:
        r = R.get(key)
        if r and "decode_ctx128_tok_s" in r:
            out.append(f"| {g} | {label} | {r['decode_ctx128_tok_s']:.2f} | {r['decode_ctx128_p95_ms']} | {r['decode_ctx1024_tok_s']:.2f} | "
                       f"{r['decode_ctx1024_p95_ms']} | {r['prefill_512_tok_s']:.1f} | {r['peak_rss_mb']:.0f} |")
    if one:
        out += ["", "### prefill 一次餵完 vs 分段（峰值記憶體）", "",
                "| 模型 | 一次 512 token：峰值 RSS MB | 分段 64：峰值 RSS MB | 一次 512 的 prefill tok/s | 分段 64 的 prefill tok/s |",
                "|---|---|---|---|---|"]
        for k, r in one["results"].items():
            if "peak_rss_mb" in r and k in R and "peak_rss_mb" in R[k]:
                out.append(f"| {k} | {r['peak_rss_mb']:.0f} | {R[k]['peak_rss_mb']:.0f} | {r['prefill_512_tok_s']:.1f} | "
                           f"{R[k]['prefill_512_tok_s']:.1f} |")
    return "\n".join(out) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None, help="寫入的 Markdown（預設只印出）")
    ap.add_argument("--title", default="# RK3399 逐元件與 KV 格式量測")
    args = ap.parse_args()
    d = Path(args.dir)
    main_p = sorted(d.glob("results_*_t2_chunk64.json"))
    if not main_p:
        print(f"{d} 裡沒有 results_*_t2_chunk64.json")
        return 1
    one_p = sorted(d.glob("results_*_t2_oneshot.json"))
    text = build(json.loads(main_p[-1].read_text(encoding="utf-8")),
                 json.loads(one_p[-1].read_text(encoding="utf-8")) if one_p else None)
    if args.out:
        Path(args.out).write_text(args.title + "\n\n" + text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
