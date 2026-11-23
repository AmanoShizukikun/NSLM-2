#!/usr/bin/env python3
"""在桌機匯出 RK3399 測速用的隨機權重 ONNX 模型（速度只和形狀有關，與權重數值無關，訓練前就能量）。

    python scripts/deploy/rk3399_bench/export_models.py --out models/rk3399_bench \
        --variants A0 A1 A2 A3 A4 A5 A6 --formats int8 --kv shared
    python scripts/deploy/rk3399_bench/export_models.py --out ...（同一個資料夾） --variants A0 --kv concat   # 追加到同一份 manifest

變體：
- `A0`–`A6`：G2 消融組（configs/model/ns-s.yaml 套上 scripts/eval/g2_ablation.py 的矩陣；A0＝plain、A1–A5＝只開一個元件、A6＝全開）。
- `ns-s`、`ns-s-plain`、`ns-m`、`ns-m-plain`：舊版量測用的規模對照。
- `configs/model/` 裡任何一份設定的檔名（不含 .yaml），例如 `nslm-2-90m-v2`、`nslm-2-90m-v3`（局部:全域 3:1）。
產出：<out>/<變體>-<格式>-<kv>/model.onnx(+.data)、ns_export.json，以及 <out>/manifest.json、measure.py、README.md。
shared 另外有 decode.onnx(+.data)：單 token decode 的靜態圖（--decode-max-len，預設 2048；0＝不匯出）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval")); sys.path.insert(0, str(ROOT / "scripts" / "deploy"))

BASE = dict(vocab_size=32768, num_hidden_layers=24, head_dim=64)
SCALES = {
    "ns-s": dict(BASE, hidden_size=512, num_attention_heads=8, num_key_value_heads=2, intermediate_size=1536,
                 engram_layers=[1, 12], engram_table_size=65536),
    "ns-m": dict(BASE, hidden_size=768, num_attention_heads=12, num_key_value_heads=4, intermediate_size=2048,
                 engram_layers=[1, 12], engram_table_size=131072),
}


def variant_config(name: str):
    from g2_ablation import matrix, run_delta

    from nslm.modeling import NSConfig
    from nslm.paths import CONFIGS
    if name in SCALES or name.replace("-plain", "") in SCALES:
        cfg = NSConfig(**SCALES[name.replace("-plain", "")])
        return cfg.plain_baseline() if name.endswith("-plain") else cfg
    own = CONFIGS / "model" / f"{name}.yaml"
    if own.exists() and name != "ns-s":                  # 整份模型設定，例如 nslm-2-90m-v2、nslm-2-90m-v3（局部:全域）
        return NSConfig(**yaml.safe_load(open(own, encoding="utf-8")))
    full = yaml.safe_load(open(CONFIGS / "model" / "ns-s.yaml", encoding="utf-8"))
    delta = run_delta(full, name)
    if delta is None:
        raise SystemExit(f"不認得的變體：{name}（可用：{', '.join(list(matrix(full)) + list(SCALES))}，"
                         "或 C-元件-元件，例如 C-gate-vres）")
    return NSConfig(**{**full, **delta})


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="*", default=["A0", "A1", "A2", "A3", "A4", "A5", "A6"])
    ap.add_argument("--formats", nargs="*", default=["int8"], choices=["int8", "q4", "fp32"])
    ap.add_argument("--kv", nargs="*", default=["shared"], choices=["shared", "concat"])
    ap.add_argument("--decode-max-len", type=int, default=2048,
                    help="shared 另外匯出 decode 靜態圖 decode.onnx（KV 緩衝固定這個長度）；0＝不匯出")
    args = ap.parse_args()
    import torch

    from export_onnx import quantize

    from nslm.modeling import NSForCausalLM, count_parameters
    from nslm.modeling.onnx_export import DECODE_ONNX, EXPORT_META, export_onnx, link_shared_initializers

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    for name in args.variants:
        torch.manual_seed(0)
        cfg = variant_config(name)
        model = NSForCausalLM(cfg).eval()
        params = count_parameters(model)
        for kv in args.kv:
            tmp = out / f"_tmp-{name}-{kv}"
            dml = min(args.decode_max_len, cfg.max_position_embeddings) if kv == "shared" else 0
            fp32 = export_onnx(model, tmp / "model.onnx", kv=kv, decode_max_len=dml or None)
            for fmt in args.formats:
                key = f"{name}-{fmt}-{kv}"
                dst = out / key
                if dst.exists():
                    shutil.rmtree(dst)
                if fmt == "fp32":
                    shutil.copytree(tmp, dst)
                else:
                    quantize(fp32, dst / "model.onnx", fmt)
                    if (tmp / DECODE_ONNX).exists():
                        quantize(tmp / DECODE_ONNX, dst / DECODE_ONNX, fmt)
                    shutil.copy2(tmp / EXPORT_META, dst / EXPORT_META)
                    link_shared_initializers(dst)
                size = sum(p.stat().st_size for p in dst.iterdir() if not p.name.startswith(DECODE_ONNX))
                dec_size = sum(p.stat().st_size for p in dst.iterdir() if p.name.startswith(DECODE_ONNX))
                manifest[key] = {"variant": name, "format": fmt, "kv": kv, "file_mb": round(size / 2**20, 1),
                                 "decode_file_mb": round(dec_size / 2**20, 1),
                                 "params_total_M": round(params["total"] / 1e6, 1),
                                 "params_dense_per_token_M": round(params["dense_per_token"] / 1e6, 1),
                                 "num_layers": cfg.num_hidden_layers, "num_kv_heads": cfg.num_key_value_heads,
                                 "head_dim": cfg.head_dim, "attn_gate": cfg.attn_gate, "value_residual": cfg.value_residual,
                                 "partial_rotary_factor": cfg.partial_rotary_factor, "nope_every": cfg.nope_every,
                                 "canon": cfg.canon, "engram_layers": list(cfg.engram_layers),
                                 "attn_window": cfg.attn_window, "global_every": cfg.global_every}
                print(f"[export] {key}: {size / 2**20:.0f} MiB（decode.onnx {dec_size / 2**20:.0f} MiB）", flush=True)
            shutil.rmtree(tmp, ignore_errors=True)
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for f in ("measure.py", "memprofile.py", "prefill_diag.py", "README.md"):
        shutil.copy(Path(__file__).with_name(f), out / f)
    print(f"[done] {out}（manifest 共 {len(manifest)} 個模型）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
