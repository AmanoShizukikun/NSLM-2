#!/usr/bin/env python3
"""把訓練好的 checkpoint 匯出成部署用的 ONNX（RK3399／一般 CPU）。

    python scripts/deploy/export_onnx.py --model models/ns-s-sft                       # → models/ns-s-sft/onnx-int8
    python scripts/deploy/export_onnx.py --model models/ns-s-sft --quant fp32 int8      # 兩種都做
    python scripts/deploy/export_onnx.py --model models/ns-s-sft --kv concat            # 只用標準 ONNX 運算（相容性最好）

輸出資料夾內容：model.onnx（＋.data）、decode.onnx（＋.data，shared 才有）、ns_export.json（狀態格式）、config.json、
tokenizer 檔案、capabilities.json（模型有的話；部署端靠它決定開哪些工具）。可以直接給 inference.py --model 使用，或整個複製到板子上。

- 量化：int8 是 RK3399 的主線格式（ARMv8.0 上比 4-bit 快，見 docs/experiments/rk3399_board.md）。
- KV：預設 shared（ORT GroupQueryAttention＋預配置緩衝，decode 不重新配置記憶體）；concat 只用標準運算。
- decode.onnx：單 token decode 專用的圖（除了 KV 緩衝長度，形狀全固定、RoPE 查表），每步執行的 ORT 節點少 2.5–4 倍，
  見 docs/experiments/rk3399_components.md。上下文上限是 --decode-max-len（預設＝模型上限）；KV 緩衝在載入時
  照使用者選的上下文長度配置（OrtEngine 的 max_len，預設 4096）；0＝不匯出。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json")
CAPS_FILE = "capabilities.json"


def capabilities_file(ckpt: Path) -> Optional[Path]:
    return next((d / CAPS_FILE for d in (ckpt, ckpt.parent) if (d / CAPS_FILE).is_file()), None)


def _non_float_matmuls(fp32: Path) -> list:
    import onnx
    m = onnx.load(str(fp32), load_external_data=False)
    types = {t.name: t.data_type for t in m.graph.initializer}
    return [n.name for n in m.graph.node if n.op_type == "MatMul"
            and any(types.get(x) not in (None, onnx.TensorProto.FLOAT) for x in n.input)]


def quantize(fp32: Path, dst: Path, fmt: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                         use_external_data_format=True)
    elif fmt == "q4":
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        qz = MatMulNBitsQuantizer(str(fp32), bits=4, block_size=32, is_symmetric=True, accuracy_level=0,
                                  nodes_to_exclude=_non_float_matmuls(fp32),
                                  op_types_to_quantize=("MatMul", "Gather"), quant_axes=(("MatMul", 0), ("Gather", 1)))
        qz.process()
        qz.model.save_model_to_file(str(dst), use_external_data_format=True)
    else:
        raise ValueError(fmt)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint 或訓練輸出資料夾")
    ap.add_argument("--out", help="輸出的上層資料夾（預設就是 --model；每種格式一個子資料夾 onnx-<格式>）")
    ap.add_argument("--quant", nargs="+", default=["int8"], choices=["fp32", "int8", "q4"])
    ap.add_argument("--kv", default="shared", choices=["shared", "concat"])
    ap.add_argument("--decode-max-len", type=int, default=None,
                    help="decode 圖支援的上下文上限（預設＝模型上限）；0＝不匯出 decode.onnx。只用於 --kv shared")
    ap.add_argument("--tokenizer", default=None, help="預設：訓練設定裡的 tokenizer，找不到就用 models/tokenizer/bbpe32k-zh3")
    args = ap.parse_args()
    import torch

    from nslm.modeling import NSForCausalLM
    from nslm.modeling.onnx_export import (DECODE_ONNX, EXPORT_META, export_onnx, link_shared_initializers, mark_quant,
                                           share_float_weights)
    from nslm.paths import repo_path, resolve_checkpoint
    sys.path.insert(0, str(ROOT))
    from inference import find_tokenizer

    src = repo_path(args.model) if not Path(args.model).exists() else Path(args.model)
    ckpt = resolve_checkpoint(src)
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
    model = NSForCausalLM.from_pretrained(str(ckpt)).float().eval()
    out_root = Path(args.out) if args.out else (src if src != ckpt else ckpt.parent)
    tok_dir = find_tokenizer(ckpt, args.tokenizer)
    caps = capabilities_file(ckpt)
    print(f"[export] {ckpt} → {out_root}（kv={args.kv}，tokenizer={tok_dir}，能力表={caps or '沒有：部署端不會開工具'}）", flush=True)
    tmp = out_root / f"_onnx-fp32-{args.kv}"
    top = model.config.max_position_embeddings
    decode_max_len = min(top if args.decode_max_len is None else args.decode_max_len, top) if args.kv == "shared" else 0
    with torch.no_grad():
        fp32 = export_onnx(model, tmp / "model.onnx", kv=args.kv, decode_max_len=decode_max_len or None)
    for fmt in args.quant:
        dst_dir = out_root / f"onnx-{fmt}" if args.kv == "shared" else out_root / f"onnx-{fmt}-concat"
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        if fmt == "fp32":
            shutil.copytree(tmp, dst_dir)
            share_float_weights(dst_dir)
        else:
            quantize(fp32, dst_dir / "model.onnx", fmt)
            if (tmp / DECODE_ONNX).exists():
                quantize(tmp / DECODE_ONNX, dst_dir / DECODE_ONNX, fmt)
            shutil.copy2(tmp / EXPORT_META, dst_dir / EXPORT_META)
            link_shared_initializers(dst_dir)
        mark_quant(dst_dir, fmt)
        model.config.save_pretrained(dst_dir)
        for f in TOKENIZER_FILES:
            if (tok_dir / f).exists():
                shutil.copy2(tok_dir / f, dst_dir / f)
        if caps is not None:
            shutil.copy2(caps, dst_dir / CAPS_FILE)
        size = sum(p.stat().st_size for p in dst_dir.iterdir()) / 2**20
        print(f"[export] {dst_dir.name}: {size:.0f} MiB", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
