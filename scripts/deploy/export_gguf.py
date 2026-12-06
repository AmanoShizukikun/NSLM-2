#!/usr/bin/env python3
"""把 checkpoint 匯出成 GGUF（llama.cpp 的 nslm 架構），CPU、Vulkan、CUDA、Metal 都用同一個檔案。

    python scripts/deploy/export_gguf.py --model models/NSLM-2-90M-1206               # → models/NSLM-2-90M-1206/gguf/NSLM-2-90M-1206-Q8_0.gguf
    python scripts/deploy/export_gguf.py --model models/NSLM-2-90M-1206 --outtype f16 q8_0

輸出資料夾也放分詞器、config.json、capabilities.json，應用程式可以直接載入。q8_0 的嵌入層（也是輸出層）留 F16：
這麼小的模型輸出層量化掉分最多。需要 gguf 套件（pip install gguf）；Q4_K_M 這類 k-quant 用 llama.cpp 的 llama-quantize 從 f16 版轉。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ARCH = "nslm"
TOKENIZER_PRE = "qwen2"
OUT_TYPES = ("f32", "f16", "bf16", "q8_0")
EMBEDDING = "token_embd.weight"
EMBEDDING_TYPE = {"q8_0": "f16"}
LAYER_TENSORS = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.gate_proj.weight": "attn_gate.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}
GLOBAL_TENSORS = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight"}
SKIPPED = ("lm_head.weight", "model.rotary.inv_freq")


def unsupported(cfg) -> list[str]:
    found = []
    if cfg.engram_layers:
        found.append(f"engram_layers={cfg.engram_layers}")
    if cfg.canon:
        found.append(f"canon={cfg.canon}")
    if cfg.nope_every:
        found.append(f"nope_every={cfg.nope_every}")
    if cfg.partial_rotary_factor != 1.0:
        found.append(f"partial_rotary_factor={cfg.partial_rotary_factor}")
    if cfg.attn_gate == "elementwise":
        found.append("attn_gate=elementwise")
    if not cfg.tie_word_embeddings:
        found.append("tie_word_embeddings=false")
    return found


def gguf_name(state_name: str) -> str | None:
    if state_name in GLOBAL_TENSORS:
        return GLOBAL_TENSORS[state_name]
    if state_name in SKIPPED or state_name.endswith("inv_freq"):
        return None
    parts = state_name.split(".", 3)
    if len(parts) == 4 and parts[0] == "model" and parts[1] == "layers" and parts[3] in LAYER_TENSORS:
        return f"blk.{parts[2]}.{LAYER_TENSORS[parts[3]]}"
    raise SystemExit(f"[gguf] 不認得的權重：{state_name}")


def layer_tensors(state: dict[str, np.ndarray], n_layer: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, value in state.items():
        if name.endswith("self_attn.v_lambda"):
            continue
        target = gguf_name(name)
        if target is not None:
            out[target] = value
    for il in range(1, n_layer):
        lam = state.get(f"model.layers.{il}.self_attn.v_lambda")
        if lam is None:
            continue
        out[f"blk.{il}.attn_v.weight"] = out[f"blk.{il}.attn_v.weight"] * np.float32(lam[0])
        out[f"blk.{il}.attn_vres_lambda.weight"] = np.asarray([lam[1]], dtype=np.float32)
    return out


def tokenizer_fields(tok_dir: Path) -> dict:
    tok = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok["model"]["vocab"]
    added = {a["id"]: a for a in tok.get("added_tokens", [])}
    size = max(max(vocab.values()), max(added, default=-1)) + 1
    tokens = [f"[PAD{i}]" for i in range(size)]
    types = [5] * size
    for piece, idx in vocab.items():
        tokens[idx], types[idx] = piece, 1
    for idx, a in added.items():
        tokens[idx], types[idx] = a["content"], 3 if a.get("special", False) else 4
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"].get("merges", [])]
    template = tok_dir / "chat_template.jinja"
    return {"tokens": tokens, "types": types, "merges": merges,
            "template": template.read_text(encoding="utf-8") if template.exists() else None}


def write_gguf(path: Path, cfg, tensors: dict[str, np.ndarray], tok: dict, outtype: str, name: str) -> None:
    import gguf

    qtypes = {"f32": gguf.GGMLQuantizationType.F32, "f16": gguf.GGMLQuantizationType.F16,
              "bf16": gguf.GGMLQuantizationType.BF16, "q8_0": gguf.GGMLQuantizationType.Q8_0}
    ftypes = {"f32": gguf.LlamaFileType.ALL_F32, "f16": gguf.LlamaFileType.MOSTLY_F16,
              "bf16": gguf.LlamaFileType.MOSTLY_BF16, "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}
    w = gguf.GGUFWriter(str(path), ARCH)
    w.add_name(name)
    w.add_file_type(ftypes[outtype])
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_key_length(cfg.head_dim)
    w.add_value_length(cfg.head_dim)
    w.add_rope_dimension_count(cfg.head_dim)
    w.add_rope_freq_base(float(cfg.rope_theta))
    w.add_layer_norm_rms_eps(float(cfg.rms_norm_eps))
    if cfg.attn_window:
        w.add_sliding_window(cfg.attn_window)
        w.add_sliding_window_pattern([cfg.layer_window(i) > 0 for i in range(cfg.num_hidden_layers)])
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(TOKENIZER_PRE)
    w.add_token_list(tok["tokens"])
    w.add_token_types(tok["types"])
    w.add_token_merges(tok["merges"])
    w.add_eos_token_id(int(cfg.eos_token_id))
    w.add_pad_token_id(int(cfg.pad_token_id))
    w.add_add_bos_token(False)
    if tok["template"]:
        w.add_chat_template(tok["template"])
    for tname, value in tensors.items():
        data = np.ascontiguousarray(value, dtype=np.float32)
        kind = EMBEDDING_TYPE.get(outtype, outtype) if tname == EMBEDDING else outtype
        qtype = qtypes[kind] if data.ndim == 2 else gguf.GGMLQuantizationType.F32
        if qtype == gguf.GGMLQuantizationType.Q8_0 and data.shape[-1] % 32:
            qtype = gguf.GGMLQuantizationType.F16
        w.add_tensor(tname, gguf.quants.quantize(data, qtype), raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint 或訓練輸出資料夾")
    ap.add_argument("--out", help="輸出資料夾（預設 <模型>/gguf）")
    ap.add_argument("--outtype", nargs="+", default=["q8_0"], choices=OUT_TYPES)
    ap.add_argument("--name", help="GGUF 裡的模型名稱與檔名開頭（預設：模型資料夾名稱）")
    ap.add_argument("--tokenizer", default=None, help="預設：訓練設定裡的 tokenizer，找不到就用 models/tokenizer/bbpe32k-zh3")
    args = ap.parse_args()

    from nslm.modeling import NSForCausalLM
    from nslm.paths import repo_path, resolve_checkpoint
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_onnx import CAPS_FILE, TOKENIZER_FILES, capabilities_file
    from inference import find_tokenizer

    src = repo_path(args.model) if not Path(args.model).exists() else Path(args.model)
    ckpt = resolve_checkpoint(src)
    model = NSForCausalLM.from_pretrained(str(ckpt)).float().eval()
    cfg = model.config
    blocked = unsupported(cfg)
    if blocked:
        raise SystemExit(f"[gguf] llama.cpp 的 nslm 架構還不支援：{', '.join(blocked)}")
    base = src if src != ckpt else ckpt.parent
    name = args.name or base.name
    out_dir = Path(args.out) if args.out else base / "gguf"
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    tensors = layer_tensors(state, cfg.num_hidden_layers)
    tok_dir = find_tokenizer(ckpt, args.tokenizer)
    tok = tokenizer_fields(tok_dir)
    for outtype in args.outtype:
        path = out_dir / f"{name}-{outtype.upper()}.gguf"
        write_gguf(path, cfg, tensors, tok, outtype, name)
        print(f"[gguf] {path}: {path.stat().st_size / 2**20:.0f} MiB", flush=True)
    cfg.save_pretrained(out_dir)
    for f in TOKENIZER_FILES:
        if (tok_dir / f).exists():
            shutil.copy2(tok_dir / f, out_dir / f)
    caps = capabilities_file(ckpt)
    if caps is not None:
        shutil.copy2(caps, out_dir / CAPS_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
