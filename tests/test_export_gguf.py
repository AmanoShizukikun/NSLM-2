import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "deploy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

gguf = pytest.importorskip("gguf")

import export_gguf
from _helpers import build_tokenizer
from nslm.modeling import NSConfig, NSForCausalLM

LAYERS = 4


def _tiny(vocab: int, **overrides) -> NSForCausalLM:
    torch.manual_seed(0)
    cfg = dict(vocab_size=vocab, hidden_size=64, num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, intermediate_size=128, max_position_embeddings=64, partial_rotary_factor=1.0, nope_every=0,
               canon="", engram_layers=[], attn_window=4, global_every=2, attn_gate="headwise", value_residual=True)
    cfg.update(overrides)
    model = NSForCausalLM(NSConfig(**cfg)).eval()
    with torch.no_grad():
        for il in range(1, LAYERS):
            model.model.layers[il].self_attn.v_lambda.copy_(torch.tensor([0.5 + 0.1 * il, 0.3 - 0.05 * il]))
    return model


def _write(tmp_path: Path, model: NSForCausalLM, outtype: str) -> tuple[Path, dict]:
    tok_dir = tmp_path / "tok"
    build_tokenizer().save_pretrained(tok_dir)
    state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    path = tmp_path / f"tiny-{outtype}.gguf"
    export_gguf.write_gguf(path, model.config, export_gguf.layer_tensors(state, LAYERS),
                           export_gguf.tokenizer_fields(tok_dir), outtype, "tiny")
    return path, state


def _field(reader, key: str):
    return reader.get_field(key).contents()


def _tensors(reader) -> dict:
    return {t.name: t for t in reader.tensors}


def test_gguf_folds_the_value_residual_and_keeps_the_layer_layout(tmp_path):
    vocab = len(build_tokenizer())
    model = _tiny(vocab)
    path, state = _write(tmp_path, model, "f32")
    reader = gguf.GGUFReader(str(path))
    tensors = _tensors(reader)

    assert _field(reader, "general.architecture") == "nslm"
    assert _field(reader, "nslm.attention.sliding_window") == 4
    assert _field(reader, "nslm.attention.sliding_window_pattern") == [True, False, True, False]
    assert _field(reader, "nslm.rope.freq_base") == pytest.approx(model.config.rope_theta)
    assert _field(reader, "tokenizer.ggml.pre") == "qwen2"
    assert len(_field(reader, "tokenizer.ggml.tokens")) == vocab

    assert len(tensors) == 2 + 12 * LAYERS + (LAYERS - 1)
    assert "output.weight" not in tensors and "blk.0.attn_vres_lambda.weight" not in tensors
    assert list(tensors["blk.0.attn_gate.weight"].shape) == [64, 4]
    for il in range(1, LAYERS):
        lam = state[f"model.layers.{il}.self_attn.v_lambda"]
        v = tensors[f"blk.{il}.attn_v.weight"].data.reshape(state[f"model.layers.{il}.self_attn.v_proj.weight"].shape)
        np.testing.assert_allclose(v, state[f"model.layers.{il}.self_attn.v_proj.weight"] * lam[0], rtol=1e-6)
        np.testing.assert_allclose(tensors[f"blk.{il}.attn_vres_lambda.weight"].data, [lam[1]], rtol=1e-6)
    np.testing.assert_array_equal(tensors["blk.0.attn_v.weight"].data.reshape(32, 64), state["model.layers.0.self_attn.v_proj.weight"])


def test_q8_0_keeps_the_tied_embedding_in_f16(tmp_path):
    model = _tiny(len(build_tokenizer()))
    path, _ = _write(tmp_path, model, "q8_0")
    types = {t.name: t.tensor_type for t in gguf.GGUFReader(str(path)).tensors}
    assert types["token_embd.weight"] == gguf.GGMLQuantizationType.F16
    assert types["blk.0.attn_q.weight"] == gguf.GGMLQuantizationType.Q8_0
    assert types["blk.0.attn_gate.weight"] == gguf.GGMLQuantizationType.Q8_0
    assert types["blk.0.attn_norm.weight"] == gguf.GGMLQuantizationType.F32
    assert types["blk.1.attn_vres_lambda.weight"] == gguf.GGMLQuantizationType.F32


def test_features_the_nslm_architecture_lacks_are_refused():
    assert export_gguf.unsupported(_tiny(300).config) == []
    found = export_gguf.unsupported(_tiny(300, engram_layers=[1], canon="AC", nope_every=4, partial_rotary_factor=0.5,
                                          attn_gate="elementwise").config)
    assert [f.split("=")[0] for f in found] == ["engram_layers", "canon", "nope_every", "partial_rotary_factor", "attn_gate"]
