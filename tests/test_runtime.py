import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nslm.modeling import NSConfig, NSForCausalLM
from nslm.modeling.modeling_ns import grouped_attention


def _tiny(variant="full", vocab=300):
    torch.manual_seed(0)
    extra = dict(attn_window=4, global_every=2) if variant.startswith("window") else {}
    if variant == "window-kv":
        extra.update(engram_layers=[], canon="")
    cfg = NSConfig(**{**dict(vocab_size=vocab, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=16, intermediate_size=128, engram_layers=[0, 2],
                             engram_table_size=97, engram_head_dim=8, max_position_embeddings=64), **extra})
    if variant == "baseline":
        cfg = cfg.plain_baseline()
    model = NSForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "canon" in n or "conv.weight" in n or "value_proj" in n:
                p.normal_(0, 0.2)
    return model


@pytest.mark.parametrize("rep", [1, 2, 4])
@pytest.mark.parametrize("past", [0, 5])
def test_grouped_attention_matches_sdpa(rep, past):
    torch.manual_seed(rep + past)
    B, Hkv, T, hd = 2, 2, 6, 8
    S = past + T
    q = torch.randn(B, Hkv * rep, T, hd)
    k, v = torch.randn(B, Hkv, S, hd), torch.randn(B, Hkv, S, hd)
    mask = (torch.arange(S)[None, :] <= (torch.arange(T) + past)[:, None])[None, None]
    ref = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=mask)
    out = grouped_attention(q, k, v, mask, False, 1.0 / hd ** 0.5)
    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()
    if past == 0:
        out2 = grouped_attention(q, k, v, None, True, 1.0 / hd ** 0.5)
        assert torch.allclose(out2, ref, atol=1e-5)


def _reference_logits(model, ids):
    with torch.no_grad():
        return model(ids, use_cache=False).logits[0].numpy()


@pytest.mark.parametrize("kv", ["concat", "shared"])
@pytest.mark.parametrize("variant", ["full", "baseline", "window", "window-kv"])
def test_ort_engine_matches_pytorch(tmp_path, kv, variant):
    pytest.importorskip("onnxruntime")
    from nslm.modeling.onnx_export import export_onnx
    from nslm.runtime import OrtEngine
    model = _tiny(variant)
    export_onnx(model, tmp_path / "model.onnx", kv=kv)
    ids = torch.randint(1, 300, (1, 17))
    full = _reference_logits(model, ids)
    eng = OrtEngine(tmp_path, threads=1, max_len=32, prefill_chunk=5)
    errs = [np.abs(eng.feed(ids[0, :12].tolist()) - full[11]).max()]
    for t in range(12, 17):
        errs.append(np.abs(eng.feed([int(ids[0, t])]) - full[t]).max())
    assert max(errs) < 1e-4, errs
    g = 1 if variant.startswith("window") else 0
    if kv == "shared":
        arr, _ = eng.kv_bufs[f"past_key.{g}"]
        assert np.abs(arr[0, :, :17]).sum() > 0 and np.abs(arr[0, :, 17:]).sum() == 0
    if variant.startswith("window"):
        assert "past_key.0" not in getattr(eng, "kv_bufs", {}) and not eng.can_truncate
        assert eng._get_state()["past_key.0"].shape[2] == 3
    eng.reset()
    assert np.abs(eng.feed(ids[0, :12].tolist()) - full[11]).max() < 1e-4


@pytest.mark.parametrize("cls", ["TorchEngine", "GraphTorchEngine"])
def test_torch_engines_window_match_full_and_truncate(tmp_path, cls):
    from nslm.runtime import engine as E
    if cls == "GraphTorchEngine" and not torch.cuda.is_available():
        pytest.skip("GraphTorchEngine 需要 CUDA")
    model = _tiny("window-kv")
    model.save_pretrained(tmp_path / "ckpt", safe_serialization=True)
    kw = {"device": "cpu"} if cls == "TorchEngine" else {}
    eng = getattr(E, cls)(tmp_path / "ckpt", max_len=32, prefill_chunk=5, **kw)
    assert eng.can_truncate
    ids = torch.randint(1, 300, (1, 20))
    full = _reference_logits(model, ids)
    errs = [np.abs(eng.feed(ids[0, :9].tolist()) - full[8]).max()]
    for t in range(9, 20):
        errs.append(np.abs(eng.feed([int(ids[0, t])]) - full[t]).max())
    eng.truncate(11)
    errs.append(np.abs(eng.feed(ids[0, 11:16].tolist()) - full[15]).max())
    assert max(errs) < (1e-4 if cls == "TorchEngine" else 1e-3), errs


def test_graph_engine_spans_match_full_across_boundaries(tmp_path):
    from nslm.runtime.engine import GraphTorchEngine
    if not torch.cuda.is_available():
        pytest.skip("GraphTorchEngine 需要 CUDA")
    model = _tiny("window-kv")
    model.save_pretrained(tmp_path / "ckpt", safe_serialization=True)
    eng = GraphTorchEngine(tmp_path / "ckpt", max_len=32, prefill_chunk=5, span_base=4)
    assert eng.spans == [4, 8, 16, 32] and set(eng.graphs) == set(eng.spans)
    ids = torch.randint(1, 300, (1, 30))
    full = _reference_logits(model, ids)
    errs = [np.abs(eng.feed(ids[0, :3].tolist()) - full[2]).max()]
    for t in range(3, 30):
        errs.append(np.abs(eng.feed([int(ids[0, t])]) - full[t]).max())
    eng.truncate(6)
    errs.append(np.abs(eng.feed(ids[0, 6:20].tolist()) - full[19]).max())
    assert max(errs) < 1e-3, errs


def test_torch_engine_matches_full_and_context_limit(tmp_path):
    from nslm.runtime import ContextFull, load_engine
    model = _tiny("full")
    model.save_pretrained(tmp_path / "ckpt-0000010", safe_serialization=True)
    eng = load_engine(tmp_path, device="cpu", max_len=20, prefill_chunk=4)
    ids = torch.randint(1, 300, (1, 14))
    full = _reference_logits(model, ids)
    assert np.abs(eng.feed(ids[0, :10].tolist()) - full[9]).max() < 1e-4
    for t in range(10, 14):
        assert np.abs(eng.feed([int(ids[0, t])]) - full[t]).max() < 1e-4
    with pytest.raises(ContextFull):
        eng.feed(list(range(1, 8)))


def test_chat_session_multi_turn_reuses_context():
    from _helpers import build_tokenizer

    from nslm.datagen.personas import NAGATO_SAKURA
    from nslm.protocol import CONTROL_TOKENS
    from nslm.runtime import ChatSession, GenConfig, TorchEngine
    tok = build_tokenizer()
    model = _tiny("full", vocab=len(tok))
    model.config.max_position_embeddings = 4096

    class _Eng(TorchEngine):
        def __init__(self, m):
            from nslm.modeling.onnx_export import NSOnnxStep, initial_states
            self.torch, self.device, self.model, self.config = torch, torch.device("cpu"), m, m.config
            self.step_fn, self._init = NSOnnxStep(m, "concat"), initial_states(m, "concat")
            self.prefill_chunk, self.max_len, self.vocab_size = 64, 4096, m.config.vocab_size
            self.resets = 0
            self.reset()

        def _reset(self):
            self.resets += 1
            super()._reset()

    eng = _Eng(model)
    chat = ChatSession(eng, tok, persona=NAGATO_SAKURA, user_nickname="主人", gen=GenConfig(max_new_tokens=12, seed=0))
    events = []
    r1 = chat.reply("主人，早安～", on_event=events.append)
    assert r1.stop_reason in ("eos", "length")
    assert not any(t in r1.final_text for t in CONTROL_TOKENS)
    pos1, resets1 = eng.pos, eng.resets
    r2 = chat.reply("今天過得怎麼樣？")
    assert eng.pos > pos1 and len(chat.messages) == 4 and r2 is not None
    assert eng.resets in (resets1, resets1 + 1)
