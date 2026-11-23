"""推論執行端：GQA 不複製 K/V 的手寫 attention、兩種 KV 格式的 ONNX、分段 prefill、PyTorch 引擎、多輪聊天。"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nslm.modeling import NSConfig, NSForCausalLM  # noqa: E402
from nslm.modeling.modeling_ns import grouped_attention  # noqa: E402


def _tiny(variant="full", vocab=300):
    torch.manual_seed(0)
    # window：局部:全域（第 0、2 層只看最近 4 個 token）；window-kv：再拿掉 Canon／Engram（只有 KV，GraphTorchEngine 能用）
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
    if past == 0:  # 不給 mask、只靠 is_causal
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
    eng = OrtEngine(tmp_path, threads=1, max_len=32, prefill_chunk=5)       # 12 個 prompt token 分成 5+5+2 三段
    errs = [np.abs(eng.feed(ids[0, :12].tolist()) - full[11]).max()]
    for t in range(12, 17):
        errs.append(np.abs(eng.feed([int(ids[0, t])]) - full[t]).max())
    assert max(errs) < 1e-4, errs
    g = 1 if variant.startswith("window") else 0                              # 第一個全域層
    if kv == "shared":   # KV 是就地寫進預配置緩衝的（沒有每步重新配置）
        arr, _ = eng.kv_bufs[f"past_key.{g}"]
        assert np.abs(arr[0, :, :17]).sum() > 0 and np.abs(arr[0, :, 17:]).sum() == 0
    if variant.startswith("window"):   # 局部層：固定 W−1＝3 個位置，不在 KV 緩衝裡、不能截斷
        assert "past_key.0" not in getattr(eng, "kv_bufs", {}) and not eng.can_truncate
        assert eng._get_state()["past_key.0"].shape[2] == 3
    eng.reset()          # 清空後重來，結果必須一樣
    assert np.abs(eng.feed(ids[0, :12].tolist()) - full[11]).max() < 1e-4


@pytest.mark.parametrize("cls", ["TorchEngine", "GraphTorchEngine"])
def test_torch_engines_window_match_full_and_truncate(tmp_path, cls):
    """PyTorch 的兩個引擎遇到局部:全域：分段 prefill（段長 5 > 視窗 4）＋逐 token 到視窗的好幾倍都等於整段算；
    局部層的 KV 仍整段保留，所以可以截斷後重餵。GraphTorchEngine 在 2026-11-21 前局部層算錯（帶狀遮罩假設
    query 在 KV 的最後面，但它的 KV 是整塊 max_len 緩衝），誤差約 0.1。"""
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


def test_torch_engine_matches_full_and_context_limit(tmp_path):
    from nslm.runtime import ContextFull, load_engine
    model = _tiny("full")
    model.save_pretrained(tmp_path / "ckpt-0000010", safe_serialization=True)
    eng = load_engine(tmp_path, device="cpu", max_len=20, prefill_chunk=4)   # 給整個輸出資料夾：自動挑最新 checkpoint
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
        def __init__(self, m):  # 不經過 from_pretrained，直接包住記憶體裡的模型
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
    assert eng.resets in (resets1, resets1 + 1)   # 重用或（tokenize 不一致時）清空重算，兩種都合法
