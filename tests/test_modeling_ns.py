"""NS 架構正確性測試：增量解碼 = 整段 forward、文件隔離打包、HF generate、存取、梯度。"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoModelForCausalLM, DynamicCache  # noqa: E402

from nslm.modeling import NSConfig, NSForCausalLM, count_parameters, engram_moduli  # noqa: E402

TINY = dict(vocab_size=300, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, intermediate_size=128, engram_layers=[0, 2], engram_table_size=97, engram_head_dim=8,
            nope_every=4, partial_rotary_factor=0.5)

VARIANTS = {
    "full": {},
    "baseline": "baseline",
    "gate_elementwise": dict(attn_gate="elementwise"),
    "no_engram_conv": dict(engram_conv_kernel=0),
    "canon_only": dict(engram_layers=[], attn_gate="none", value_residual=False),
    "engram_only": dict(canon="", attn_gate="none", value_residual=False),
}


def make(variant="full", seed=0, **over):
    torch.manual_seed(seed)
    cfg = NSConfig(**{**TINY, **over})
    v = VARIANTS[variant]
    if v == "baseline":
        cfg = cfg.plain_baseline()
    else:
        cfg = NSConfig(**{**TINY, **v, **over})
    model = NSForCausalLM(cfg).eval()
    # 讓 0 初始化的元件也有作用，否則測不出狀態處理錯誤
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "canon" in n or "conv.weight" in n or "value_proj" in n:
                p.normal_(0, 0.2)
    return model


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_incremental_equals_full(variant):
    model = make(variant)
    ids = torch.randint(1, 300, (2, 13))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        cache = DynamicCache(config=model.config)
        outs = [model(ids[:, :5], past_key_values=cache, use_cache=True).logits]      # prefill
        outs.append(model(ids[:, 5:8], past_key_values=cache, use_cache=True).logits)  # 分段 prefill（T>1 且有 past）
        for t in range(8, 13):                                                       # 逐 token decode
            outs.append(model(ids[:, t:t + 1], past_key_values=cache, use_cache=True).logits)
        inc = torch.cat(outs, dim=1)
    assert (full - inc).abs().max().item() < 1e-4


def test_segment_packing_isolation():
    model = make("full")
    a, b = torch.randint(1, 300, (1, 6)), torch.randint(1, 300, (1, 5))
    packed = torch.cat([a, b], dim=1)
    seg = torch.tensor([[1] * 6 + [2] * 5])
    with torch.no_grad():
        lp = model(packed, segment_ids=seg).logits
        la = model(a, use_cache=False).logits
        lb = model(b, use_cache=False).logits
    assert (lp[:, :6] - la).abs().max().item() < 1e-4
    assert (lp[:, 6:] - lb).abs().max().item() < 1e-4


def test_generate_matches_manual_greedy():
    model = make("full")
    ids = torch.randint(1, 300, (1, 6))
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=6, do_sample=False, pad_token_id=0, eos_token_id=None)
        cur = ids
        for _ in range(6):
            nxt = model(cur, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
    assert torch.equal(gen, cur)


def test_save_load_automodel(tmp_path):
    model = make("full")
    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert type(loaded).__name__ == "NSForCausalLM"
    assert loaded.lm_head.weight.data_ptr() == loaded.model.embed_tokens.weight.data_ptr()
    ids = torch.randint(1, 300, (1, 9))
    with torch.no_grad():
        assert torch.equal(model(ids, use_cache=False).logits, loaded(ids, use_cache=False).logits)


def test_parameter_groups_and_engram_size():
    model = make("full")
    groups = count_parameters(model)
    cfg = model.config
    want_table = sum(p for layer in engram_moduli(cfg) for order in layer for p in order) * cfg.engram_head_dim
    assert groups["engram_table"] == want_table
    assert groups["total"] == sum(p.numel() for p in model.parameters())
    assert groups["attn_gate"] == cfg.num_hidden_layers * cfg.hidden_size * cfg.num_attention_heads


def test_training_step_has_finite_grads():
    model = make("full").train()
    ids = torch.randint(1, 300, (2, 16))
    out = model(ids, labels=ids, use_cache=False)
    out.loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing


# ---------------------------------------------------------------- 局部:全域注意力（attn_window，2026-11-21）

LG = dict(attn_window=4, global_every=2, engram_layers=[], canon="")       # 4 層：第 0、2 層局部（視窗 4），第 1、3 層全域


def test_layer_window_pattern_and_params():
    cfg = NSConfig(num_hidden_layers=24, attn_window=128, global_every=4)
    assert [i for i in range(24) if cfg.layer_window(i) == 0] == [3, 7, 11, 15, 19, 23]      # 局部:全域 3:1
    assert cfg.layer_window(0) == 128 and NSConfig(num_hidden_layers=24).layer_window(0) == 0
    assert NSConfig(**TINY, attn_window=4).plain_baseline().attn_window == 0
    a, b = make("full", **LG), make("full", engram_layers=[], canon="")
    assert count_parameters(a)["total"] == count_parameters(b)["total"]                      # 視窗不改參數量
    with pytest.raises(ValueError):
        NSConfig(attn_window=-1)


def test_windowed_attention_matches_dense_mask():
    from nslm.modeling.modeling_ns import grouped_attention, windowed_attention
    torch.manual_seed(0)
    B, H, Hkv, T, hd, W = 2, 4, 2, 37, 8, 5                                  # T 不是 W 的倍數
    q, k, v = torch.randn(B, H, T, hd), torch.randn(B, Hkv, T, hd), torch.randn(B, Hkv, T, hd)
    seg = torch.tensor([[0] * 9 + [1] * 3 + [2] * 25, [5] * 37])              # 文件比視窗短、比視窗長、整列一篇
    i = torch.arange(T)
    band = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < W)
    for s in (seg, None):
        dense = band[None, None] if s is None else (band[None] & (s[:, :, None] == s[:, None, :]))[:, None]
        ref = grouped_attention(q, k, v, dense, False, hd ** -0.5)
        out = windowed_attention(q, k, v, W, s)
        assert out.shape == ref.shape and (out - ref).abs().max().item() < 1e-5


def test_local_global_incremental_equals_full():
    model = make("full", **LG)
    ids = torch.randint(1, 300, (2, 23))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits                             # 整段：分塊的 windowed_attention
        cache = DynamicCache(config=model.config)
        outs = [model(ids[:, :9], past_key_values=cache, use_cache=True).logits]       # prefill（比視窗長）
        outs.append(model(ids[:, 9:14], past_key_values=cache, use_cache=True).logits)  # 分段 prefill：帶狀遮罩
        for t in range(14, 23):                                                        # 逐 token：只取視窗內的 KV
            outs.append(model(ids[:, t:t + 1], past_key_values=cache, use_cache=True).logits)
        hidden = model.lm_head(model.forward_hidden(ids))
    assert (full - torch.cat(outs, dim=1)).abs().max().item() < 1e-4
    assert (full - hidden).abs().max().item() < 1e-4
    assert (full - make("full", engram_layers=[], canon="")(ids, use_cache=False).logits).abs().max().item() > 1e-3   # 視窗真的有作用


def test_local_layers_only_see_window():
    model = make("full", attn_window=3, global_every=99, engram_layers=[], canon="")     # 全部是局部層：4 層 × 2 ＝ 最多往前看 8 個
    ids = torch.randint(1, 300, (1, 16))
    other = ids.clone()
    other[0, :4] = (other[0, :4] + 7) % 299 + 1
    with torch.no_grad():
        a, b = model(ids, use_cache=False).logits, model(other, use_cache=False).logits
    assert (a[:, 12:] - b[:, 12:]).abs().max().item() < 1e-5 and (a[:, :8] - b[:, :8]).abs().max().item() > 1e-3


def test_local_global_segment_isolation():
    model = make("full", **LG)
    a, b = torch.randint(1, 300, (1, 11)), torch.randint(1, 300, (1, 9))
    packed, seg = torch.cat([a, b], dim=1), torch.tensor([[1] * 11 + [2] * 9])
    with torch.no_grad():
        lp = model.lm_head(model.forward_hidden(packed, segment_ids=seg))
        la, lb = model(a, use_cache=False).logits, model(b, use_cache=False).logits
    assert (lp[:, :11] - la).abs().max().item() < 1e-4 and (lp[:, 11:] - lb).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU（varlen 的訓練路徑）")
def test_local_global_cuda_training_path_matches_cpu():
    model = make("full", **LG)
    ids = torch.randint(1, 300, (2, 40))
    seg = torch.tensor([[0] * 13 + [1] * 2 + [2] * 25, [3] * 40])
    with torch.no_grad():
        ref = model.forward_hidden(ids, segment_ids=seg)                       # CPU：T×T 遮罩 & 帶狀
        out = model.cuda().forward_hidden(ids.cuda(), segment_ids=seg.cuda()).cpu()    # GPU：全域層 varlen、局部層分塊
    assert (ref - out).abs().max().item() < 1e-3
    model.train()
    loss = model.cuda().forward_hidden(ids.cuda(), segment_ids=seg.cuda()).float().pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

