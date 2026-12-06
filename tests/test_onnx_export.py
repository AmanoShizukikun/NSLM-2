import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ort = pytest.importorskip("onnxruntime")

from nslm.modeling import NSConfig, NSForCausalLM
from nslm.modeling.onnx_export import OrtRunner, export_onnx


@pytest.mark.parametrize("variant", ["full", "baseline"])
def test_onnx_matches_pytorch(tmp_path, variant):
    torch.manual_seed(0)
    cfg = NSConfig(vocab_size=300, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=16, intermediate_size=128, engram_layers=[0, 2], engram_table_size=97, engram_head_dim=8)
    if variant == "baseline":
        cfg = cfg.plain_baseline()
    model = NSForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "canon" in n or "conv.weight" in n or "value_proj" in n:
                p.normal_(0, 0.2)
    path = export_onnx(model, tmp_path / "ns.onnx")
    runner = OrtRunner(path, model)
    ids = torch.randint(1, 300, (1, 12))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].numpy()
    logits, st = runner.step(ids[:, :7].numpy(), dict(runner.init))
    errs = [abs(logits[0] - full[6]).max()]
    for t in range(7, 12):
        logits, st = runner.step(ids[:, t:t + 1].numpy(), st)
        errs.append(abs(logits[0] - full[t]).max())
    assert max(errs) < 1e-4, errs
    assert not runner.needs_total_len


W = 4


def _windowed(head_dim=16, **over):
    torch.manual_seed(0)
    kw = dict(vocab_size=300, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
              head_dim=head_dim, intermediate_size=128, engram_layers=[0, 2], engram_table_size=97,
              engram_head_dim=8, attn_window=W, global_every=2)
    cfg = NSConfig(**{**kw, **over})
    model = NSForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "canon" in n or "conv.weight" in n or "value_proj" in n:
                p.normal_(0, 0.2)
    return model


@pytest.mark.parametrize("kv", ["concat", "shared"])
@pytest.mark.parametrize("over", [{}, {"engram_layers": [], "canon": ""}, {"global_every": 99}],
                         ids=["full", "kv-only", "all-local"])
def test_onnx_window_matches_pytorch(tmp_path, kv, over):
    from nslm.modeling.onnx_export import state_specs
    model = _windowed(**over)
    path = export_onnx(model, tmp_path / "ns.onnx", kv=kv)
    meta = json.loads((tmp_path / "ns_export.json").read_text(encoding="utf-8"))
    wins = [model.config.layer_window(i) for i in range(4)]
    assert meta["layer_windows"] == wins and meta["inputs"] == ["input_ids", "total_len"]
    for s in state_specs(model, kv):
        if s.is_kv:
            e = next(x for x in meta["states"] if x["name"] == s.name)
            i = int(s.name.split(".")[1])
            assert e.get("window", 0) == wins[i]
            assert e["shape"][2] == (W - 1 if wins[i] else (-1 if kv == "concat" else -2))
    runner = OrtRunner(path, model, kv=kv, max_len=32)
    assert runner.needs_total_len
    ids = torch.randint(1, 300, (1, 3 * W + 6))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].numpy()
    logits, st = runner.step(ids[:, :W + 2].numpy(), dict(runner.init), W + 2)
    errs = [abs(logits[0] - full[W + 1]).max()]
    logits, st = runner.step(ids[:, W + 2:2 * W + 3].numpy(), st, 2 * W + 3)
    errs.append(abs(logits[0] - full[2 * W + 2]).max())
    for t in range(2 * W + 3, ids.shape[1]):
        logits, st = runner.step(ids[:, t:t + 1].numpy(), st, t + 1)
        errs.append(abs(logits[0] - full[t]).max())
        for i, w in enumerate(wins):
            n = st[f"past_key.{i}"].shape[2]
            assert n == (W - 1 if w else (t + 1 if kv == "concat" else 32)), (i, n)
    assert max(errs) < 1e-4, errs


def test_onnx_window_short_prompt_and_rejects_window_1(tmp_path):
    model = _windowed(engram_layers=[], canon="")
    path = export_onnx(model, tmp_path / "ns.onnx", kv="concat")
    runner = OrtRunner(path, model)
    ids = torch.randint(1, 300, (1, 2 * W))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].numpy()
    st, errs = dict(runner.init), []
    for t in range(ids.shape[1]):
        logits, st = runner.step(ids[:, t:t + 1].numpy(), st, t + 1)
        errs.append(abs(logits[0] - full[t]).max())
    assert max(errs) < 1e-4, errs
    with pytest.raises(ValueError):
        export_onnx(_windowed(attn_window=1, engram_layers=[], canon=""), tmp_path / "w1.onnx")


def test_export_takes_capabilities_from_checkpoint_or_model_folder(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("export_onnx_script", Path(__file__).resolve().parents[1] / "scripts" / "deploy" / "export_onnx.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    ckpt = tmp_path / "model" / "ckpt-0000600"
    ckpt.mkdir(parents=True)
    assert script.capabilities_file(ckpt) is None
    (tmp_path / "model" / script.CAPS_FILE).write_text('{"tool_protocol": 4}', encoding="utf-8")
    assert script.capabilities_file(ckpt) == tmp_path / "model" / script.CAPS_FILE
    (ckpt / script.CAPS_FILE).write_text('{"tool_protocol": 4}', encoding="utf-8")
    assert script.capabilities_file(ckpt) == ckpt / script.CAPS_FILE
