import collections
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "deploy"))

ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from nslm.modeling import NSConfig, NSForCausalLM
from nslm.modeling.onnx_export import (DECODE_ONNX, EXPORT_META, FLOAT_DATA, export_onnx, gqa_rotary_ok,
                                       link_shared_initializers, mark_quant, share_float_weights, state_specs)

M = 48
VARIANTS = [("full", 16), ("baseline", 16), ("full", 32), ("window", 16), ("window", 32)]


def _tiny(variant="full", head_dim=16):
    torch.manual_seed(0)
    extra = dict(attn_window=4, global_every=2) if variant == "window" else {}
    cfg = NSConfig(vocab_size=300, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=head_dim, intermediate_size=128, engram_layers=[0, 2], engram_table_size=97,
                   engram_head_dim=8, max_position_embeddings=64, **extra)
    if variant == "baseline":
        cfg = cfg.plain_baseline()
    model = NSForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "canon" in n or "conv.weight" in n or "value_proj" in n:
                p.normal_(0, 0.2)
    return model


def _export(tmp_path, model, int8=False) -> Path:
    fp = tmp_path / "fp32"
    export_onnx(model, fp / "model.onnx", kv="shared", decode_max_len=M)
    if not int8:
        return fp
    from export_onnx import quantize
    q = tmp_path / "int8"
    quantize(fp / "model.onnx", q / "model.onnx", "int8")
    quantize(fp / DECODE_ONNX, q / DECODE_ONNX, "int8")
    shutil.copy2(fp / EXPORT_META, q / EXPORT_META)
    link_shared_initializers(q, min_bytes=0)
    return q


def _session(path, opt_out=None):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    if opt_out is not None:
        so.optimized_model_filepath = str(opt_out)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _run(sess, specs, ids, total, st):
    feeds = {"input_ids": ids, "total_len": np.array([total], dtype=np.int64)}
    feeds.update({f"in.{s.name}": st[s.name] for s in specs})
    outs = sess.run(None, feeds)
    return outs[0], {s.name: o for s, o in zip(specs, outs[1:])}


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("variant,head_dim", VARIANTS)
def test_decode_graph_matches_shared_graph(tmp_path, variant, head_dim, int8):
    model = _tiny(variant, head_dim)
    out = _export(tmp_path, model, int8)
    meta = json.loads((out / EXPORT_META).read_text(encoding="utf-8"))
    assert meta["decode"] == {"file": DECODE_ONNX, "max_len": M, "kv": "dynamic",
                              "rotary": "gqa" if gqa_rotary_ok(model.config) else "table"}
    specs = state_specs(model, "shared")
    pre, dec = _session(out / "model.onnx"), _session(out / DECODE_ONNX)
    st = {s.name: np.zeros([M if d == -2 else d for d in s.shape], dtype=np.int64 if s.dtype == torch.long else np.float32)
          for s in specs}
    ids = torch.randint(1, 300, (1, 18)).numpy()
    _, st = _run(pre, specs, ids[:, :8], 8, st)
    st_a, st_b = dict(st), dict(st)
    logit_err, state_err = [], collections.defaultdict(float)
    for t in range(8, 18):
        la, st_a = _run(pre, specs, ids[:, t:t + 1], t + 1, st_a)
        lb, st_b = _run(dec, specs, ids[:, t:t + 1], t + 1, st_b)
        logit_err.append(float(np.abs(la - lb).max()))
        for k in st_a:
            state_err[k] = max(state_err[k], float(np.abs(st_a[k] - st_b[k]).max()))
    tol = 1e-3 if int8 else 1e-5
    assert max(logit_err) < tol, logit_err
    assert max(state_err.values()) < tol, dict(state_err)
    assert set(state_err) == {s.name for s in specs}


@pytest.mark.parametrize("variant", ["full", "window"])
def test_decode_graph_is_static_and_smaller(tmp_path, variant):
    out = _export(tmp_path, _tiny(variant, 32))
    raw = onnx.load(str(out / DECODE_ONNX))
    assert not [n for n in raw.graph.node if n.op_type == "Shape"]
    ops = collections.Counter(n.op_type for n in raw.graph.node)
    assert ops["RotaryEmbedding"] == (4 if variant == "window" else 0), ops
    assert ops["GroupQueryAttention"] == (2 if variant == "window" else 4), ops
    counts = {}
    for name in ("model.onnx", DECODE_ONNX):
        _session(out / name, tmp_path / f"opt-{name}")
        counts[name] = collections.Counter(n.op_type for n in onnx.load(str(tmp_path / f"opt-{name}")).graph.node)
    dec = counts[DECODE_ONNX]
    assert dec["Shape"] == 0 and dec["Transpose"] == 0 and dec["Conv"] == 0, dec
    assert 2 * sum(dec.values()) < sum(counts["model.onnx"].values()), counts


@pytest.mark.parametrize("variant,head_dim", VARIANTS)
def test_ort_engine_decode_graph_int8(tmp_path, variant, head_dim):
    from nslm.runtime import OrtEngine
    model = _tiny(variant, head_dim)
    out = _export(tmp_path, model, int8=True)
    a = OrtEngine(out, threads=1, prefill_chunk=5)
    b = OrtEngine(out, threads=1, prefill_chunk=5, decode_graph=False)
    assert a.dec_sess is not None and b.dec_sess is None
    names = set(a._shared_init)
    assert "model.model.embed_tokens.weight" in names
    assert len(names) == 1 + (len(model.config.engram_layers) if variant != "baseline" else 0)
    ids = torch.randint(1, 300, (1, 27))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].numpy()
    errs = [np.abs(a.feed(ids[0, :11].tolist()) - b.feed(ids[0, :11].tolist())).max()]
    ref = []
    for t in range(11, 27):
        la, lb = a.feed([int(ids[0, t])]), b.feed([int(ids[0, t])])
        errs.append(np.abs(la - lb).max())
        ref.append(np.abs(la - full[t]).max())
    assert max(errs) < 1e-3, errs
    assert max(ref) < 0.1, ref
    for k, (arr, _) in a.kv_bufs.items():
        diff = np.abs(arr[..., :27, :] - b.kv_bufs[k][0][..., :27, :])
        assert diff.max() < 2e-2 and (diff > 1e-3).mean() < 0.05, (k, float(diff.max()), float((diff > 1e-3).mean()))


def test_ort_engine_decode_graph_fp32_and_limits(tmp_path):
    from nslm.runtime import ContextFull, OrtEngine, load_engine
    model = _tiny("full", 32)
    out = _export(tmp_path, model)
    ids = torch.randint(1, 300, (1, 20))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].numpy()
    eng = load_engine(out, threads=1, prefill_chunk=4)
    assert eng.dec_sess is not None and eng.max_len == M
    errs = [np.abs(eng.feed(ids[0, :9].tolist()) - full[8]).max()]
    for t in range(9, 20):
        errs.append(np.abs(eng.feed([int(ids[0, t])]) - full[t]).max())
    assert max(errs) < 1e-4, errs
    arr, _ = eng.kv_bufs["past_key.0"]
    assert arr.shape[2] == M and np.abs(arr[0, :, :20]).sum() > 0 and np.abs(arr[0, :, 20:]).sum() == 0
    eng.reset()
    assert np.abs(eng.feed(ids[0, :9].tolist()) - full[8]).max() < 1e-4
    assert np.abs(eng.feed([int(ids[0, 9])]) - full[9]).max() < 1e-4
    small = OrtEngine(out, threads=1, max_len=12)
    assert small.dec_sess is not None and small.max_len == 12 and small.kv_bufs["past_key.0"][0].shape[2] == 12
    small.feed(ids[0, :12].tolist())
    with pytest.raises(ContextFull):
        small.feed([1])
    big = OrtEngine(out, threads=1, max_len=M + 8)
    assert big.dec_sess is None and big.max_len == M + 8


@pytest.mark.parametrize("head_dim", [16, 32])
def test_ort_engine_window_fp32_state_sizes_and_snapshot(tmp_path, head_dim):
    from nslm.runtime import OrtEngine
    model = _tiny("window", head_dim)
    out = _export(tmp_path, model)
    W, wins = 4, [model.config.layer_window(i) for i in range(4)]
    eng = OrtEngine(out, threads=1, prefill_chunk=5)
    assert eng.dec_sess is not None and not eng.can_truncate
    assert set(eng.kv_bufs) == {f"past_{kv}.{i}" for i in (1, 3) for kv in ("key", "value")}
    assert all(eng.kv_bufs[k][0].shape[2] == M for k in eng.kv_bufs)
    local = {s["name"]: s for s in eng.small if s["name"].startswith("past_")}
    assert set(local) == {f"past_{kv}.{i}" for i in (0, 2) for kv in ("key", "value")}
    assert all(s["shape"][2] == W - 1 and s["window"] == W for s in local.values())
    ids = torch.randint(1, 300, (1, 30))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0].numpy()
    errs = [np.abs(eng.feed(ids[0, :11].tolist()) - full[10]).max()]
    for t in range(11, 20):
        errs.append(np.abs(eng.feed([int(ids[0, t])]) - full[t]).max())
    snap = eng.snapshot()
    assert snap["past_key.0"].shape[2] == W - 1 and snap["past_key.1"].shape[2] == 20
    tail = [eng.feed([int(ids[0, t])]) for t in range(20, 30)]
    errs += [np.abs(x - full[t]).max() for x, t in zip(tail, range(20, 30))]
    assert max(errs) < 1e-4, errs
    eng.restore(snap)
    again = [eng.feed([int(ids[0, t])]) for t in range(20, 30)]
    assert max(np.abs(a - b).max() for a, b in zip(again, tail)) < 1e-5
    with pytest.raises(NotImplementedError):
        eng.truncate(5)
    assert wins == [W, 0, W, 0]


@pytest.mark.parametrize("variant", ["full", "window"])
def test_decode_graph_kv_length_is_chosen_at_load(tmp_path, variant):
    from nslm.modeling.onnx_export import KV_DIM
    from nslm.runtime import OrtEngine
    from nslm.runtime import engine as engine_mod
    assert engine_mod.KV_DIM == KV_DIM
    model = _tiny(variant, 32)
    out = _export(tmp_path, model, int8=True)
    raw = onnx.load(str(out / DECODE_ONNX), load_external_data=False)
    kv_inputs = [i for i in raw.graph.input if i.name.startswith("in.past_") and i.type.tensor_type.shape.dim[2].dim_param]
    assert kv_inputs and all(i.type.tensor_type.shape.dim[2].dim_param == KV_DIM for i in kv_inputs)
    ids = torch.randint(1, 300, (1, 30))
    runs = {}
    for n_ctx in (30, 40, M):
        eng = OrtEngine(out, threads=1, max_len=n_ctx, prefill_chunk=5)
        assert eng.dec_sess is not None and eng.max_len == n_ctx
        assert all(arr.shape[2] == n_ctx for arr, _ in eng.kv_bufs.values())
        runs[n_ctx] = [eng.feed(ids[0, :9].tolist())] + [eng.feed([int(ids[0, t])]) for t in range(9, 30)]
    for n_ctx in (30, 40):
        assert max(np.abs(a - b).max() for a, b in zip(runs[n_ctx], runs[M])) < 1e-4


def test_fp32_decode_graph_reads_the_prefill_weights(tmp_path):
    from nslm.runtime import load_engine
    model = _tiny("window", 16)
    out = _export(tmp_path, model)
    before = load_engine(out, threads=1, prefill_chunk=4)
    ids = torch.randint(1, 300, (1, 14))
    want = [before.feed(ids[0, :6].tolist())] + [before.feed([int(ids[0, t])]) for t in range(6, 14)]
    del before
    size_before = sum(f.stat().st_size for f in out.iterdir())
    counts = share_float_weights(out)
    mark_quant(out, "fp32")
    assert counts["shared"] > 3 * counts["own"]
    dm = onnx.load(str(out / DECODE_ONNX), load_external_data=False)
    locations = collections.Counter(e.value for t in dm.graph.initializer for e in t.external_data if e.key == "location")
    assert set(locations) <= {FLOAT_DATA, DECODE_ONNX + ".data"} and locations[FLOAT_DATA] == counts["shared"]
    assert (out / (DECODE_ONNX + ".data")).stat().st_size < 0.1 * (out / FLOAT_DATA).stat().st_size
    assert sum(f.stat().st_size for f in out.iterdir()) < 0.7 * size_before
    assert json.loads((out / EXPORT_META).read_text(encoding="utf-8"))["quant"] == "fp32"
    after = load_engine(out, threads=1, prefill_chunk=4)
    assert after.dec_sess is not None
    got = [after.feed(ids[0, :6].tolist())] + [after.feed([int(ids[0, t])]) for t in range(6, 14)]
    assert max(float(np.abs(a - b).max()) for a, b in zip(want, got)) == 0.0
