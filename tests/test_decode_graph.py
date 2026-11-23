"""decode 靜態圖（decode.onnx，NSDecodeStep）：每一步的 logits 與所有狀態（KV、Canon、Engram）都必須和原本的
shared 圖（model.onnx）一致；int8 量化後也一樣；OrtEngine 單 token 時改用它，prefill 仍用 model.onnx。"""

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

from nslm.modeling import NSConfig, NSForCausalLM  # noqa: E402
from nslm.modeling.onnx_export import (DECODE_ONNX, EXPORT_META, export_onnx, gqa_rotary_ok,  # noqa: E402
                                       link_shared_initializers, state_specs)

M = 48  # decode 圖的 KV 緩衝長度
# full（hd16）：partial RoPE 的 rot/2＝4，不符合 GroupQueryAttention 限制 → RoPE 查表；baseline：GQA 自己旋轉；
# full（hd32）：GQA 旋轉＋partial RoPE／NoPE＋閘門＋value residual＋Canon＋Engram 全開
# window：full 再加局部:全域（attn_window=4、global_every=2：第 0、2 層局部）；hd16 查表旋轉、hd32 全域層交給 GQA 旋轉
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
    link_shared_initializers(q, min_bytes=0)                # 測試模型很小，門檻設 0 才會共用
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
    """prefill 8 token 後，兩張圖各自從同一份狀態接著 decode 10 步：每一步的 logits 與每個狀態張量都要一致。"""
    model = _tiny(variant, head_dim)
    out = _export(tmp_path, model, int8)
    meta = json.loads((out / EXPORT_META).read_text(encoding="utf-8"))
    assert meta["decode"] == {"file": DECODE_ONNX, "max_len": M,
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
    # fp32：只差在運算順序（~1e-7）。int8：兩張圖的權重量化參數相同，只差動態量化的捨入，遠小於 int8 本身的誤差（~1e-2）
    tol = 1e-3 if int8 else 1e-5
    assert max(logit_err) < tol, logit_err
    assert max(state_err.values()) < tol, dict(state_err)
    assert set(state_err) == {s.name for s in specs}


@pytest.mark.parametrize("variant", ["full", "window"])
def test_decode_graph_is_static_and_smaller(tmp_path, variant):
    """decode 圖沒有任何 Shape 節點；ORT 優化後也沒有 Transpose／Conv（Canon 改成乘加），節點數不到 prefill 圖的一半。"""
    out = _export(tmp_path, _tiny(variant, 32))
    raw = onnx.load(str(out / DECODE_ONNX))
    assert not [n for n in raw.graph.node if n.op_type == "Shape"]
    ops = collections.Counter(n.op_type for n in raw.graph.node)
    # 局部層（第 0、2 層，都有 RoPE）的 q、k 各一個 RotaryEmbedding；只有全域層（第 1、3 層）用 GroupQueryAttention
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
    """int8：OrtEngine 用 decode 圖與不用時，分段 prefill＋16 步 decode 的 logits 與 KV 緩衝一致；
    11 token 的 prompt 分成 5+5+1，最後一段也走 decode 圖。大型查表權重由兩個 session 共用。"""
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
    assert max(ref) < 0.1, ref                                 # int8 本身和 PyTorch fp32 的差距（約 1e-2）
    # int8 是動態量化：兩張圖前面的浮點數算法差一點點，下一層量化輸入時偶爾會在某個 token 捨入跳一格。
    # Ryzen 5600 實測 window-16：只有第 17 個位置、第 3 層的 K 差 0.0074（數值 ±2.7），其他 26 個位置完全相同，
    # logits 只差 1.5e-5（i9-13900K 上完全相同）。所以 int8 允許少數元素差一格，fp32 的比對（上面的測試）維持嚴格。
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
    arr, _ = eng.kv_bufs["past_key.0"]                         # decode 圖也是就地寫進同一塊緩衝
    assert arr.shape[2] == M and np.abs(arr[0, :, :20]).sum() > 0 and np.abs(arr[0, :, 20:]).sum() == 0
    eng.reset()
    assert np.abs(eng.feed(ids[0, :9].tolist()) - full[8]).max() < 1e-4
    assert np.abs(eng.feed([int(ids[0, 9])]) - full[9]).max() < 1e-4
    # max_len 比 decode 圖小：緩衝仍是 M（靜態形狀），上限照 max_len
    small = OrtEngine(out, threads=1, max_len=12)
    assert small.dec_sess is not None and small.max_len == 12 and small.kv_bufs["past_key.0"][0].shape[2] == M
    small.feed(ids[0, :12].tolist())
    with pytest.raises(ContextFull):
        small.feed([1])
    # max_len 比 decode 圖大：不用 decode 圖
    big = OrtEngine(out, threads=1, max_len=M + 8)
    assert big.dec_sess is None and big.max_len == M + 8


@pytest.mark.parametrize("head_dim", [16, 32])
def test_ort_engine_window_fp32_state_sizes_and_snapshot(tmp_path, head_dim):
    """局部:全域（fp32）：OrtEngine（decode 圖）分段 prefill＋decode 到視窗的好幾倍都等於 PyTorch；
    只有全域層有 M 長的 KV 緩衝，局部層的 KV 是固定 W−1 個位置的小狀態；不能截斷，但快照還原是精確的。"""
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
    eng.restore(snap)                                          # 回到第 20 個 token 之後，接著餵要得到同樣的結果
    again = [eng.feed([int(ids[0, t])]) for t in range(20, 30)]
    assert max(np.abs(a - b).max() for a, b in zip(again, tail)) < 1e-5
    with pytest.raises(NotImplementedError):
        eng.truncate(5)
    assert wins == [W, 0, W, 0]
