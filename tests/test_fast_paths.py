"""GPU 訓練加速路徑（varlen 注意力、conv1d＋邊界修正、融合 RMSNorm、CE 計算 dtype）與 CPU 參考實作等價。需要 CUDA。"""

import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

from nslm.modeling import NSConfig, NSForCausalLM  # noqa: E402
from nslm.train.loss import chunked_cross_entropy  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
_SM = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
# Turing（sm75：T4、1660 Ti）沒有 bf16 kernel，只測 fp16
AMP_DTYPES = [pytest.param(torch.bfloat16, marks=pytest.mark.skipif(_SM < 8, reason="sm<80 沒有 bf16")), torch.float16]


def _model():
    cfg = NSConfig(vocab_size=320, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=16, intermediate_size=128, engram_layers=[0, 2], engram_table_size=97, engram_head_dim=8,
                   canon="AC", attn_gate="headwise", value_residual=True, partial_rotary_factor=0.5, nope_every=2)
    torch.manual_seed(0)
    m = NSForCausalLM(cfg).float()
    with torch.no_grad():  # Canon／Engram 卷積是 0 初始化（恆等），給隨機值才測得到
        for n, p in m.named_parameters():
            if "canon" in n or ".conv." in n or "v_lambda" in n:
                p.normal_(0, 0.3)
    return m


def _batch(T=96):
    torch.manual_seed(1)
    ids = torch.randint(64, 320, (2, T))
    seg = torch.zeros(2, T, dtype=torch.long)
    # 第 0 列：長度 30、2、1、5、其餘（短於卷積跨度 S=3／9 的文件都要對）；第 1 列：單一文件
    edges = [0, 30, 32, 33, 38, T]
    for i in range(len(edges) - 1):
        seg[0, edges[i]:edges[i + 1]] = i + 1
    seg[1] = 1
    return ids, seg


def _run(model, ids, seg, device):
    model = model.to(device)
    model.zero_grad(set_to_none=True)
    h = model.forward_hidden(ids.to(device), seg.to(device))
    h.float().pow(2).mean().backward()
    grads = {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}
    return h.detach().cpu(), grads


def test_fast_paths_match_reference_fp32():
    m = _model()
    ids, seg = _batch()
    h_ref, g_ref = _run(copy.deepcopy(m), ids, seg, "cpu")
    h_gpu, g_gpu = _run(copy.deepcopy(m), ids, seg, "cuda")
    assert torch.allclose(h_gpu, h_ref, atol=2e-4, rtol=1e-3), (h_gpu - h_ref).abs().max()
    assert set(g_ref) == set(g_gpu)
    for n in g_ref:
        scale = g_ref[n].abs().max().clamp_min(1e-6)
        assert ((g_gpu[n] - g_ref[n]).abs().max() / scale) < 2e-3, n


@pytest.mark.parametrize("amp", AMP_DTYPES)
def test_fast_paths_autocast_close(amp):
    m = _model().cuda()
    ids, seg = _batch()
    with torch.no_grad():
        ref = m.forward_hidden(ids.cuda(), seg.cuda()).float()
        with torch.autocast("cuda", dtype=amp):
            got = m.forward_hidden(ids.cuda(), seg.cuda()).float()
    rel = (got - ref).norm() / ref.norm()
    assert rel < 2e-2, rel


def test_ce_compute_dtype_close():
    torch.manual_seed(0)
    h = torch.randn(2, 64, 32, device="cuda", requires_grad=True)
    w = torch.randn(320, 32, device="cuda", requires_grad=True)
    lab = torch.randint(0, 320, (2, 64), device="cuda")
    l32, _, _ = chunked_cross_entropy(h, w, lab, chunk=50)
    l16, _, _ = chunked_cross_entropy(h, w, lab, chunk=50, compute_dtype=torch.bfloat16)
    assert abs(l32.item() - l16.item()) < 2e-2 * abs(l32.item())


@pytest.mark.parametrize("amp", AMP_DTYPES)
def test_fast_paths_causal_and_document_isolated(amp):
    """不依賴數值容差的不變性：改未來 token 不影響前面位置；改前一篇文件不影響後一篇文件（GPU 低精度加速路徑）。"""
    m = _model().cuda().eval()
    ids, seg = _batch()
    ids, seg = ids.cuda(), seg.cuda()

    def run(x):
        with torch.no_grad(), torch.autocast("cuda", dtype=amp):
            return m.forward_hidden(x, seg).float()

    base = run(ids)
    fut = ids.clone()
    fut[:, 50:] = torch.randint(64, 320, fut[:, 50:].shape, device="cuda")
    assert torch.equal(run(fut)[:, :50], base[:, :50])           # 因果：前 50 個位置完全不變
    prev = ids.clone()
    prev[0, :38] = torch.randint(64, 320, (38,), device="cuda")   # 第 0 列前四篇文件（位置 0–37）
    assert torch.equal(run(prev)[0, 38:], base[0, 38:])          # 文件隔離：第五篇文件完全不變
    assert not torch.equal(run(prev)[0, :38], base[0, :38])


def test_training_cpu_vs_gpu_fp32_match(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_trainer import cfgs, make_packed
    from nslm.train.trainer import Trainer
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 20)
    m.update(canon="AC", attn_gate="headwise", value_residual=True, partial_rotary_factor=0.5, nope_every=2)
    t.update(precision="fp32")
    res = {}
    for dev in ("cpu", "cuda"):
        torch.manual_seed(0)
        tr = Trainer(m, d, t, str(tmp_path / f"run_{dev}"), device=dev, log=lambda *_: None)
        res[dev] = tr.train()
    assert abs(res["cpu"]["bpb/all"] - res["cuda"]["bpb/all"]) < 2e-3 * res["cpu"]["bpb/all"], res


@pytest.mark.parametrize("amp", AMP_DTYPES)
def test_fast_paths_forward_deterministic(amp):
    m = _model().cuda().eval()
    ids, seg = _batch()
    with torch.no_grad(), torch.autocast("cuda", dtype=amp):
        a = m.forward_hidden(ids.cuda(), seg.cuda())
        b = m.forward_hidden(ids.cuda(), seg.cuda())
    assert torch.equal(a, b)


@pytest.mark.parametrize("sharp", [1.0, 6.0])
def test_ce_low_precision_grads_match_fp32(sharp):
    """fp16 下預先算好的 CE 梯度不可落入次正規數（T4 曾因此訓練變差）；sharp 放大 logits，模擬訓練後的尖銳分布。"""
    torch.manual_seed(0)
    h0 = torch.randn(2, 2048, 128, device="cuda") * sharp
    w = (torch.randn(32768, 128, device="cuda") * 0.05).requires_grad_()
    lab = torch.randint(0, 32768, (2, 2048), device="cuda")
    out = {}
    for cdt, hdt in ((torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.float16, torch.float16)):
        if cdt == torch.bfloat16 and _SM < 8:
            out[cdt] = None
            continue
        h = h0.detach().clone().to(hdt).requires_grad_()
        w.grad = None
        loss, _, _ = chunked_cross_entropy(h, w, lab, chunk=2048, compute_dtype=cdt)
        (loss * 1024.0).backward()            # 模擬 GradScaler：反向時才乘 scale
        out[cdt] = (h.grad.float() / 1024.0, w.grad.clone() / 1024.0)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
    gh32, gw32 = out[torch.float32]
    for cdt, tol in ((torch.bfloat16, 0.01), (torch.float16, 0.005)):
        if out[cdt] is None:
            continue
        gh, gw = out[cdt]
        assert rel(gh, gh32) < tol and rel(gw, gw32) < tol, (cdt, sharp, rel(gh, gh32), rel(gw, gw32))
