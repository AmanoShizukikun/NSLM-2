import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_trainer import cfgs, make_packed

from nslm.train.trainer import Trainer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


def _cfg(root, steps, **train):
    m, d, t = cfgs(root, steps)
    t.update(precision="fp16", **train)
    return m, d, t


def test_fp16_overflow_skips_and_loss_drops(tmp_path):
    make_packed(tmp_path)
    m, d, t = _cfg(tmp_path, 30, fp16_init_scale=2.0 ** 24)
    logs = []
    tr = Trainer(m, d, t, str(tmp_path / "run"), device="cuda", log=logs.append)
    assert tr.scaler.is_enabled() and tr.amp_dtype == torch.float16
    before = tr.evaluate()
    res = tr.train()
    over = [x for x in logs if str(x).startswith("[amp]")]
    assert over and tr.overflow_steps >= len(over) and tr.scaler.get_scale() < 2.0 ** 24
    assert res["bpb/all"] < before["bpb/all"] * 0.9, (before, res)


def test_fp16_resume_restores_scaler(tmp_path):
    make_packed(tmp_path)
    m, d, t = _cfg(tmp_path, 8)
    a = Trainer(m, d, t, str(tmp_path / "a"), device="cuda", log=lambda *_: None)
    a.train(stop_after=4)
    scale_at_4 = a.scaler.get_scale()
    b = Trainer(m, d, t, str(tmp_path / "a"), device="cuda", log=lambda *_: None)
    assert b.resume("auto") and b.step == 4 and b.scaler.get_scale() == scale_at_4
    rb = b.train()
    c = Trainer(m, d, t, str(tmp_path / "c"), device="cuda", log=lambda *_: None)
    rc = c.train()
    assert abs(rb["bpb/all"] - rc["bpb/all"]) < 1e-3, (rb, rc)
