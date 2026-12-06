import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nslm.data.dataset import PackedWindowDataset, SourceSpec
from nslm.train.trainer import Trainer

V, T, EOT = 300, 32, 1


def make_packed(root: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    patterns = [rng.integers(10, V, 7) for _ in range(5)]
    for name, n_shards in (("zh", 3), ("en", 2)):
        d = root / name
        d.mkdir(parents=True)
        for s in range(n_shards):
            toks, offs, tw = [], [0], []
            for _ in range(60):
                doc = np.concatenate([patterns[rng.integers(0, 5)] for _ in range(rng.integers(1, 6))] + [[EOT]])
                toks.append(doc)
                offs.append(offs[-1] + len(doc))
                tw.append(int(rng.integers(0, 4)))
            np.concatenate(toks).astype(np.uint16).tofile(d / f"s{s}.bin")
            np.save(d / f"s{s}.idx.npy", np.array(offs, dtype=np.int64))
            np.save(d / f"s{s}.tw.npy", np.array(tw, dtype=np.uint8))
    vocab = {f"t{i}": i for i in range(V)}
    (root / "tok.json").write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": [{"id": 0}, {"id": 1}]}))


def cfgs(root: Path, steps: int):
    model = dict(vocab_size=V, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                 head_dim=16, intermediate_size=128, engram_layers=[0], engram_table_size=97, engram_head_dim=8)
    data = {"packed_root": str(root), "tokenizer": str(root / "tok.json"), "seq_len": T, "eval_windows": 4,
            "sources": [{"name": "zh", "weight": 0.7}, {"name": "en", "weight": 0.3}]}
    train = {"total_tokens": steps * 2 * T, "tokens_per_step": 2 * T, "micro_batch_rows": 1, "seed": 7,
             "optimizer": {"name": "adamw", "lr": 3e-3, "weight_decay": 0.1}, "schedule": {"warmup_steps": 2},
             "eval_every": 5, "checkpoint_every": 100, "log_every": 1, "keep_last": 2}
    return model, data, train


def test_dataset_windows_and_labels(tmp_path):
    make_packed(tmp_path)
    ds = PackedWindowDataset(str(tmp_path), [SourceSpec("zh", 0.7), SourceSpec("en", 0.3)], T, 40, seed=1)
    item = ds[0]
    seg, lab = item["segment_ids"].numpy(), item["labels"].numpy()
    starts = np.r_[True, seg[1:] != seg[:-1]]
    assert (lab[starts] == -100).all() and (lab[~starts] >= 0).all()
    mix = ds.describe()
    assert mix["zh"] > mix["en"] > 0
    hold = PackedWindowDataset(str(tmp_path), [SourceSpec("zh", 1), SourceSpec("en", 1)], T, 4, split="holdout")
    train_files = {str(ds.shards[int(s)].prefix) for s in ds.index[:, 1]}
    hold_files = {str(hold.shards[int(s)].prefix) for s in hold.index[:, 1]}
    assert len(hold) == 4 and not (train_files & hold_files)
    assert all(Path(f).name == "s0" for f in hold_files)


def test_single_shard_holdout_is_disjoint(tmp_path):
    make_packed(tmp_path)
    for f in (tmp_path / "en").glob("s1.*"):
        f.unlink()
    tr = PackedWindowDataset(str(tmp_path), [SourceSpec("en", 1, max_epochs=1)], T, 10_000, holdout_frac=0.1)
    ho = PackedWindowDataset(str(tmp_path), [SourceSpec("en", 1, max_epochs=1)], T, 10_000, split="holdout", holdout_frac=0.1)
    sh = tr.shards[0]
    tr_end = int(tr.index[:, 2].max()) + T
    ho_start = int(ho.index[:, 2].min())
    assert len(ho) >= 1 and len(tr) > len(ho) and tr_end <= ho_start
    assert ho_start in set(sh.offsets.tolist())


def test_loss_decreases_and_eval(tmp_path):
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 30)
    tr = Trainer(m, d, t, str(tmp_path / "run"), device="cpu", log=lambda *_: None)
    orig = tr.evaluate()
    res = tr.train()
    assert res["bpb/all"] < orig["bpb/all"] * 0.8, (orig, res)
    assert {"bpb/zh", "bpb/en"} <= set(res)
    assert (tmp_path / "run" / "metrics.csv").exists() and list((tmp_path / "run").glob("ckpt-*"))


def test_resume_is_bitwise_identical(tmp_path):
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 8)
    a = Trainer(m, d, t, str(tmp_path / "a"), device="cpu", log=lambda *_: None)
    a.train()
    b1 = Trainer(m, d, t, str(tmp_path / "b"), device="cpu", log=lambda *_: None)
    b1.train(stop_after=4)
    b2 = Trainer(m, d, t, str(tmp_path / "b"), device="cpu", log=lambda *_: None)
    assert b2.resume("auto") and b2.step == 4
    b2.train()
    for (na, pa), (nb, pb) in zip(a.model.named_parameters(), b2.model.named_parameters()):
        assert torch.equal(pa, pb), na
    assert b2.model.lm_head.weight.data_ptr() == b2.model.model.embed_tokens.weight.data_ptr()


def test_muon_optimizer_runs(tmp_path):
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 3)
    t["optimizer"] = {"name": "muon", "lr": 2e-3, "weight_decay": 0.1}
    tr = Trainer(m, d, t, str(tmp_path / "mu"), device="cpu", log=lambda *_: None)
    assert len(tr.opts) == 2
    tr.train()


def test_pause_file_saves_and_resume_matches(tmp_path):
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 8)
    ref = Trainer(m, d, t, str(tmp_path / "ref"), device="cpu", log=lambda *_: None).train()
    (tmp_path / "runs").mkdir()
    a = Trainer(m, d, t, str(tmp_path / "runs" / "a"), device="cpu", log=lambda *_: None)
    (tmp_path / "runs" / "PAUSE").write_text("")
    res = a.train()
    assert res.get("paused") and a.step == 1 and list((tmp_path / "runs" / "a").glob("ckpt-*"))
    (tmp_path / "runs" / "PAUSE").unlink()
    b = Trainer(m, d, t, str(tmp_path / "runs" / "a"), device="cpu", log=lambda *_: None)
    assert b.resume("auto") and b.step == 1
    out = b.train()
    assert "paused" not in out and out["bpb/all"] == ref["bpb/all"]


def test_init_from_inherits_architecture(tmp_path):
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 2)
    base = dict(m, attn_window=8, global_every=2, rope_theta=2500000.0, max_position_embeddings=128)
    pre = Trainer(base, d, t, str(tmp_path / "pre"), device="cpu", log=lambda *_: None)
    pre.train()
    pre.save()
    logs = []
    sft = Trainer(m, d, {**t, "init_from": str(tmp_path / "pre")}, str(tmp_path / "sft"), device="cpu", log=logs.append)
    c = sft.model.config
    assert (c.attn_window, c.global_every, c.rope_theta, c.max_position_embeddings) == (8, 2, 2500000.0, 128)
    assert [l.self_attn.window for l in sft.model.model.layers] == [8, 0]
    assert any("attn_window: 0 → 8" in x and "rope_theta" in x for x in logs)
    run = json.loads((tmp_path / "sft" / "run_config.json").read_text(encoding="utf-8"))
    assert run["model"]["attn_window"] == 8
    sft.resume("auto")
    for (n, p), (_, q) in zip(pre.model.named_parameters(), sft.model.named_parameters()):
        assert torch.equal(p, q), n
    same = Trainer(base, d, {**t, "init_from": str(tmp_path / "pre")}, str(tmp_path / "sft2"), device="cpu", log=logs.append)
    assert same.model.config.attn_window == 8


def test_init_from_old_checkpoint_without_window_fields(tmp_path):
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 2)
    pre = Trainer(m, d, t, str(tmp_path / "pre"), device="cpu", log=lambda *_: None)
    pre.train()
    ck = pre.save()
    cfg = json.loads((ck / "config.json").read_text(encoding="utf-8"))
    for k in ("attn_window", "global_every"):
        cfg.pop(k, None)
    (ck / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    logs = []
    local = dict(m, attn_window=8, global_every=2)
    sft = Trainer(local, d, {**t, "init_from": str(tmp_path / "pre")}, str(tmp_path / "sft"), device="cpu", log=logs.append)
    assert sft.model.config.attn_window == 0
    assert [l.self_attn.window for l in sft.model.model.layers] == [0, 0]
    assert any("attn_window: 8 → 0" in x for x in logs)


def test_resume_refuses_different_architecture(tmp_path):
    make_packed(tmp_path)
    m, d, t = cfgs(tmp_path, 8)
    a = Trainer(m, d, t, str(tmp_path / "run"), device="cpu", log=lambda *_: None)
    a.train(stop_after=2)
    b = Trainer(dict(m, attn_window=8, global_every=2), d, t, str(tmp_path / "run"), device="cpu", log=lambda *_: None)
    with pytest.raises(RuntimeError, match="attn_window"):
        b.resume("auto")
    c = Trainer(m, d, t, str(tmp_path / "run"), device="cpu", log=lambda *_: None)
    assert c.resume("auto") and c.step == 2
