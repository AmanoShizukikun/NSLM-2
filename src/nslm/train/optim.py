"""優化器分組與 WSD 學習率排程。

分組規則：
- 不做 weight decay：RMSNorm 權重、token embedding（tied 時也是 LM head）、Engram 查表、Canon 卷積核、value residual λ。
- Muon（選配）：只處理隱藏層的 2D 矩陣（attention、MLP、閘門、Engram 投影）；其餘參數一律 AdamW。
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

NO_DECAY_KEYS = ("norm", "embed_tokens", "engram.table", "canon", "conv.weight", "v_lambda", "inv_freq")


def param_groups(model: torch.nn.Module, weight_decay: float, use_muon: bool) -> Tuple[List[Dict], List[Dict]]:
    """回傳（AdamW 分組、Muon 分組）。"""
    decay, no_decay, muon = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in NO_DECAY_KEYS):
            no_decay.append(p)
        elif use_muon and p.ndim == 2:
            muon.append(p)
        else:
            decay.append(p)
    adamw = [g for g in ({"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}) if g["params"]]
    mu = [{"params": muon, "weight_decay": weight_decay}] if muon else []
    return adamw, mu


def build_optimizers(model: torch.nn.Module, cfg: Dict) -> List[torch.optim.Optimizer]:
    name = cfg.get("name", "adamw")
    lr, wd = float(cfg["lr"]), float(cfg.get("weight_decay", 0.1))
    adamw_groups, muon_groups = param_groups(model, wd, use_muon=(name == "muon"))
    fused = torch.cuda.is_available() and next(model.parameters()).is_cuda
    opts: List[torch.optim.Optimizer] = [torch.optim.AdamW(adamw_groups, lr=lr, betas=tuple(cfg.get("betas", (0.9, 0.95))),
                                                           eps=float(cfg.get("eps", 1e-8)), fused=fused)]
    if muon_groups:
        opts.append(torch.optim.Muon(muon_groups, lr=float(cfg.get("muon_lr", lr)), weight_decay=wd,
                                     momentum=float(cfg.get("momentum", 0.95)),
                                     adjust_lr_fn=cfg.get("adjust_lr_fn", "match_rms_adamw")))
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts


def wsd_multiplier(step: int, total: int, warmup: int, decay_frac: float, min_ratio: float = 0.0,
                   shape: str = "linear") -> float:
    """Warmup–Stable–Decay：線性暖身 → 平台 → 最後 decay_frac 降到 min_ratio（linear 或 1-sqrt）。"""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    frac = min(1.0, (step - decay_start) / max(1, total - decay_start))
    if shape == "sqrt":
        f = 1 - math.sqrt(frac)
    else:
        f = 1 - frac
    return min_ratio + (1 - min_ratio) * f


def set_lr(opts: List[torch.optim.Optimizer], mult: float) -> float:
    lr = 0.0
    for o in opts:
        for g in o.param_groups:
            g["lr"] = g["base_lr"] * mult
            lr = g["lr"]
    return lr
