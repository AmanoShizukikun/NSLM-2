"""取樣：溫度、top-k、top-p、重複懲罰，以及協定要求的禁用 token（關閉的通道在取樣層就不可能出現）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


@dataclass
class GenConfig:
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.05
    repetition_window: int = 64
    max_think_tokens: int = 96
    seed: Optional[int] = None


def sample_next(logits: np.ndarray, rng: np.random.Generator, cfg: GenConfig, recent: Iterable[int] = (),
                banned: Iterable[int] = (), allowed: Optional[np.ndarray] = None) -> int:
    """allowed：布林遮罩 [vocab]（nslm.runtime.fsm 的受限解碼）；不在遮罩裡的 token 機率歸零。"""
    x = np.asarray(logits, dtype=np.float64).copy()
    banned = list(banned)
    if banned:
        x[banned] = -np.inf
    if allowed is not None:
        x[~allowed] = -np.inf
    recent = np.unique(np.fromiter(recent, dtype=np.int64)) if recent else np.empty(0, dtype=np.int64)
    if cfg.repetition_penalty != 1.0 and recent.size:
        v = x[recent]
        x[recent] = np.where(v > 0, v / cfg.repetition_penalty, v * cfg.repetition_penalty)
    if cfg.temperature <= 0:
        return int(np.argmax(x))
    x /= cfg.temperature
    if 0 < cfg.top_k < x.size:
        kth = np.partition(x, -cfg.top_k)[-cfg.top_k]
        x[x < kth] = -np.inf
    x -= x.max()
    p = np.exp(x)
    p /= p.sum()
    if cfg.top_p < 1.0:
        order = np.argsort(-p)
        keep = np.cumsum(p[order]) - p[order] < cfg.top_p      # 至少保留機率最高的一個
        q = np.zeros_like(p)
        q[order[keep]] = p[order[keep]]
        p = q / q.sum()
    return int(rng.choice(p.size, p=p))
