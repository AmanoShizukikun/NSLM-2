"""訓練用資料集：從 pack.py 的 token shard 切出固定長度視窗，依權重混合來源。

- 視窗在每個 shard 內不重疊地切（長文件自然被切塊，不截斷丟棄）。
- 每個視窗附 segment_ids（同一文件同一 id），模型以此做文件隔離注意力並重設位置。
- labels 在每篇文件的第一個 token 設為 -100：不要求模型從上一篇文件預測下一篇的開頭。
- shard 若有 .mask.npy（SFT），mask 為 0 的位置也設為 -100：只學 assistant 的輸出。
- 取樣順序由 seed 決定且可由 step 編號重現 → 斷點續訓只要記住目前第幾個視窗。
- holdout：每個來源排序後的「前」holdout_shards 個 shard（之後加檔只會排在後面，holdout 不變、跨次 bpb 可比）；
  只有單一 shard 的來源（青空文庫、tengentoppa）改取該 shard 尾端 holdout_frac 的視窗，切點對齊文件邊界。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SourceSpec:
    name: str
    weight: float
    max_epochs: float = 4.0
    min_tw: Optional[int] = None   # 只取起點文件台灣分數 ≥ min_tw 的視窗（decay 階段用）
    root: Optional[str] = None     # 這個來源的 shard 根目錄（預設用資料集的 root；SFT 混預訓練回放時用）


class _Shard:
    def __init__(self, prefix: Path):
        self.prefix = prefix
        self.tokens = np.memmap(str(prefix) + ".bin", dtype=np.uint16, mode="r")
        self.offsets = np.load(str(prefix) + ".idx.npy")
        self.tw = np.load(str(prefix) + ".tw.npy")
        mp = Path(str(prefix) + ".mask.npy")
        self.mask = np.load(str(mp), mmap_mode="r") if mp.exists() else None  # SFT：1＝計 loss


class PackedWindowDataset(Dataset):
    def __init__(self, root: str, sources: List[SourceSpec], seq_len: int, total_windows: int, seed: int = 0,
                 holdout_shards: int = 1, split: str = "train", holdout_frac: float = 0.02):
        self.root, self.T, self.seed = Path(root), seq_len, seed
        self.shards: List[_Shard] = []
        per_source: List[np.ndarray] = []
        self.source_names = []
        for si, spec in enumerate(sources):
            src_dir = (Path(spec.root) if spec.root else self.root) / spec.name
            prefixes = sorted(p.with_suffix("") for p in src_dir.glob("*.bin"))
            prefixes = [Path(str(p)) for p in prefixes]
            if not prefixes:
                raise FileNotFoundError(f"找不到來源 {spec.name} 的 shard：{src_dir}")
            single = len(prefixes) <= holdout_shards
            if single:
                chosen = prefixes
            else:
                chosen = prefixes[:holdout_shards] if split == "holdout" else prefixes[holdout_shards:]
            wins = []
            for p in chosen:
                sh = _Shard(p)
                sid = len(self.shards)
                self.shards.append(sh)
                starts = self._starts(sh, seq_len, split if single else "all", holdout_frac)
                if len(starts) == 0:
                    continue
                if spec.min_tw is not None and len(sh.tw):
                    doc = np.searchsorted(sh.offsets, starts, side="right") - 1
                    starts = starts[sh.tw[np.clip(doc, 0, len(sh.tw) - 1)] >= spec.min_tw]
                wins.append(np.stack([np.full(len(starts), sid, np.int64), starts], 1))
            per_source.append(np.concatenate(wins) if wins else np.zeros((0, 2), np.int64))
            self.source_names.append(spec.name)
        self.index = self._schedule(sources, per_source, total_windows)

    @staticmethod
    def _starts(sh: "_Shard", T: int, part: str, frac: float) -> np.ndarray:
        """不重疊視窗起點；part="train"／"holdout" 時把單一 shard 依文件邊界切成兩段。"""
        n_tok = len(sh.tokens)
        if part == "all":
            return np.arange(0, n_tok - T, T, dtype=np.int64)
        n = (n_tok - 1) // T
        n_hold = max(1, int(n * frac)) if n >= 2 else 0
        cut = (n - n_hold) * T
        if part == "train":
            return np.arange(0, cut - T + 1, T, dtype=np.int64)
        j = int(np.searchsorted(sh.offsets, cut, side="left"))
        lo = int(sh.offsets[j]) if j < len(sh.offsets) and sh.offsets[j] < n_tok - T else cut
        return np.arange(lo, n_tok - T, T, dtype=np.int64)

    def _schedule(self, sources: List[SourceSpec], per_source: List[np.ndarray], total: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        w = np.array([s.weight for s in sources], dtype=np.float64)
        w = w / w.sum()
        want = np.floor(w * total).astype(np.int64)
        streams = []
        for si, (spec, wins) in enumerate(zip(sources, per_source)):
            if len(wins) == 0:
                continue
            cap = int(len(wins) * spec.max_epochs)
            n = min(int(want[si]), cap)
            reps = []
            while sum(len(r) for r in reps) < n:
                reps.append(wins[rng.permutation(len(wins))])
            s = np.concatenate(reps)[:n] if reps else wins[:0]
            streams.append(np.concatenate([np.full((len(s), 1), si, np.int64), s], 1))
        allw = np.concatenate(streams) if streams else np.zeros((0, 3), np.int64)
        return allw[rng.permutation(len(allw))]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        _, sid, start = (int(x) for x in self.index[i])
        sh = self.shards[sid]
        ids = np.asarray(sh.tokens[start:start + self.T], dtype=np.int64)
        doc = np.searchsorted(sh.offsets, np.arange(start, start + self.T), side="right") - 1
        seg = (doc - doc[0] + 1).astype(np.int64)
        labels = ids.copy()
        first = np.ones(self.T, dtype=bool)
        first[1:] = seg[1:] != seg[:-1]
        labels[first] = -100
        if sh.mask is not None:
            labels[np.asarray(sh.mask[start:start + self.T]) == 0] = -100
        return {"input_ids": torch.from_numpy(ids), "labels": torch.from_numpy(labels),
                "segment_ids": torch.from_numpy(seg)}

    def describe(self) -> Dict:
        counts = np.bincount(self.index[:, 0], minlength=len(self.source_names)) if len(self.index) else []
        return {n: int(c) for n, c in zip(self.source_names, counts)}


def token_byte_lengths(tokenizer_json: str) -> np.ndarray:
    """每個 token 的 UTF-8 位元組數（byte-level BPE 的 token 字串每個字元對應 1 byte；控制 token 計 0），算 bpb 用。"""
    vocab = json.load(open(tokenizer_json, encoding="utf-8"))
    v = vocab["model"]["vocab"]
    out = np.zeros(max(v.values()) + 1, dtype=np.int32)
    for tok, i in v.items():
        out[i] = len(tok)
    for a in vocab.get("added_tokens", []):
        out[a["id"]] = 0
    return out
