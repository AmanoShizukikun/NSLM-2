"""保證指定字元（教育部常用 4,808 字、日文常用漢字）都是單一 token。

做法：移除 BPE 合併清單尾端（頻率最低）的 N 個合併與其產生的 token，換成讓每個缺字完整合併的規則；
既有 token 的 ID 不變（尾端合併正好對應最大的 ID），總詞表不超過原本大小。
"""

from __future__ import annotations

import copy
import json
from typing import Dict, List, Tuple

from tokenizers import Tokenizer


def _truncate(tj: dict, remove: int) -> dict:
    j = copy.deepcopy(tj)
    if remove <= 0:
        return j
    model = j["model"]
    vocab: Dict[str, int] = model["vocab"]
    top = max(vocab.values())
    drop_ids = set(range(top - remove + 1, top + 1))
    removed = [m for m in model["merges"][-remove:]]
    model["merges"] = model["merges"][:-remove]
    inv = {i: t for t, i in vocab.items()}
    for i in drop_ids:
        vocab.pop(inv[i], None)
    assert all("".join(m) not in vocab or vocab["".join(m)] < top - remove + 1 for m in removed)
    return j


def _plan(tok: Tokenizer, vocab: Dict[str, int], merges_set: set, chars: str) -> Tuple[List[List[str]], List[str], List[str]]:
    new_merges: List[List[str]] = []
    new_tokens: List[str] = []
    seen_tok, seen_merge = set(), set()
    todo = []
    for c in chars:
        pieces = tok.encode(c, add_special_tokens=False).tokens
        if len(pieces) <= 1:
            continue
        todo.append(c)
        while len(pieces) > 1:
            a, b = pieces[0], pieces[1]
            t = a + b
            key = (a, b)
            if key not in merges_set and key not in seen_merge:
                new_merges.append([a, b])
                seen_merge.add(key)
            if t not in vocab and t not in seen_tok:
                new_tokens.append(t)
                seen_tok.add(t)
            pieces = [t] + pieces[2:]
    return new_merges, new_tokens, todo


def ensure_single_tokens(tj: dict, chars: str, max_iter: int = 10) -> Tuple[dict, Dict]:
    remove = 0
    for _ in range(max_iter):
        j = _truncate(tj, remove)
        tok = Tokenizer.from_str(json.dumps(j))
        vocab = j["model"]["vocab"]
        merges_set = {tuple(m) for m in j["model"]["merges"]}
        new_merges, new_tokens, todo = _plan(tok, vocab, merges_set, chars)
        if len(new_tokens) <= remove:
            break
        remove = len(new_tokens)
    start = max(vocab.values()) + 1
    for k, t in enumerate(new_tokens):
        vocab[t] = start + k
    j["model"]["merges"] = j["model"]["merges"] + new_merges
    stats = {"missing_chars": len(todo), "removed_tail_merges": remove, "added_tokens": len(new_tokens),
             "added_merges": len(new_merges), "final_vocab": len(vocab), "free_ids": len(tj["model"]["vocab"]) - len(vocab)}
    return j, stats
