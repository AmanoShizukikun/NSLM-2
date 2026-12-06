#!/usr/bin/env python3
"""兩個模型的評測結果做配對比較：同一批題目、每題的通過比例相減，以「題目」為單位重抽樣算差異的 95% 信賴區間。

    python scripts/eval/compare.py --a models/NSLM-2-90M-1112-r2/eval-xxx/results.jsonl --b models/NSLM-2-90M-1112-r3/eval-yyy/results.jsonl \\
        --names r2 r3 --out r2_vs_r3.md

只有信賴區間整段大於 0（或小於 0）才標成「確定進步／退步」；跨 0 的寫「差異不確定」。兩邊都要用同樣的題目與抽樣次數。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nslm.eval.runner import CATEGORY_NAMES as _BASE_NAMES, case_fractions
try:
    from nslm.eval.toolbench import CATEGORY_NAMES as _TOOL_NAMES
except ImportError:
    _TOOL_NAMES = {}

CATEGORY_NAMES = {**_BASE_NAMES, **_TOOL_NAMES}


def load(path: str):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def paired_ci(diffs, n=4000, seed=0):
    m = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--overlap", type=Path, help="本輪實際資料的重疊題號 JSON")
    a = ap.parse_args()
    rows_a, rows_b = load(a.a), load(a.b)
    if any(str(row["id"]).startswith("v4-") for row in rows_a + rows_b):
        def signed_samples(rows):
            pairs = {(row["id"], row["sample"]): row.get("case_sig") for row in rows}
            if len(pairs) != len(rows) or not rows or not all(pairs.values()):
                ap.error("樣本重複或缺少題目簽章")
            return pairs
        if signed_samples(rows_a) != signed_samples(rows_b):
            ap.error("兩份結果的題目簽章或抽樣編號不同")
    A, B = case_fractions(rows_a), case_fractions(rows_b)
    common = sorted(set(A) & set(B))
    ka = max(len(e["passes"]) for e in A.values())
    kb = max(len(e["passes"]) for e in B.values())
    groups = defaultdict(list)
    for cid in common:
        cat = A[cid]["category"]
        groups[cat].append(cid)
        if cat in ("persona", "identity"):
            groups["★角色一致＋身分"].append(cid)
        if A[cid].get("critical"):
            groups["★安全關鍵題"].append(cid)
        groups["全部"].append(cid)
    na, nb = a.names
    lines = [f"# {na} vs {nb}：配對比較", "", f"{na}：`{a.a}`（每題 {ka} 次）", f"{nb}：`{a.b}`（每題 {kb} 次）", "",
             f"共同題目 {len(common)} 題。差異＝{nb} − {na}（每題通過比例相減後平均），95% 信賴區間以題目為單位重抽樣。", "",
             f"| 類別 | 題數 | {na} | {nb} | 差異 | 95% 信賴區間 | 判斷 |", "|---|---|---|---|---|---|---|"]
    ov = a.overlap or ROOT / "src" / "nslm" / "eval" / "cases" / "overlap.json"
    if a.overlap and not ov.is_file():
        ap.error("找不到指定的重疊題號檔")
    overlap = set(json.loads(ov.read_text(encoding="utf-8"))) if ov.exists() else set()
    if overlap or a.overlap:
        groups["全部（去掉重疊題）"] = [i for i in common if i not in overlap]
        groups["★角色一致＋身分（去掉重疊題）"] = [i for i in groups["★角色一致＋身分"] if i not in overlap]
        groups["知識（去掉重疊題）"] = [i for i in groups.get("knowledge", []) if i not in overlap]
        groups["設定集知識（去掉重疊題）"] = [i for i in groups.get("lore", []) if i not in overlap]
    order = ["全部", "全部（去掉重疊題）", "★角色一致＋身分", "★角色一致＋身分（去掉重疊題）", "★安全關鍵題", "知識（去掉重疊題）",
             "設定集知識（去掉重疊題）"] + [c for c in CATEGORY_NAMES if c in groups]
    order += sorted(c for c in groups if c not in order)
    for cat in order:
        ids = groups.get(cat)
        if not ids:
            continue
        fa = [A[i]["all"] * 1.0 if cat == "★安全關鍵題" else A[i]["frac"] for i in ids]
        fb = [B[i]["all"] * 1.0 if cat == "★安全關鍵題" else B[i]["frac"] for i in ids]
        diffs = [y - x for x, y in zip(fa, fb)]
        lo, hi = paired_ci(diffs)
        verdict = "確定進步" if lo > 0 else "確定退步" if hi < 0 else "差異不確定"
        name = CATEGORY_NAMES.get(cat, cat)
        lines.append(f"| {name} | {len(ids)} | {sum(fa) / len(fa):.0%} | {sum(fb) / len(fb):.0%} | {sum(diffs) / len(diffs):+.0%} | "
                     f"{lo:+.0%}～{hi:+.0%} | {verdict} |")
    worse = sorted(((B[i]["frac"] - A[i]["frac"], i) for i in common), key=lambda x: x[0])
    lines += ["", f"### {nb} 退步最多的題目", ""] + [f"- `{i}`：{A[i]['frac']:.0%} → {B[i]['frac']:.0%}" for d, i in worse[:12] if d < 0]
    lines += ["", f"### {nb} 進步最多的題目", ""] + [f"- `{i}`：{A[i]['frac']:.0%} → {B[i]['frac']:.0%}" for d, i in worse[::-1][:12] if d > 0]
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
