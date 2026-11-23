"""預訓練資料管線：多行程讀來源 → 清理 → 斷詞 → 寫成 uint16 token shard（含文件邊界與台灣分數）。

用法（倉庫根目錄）：
    python scripts/data/pack_pretrain.py --config pretrain_zh3 --workers 12

輸出（每個來源一個資料夾）：
    <out>/<source>/<shard>.bin       uint16 token 串（每篇文件後接 <|endoftext|>）
    <out>/<source>/<shard>.idx.npy   int64 [n_docs+1] 文件起點（token 位移）
    <out>/<source>/<shard>.tw.npy    uint8 [n_docs] 台灣分數 0–3（非中文來源為 255）
    <out>/<source>/<shard>.json      統計：篇數、token 數、拒收原因、在地化與 PII 次數
    <out>/manifest.json              全部來源彙整（可重跑：已完成的 shard 會略過）
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nslm.paths import config_path, repo_path  # noqa: E402

_TOK = None


def _tokenizer(path: str):
    global _TOK
    if _TOK is None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(path)
    return _TOK


def _iter_records(path: str, kind: str, fields: List[str], url_field: str, where: Dict | None = None) -> Iterator[Tuple[str, str]]:
    """where（只有 parquet）：{欄位: 值}，整列都要相等才收，例如 {top: true}（score_corpus 分出的頂級好資料）。"""
    if kind == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        where = where or {}
        cols = list(dict.fromkeys(fields + ([url_field.split(".")[0]] if url_field else []) + list(where)))
        for g in range(pf.num_row_groups):
            for rec in pf.read_row_group(g, columns=cols).to_pylist():
                if any(rec.get(k) != v for k, v in where.items()):
                    continue
                text = "\n".join(str(rec.get(f) or "").strip() for f in fields if rec.get(f))
                url = ""
                if url_field:
                    head, _, tail = url_field.partition(".")
                    v = rec.get(head)
                    url = (v or {}).get(tail, "") if tail else (v or "")
                yield text, url
    elif kind == "jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                yield "\n".join(str(rec.get(fl) or "").strip() for fl in fields if rec.get(fl)), ""
    elif kind == "jsonarray":
        data = json.load(open(path, encoding="utf-8"))
        for rec in data:
            yield "\n".join(str(rec.get(fl) or "").strip() for fl in fields if rec.get(fl)), ""
    else:
        raise ValueError(kind)


def process_file(job: Dict) -> Dict:
    """工作者：處理一個來源檔，寫出一個 shard。"""
    from nslm.data.clean import process, tw_bucket
    out = Path(job["out_prefix"])
    if Path(str(out) + ".json").exists():
        return json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    tok = _tokenizer(job["tokenizer"])
    eot = tok.token_to_id("<|endoftext|>")
    lang = job["lang"]
    seen = set()
    texts, tw = [], []
    stats = Counter()
    t0 = time.time()
    min_chars = int(job.get("min_chars") or 0)
    for text, url in _iter_records(job["path"], job["kind"], job["fields"], job.get("url_field", ""), job.get("where")):
        stats["read"] += 1
        if min_chars and len(text) < min_chars:                 # 長文件來源（長上下文階段）：短的不收
            stats["skip:short"] += 1
            continue
        clean, info = process(text, lang, url, job.get("localize", "auto"))
        if clean is None:
            stats["reject:" + info.get("reject", "?")] += 1
            continue
        h = hashlib.blake2b(clean.encode("utf-8"), digest_size=12).digest()
        if h in seen:
            stats["reject:exact_dup"] += 1
            continue
        seen.add(h)
        stats["localized"] += info.get("localized", 0)
        stats["pii"] += info.get("pii", 0)
        texts.append(clean)
        tw.append(tw_bucket(info) if lang.startswith("zh") else 255)
    ids_all, offsets = [], [0]
    for i in range(0, len(texts), 1024):
        for enc in tok.encode_batch(texts[i:i + 1024], add_special_tokens=False):
            ids = enc.ids
            ids.append(eot)
            ids_all.append(np.asarray(ids, dtype=np.uint16))
            offsets.append(offsets[-1] + len(ids))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".bin.tmp")
    (np.concatenate(ids_all) if ids_all else np.zeros(0, np.uint16)).tofile(tmp)
    np.save(str(out) + ".idx.npy", np.asarray(offsets, dtype=np.int64))
    np.save(str(out) + ".tw.npy", np.asarray(tw, dtype=np.uint8))
    tmp.replace(str(out) + ".bin")
    meta = {"source": job["source"], "path": job["path"], "docs": len(texts), "tokens": int(offsets[-1]),
            "chars": int(sum(map(len, texts))), "seconds": round(time.time() - t0, 1), "stats": dict(stats),
            "tw_hist": dict(Counter(tw))}
    Path(str(out) + ".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=None, help="只處理這些來源")
    ap.add_argument("--limit-files", type=int, default=0, help="每個來源最多處理幾個檔（試跑用）")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(config_path("data", args.config), encoding="utf-8"))
    out_root = repo_path(cfg["out"])
    tokenizer = str(repo_path(cfg["tokenizer"]).resolve())
    jobs = []
    for src in cfg["sources"]:
        if args.only and src["name"] not in args.only:
            continue
        files = sorted(set(p for pat in src["paths"] for p in glob.glob(str(repo_path(pat)))))
        if src.get("exclude"):                                  # 檔名（不含副檔名）在這裡的不收，例如 v1 的 holdout 對應檔
            files = [f for f in files if Path(f).stem not in set(src["exclude"])]
        if src.get("max_files"):
            files = files[:int(src["max_files"])]
        if args.limit_files:
            files = files[:args.limit_files]
        for f in files:
            stem = Path(f).stem.replace(".", "_")
            jobs.append({"source": src["name"], "path": f, "kind": src["kind"], "fields": src["fields"],
                         "url_field": src.get("url_field", ""), "lang": src["lang"], "localize": src.get("localize", "auto"),
                         "where": src.get("where"), "min_chars": src.get("min_chars"),
                         "tokenizer": tokenizer, "out_prefix": str(out_root / src["name"] / stem)})
    jobs.sort(key=lambda j: -os.path.getsize(j["path"]))  # 大檔先跑，避免最後只剩一兩個大檔拖尾
    print(f"[pack] {len(jobs)} 個檔案、{args.workers} 個行程 → {out_root}", flush=True)
    t0 = time.time()
    metas = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_file, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                m = fut.result()
                metas.append(m)
                print(f"[{i}/{len(jobs)}] {j['source']} {Path(j['path']).name}: {m['docs']} 篇 {m['tokens'] / 1e6:.1f}M token "
                      f"({m['seconds']}s)；經過 {(time.time() - t0) / 60:.1f} 分", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(jobs)}] 失敗 {j['path']}: {type(e).__name__}: {e}", flush=True)
    summary: Dict[str, Dict] = {}
    for m in metas:
        s = summary.setdefault(m["source"], {"files": 0, "docs": 0, "tokens": 0, "chars": 0, "stats": Counter(), "tw_hist": Counter()})
        s["files"] += 1
        s["docs"] += m["docs"]
        s["tokens"] += m["tokens"]
        s["chars"] += m["chars"]
        s["stats"].update(m["stats"])
        s["tw_hist"].update({int(k): v for k, v in m["tw_hist"].items()})
    for s in summary.values():
        s["stats"], s["tw_hist"] = dict(s["stats"]), dict(s["tw_hist"])
    manifest = {"config": args.config, "tokenizer": tokenizer, "built": time.strftime("%Y-%m-%d %H:%M"),
                "sources": summary, "total_tokens": sum(s["tokens"] for s in summary.values())}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {"docs": v["docs"], "tokens_M": round(v["tokens"] / 1e6, 1)} for k, v in summary.items()},
                     ensure_ascii=False, indent=1))
    print(f"[pack] 完成，共 {manifest['total_tokens'] / 1e9:.2f}B token，{(time.time() - t0) / 60:.1f} 分")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
