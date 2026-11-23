"""訓練 NS-LM v3 tokenizer（byte-level BPE，Qwen2 切分正則，NFC），並跑第 5.3 節驗收。

用法（倉庫根目錄）：
    python scripts/data/train_tokenizer.py --profile zh3 --out models/tokenizer/bbpe32k-zh3
    python scripts/data/train_tokenizer.py --profile zh --out models/tokenizer/bbpe32k-zh

控制 token 固定在 ID 0–63（`nslm/protocol/special_tokens.py`）。教育部常用 4,808 字與日文常用漢字以
「每字獨立一行、重複多次」的方式加進訓練語料，讓它們都能成為單一 token。
"""

from __future__ import annotations

import argparse
import glob
import os
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nslm.paths import DATA, REPO, RESULTS  # noqa: E402
from nslm.protocol import CONTROL_TOKENS, build_chat_template  # noqa: E402

QWEN2_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
CHARSETS = json.loads((Path(__file__).with_name("charsets.json")).read_text(encoding="utf-8"))
MAX_DOC_CHARS = 6000


@dataclass
class Source:
    name: str
    lang: str
    paths: List[str]
    kind: str            # parquet / jsonl / json
    fields: List[str]    # 依序串接的欄位
    budget: int          # 字元數
    files_cap: int = 0   # 只抽前 N 個隨機檔案（0 = 不限）


def _profile(name: str) -> List[Source]:
    G = os.environ.get("NSLM_DATA_ROOT", "data")      # 原始語料的根目錄（底下是 raw/pretrain、raw/instruct）
    zh = [
        Source("fineweb-zhtw", "zh", sorted(glob.glob(f"{G}/raw/pretrain/fineweb-zhtw/data/*.parquet")), "parquet", ["text"], 90_000_000, 8),
        Source("edu-qa", "zh", sorted(glob.glob(f"{G}/raw/instruct/fineweb-edu-chinese-qa/v2.2-parquet/fineweb-edu-chinese-sft-cleaned-V2.*.parquet")), "parquet",
               ["instruction", "output"], 25_000_000, 6),
        Source("wiki-zh-tw", "zh", sorted(glob.glob(f"{G}/raw/pretrain/wikipedia-zh-tw/*.parquet")), "parquet", ["text"], 20_000_000, 3),
        Source("chat-ns-sft", "zh_chat", sorted(glob.glob(f"{G}/raw/instruct/nslm-legacy/ns-sft/*.json")), "json", ["instruction", "output"], 6_000_000),
        Source("chat-roleplay", "zh_chat", [f"{G}/raw/instruct/role-play-chinese/alpaca_format.json"], "json",
               ["system", "input", "output"], 6_000_000),
        Source("chat-synth", "zh_chat", sorted(glob.glob(f"{G}/raw/instruct/nslm-synth/smoke-*/*.jsonl")), "synth", [], 2_000_000),
    ]
    other = [
        Source("aozora", "ja", [f"{G}/raw/pretrain/aozorabunko/aozorabunko-dedupe-clean.jsonl"], "jsonl", ["text"], 20_000_000),
        Source("tengentoppa", "ja", [f"{G}/raw/instruct/tengentoppa-sft/tengentoppa-sft-v1.json"],
               "jsonarray", ["instruction", "output"], 15_000_000),
        Source("fineweb-edu", "en", [f"{G}/raw/pretrain/fineweb-edu-en/sample/10BT/000_00000.parquet"], "parquet", ["text"], 37_000_000),
    ]
    if name == "zh3":
        return zh + other
    if name == "zh":
        return zh + [Source("fineweb-edu", "en", [f"{G}/raw/pretrain/fineweb-edu-en/sample/10BT/000_00000.parquet"], "parquet",
                            ["text"], 8_000_000)]
    raise ValueError(name)


def _join(rec: dict, fields: List[str]) -> str:
    return "\n".join(str(rec.get(f) or "").strip() for f in fields if rec.get(f))


def _iter_source(src: Source, rng: random.Random) -> Iterator[str]:
    paths = [p for p in src.paths if Path(p).exists()]
    rng.shuffle(paths)
    if src.files_cap:
        paths = paths[:src.files_cap]
    for p in paths:
        if src.kind == "parquet":
            pf = pq.ParquetFile(p)
            groups = list(range(pf.num_row_groups))
            rng.shuffle(groups)
            for g in groups:
                for rec in pf.read_row_group(g, columns=src.fields).to_pylist():
                    yield _join(rec, src.fields)
        elif src.kind == "jsonl":
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if rng.random() < 0.5:
                        yield _join(json.loads(line), src.fields)
        elif src.kind == "json":
            data = json.load(open(p, encoding="utf-8"))
            rng.shuffle(data)
            for rec in data:
                yield _join(rec, src.fields)
        elif src.kind == "jsonarray":  # 巨大 JSON 陣列：隨機 seek 抽樣
            sys.path.insert(0, str(REPO / "scripts" / "data"))
            from tokenizer_bench import sample_json_array
            for rec_text in sample_json_array(Path(p), 40000, rng):
                yield rec_text
            return
        elif src.kind == "synth":
            with open(p, encoding="utf-8") as f:
                for line in f:
                    s = json.loads(line)
                    yield "\n".join(str(m.get("content")) for m in s.get("messages", []) if m.get("role") in ("user", "assistant"))


def build_corpus(profile: str, seed: int) -> tuple:
    rng = random.Random(seed)
    docs: List[str] = []
    stats: Dict[str, Dict[str, int]] = {}
    for src in _profile(profile):
        n_chars = n_docs = 0
        for text in _iter_source(src, rng):
            text = text[:MAX_DOC_CHARS]
            if len(text) < 10:
                continue
            docs.append(text)
            n_chars += len(text)
            n_docs += 1
            if n_chars >= src.budget:
                break
        stats[src.name] = {"lang": src.lang, "chars": n_chars, "docs": n_docs}
        print(f"[corpus] {src.name:14s} {src.lang:7s} {n_chars / 1e6:6.1f}M 字 {n_docs:7d} 篇", flush=True)
    boost = ["\n".join(CHARSETS["zh_common_4808"])] * 30
    if profile == "zh3":
        boost += ["\n".join(CHARSETS["ja_joyo_2136"])] * 15
    docs += boost
    rng.shuffle(docs)
    return docs, stats


def train_tokenizer(docs: List[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN2_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=CONTROL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    return tok


# ----------------------------------------------------------------------------- 驗收
def _holdouts(seed: int) -> Dict[str, List[str]]:
    rng = random.Random(seed + 1)
    G = os.environ.get("NSLM_DATA_ROOT", "data")      # 原始語料的根目錄（底下是 raw/pretrain、raw/instruct）
    out: Dict[str, List[str]] = {}
    fw = sorted(glob.glob(f"{G}/raw/pretrain/fineweb-zhtw/data/*.parquet"))
    out["zh_web"] = [t[:MAX_DOC_CHARS] for t in pq.ParquetFile(fw[-1]).read_row_group(0, columns=["text"]).column("text").to_pylist()[:1500]]
    edu = sorted(glob.glob(f"{G}/raw/instruct/fineweb-edu-chinese-qa/v2.2-parquet/fineweb-edu-chinese-sft-cleaned-V2.2-20.parquet"))
    if edu:
        t = pq.read_table(edu[0], columns=["instruction", "output"]).slice(40000, 1500).to_pylist()
        out["zh_edu"] = [_join(r, ["instruction", "output"]) for r in t]
    ident = [p for p in (str(DATA / "eval/ns-identity-zh-v1.json"),) if Path(p).exists()]
    if ident:
        out["zh_chat"] = [_join(r, ["instruction", "output"]) for r in json.load(open(ident[0], encoding="utf-8"))]
    aoz = []
    with open(f"{G}/raw/pretrain/aozorabunko/aozorabunko-dedupe-clean.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 50 == 7:
                aoz.append(json.loads(line)["text"][:MAX_DOC_CHARS])
            if len(aoz) >= 400:
                break
    out["ja"] = aoz
    out["en"] = [t[:MAX_DOC_CHARS] for t in pq.ParquetFile(f"{G}/raw/pretrain/fineweb-edu-en/sample/10BT/001_00000.parquet").read_row_group(0, columns=["text"]).column("text").to_pylist()[:1000]]
    return out


REFERENCES = {"NS-v2-32k": REPO / "backup/NS-LM-v2.0.0/tokenizers/NS-v2-32k/tokenizer.json",
              "bench-BBPE-tri-32k": RESULTS / "tok_BBPE-tri-32k.json"}
# 相對門檻：在同一份 held-out 上，與參考 tokenizer 中最好的那個相比（字/token 越高越好）
# zh_edu 只要求 0.90×：參考的 bench-BBPE 只用教育問答訓練，是該領域的專門化 tokenizer（2026-11-08 決定，見計畫第 5.1 節）
REL_TARGET = {"zh_web": 0.97, "zh_edu": 0.90, "zh_chat": 0.97, "ja": 0.92, "en": 0.92}


def _cpt(tok: Tokenizer, texts: List[str]) -> float:
    enc = tok.encode_batch(texts, add_special_tokens=False)
    return sum(map(len, texts)) / max(1, sum(len(e.ids) for e in enc))


def acceptance(tok: Tokenizer, profile: str, seed: int) -> Dict:
    refs = {n: Tokenizer.from_file(str(p)) for n, p in REFERENCES.items() if p.exists()}
    res: Dict = {"chars_per_token": {}, "reference_chars_per_token": {n: {} for n in refs}, "checks": {}}
    for name, texts in _holdouts(seed).items():
        if profile == "zh" and name in ("ja", "en"):
            continue
        enc = tok.encode_batch(texts, add_special_tokens=False)
        cpt = sum(map(len, texts)) / max(1, sum(len(e.ids) for e in enc))
        rt = sum(tok.decode(e.ids) == normalizers.NFC().normalize_str(t) for t, e in zip(texts[:300], enc[:300]))
        res["chars_per_token"][name] = round(cpt, 3)
        res["checks"][f"roundtrip_{name}"] = rt == min(300, len(texts))
        ref_vals = {}
        for rn, rt_ in refs.items():
            ref_vals[rn] = round(_cpt(rt_, texts), 3)
            res["reference_chars_per_token"][rn][name] = ref_vals[rn]
        if ref_vals and name in REL_TARGET:
            best = max(ref_vals.values())
            res["checks"][f"cpt_{name}>={REL_TARGET[name]}x_best_ref({best})"] = cpt >= REL_TARGET[name] * best
    res["checks"]["control_ids_0_63"] = all(tok.token_to_id(t) == i for i, t in enumerate(CONTROL_TOKENS))
    missing = [c for c in CHARSETS["zh_common_4808"] if len(tok.encode(c, add_special_tokens=False).ids) != 1]
    res["zh_common_missing"] = "".join(missing)
    res["checks"]["zh_common_4808_single_token"] = not missing
    if profile == "zh3":
        miss_ja = [c for c in CHARSETS["ja_joyo_2136"] if len(tok.encode(c, add_special_tokens=False).ids) != 1]
        res["ja_joyo_missing_count"] = len(miss_ja)
    res["passed"] = all(res["checks"].values())
    return res


def save_hf(tok: Tokenizer, out: Path) -> None:
    from transformers import PreTrainedTokenizerFast
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<|pad|>", eos_token="<|im_end|>",
                                 additional_special_tokens=CONTROL_TOKENS[1:])
    hf.chat_template = build_chat_template(trained_thinking=True, trained_actions=True)
    hf.model_max_length = 4096
    hf.save_pretrained(str(out))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["zh3", "zh"], default="zh3")
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repair-only", action="store_true", help="不重訓，只對 --out 既有的 tokenizer.json 補字並重新驗收")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.repair_only:
        tok = Tokenizer.from_file(str(out / "tokenizer.json"))
        prev = out / "build_info.json"
        stats = json.loads(prev.read_text(encoding="utf-8"))["corpus"] if prev.exists() else {}
    else:
        docs, stats = build_corpus(args.profile, args.seed)
        print(f"[corpus] 共 {sum(map(len, docs)) / 1e6:.1f}M 字，{time.time() - t0:.0f}s", flush=True)
        t1 = time.time()
        tok = train_tokenizer(docs, args.vocab)
        print(f"[train] 完成，詞表 {tok.get_vocab_size()}，{time.time() - t1:.0f}s", flush=True)
    from nslm.tokenizer.coverage import ensure_single_tokens
    chars = CHARSETS["zh_common_4808"] + (CHARSETS["ja_joyo_2136"] if args.profile == "zh3" else "")
    fixed, cov = ensure_single_tokens(json.loads(tok.to_str()), chars)
    tok = Tokenizer.from_str(json.dumps(fixed, ensure_ascii=False))
    print(f"[coverage] {cov}", flush=True)
    tok.save(str(out / "tokenizer.json"))
    save_hf(tok, out)
    acc = acceptance(tok, args.profile, args.seed)
    sha = hashlib.sha256((out / "tokenizer.json").read_bytes()).hexdigest()
    info = {"name": out.name, "profile": args.profile, "vocab_size": tok.get_vocab_size(), "seed": args.seed,
            "sha256": sha, "built": time.strftime("%Y-%m-%d %H:%M"), "algorithm": "byte-level BPE, Qwen2 regex, NFC",
            "control_tokens": "ID 0-63 = nslm/protocol/special_tokens.py", "corpus": stats, "coverage_repair": cov,
            "acceptance": acc}
    (out / "build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(acc, ensure_ascii=False, indent=1))
    print(f"[done] {'通過' if acc['passed'] else '未通過'}驗收；sha256 {sha[:12]}；共 {time.time() - t0:.0f}s")
    return 0 if acc["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
