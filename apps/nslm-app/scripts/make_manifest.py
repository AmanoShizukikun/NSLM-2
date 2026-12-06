#!/usr/bin/env python3
"""產生應用程式「模型下載」頁用的清單（manifest.json）：列出每個模型的檔案、大小、SHA-256，以及在各個來源的路徑。

    python apps/nslm-app/scripts/make_manifest.py --out manifest.json \
        --github https://github.com/<擁有者>/<倉庫>/releases/download \
        --huggingface https://huggingface.co/<擁有者>/<倉庫>/resolve/main \
        --model models/NSLM-2-90M-1112-r4/onnx-int8 --title "NSLM-2-90M r4" --description "繁中 9 千萬參數，int8"

    python apps/nslm-app/scripts/make_manifest.py --out apps/nslm-app/crates/nslm-core/data/models.json \
        --model <下載下來的 Hugging Face 倉庫> --id NSLM-2-90M-Base --hf-repo <擁有者>/NSLM-2-90M-Base \
        --title "NSLM-2-90M Base" --license apache-2.0

每個 --model 是一個 ONNX 匯出的資料夾（scripts/deploy/export_onnx.py 的輸出；資料夾叫 onnx-int8 時模型名稱用上一層的）、
一個 PyTorch 模型資料夾（config.json、model.safetensors、tokenizer.json，例如 Hugging Face 上的倉庫），
或一個 GGUF 資料夾（config.json、tokenizer.json 和 .gguf 檔；有好幾個 .gguf 時只列應用程式會載入的那個，順序是 Q8_0、F16、BF16）。
--title／--description／--license／--id／--hf-repo 依序對應前面的 --model；--id 空白就用資料夾名稱。

各來源的路徑規則（上傳時照這個放）：
- GitHub Releases：一個模型一個 release，tag＝模型名稱，檔名不變 → `<模型名稱>/<檔名>`
- Hugging Face：倉庫裡 `<模型名稱>/<檔名>`
- 有 --hf-repo 的模型：一個模型一個 Hugging Face 倉庫，檔案在倉庫最上層 → `<擁有者>/<倉庫>/resolve/main/<檔名>`，
  這時 Hugging Face 的基底網址是 https://huggingface.co（不能和 --huggingface 一起用），也不列 GitHub 的路徑。
decode.onnx 與它的 .data 標成選配（手機不下載：比較快，但多佔 150 MB 的空間與記憶體）。

應用程式內建的清單在 apps/nslm-app/crates/nslm-core/data/models.json（沒有設定清單網址時用它）。
公開權重不收 NC 授權或 GPT 產生的資料訓練的模型（專案規則）：要放哪個模型由維護者決定，這支程式只算雜湊。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

REQUIRED = ("ns_export.json", "model.onnx", "tokenizer.json")
SAFETENSORS_REQUIRED = ("config.json", "model.safetensors", "tokenizer.json")
OPTIONAL = ("decode.onnx", "decode.onnx.data")
KEEP = (".onnx", ".onnx.data", ".json", ".jinja")
SAFETENSORS_KEEP = (".safetensors", ".json", ".jinja")
GGUF_REQUIRED = ("config.json", "tokenizer.json")
GGUF_KEEP = (".json", ".jinja")
GGUF_PREFERENCE = ("-Q8_0.gguf", "-F16.gguf", "-BF16.gguf", "model.gguf")
MODEL_TYPE = "nslm"
HF_HOST = "https://huggingface.co"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def folder_name(folder: Path) -> str:
    if folder.name == "onnx-int8":
        return folder.parent.name
    return f"{folder.parent.name}-{folder.name[5:]}" if folder.name.startswith("onnx-") else folder.name


def has_all(folder: Path, names: tuple[str, ...]) -> bool:
    return all((folder / n).is_file() for n in names)


def onnx_ctx(folder: Path) -> int:
    meta = json.loads((folder / "ns_export.json").read_text(encoding="utf-8"))
    if meta.get("kv") != "shared":
        raise SystemExit(f"{folder} 的 KV 格式是 {meta.get('kv')}；應用程式只支援 shared")
    dec = meta.get("decode") or {}
    return int(dec.get("max_len") or min(2048, int(meta.get("max_position_embeddings") or 2048)))


def gguf_pick(folder: Path) -> Path | None:
    found = sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(".gguf"))
    for suffix in GGUF_PREFERENCE:
        for p in found:
            if p.name.endswith(suffix):
                return p
    return found[0] if found else None


def safetensors_ctx(folder: Path) -> int:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != MODEL_TYPE:
        raise SystemExit(f"{folder}/config.json 的 model_type 是 {config.get('model_type')!r}，應用程式只認得 {MODEL_TYPE}")
    return int(config.get("max_position_embeddings") or 4096)


def model_entry(folder: Path, title: str, description: str, license_: str, model_id: str, hf_repo: str) -> dict:
    name = model_id or folder_name(folder)
    gguf = None
    if has_all(folder, REQUIRED):
        n_ctx, keep = onnx_ctx(folder), KEEP
    elif has_all(folder, SAFETENSORS_REQUIRED):
        n_ctx, keep = safetensors_ctx(folder), SAFETENSORS_KEEP
    elif has_all(folder, GGUF_REQUIRED) and (gguf := gguf_pick(folder)):
        n_ctx, keep = safetensors_ctx(folder), GGUF_KEEP
    else:
        raise SystemExit(f"{folder} 不是 ONNX 匯出（{'、'.join(REQUIRED)}）、PyTorch 模型（{'、'.join(SAFETENSORS_REQUIRED)}）"
                         f"也不是 GGUF（{'、'.join(GGUF_REQUIRED)}＋.gguf）")
    caps = {}
    if (folder / "capabilities.json").is_file():
        caps = json.loads((folder / "capabilities.json").read_text(encoding="utf-8"))
    files = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or not (p.name.endswith(keep) or p == gguf):
            continue
        entry = {"name": p.name, "size": p.stat().st_size, "sha256": sha256(p)}
        if hf_repo:
            entry["huggingface"] = f"{hf_repo}/resolve/main/{p.name}"
        else:
            entry["github"] = entry["huggingface"] = f"{name}/{p.name}"
        if p.name in OPTIONAL:
            entry["optional"] = True
        files.append(entry)
        print(f"  {name}/{p.name}  {p.stat().st_size / 1e6:8.1f} MB  {entry['sha256'][:16]}…", file=sys.stderr)
    return {"id": name, "title": title or name, "description": description, "license": license_,
            "n_ctx": n_ctx, "think_effort": bool(caps.get("think_effort")), "files": files}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="ONNX 匯出、PyTorch 模型或 GGUF 的資料夾（可以給多次）")
    ap.add_argument("--title", action="append", default=[])
    ap.add_argument("--description", action="append", default=[])
    ap.add_argument("--license", action="append", default=[])
    ap.add_argument("--id", action="append", default=[], help="模型名稱（空白＝用資料夾名稱）")
    ap.add_argument("--hf-repo", action="append", default=[], help="這個模型自己的 Hugging Face 倉庫（<擁有者>/<倉庫>）")
    ap.add_argument("--github", default="", help="GitHub Releases 的基底網址（…/releases/download）")
    ap.add_argument("--huggingface", default="", help="Hugging Face 的基底網址（…/resolve/main）")
    ap.add_argument("--out", default="manifest.json")
    a = ap.parse_args()
    if any(a.hf_repo) and a.huggingface:
        raise SystemExit("--hf-repo 的模型用 https://huggingface.co 當基底網址，不能再給 --huggingface")
    pick = lambda xs, i: xs[i] if i < len(xs) else ""
    models = [model_entry(Path(m), pick(a.title, i), pick(a.description, i), pick(a.license, i), pick(a.id, i), pick(a.hf_repo, i))
              for i, m in enumerate(a.model)]
    hf_base = HF_HOST if any(a.hf_repo) else a.huggingface
    sources = {k: v.rstrip("/") for k, v in (("github", a.github), ("huggingface", hf_base)) if v}
    manifest = {"format": "nslm-models/1", "updated": date.today().isoformat(), "sources": sources, "models": models}
    Path(a.out).write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{a.out}：{len(models)} 個模型", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
