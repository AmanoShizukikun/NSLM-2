from __future__ import annotations

from pathlib import Path
from typing import List, Union

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
CONFIGS = REPO / "configs"
DATA = REPO / "data"
MODELS = REPO / "models"
TOKENIZER = MODELS / "tokenizer" / "bbpe32k-zh3"
DOCS = REPO / "docs"
RESULTS = DOCS / "results"

PathLike = Union[str, Path]


LEGACY_PREFIXES = {"artifacts/tokenizer/": "models/tokenizer/"}


def repo_path(p: PathLike) -> Path:
    p = Path(p)
    if p.is_absolute():
        return p
    s = p.as_posix()
    for old, new in LEGACY_PREFIXES.items():
        if s.startswith(old) and not (REPO / p).exists():
            return REPO / (new + s[len(old):])
    return REPO / p


def available_configs(kind: str) -> List[str]:
    return sorted(f.stem for f in (CONFIGS / kind).glob("*.yaml"))


CONFIG_ALIASES = {"model": {"ns-edge-s": "nslm-2-90m", "nslm-2-90m-v3": "nslm-2-90m"}}


def config_path(kind: str, name: PathLike) -> Path:
    p = Path(CONFIG_ALIASES.get(kind, {}).get(str(name), name))
    for cand in (p, REPO / p, CONFIGS / kind / p, CONFIGS / kind / f"{p}.yaml"):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"找不到 {kind} 設定「{name}」；可用的有：{', '.join(available_configs(kind)) or '（無）'}")


def resolve_checkpoint(p: PathLike) -> Path:
    p = Path(p)
    if (p / "model.safetensors").exists() or (p / "model.onnx").exists():
        return p
    ckpts = sorted(p.glob("ckpt-*"), key=lambda c: int(c.name.split("-")[1]) if c.name.split("-")[1].isdigit() else -1)
    ckpts = [c for c in ckpts if (c / "model.safetensors").exists()]
    if not ckpts:
        return p
    finals = [c for c in ckpts if (c / "KEEP").exists() and (c / "KEEP").read_text(encoding="utf-8").strip() == "final"]
    return (finals or ckpts)[-1]
