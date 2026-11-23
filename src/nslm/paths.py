"""倉庫路徑。

設定檔裡的相對路徑（tokenizer、資料、checkpoint）一律相對於**倉庫根目錄**，與目前所在的資料夾無關。
命令列參數的路徑則照一般習慣，相對於目前的資料夾。
"""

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


LEGACY_PREFIXES = {"artifacts/tokenizer/": "models/tokenizer/"}  # 結構重整前（NS-LM-v3/）的設定檔與 run_config.json


def repo_path(p: PathLike) -> Path:
    """絕對路徑原樣回傳；相對路徑接在倉庫根目錄後面。舊結構的路徑會對應到新位置。"""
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


# 改名前的短名（NSLM-2 命名：<專案>-<參數量>；預訓練輸出加 -Base）
CONFIG_ALIASES = {"model": {"ns-edge-s": "nslm-2-90m", "ns-m": "nslm-2-250m"}}


def config_path(kind: str, name: PathLike) -> Path:
    """設定檔可以寫短名或路徑。

    `nslm-2-90m` 對應 `configs/model/nslm-2-90m.yaml`；舊名 `ns-edge-s` 也還能用。
    相對路徑會先從目前的資料夾找，找不到再從倉庫根目錄找。
    """
    p = Path(CONFIG_ALIASES.get(kind, {}).get(str(name), name))
    for cand in (p, REPO / p, CONFIGS / kind / p, CONFIGS / kind / f"{p}.yaml"):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"找不到 {kind} 設定「{name}」；可用的有：{', '.join(available_configs(kind)) or '（無）'}")


def resolve_checkpoint(p: PathLike) -> Path:
    """接受 checkpoint 資料夾（含 model.safetensors），或整個訓練輸出資料夾。

    給的是訓練輸出資料夾時：有標記為 final 的 checkpoint 就用它，否則用最新的。
    """
    p = Path(p)
    if (p / "model.safetensors").exists() or (p / "model.onnx").exists():
        return p
    ckpts = sorted(p.glob("ckpt-*"), key=lambda c: int(c.name.split("-")[1]) if c.name.split("-")[1].isdigit() else -1)
    ckpts = [c for c in ckpts if (c / "model.safetensors").exists()]
    if not ckpts:
        return p
    finals = [c for c in ckpts if (c / "KEEP").exists() and (c / "KEEP").read_text(encoding="utf-8").strip() == "final"]
    return (finals or ckpts)[-1]
