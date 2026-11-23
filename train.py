#!/usr/bin/env python3
"""NSLM-2（長門櫻語言模型 2）：訓練入口。

    python train.py                                               # NSLM-2-90M 預訓練，輸出到 models/NSLM-2-90M-Base
    python train.py --preset sft --init models/NSLM-2-90M-Base    # NSLM-2-90M 的 SFT（nslm-chat/1.1），輸出到 models/NSLM-2-90M
    python train.py --model ns-s --out models/ns-s-pretrain       # 換成其他架構（ns-s：G2 對照組；nslm-2-250m：PC 版，暫停）
    python train.py --list                                   # 列出所有可用的設定
    python train.py --dry-run                                # 只印出實際使用的設定，不訓練

- 預設組合（--preset）只是三個設定檔的捷徑；--model／--data／--train 可以個別換掉。
  它們可以寫短名，例如 ns-s，也可以寫 YAML 路徑。
- --set 可以覆寫任何欄位，例如 --set train.optimizer.lr=0.002 model.attn_gate=none。
- --init（SFT）：模型結構一律照那個 checkpoint 自己的 config.json（局部:全域視窗、rope_theta 等），不照 --model 的 YAML；
  有改到的欄位會寫進 log（2026-11-21：Base2 是局部:全域 3:1、rope_theta 2.5e6，SFT 預設的 YAML 沒有視窗）。
- 中斷後執行同一個指令，會從最新的 checkpoint 逐位元續訓。
- 想暫停時，在輸出資料夾放一個名為 PAUSE 的空檔案：訓練器會在下一個 step 存檔後退出。刪掉它再執行同一個指令即可續訓。
- 訓練資料要先打包好：預訓練用 scripts/data/pack_pretrain.py，SFT 用 scripts/data/build_sft.py。詳見 README.md。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

PRESETS = {
    # 2026-11-11：專注邊緣版，預設模型是 NSLM-2-90M（configs/model/nslm-2-90m.yaml，舊稱 NS-Edge-S）；SFT 用邊緣版混合 mix_sft_edge（2026-11-12：不含動作通道與表情手勢）
    "pretrain": {"model": "nslm-2-90m", "data": "mix_pretrain_zh3", "train": "pretrain_wsd"},
    "sft": {"model": "nslm-2-90m", "data": "mix_sft_edge", "train": "sft"},   # 邊緣版：不教動作與表情（sft_edge.yaml）
}


def default_out_name(model: str, preset: str) -> str:
    """nslm-2-90m → NSLM-2-90M-Base（預訓練）／NSLM-2-90M（SFT 後的對話版）；其他架構維持 <名稱>-<組合>。"""
    stem = Path(model).stem
    stem = {"ns-edge-s": "nslm-2-90m", "ns-m": "nslm-2-250m"}.get(stem, stem)
    if stem.startswith("nslm-2-"):
        return stem.upper() + ("-Base" if preset == "pretrain" else "")
    return f"{stem}-{preset}"


def build_argv(args) -> list:
    from nslm.paths import config_path

    preset = PRESETS[args.preset]
    names = {k: getattr(args, k) or preset[k] for k in ("model", "data", "train")}
    paths = {k: config_path(k, v) for k, v in names.items()}
    out = args.out or str(ROOT / "models" / default_out_name(names["model"], args.preset))
    sets = list(args.set)
    if args.init:
        sets.append(f"train.init_from={Path(args.init).resolve().as_posix()}")
    argv = ["--model", str(paths["model"]), "--data", str(paths["data"]), "--train", str(paths["train"]), "--out", out,
            "--resume", args.resume]
    if sets:
        argv += ["--set", *sets]
    if args.device:
        argv += ["--device", args.device]
    return argv


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="長門櫻語言模型 v3 訓練", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--preset", choices=sorted(PRESETS), default="pretrain", help="預設組合（預設 pretrain）")
    ap.add_argument("--model", help="模型設定，例如 nslm-2-90m（預設）、ns-s")
    ap.add_argument("--data", help="資料混合設定，例如 mix_pretrain_zh3、mix_sft_v1")
    ap.add_argument("--train", help="訓練超參數，例如 pretrain_wsd、sft、ablation_screen")
    ap.add_argument("--out", help="輸出資料夾（預設 models/<模型>-<組合>）")
    ap.add_argument("--init", help="SFT 用：從這個預訓練 checkpoint（或訓練輸出資料夾）載入權重")
    ap.add_argument("--resume", default="auto", help="auto（從最新 checkpoint 續訓）／none／checkpoint 路徑")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="覆寫任何設定欄位")
    ap.add_argument("--device", help="cuda、cpu 等（預設自動）")
    ap.add_argument("--list", action="store_true", help="列出可用的設定後結束")
    ap.add_argument("--dry-run", action="store_true", help="只印出實際的訓練指令與設定，不訓練")
    args = ap.parse_args()

    from nslm.paths import available_configs
    if args.list:
        for kind in ("model", "data", "train"):
            print(f"{kind:5s}: {', '.join(available_configs(kind))}")
        print(f"preset: " + "; ".join(f"{k} = {v['model']} + {v['data']} + {v['train']}" for k, v in PRESETS.items()))
        return 0
    if args.preset == "sft" and not args.init and not any(s.startswith("train.init_from=") for s in args.set):
        out = Path(args.out) if args.out else ROOT / "models" / default_out_name(args.model or PRESETS["sft"]["model"], "sft")
        if not (out.exists() and any(out.glob("ckpt-*"))):
            ap.error("SFT 需要 --init <預訓練 checkpoint 或訓練輸出資料夾>")

    argv = build_argv(args)
    if args.dry_run:
        import json

        import yaml
        from nslm.train.trainer import _load_yaml, apply_overrides
        cfgs = {k: _load_yaml(argv[argv.index(f"--{k}") + 1]) for k in ("model", "data", "train")}
        sets = []
        if "--set" in argv:
            i = argv.index("--set") + 1
            while i < len(argv) and not argv[i].startswith("--"):
                sets.append(argv[i])
                i += 1
        apply_overrides(cfgs, sets)
        print("python -m nslm.train " + " ".join(argv))
        print(yaml.safe_dump(json.loads(json.dumps(cfgs)), allow_unicode=True, sort_keys=False))
        return 0
    from nslm.train.trainer import main as train_main
    return train_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
