#!/usr/bin/env python3
"""自建評測（繁中 120 組＋安全 60 組）。用法見 `python scripts/eval/run_eval.py --help`。

    python scripts/eval/run_eval.py --model models/ns-s-sft
    python scripts/eval/run_eval.py --model models/ns-s-sft/onnx-int8 --sets safety60
    python scripts/eval/run_eval.py --check-cases
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nslm.eval.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
