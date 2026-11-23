#!/usr/bin/env python3
"""訓練 byte-level BPE tokenizer（繁中＋英＋日）。

    python scripts/data/train_tokenizer.py --profile zh3 --out models/tokenizer/bbpe32k-zh3

"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from nslm.tokenizer.train_bbpe import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
