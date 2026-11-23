#!/usr/bin/env python3
"""預訓練資料打包：原始文字 → tokenize → data/pre-train/packed/<名稱>/*.bin（文件邊界、holdout 分片）。

    python scripts/data/pack_pretrain.py --config pretrain_zh3 --workers 12

設定檔在 configs/data/。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from nslm.data.pack import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
