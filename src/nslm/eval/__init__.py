"""自建評測：繁中 120 組（第 11.2 節）與安全 60 組（第 12.3 節）。執行入口是 scripts/eval/run_eval.py。"""

from .checks import CHECK_TYPES, check_one
from .runner import CASES_DIR, SETS, load_cases, run_case, score, summarize, validate_case

__all__ = ["CASES_DIR", "CHECK_TYPES", "SETS", "check_one", "load_cases", "run_case", "score", "summarize", "validate_case"]
