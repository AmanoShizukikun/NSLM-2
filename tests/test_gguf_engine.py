import os

import numpy as np
import pytest

from nslm.paths import repo_path
from nslm.runtime.gguf_engine import GgufEngine, gguf_file, open_llama, shim_dir

LLAMA = shim_dir([os.environ.get("NSLM_LLAMA_DIR"), repo_path("webui/llama"), repo_path("apps/nslm-app/target/llama/dist")])
MODEL = repo_path("models/NSLM-2-90M-r7b")
F32 = MODEL / "gguf" / "NSLM-2-90M-F32.gguf"
pytestmark = pytest.mark.skipif(LLAMA is None or not F32.is_file(), reason="沒有 llama.cpp 的 DLL 或 r7b 的 F32 GGUF")


def cpu_engine() -> GgufEngine:
    return GgufEngine(open_llama(str(LLAMA)), F32, "", max_len=256, threads=2)


def test_llama_on_cpu_matches_pytorch():
    from nslm.runtime.engine import load_engine
    ids = [10, 200, 3000, 45, 678, 9]
    want = load_engine(MODEL, backend="torch", device="cpu", max_len=256).feed(ids)
    got = cpu_engine().feed(ids)
    assert got.shape == want.shape
    assert int(got.argmax()) == int(want.argmax())
    assert float(np.abs(got - want).max()) < 1e-2


def test_truncating_then_continuing_matches_a_fresh_prefix():
    a, b, c = [10, 200, 3000], [45, 678], [9, 12]
    eng = cpu_engine()
    eng.feed(a + b)
    eng.truncate(len(a))
    got = eng.feed(c)
    want = cpu_engine().feed(a + c)
    assert eng.pos == len(a + c)
    assert float(np.abs(got - want).max()) < 1e-4


def test_f16_is_preferred_over_other_precisions():
    assert gguf_file(MODEL).stem.upper().endswith("F16")
