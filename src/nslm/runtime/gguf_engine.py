from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

from .engine import Engine

SHIM_ABI = 1
SHIM_FILE = "nslm-llama.dll" if os.name == "nt" else "libnslm-llama.dylib" if sys.platform == "darwin" else "libnslm-llama.so"
KINDS = {1: "gpu", 2: "igpu", 3: "accel"}
TEXT_CAP = 256
ERROR_CAP = 512
PRECISION_ORDER = ("F16", "Q8_0", "F32")


@dataclass(frozen=True)
class LlamaDevice:
    name: str
    description: str
    kind: str
    memory_mb: int

    @property
    def is_gpu(self) -> bool:
        return self.kind in ("gpu", "igpu")


class Llama:
    def __init__(self, directory: Path):
        directory = directory.resolve()
        path = directory / SHIM_FILE
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}")
        if os.name == "nt":
            os.add_dll_directory(str(directory))
        lib = ctypes.CDLL(str(path))
        lib.nslm_abi_version.restype = ctypes.c_int32
        version = lib.nslm_abi_version()
        if version != SHIM_ABI:
            raise RuntimeError(f"{SHIM_FILE} 的介面版本是 {version}，這個程式要 {SHIM_ABI}")
        c_text, c_int, c_ptr = ctypes.c_char_p, ctypes.c_int32, ctypes.c_void_p
        lib.nslm_init.argtypes, lib.nslm_init.restype = [c_text], c_int
        lib.nslm_device_info.argtypes = [c_int, c_text, c_int, c_text, c_int, ctypes.POINTER(c_int),
                                         ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        lib.nslm_device_info.restype = c_int
        lib.nslm_load.argtypes, lib.nslm_load.restype = [c_text, c_text, c_int, c_int, c_int, c_text, c_int], c_ptr
        lib.nslm_n_vocab.argtypes, lib.nslm_n_vocab.restype = [c_ptr], c_int
        lib.nslm_n_ctx.argtypes, lib.nslm_n_ctx.restype = [c_ptr], c_int
        lib.nslm_eval.argtypes = [c_ptr, ctypes.POINTER(c_int), c_int, c_int, ctypes.POINTER(ctypes.c_float), c_text, c_int]
        lib.nslm_eval.restype = c_int
        lib.nslm_truncate.argtypes, lib.nslm_truncate.restype = [c_ptr, c_int], c_int
        lib.nslm_reset.argtypes, lib.nslm_reset.restype = [c_ptr], None
        lib.nslm_free.argtypes, lib.nslm_free.restype = [c_ptr], None
        self.lib = lib
        count = lib.nslm_init(str(directory).encode())
        self.devices: List[LlamaDevice] = []
        for i in range(max(count, 0)):
            name, desc = ctypes.create_string_buffer(TEXT_CAP), ctypes.create_string_buffer(TEXT_CAP)
            kind, total, free = ctypes.c_int32(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
            if lib.nslm_device_info(i, name, TEXT_CAP, desc, TEXT_CAP, ctypes.byref(kind), ctypes.byref(total), ctypes.byref(free)) == 0:
                self.devices.append(LlamaDevice(name.value.decode(errors="replace").strip(), desc.value.decode(errors="replace").strip(),
                                                KINDS.get(kind.value, "cpu"), total.value // (1 << 20)))

    def gpus(self) -> List[LlamaDevice]:
        return [d for d in self.devices if d.is_gpu]


def shim_dir(candidates: Iterable[Optional[Path]]) -> Optional[Path]:
    return next((Path(c) for c in candidates if c and (Path(c) / SHIM_FILE).is_file()), None)


@lru_cache(maxsize=4)
def open_llama(directory: str) -> Llama:
    return Llama(Path(directory))


def gguf_file(model_dir: Path) -> Optional[Path]:
    files = sorted((model_dir / "gguf").glob("*.gguf")) + sorted(model_dir.glob("*.gguf"))
    rank = lambda p: next((i for i, tag in enumerate(PRECISION_ORDER) if p.stem.upper().endswith(tag)), len(PRECISION_ORDER))
    return min(files, key=rank) if files else None


class GgufEngine(Engine):
    can_truncate = True

    def __init__(self, llama: Llama, path: Path, device: str, max_len: int, threads: int = 4, batch: int = 512):
        self.llama, self.lib = llama, llama.lib
        error = ctypes.create_string_buffer(ERROR_CAP)
        self.handle = self.lib.nslm_load(str(path).encode(), device.encode(), max_len, threads, batch, error, ERROR_CAP)
        if not self.handle:
            raise RuntimeError(f"llama.cpp 載入 {path.name} 失敗：{error.value.decode(errors='replace')}")
        self.max_len = int(self.lib.nslm_n_ctx(self.handle))
        self.prefill_chunk = batch
        self.logits = np.zeros(int(self.lib.nslm_n_vocab(self.handle)), dtype=np.float32)
        self.device = device
        self.precision = next((tag for tag in PRECISION_ORDER if path.stem.upper().endswith(tag)), "GGUF")

    def _reset(self) -> None:
        self.lib.nslm_reset(self.handle)

    def _step(self, ids: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(ids.reshape(-1), dtype=np.int32)
        error = ctypes.create_string_buffer(ERROR_CAP)
        rc = self.lib.nslm_eval(self.handle, flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(flat.size), self.pos,
                                self.logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), error, ERROR_CAP)
        if rc != 0:
            raise RuntimeError(f"llama.cpp 計算失敗（{rc}）：{error.value.decode(errors='replace')}")
        return self.logits.copy()

    def _truncate(self, pos: int) -> None:
        if self.lib.nslm_truncate(self.handle, pos) != 0:
            raise RuntimeError(f"llama.cpp 不能截斷到 {pos}")

    def __del__(self) -> None:
        handle = getattr(self, "handle", None)
        if handle:
            self.lib.nslm_free(handle)
            self.handle = None
