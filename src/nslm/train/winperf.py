from __future__ import annotations

import ctypes
import os


def disable_power_throttling() -> bool:
    if os.name != "nt":
        return False

    class _State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    state = _State(1, 0x1 | 0x4, 0)
    ok = k32.SetProcessInformation(ctypes.c_void_p(k32.GetCurrentProcess()), 4, ctypes.byref(state), ctypes.sizeof(state))
    return bool(ok)
