"""Windows：讓長時間訓練行程不被系統當成背景工作降速。

i9-13900K 這類大小核 CPU 上，沒有前景視窗的行程（例如用 WMI／排程啟動的訓練）會被套用 EcoQoS，
執行緒被排到 E-core、時脈降低。訓練迴圈的主執行緒受限於單核送 kernel 的速度，實測因此慢 30–40%。
這裡只對「目前這個行程」關閉降速（SetProcessInformation／ProcessPowerThrottling），不需要系統管理員權限、
不改任何系統設定。非 Windows 平台直接略過。
"""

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
    state = _State(1, 0x1 | 0x4, 0)  # EXECUTION_SPEED＋IGNORE_TIMER_RESOLUTION：控制但不啟用 → 關閉降速
    ok = k32.SetProcessInformation(ctypes.c_void_p(k32.GetCurrentProcess()), 4, ctypes.byref(state), ctypes.sizeof(state))
    return bool(ok)
