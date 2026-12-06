from __future__ import annotations

import ctypes
import socket
import sys
import threading
from ctypes import POINTER, byref, c_float, c_int, c_uint, c_void_p
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from . import device as D

PC_TOOLS = ("device_status", "volume_set")
AUDIO_UNKNOWN = "音量：讀不到"
ERR_AUDIO = "錯誤：現在調不了音量（系統的音訊裝置沒有回應）"


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    @classmethod
    def of(cls, text: str) -> "_GUID":
        h = text.strip("{}").replace("-", "")
        g = cls(int(h[:8], 16), int(h[8:12], 16), int(h[12:16], 16))
        for i in range(8):
            g.d[i] = int(h[16 + 2 * i:18 + 2 * i], 16)
        return g


CLSID_ENUMERATOR = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
IID_ENUMERATOR = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
IID_ENDPOINT_VOLUME = "{5CDF2C82-841E-4546-9722-0CF74078229A}"
CLSCTX_ALL = 23
E_RENDER, E_MULTIMEDIA = 0, 1


def _method(obj: c_void_p, index: int, *argtypes: Any) -> Callable[..., int]:
    vtable = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p, *argtypes)
    fn = proto(vtable[index])
    return lambda *args: fn(obj, *args)


COINIT_MULTITHREADED = 0x0
RPC_E_CHANGED_MODE = -2147417850


class WindowsAudio:
    def __init__(self) -> None:
        self._ole = ctypes.OleDLL("ole32")
        self._ready = threading.local()

    def _com(self) -> None:
        if getattr(self._ready, "done", False):
            return
        try:
            self._ole.CoInitializeEx(None, COINIT_MULTITHREADED)
        except OSError as e:
            if getattr(e, "winerror", None) != RPC_E_CHANGED_MODE:
                raise
        self._ready.done = True

    def _endpoint(self) -> c_void_p:
        self._com()
        enum = c_void_p()
        self._ole.CoCreateInstance(byref(_GUID.of(CLSID_ENUMERATOR)), None, CLSCTX_ALL, byref(_GUID.of(IID_ENUMERATOR)), byref(enum))
        dev = c_void_p()
        _method(enum, 4, c_int, c_int, POINTER(c_void_p))(E_RENDER, E_MULTIMEDIA, byref(dev))
        vol = c_void_p()
        _method(dev, 3, POINTER(_GUID), c_uint, c_void_p, POINTER(c_void_p))(byref(_GUID.of(IID_ENDPOINT_VOLUME)), CLSCTX_ALL, None,
                                                                               byref(vol))
        _method(dev, 2)()
        _method(enum, 2)()
        return vol

    def get(self) -> Tuple[int, bool]:
        vol = self._endpoint()
        try:
            level, muted = c_float(), ctypes.c_int()
            _method(vol, 9, POINTER(c_float))(byref(level))
            _method(vol, 15, POINTER(ctypes.c_int))(byref(muted))
            return int(level.value * 100 + 0.5), bool(muted.value)
        finally:
            _method(vol, 2)()

    def set(self, percent: int) -> None:
        vol = self._endpoint()
        try:
            _method(vol, 7, c_float, c_void_p)(c_float(percent / 100), None)
            if percent > 0:
                _method(vol, 14, ctypes.c_int, c_void_p)(0, None)
        finally:
            _method(vol, 2)()


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte),
                ("life", ctypes.c_uint32), ("full", ctypes.c_uint32)]


def windows_power() -> Tuple[Optional[int], bool]:
    st = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(byref(st)):
        return None, False
    if st.flag == 128 or st.percent == 255:
        return None, st.ac == 1
    return int(st.percent), st.ac == 1 and bool(st.flag & 8)


def default_network() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            local = s.getsockname()[0]
    except OSError:
        return "none"
    try:
        import psutil
    except ImportError:
        return "other"
    for name, addrs in psutil.net_if_addrs().items():
        if any(a.address == local for a in addrs):
            low = name.lower()
            return "wifi" if any(k in low for k in ("wi-fi", "wifi", "wlan", "wireless", "無線")) else "ethernet"
    return "other"


class PcDevice:
    def __init__(self, audio: Optional[Any] = None, power: Callable[[], Tuple[Optional[int], bool]] = windows_power,
                 network: Callable[[], str] = default_network) -> None:
        self.audio, self.power, self.network = audio, power, network

    def supported(self) -> Sequence[str]:
        return PC_TOOLS if self.audio is not None else ("device_status",)

    def _status(self) -> str:
        percent, charging = self.power()
        bat = "電量：沒有電池（接著電源）" if percent is None else f"電量 {percent}%，{'充電中' if charging else '沒有在充電'}"
        parts = [bat]
        if self.audio is not None:
            try:
                level, muted = self.audio.get()
                parts.append(f"音量 {level}%" + ("（靜音）" if muted else ""))
            except OSError:
                parts.append(AUDIO_UNKNOWN)
        parts.append(D.NETWORKS.get(self.network(), D.NETWORKS["other"]))
        return "｜".join(parts)

    def run(self, name: str, args: Dict[str, Any]) -> str:
        if name == "device_status":
            return self._status()
        if name == "volume_set" and self.audio is not None:
            return self._volume(args)
        return D.unsupported(name)

    def _volume(self, args: Dict[str, Any]) -> str:
        has_level, has_delta = args.get("level") is not None, args.get("delta") is not None
        if has_level == has_delta:
            return D.ERR_LEVEL_ONE
        v = D.as_int(args.get("level") if has_level else args.get("delta"))
        if v is None:
            return D.ERR_LEVEL_INT if has_level else D.ERR_DELTA_INT
        if has_level and not 0 <= v <= 100:
            return D.ERR_LEVEL_RANGE
        if has_delta and (v == 0 or not -100 <= v <= 100):
            return D.ERR_DELTA_RANGE
        try:
            target = v if has_level else min(100, max(0, self.audio.get()[0] + v))
            self.audio.set(target)
            return f"音量已調到 {self.audio.get()[0]}%"
        except OSError:
            return ERR_AUDIO


def local_device() -> Optional[PcDevice]:
    if sys.platform != "win32":
        return None
    try:
        audio: Optional[WindowsAudio] = WindowsAudio()
        audio.get()
    except OSError:
        audio = None
    return PcDevice(audio)
