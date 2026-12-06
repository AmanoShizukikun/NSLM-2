from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

SCOPES = ("all", "battery", "audio", "network")
TOOLS = ("device_status", "flashlight_set", "volume_set")
NETWORKS = {"wifi": "網路：Wi-Fi", "cellular": "網路：行動網路", "ethernet": "網路：有線", "other": "網路：其他", "none": "網路：沒有連線"}
ERR_SCOPE = "錯誤：scope 只能是 all、battery、audio、network"
ERR_ON = "錯誤：on 要是 true 或 false"
ERR_LEVEL_RANGE = "錯誤：level 要在 0 到 100 之間"
ERR_LEVEL_INT = "錯誤：level 要是整數"
ERR_LEVEL_ONE = "錯誤：level 和 delta 要給一個，而且只能給一個"
ERR_DELTA_INT = "錯誤：delta 要是整數"
ERR_DELTA_RANGE = "錯誤：delta 要在 -100 到 100 之間，而且不能是 0"
ERR_NO_TORCH = "錯誤：這台裝置沒有手電筒"
ERR_TORCH_BUSY = "錯誤：相機正在使用，手電筒現在不能控制"
ERR_VOLUME_FIXED = "錯誤：這台裝置的音量是固定的，不能調"
ERR_VOLUME_DENIED = "錯誤：系統不允許調音量（勿擾模式可能開著）"


def as_int(v: Any) -> Optional[int]:
    if isinstance(v, bool) or not isinstance(v, (int, str)):
        return None
    if isinstance(v, str):
        if not (v.isascii() and v.lstrip("-").isdigit() and len(v) <= 6):
            return None
        return int(v)
    return v


def unsupported(name: str) -> str:
    return f"錯誤：這台裝置不支援 {name}"


class SimDevice:
    def __init__(self, battery: int = 80, charging: bool = False, volume_steps: int = 30, volume_index: int = 13,
                 network: str = "wifi", dnd: bool = False, has_torch: bool = True, torch: bool = False,
                 camera_busy: bool = False, volume_fixed: bool = False, volume_denied: bool = False) -> None:
        self.battery, self.charging = battery, charging
        self.volume_steps, self.volume_index = volume_steps, volume_index
        self.network, self.dnd = network, dnd
        self.has_torch, self.torch, self.camera_busy = has_torch, torch, camera_busy
        self.volume_fixed, self.volume_denied = volume_fixed, volume_denied

    def supported(self) -> Sequence[str]:
        return tuple(t for t in TOOLS if t != "flashlight_set" or self.has_torch)

    def volume_percent(self) -> int:
        return int(self.volume_index / self.volume_steps * 100 + 0.5)

    def _status(self, scope: str) -> str:
        bat = f"電量 {self.battery}%，{'充電中' if self.charging else '沒有在充電'}"
        vol = f"媒體音量 {self.volume_percent()}%"
        net = NETWORKS.get(self.network, NETWORKS["other"])
        dnd = f"勿擾：{'開' if self.dnd else '關'}"
        return {"all": "｜".join([bat, vol, net, dnd]), "battery": bat, "audio": f"{vol}｜{dnd}", "network": net}[scope]

    def run(self, name: str, args: Dict[str, Any]) -> str:
        if name == "device_status":
            scope = args.get("scope", "all") if "scope" in args else "all"
            return self._status(scope) if isinstance(scope, str) and scope in SCOPES else ERR_SCOPE
        if name == "flashlight_set":
            on = args.get("on")
            if isinstance(on, str) and on in ("true", "false"):
                on = on == "true"
            if not isinstance(on, bool):
                return ERR_ON
            if not self.has_torch:
                return ERR_NO_TORCH
            if self.camera_busy:
                return ERR_TORCH_BUSY
            if self.torch == on:
                return "手電筒本來就是開的" if on else "手電筒本來就是關的"
            self.torch = on
            return "手電筒已開啟" if on else "手電筒已關閉"
        if name == "volume_set":
            has_level, has_delta = args.get("level") is not None, args.get("delta") is not None
            if has_level == has_delta:
                return ERR_LEVEL_ONE
            v = as_int(args.get("level") if has_level else args.get("delta"))
            if v is None:
                return ERR_LEVEL_INT if has_level else ERR_DELTA_INT
            if has_level and not 0 <= v <= 100:
                return ERR_LEVEL_RANGE
            if has_delta and (v == 0 or not -100 <= v <= 100):
                return ERR_DELTA_RANGE
            if self.volume_fixed:
                return ERR_VOLUME_FIXED
            if self.volume_denied:
                return ERR_VOLUME_DENIED
            if has_level:
                self.volume_index = int(v / 100 * self.volume_steps + 0.5)
            else:
                target = min(100, max(0, self.volume_percent() + v))
                idx = int(target / 100 * self.volume_steps + 0.5)
                if idx == self.volume_index:
                    idx = min(self.volume_steps, idx + 1) if v > 0 else max(0, idx - 1)
                self.volume_index = idx
            return f"音量已調到 {self.volume_percent()}%"
        return f"錯誤：沒有 {name} 這個工具"


def tool_specs():
    from nslm.protocol.calls import ArgSpec, CallSpec

    return (
        CallSpec("device_status", (), desc="查裝置的電量、音量、網路狀態", json=True),
        CallSpec("flashlight_set", (ArgSpec("on", "bool"),), desc="開或關手電筒", json=True),
        CallSpec("volume_set", (ArgSpec("level", "int", required=False), ArgSpec("delta", "int", required=False)),
                 desc="調媒體音量：level 是調到多少（0 到 100），delta 是加減多少（大聲一點 15、小聲一點 -15）；只給一個", json=True),
    )
