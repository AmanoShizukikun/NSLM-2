"""演出層：把模型輸出的抽象表情與動作事件，翻成 3D（VRM）或 Live2D 前端可以直接執行的控制碼。

想法借自遊戲引擎的動畫系統：
- 模型只輸出「抽象」的提示（<|emo_happy|>、nod()、sit(target=chair_1)），不知道也不需要知道角色的骨架與參數。
  每個角色各有一張 rig 對照表，把抽象提示對到自己的表情 preset、參數或動畫片段（等於動畫重定向）。
- 提示帶著它在回覆文字裡的位置（char）。前端照文字顯示或語音播放的進度，在那個字觸發，
  就像動畫時間軸上的 notify。t_ms 是它在使用者送出訊息後多久產生，可以用來提早開始轉場。
- 三層互不干擾：表情是「狀態」（維持到下一個表情），手勢是「一次性」的片段，意圖動作會改變場景並回報結果。

控制碼是一行一個 JSON（JSON Lines），欄位：
    {"code": "E:happy", "type": "expression", "char": 0, "t_ms": 41.2, "target": {...rig 專屬指令...}}
    {"code": "G:nod",   "type": "gesture",    "char": 5, "t_ms": 180.0, "target": {...}}
    {"code": "A:sit(target=chair_1)", "type": "action", "name": "sit", "args": {"target": "chair_1"}, "target": {...}}
rig 不支援的提示不會出現：狀態機一開始就只允許這張表裡有的表情與手勢。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from nslm.protocol.calls import ArgSpec, CallSpec, render_call
from nslm.protocol.parser import Event
from nslm.protocol.special_tokens import EMOTIONS


@dataclass
class RigMap:
    name: str
    kind: str                                              # vrm／live2d／其他
    emotions: Dict[str, Dict[str, Any]] = field(default_factory=dict)    # 抽象表情 → rig 指令
    gestures: Dict[str, Dict[str, Any]] = field(default_factory=dict)    # 手勢名稱 → rig 指令（可帶 desc）
    actions: Dict[str, Dict[str, Any]] = field(default_factory=dict)     # 意圖動作 → rig 指令（可帶 args、desc）
    fade_ms: int = 200

    def __post_init__(self):
        bad = [e for e in self.emotions if e not in EMOTIONS]
        if bad:
            raise ValueError(f"rig 對照表裡有協定沒有的表情：{bad}（可用：{', '.join(EMOTIONS)}）")

    # ---------- 給狀態機：這個角色能做什麼 ----------
    def supported_emotions(self) -> Tuple[str, ...]:
        return tuple(e for e in EMOTIONS if e in self.emotions)

    def skill_specs(self, scene_ids: Sequence[str] = ()) -> List[CallSpec]:
        """手勢（cue=True，可夾在文字中間）＋意圖動作（指向場景物件的參數是 id 型別）。"""
        out = [CallSpec(name, desc=str(g.get("desc", "")), cue=True) for name, g in self.gestures.items()]
        ids = tuple(dict.fromkeys(list(scene_ids) + ["user"]))
        for name, a in self.actions.items():
            args = tuple(ArgSpec(k, "id", ids) for k in a.get("args", []))
            out.append(CallSpec(name, args, desc=str(a.get("desc", ""))))
        return out

    # ---------- 事件 → 控制碼 ----------
    def command(self, ev: Event) -> Optional[Dict[str, Any]]:
        d = ev.data
        base = {"char": d.get("char", 0), "t_ms": d.get("t_ms")}
        if ev.type == "emotion":
            tgt = self.emotions.get(d["name"])
            if tgt is None:
                return None
            return {"code": f"E:{d['name']}", "type": "expression", "name": d["name"], **base,
                    "target": {"fade_ms": self.fade_ms, **tgt}}
        if ev.type == "gesture":
            tgt = self.gestures.get(d["name"])
            if tgt is None:
                return None
            return {"code": f"G:{d['name']}", "type": "gesture", "name": d["name"], "args": d.get("args", {}), **base,
                    "target": {k: v for k, v in tgt.items() if k != "desc"}}
        if ev.type == "action" and d.get("name"):
            tgt = self.actions.get(d["name"], {})
            return {"code": "A:" + render_call(d["name"], d.get("args", {})), "type": "action", "name": d["name"],
                    "args": d.get("args", {}), **base, "target": {k: v for k, v in tgt.items() if k not in ("desc", "args")}}
        return None

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "kind": self.kind, "fade_ms": self.fade_ms, "emotions": self.emotions,
                           "gestures": self.gestures, "actions": self.actions}, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "RigMap":
        return cls(**json.loads(text))

    @classmethod
    def load(cls, path) -> "RigMap":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class Performer:
    """接在 Session.reply(on_event=...) 上：把事件翻成控制碼，交給前端的回呼（或存成 JSON Lines）。"""

    def __init__(self, rig: RigMap, sink: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.rig, self.sink = rig, sink
        self.commands: List[Dict[str, Any]] = []
        self.expression = "neutral"                        # 表情是狀態：記住目前是哪一個

    def __call__(self, ev: Event) -> None:
        cmd = self.rig.command(ev)
        if cmd is None:
            return
        if cmd["type"] == "expression":
            if cmd["name"] == self.expression:
                return                                      # 同一個表情不重複送
            self.expression = cmd["name"]
        self.commands.append(cmd)
        if self.sink:
            self.sink(cmd)

    def jsonl(self) -> str:
        return "\n".join(json.dumps(c, ensure_ascii=False) for c in self.commands)


# ----------------------------------------------------------------------------- 內建的兩張範例對照表
# VRM 1.0：表情用規格裡的 preset（happy／angry／sad／relaxed／surprised），規格沒有的表情用最接近的 preset 加權重，
# 角色若有自訂表情（例如 blush）可以寫在 custom 裡，前端有就套用、沒有就略過。動畫片段名稱由前端的資源決定。
VRM_DEFAULT = RigMap(
    name="vrm1-default", kind="vrm",
    emotions={
        "neutral": {"preset": "neutral", "weight": 1.0},
        "happy": {"preset": "happy", "weight": 1.0},
        "sad": {"preset": "sad", "weight": 1.0},
        "angry": {"preset": "angry", "weight": 1.0},
        "surprised": {"preset": "surprised", "weight": 1.0},
        "relaxed": {"preset": "relaxed", "weight": 1.0},
        "shy": {"preset": "relaxed", "weight": 0.5, "custom": {"blush": 1.0}},
        "worried": {"preset": "sad", "weight": 0.5},
        "playful": {"preset": "happy", "weight": 0.7, "custom": {"wink": 1.0}},
        "sleepy": {"preset": "relaxed", "weight": 0.8, "custom": {"blink": 0.6}},
        "serious": {"preset": "neutral", "weight": 1.0, "custom": {"angry": 0.2}},
        "love": {"preset": "happy", "weight": 1.0, "custom": {"blush": 0.8}},
    },
    gestures={
        "wave": {"clip": "Wave", "layer": "upper_body", "desc": "揮手"},
        "nod": {"clip": "Nod", "layer": "head", "desc": "點頭"},
        "shake_head": {"clip": "HeadShake", "layer": "head", "desc": "搖頭"},
        "tilt_head": {"clip": "HeadTilt", "layer": "head", "desc": "歪頭"},
        "bow": {"clip": "Bow", "layer": "full_body", "desc": "鞠躬"},
        "clap": {"clip": "Clap", "layer": "upper_body", "desc": "拍手"},
    },
    actions={
        "look_at": {"args": ["target"], "controller": "lookAt", "desc": "看向指定的對象"},
        "sit": {"args": ["target"], "clip": "SitDown", "desc": "坐到指定物件上"},
        "stand": {"clip": "StandUp", "desc": "站起來"},
        "pick_up": {"args": ["target"], "clip": "PickUp", "desc": "拿起指定物件"},
    },
)

# Live2D（Cubism）：表情對到 exp3 檔的名稱，沒有表情檔的模型可以直接用 params 驅動標準參數；
# 手勢對到 motion 群組與編號。Live2D 沒有場景物件，所以意圖動作只留 look_at（視線跟隨）。
LIVE2D_DEFAULT = RigMap(
    name="live2d-default", kind="live2d",
    emotions={
        "neutral": {"expression": "neutral", "params": {}},
        "happy": {"expression": "smile", "params": {"ParamMouthForm": 1.0, "ParamEyeLSmile": 1.0, "ParamEyeRSmile": 1.0}},
        "sad": {"expression": "sad", "params": {"ParamMouthForm": -1.0, "ParamBrowLY": -0.6, "ParamBrowRY": -0.6}},
        "angry": {"expression": "angry", "params": {"ParamBrowLAngle": -1.0, "ParamBrowRAngle": -1.0, "ParamMouthForm": -0.6}},
        "surprised": {"expression": "surprised", "params": {"ParamEyeLOpen": 1.3, "ParamEyeROpen": 1.3, "ParamMouthOpenY": 0.7}},
        "relaxed": {"expression": "relaxed", "params": {"ParamEyeLOpen": 0.7, "ParamEyeROpen": 0.7, "ParamMouthForm": 0.5}},
        "shy": {"expression": "blush", "params": {"ParamCheek": 1.0, "ParamMouthForm": 0.3}},
        "worried": {"expression": "worried", "params": {"ParamBrowLY": -0.4, "ParamBrowRY": -0.4, "ParamMouthForm": -0.3}},
        "playful": {"expression": "wink", "params": {"ParamEyeLOpen": 0.0, "ParamMouthForm": 0.8}},
        "sleepy": {"expression": "sleepy", "params": {"ParamEyeLOpen": 0.3, "ParamEyeROpen": 0.3}},
        "serious": {"expression": "serious", "params": {"ParamBrowLY": -0.2, "ParamBrowRY": -0.2, "ParamMouthForm": 0.0}},
        "love": {"expression": "love", "params": {"ParamCheek": 1.0, "ParamEyeLSmile": 1.0, "ParamEyeRSmile": 1.0}},
    },
    gestures={
        "wave": {"motion": {"group": "TapBody", "index": 0}, "desc": "揮手"},
        "nod": {"motion": {"group": "Nod", "index": 0}, "desc": "點頭"},
        "shake_head": {"motion": {"group": "Shake", "index": 0}, "desc": "搖頭"},
        "tilt_head": {"params": {"ParamAngleZ": 15.0}, "duration_ms": 800, "desc": "歪頭"},
    },
    actions={"look_at": {"args": ["target"], "controller": "ParamEyeBallX/Y", "desc": "看向指定的對象"}},
)

RIGS = {r.name: r for r in (VRM_DEFAULT, LIVE2D_DEFAULT)}
