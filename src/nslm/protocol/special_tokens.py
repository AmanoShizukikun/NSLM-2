from __future__ import annotations

from typing import Dict, List

PROTOCOL_VERSION = "nslm-chat/1.1"
NUM_RESERVED_IDS = 64
ESCAPE_CHAR = "⁣"

EMOTIONS: List[str] = ["neutral", "happy", "sad", "angry", "surprised", "relaxed",
                       "shy", "worried", "playful", "sleepy", "serious", "love"]

CONTROL_TOKENS: List[str] = [
    "<|pad|>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|think_start|>",
    "<|think_end|>",
    "<|act_start|>",
    "<|act_end|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|image|>",
    "<|audio|>",
    "<|video|>",
    "<|tool_end|>",
]
EMOTION_TOKENS: List[str] = [f"<|emo_{e}|>" for e in EMOTIONS]
CONTROL_TOKENS += EMOTION_TOKENS
CONTROL_TOKENS += [f"<|reserved_{i}|>" for i in range(len(CONTROL_TOKENS), NUM_RESERVED_IDS)]
assert len(CONTROL_TOKENS) == NUM_RESERVED_IDS

TOKEN_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(CONTROL_TOKENS)}
EMOTION_IDS: Dict[str, int] = {e: TOKEN_TO_ID[f"<|emo_{e}|>"] for e in EMOTIONS}
ID_TO_EMOTION: Dict[int, str] = {i: e for e, i in EMOTION_IDS.items()}

ROLES_TRAINED = ("system", "user", "assistant", "memory", "event", "scene")
ROLES_RESERVED = ("tool",)

CH_PROMPT, CH_TEXT, CH_THINK, CH_ACT, CH_CONTROL, CH_TOOL = 0, 1, 2, 3, 4, 5
