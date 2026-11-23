"""nslm-chat/1.1 特殊 token 規劃。

規則：
- ID 0–63 永久保留給控制 token；詞表其餘部分由 tokenizer 訓練產生。
- 所有控制 token 一律是 "<|...|>" 形式，這樣模板只要跳脫 "<|" 就能防止使用者文字被 tokenizer 當成控制 token。
- 未使用的 <|reserved_N|> 可在日後改名啟用（例如新增工具或模態），不需改變詞表大小或重訓 tokenizer；
  但新啟用的 token embedding 是未訓練的，必須再做一次包含它的 SFT。

1.1（2026-11-10）相對 1.0 的差異，全部是啟用原本保留的 ID，既有 ID 與打包好的預訓練資料都不變：
- 工具呼叫啟用：`<|tool_call|>名稱(參數)<|tool_result|>結果<|tool_end|>`。`<|tool_result|>` 由模型產生（＝呼叫寫完了），
  結果文字與 `<|tool_end|>` 由執行端寫入。記憶庫的查詢與寫入也是工具（mem_search、mem_save）。
- 表情提示：12 個固定的表情 token（ID 14–25），動作模式開啟時可以夾在回覆文字中間，一個 token 就是一個控制碼。
  它們是抽象表情，實際對應到哪個 VRM／Live2D 參數由前端的 rig 對照表決定（nslm.runtime.perform）。
"""

from __future__ import annotations

from typing import Dict, List

PROTOCOL_VERSION = "nslm-chat/1.1"
NUM_RESERVED_IDS = 64
ESCAPE_CHAR = "⁣"  # INVISIBLE SEPARATOR：把不受信任文字中的 "<|" 改成 "<⁣|"

# 抽象表情（順序＝ID 順序，不可更動；新增只能接在後面並佔用新的 reserved ID）
EMOTIONS: List[str] = ["neutral", "happy", "sad", "angry", "surprised", "relaxed",
                       "shy", "worried", "playful", "sleepy", "serious", "love"]

CONTROL_TOKENS: List[str] = [
    "<|pad|>",          # 0
    "<|endoftext|>",    # 1  預訓練文件結尾
    "<|im_start|>",     # 2  訊息開頭，後接角色名稱與換行
    "<|im_end|>",       # 3  訊息結尾；聊天推論的 EOS
    "<|think_start|>",  # 4  思考通道（選配）
    "<|think_end|>",    # 5
    "<|act_start|>",    # 6  動作通道（選配）：開頭的意圖動作，以及夾在文字中間的手勢提示
    "<|act_end|>",      # 7
    "<|tool_call|>",    # 8  工具呼叫開頭（1.1 啟用）
    "<|tool_result|>",  # 9  呼叫結束、結果開始（模型產生；之後的結果由執行端寫入）
    "<|image|>",        # 10 多模態佔位（未訓練）
    "<|audio|>",        # 11
    "<|video|>",        # 12
    "<|tool_end|>",     # 13 工具結果結尾（執行端寫入）
]
EMOTION_TOKENS: List[str] = [f"<|emo_{e}|>" for e in EMOTIONS]   # 14–25
CONTROL_TOKENS += EMOTION_TOKENS
CONTROL_TOKENS += [f"<|reserved_{i}|>" for i in range(len(CONTROL_TOKENS), NUM_RESERVED_IDS)]
assert len(CONTROL_TOKENS) == NUM_RESERVED_IDS

TOKEN_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(CONTROL_TOKENS)}
EMOTION_IDS: Dict[str, int] = {e: TOKEN_TO_ID[f"<|emo_{e}|>"] for e in EMOTIONS}
ID_TO_EMOTION: Dict[int, str] = {i: e for e, i in EMOTION_IDS.items()}

# 角色名稱是一般文字（ChatML 慣例），不是特殊 token
ROLES_TRAINED = ("system", "user", "assistant", "memory", "event", "scene")
ROLES_RESERVED = ("tool",)

# 通道標籤（trainer 用來做分通道 loss 權重；也給 parser 測試）
CH_PROMPT, CH_TEXT, CH_THINK, CH_ACT, CH_CONTROL, CH_TOOL = 0, 1, 2, 3, 4, 5
