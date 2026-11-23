"""工具登錄與風險分級（上下文與工具引擎 v2，2026-11-14；docs/architecture/context_tool_engine.md）。

- 綠燈（只讀）：mem_search、now、calc → 直接執行。
- 黃燈（寫入）：mem_save → 執行，但寫進帳本、回傳可以撤銷的 id，介面上顯示「記住了：…」並可以復原。
- 紅燈：目前沒有。登錄成紅燈的工具永遠不會放進 system 的工具表（受限解碼的文法裡就沒有它），
  就算有人直接呼叫 `run()` 也只回拒絕。

「放進 system 給模型用」和「登錄」分開：模型只看得到**它訓練過**的工具（`exposed(trained)`）。
目前 SFT 只訓練過 mem_search／mem_save（nslm.data.views 的 tools 視圖）；now、calc 已經可以執行，
等有對應的訓練資料（r5 起）再放進工具表。沒訓練過的工具放進 system，只會讓模型亂用或干擾一般對話。
"""

from __future__ import annotations

import ast
import datetime as _dt
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from nslm.protocol.calls import ArgSpec, CallSpec

GREEN, YELLOW, RED = "green", "yellow", "red"
TRAINED_TOOLS = ("mem_search", "mem_save")          # r3 的 SFT 有教過的工具
NO_RESULT = "（沒有相關記憶）"                       # 和訓練資料（nslm.runtime.memory）同一句


@dataclass
class ToolDef:
    spec: CallSpec
    handler: Callable[[Dict[str, Any]], str]
    risk: str = GREEN
    label: str = ""                                  # 介面上的小標記：「想起了」「記住了」「看了時間」「算了一下」


@dataclass
class ToolRecord:
    name: str
    args: Dict[str, Any]
    result: str
    risk: str
    label: str
    undo: Optional[str] = None                       # 黃燈：可以撤銷的項目 id


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: Dict[str, ToolDef] = {}
        self.log: List[ToolRecord] = []              # 這一輪執行過的工具（介面顯示、帳本）
        self.on_write: Optional[Callable[[ToolRecord], None]] = None

    def register(self, tool: ToolDef) -> None:
        if tool.risk not in (GREEN, YELLOW, RED):
            raise ValueError(f"風險等級不合法：{tool.risk}")
        self.tools[tool.spec.name] = tool

    def exposed(self, trained: Sequence[str] = TRAINED_TOOLS) -> List[CallSpec]:
        """放進 system 工具表的工具：模型訓練過、而且不是紅燈。順序照 trained（和訓練時一樣）。"""
        return [self.tools[n].spec for n in trained if n in self.tools and self.tools[n].risk != RED]

    def handlers(self) -> Dict[str, Callable[[Dict[str, Any]], str]]:
        """給 Session 的 tool_handlers：每個呼叫都經過 run()（風險檢查＋記錄）。"""
        return {name: (lambda args, _n=name: self.run(_n, args)) for name in self.tools}

    def run(self, name: str, args: Dict[str, Any]) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"錯誤：沒有 {name} 這個工具"
        if tool.risk == RED:
            return "錯誤：這個工具不能由模型呼叫"
        result = str(tool.handler(dict(args)))
        rec = ToolRecord(name, dict(args), result, tool.risk, tool.label)
        if tool.risk == YELLOW and result.startswith("已記住 ["):
            rec.undo = result[len("已記住 ["):].rstrip("]")
        self.log.append(rec)
        if tool.risk == YELLOW and self.on_write:
            self.on_write(rec)
        return result

    def take_log(self) -> List[ToolRecord]:
        out, self.log = self.log, []
        return out


# ----------------------------------------------------------------------------- calc：安全的四則運算
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_TRANS = str.maketrans({"×": "*", "＊": "*", "÷": "/", "／": "/", "＋": "+", "－": "-", "−": "-", "（": "(", "）": ")",
                        "％": "%", "，": "", ",": "", "＝": "", "=": "", "^": "**", " ": "", "　": ""})


def calc(expr: str) -> str:
    """只允許數字、+ - * / // % ** 與括號；次方的指數限制在 ±64、結果超過 1e15 就拒絕。不用 eval。"""
    s = (expr or "").translate(_TRANS)
    for d in "０１２３４５６７８９．":
        s = s.replace(d, "0123456789."["０１２３４５６７８９．".index(d)])
    if not s or len(s) > 80:
        return "錯誤：算式太長或是空的"
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return "錯誤：看不懂這個算式"

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 64:
                raise ValueError("指數太大")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        raise ValueError("不允許的寫法")

    try:
        v = ev(tree)
    except ZeroDivisionError:
        return "錯誤：不能除以 0"
    except (ValueError, OverflowError, TypeError):
        return "錯誤：不允許的算式"
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v) or abs(v) > 1e15:
            return "錯誤：結果太大"
        v = round(v, 6)
        v = int(v) if v == int(v) else v
    elif abs(v) > 10 ** 15:
        return "錯誤：結果太大"
    return f"{expr.strip()} = {v}"


# ----------------------------------------------------------------------------- now：現在時間
_WK = "一二三四五六日"


def now_text(t: Optional[_dt.datetime] = None) -> str:
    t = t or _dt.datetime.now()
    h = t.hour
    part = "凌晨" if h < 5 else "早上" if h < 11 else "中午" if h < 13 else "下午" if h < 18 else "晚上"
    h12 = 12 if h % 12 == 0 else h % 12
    return f"現在是 {t.year} 年 {t.month} 月 {t.day} 日（星期{_WK[t.weekday()]}）{part} {h12}:{t.minute:02d}"


# ----------------------------------------------------------------------------- 預設的工具組
def default_registry(memdb=None, clock: Callable[[], _dt.datetime] = _dt.datetime.now) -> ToolRegistry:
    """memdb：nslm.runtime.memdb.MemoryDB（WebUI 的記憶庫）。沒有記憶庫（臨時對話）時，記憶工具回「沒有相關記憶」、不寫入。"""
    from nslm.runtime.memory import MemoryStore, age_label

    reg = ToolRegistry()

    def mem_search(args: Dict[str, Any]) -> str:
        """和訓練資料同一種格式：`- n3（2 週前）使用者養了一隻叫麻糬的貓`。檔案卡（事實）已經常駐在上下文，這裡只搜筆記。"""
        if memdb is None:
            return NO_RESULT
        k = min(max(int(args.get("k", 3) or 3), 1), 5)
        today = clock().date().isoformat()
        lines = []
        for n in memdb.search(str(args.get("q", "")), k):
            age = age_label(n.time[:10], today)
            lines.append(f"- {n.id}{'（' + age + '）' if age else ''}{n.text}")
        return "\n".join(lines) or NO_RESULT

    def mem_save(args: Dict[str, Any]) -> str:
        text = str(args.get("text", "")).strip()
        if not text:
            return "沒有內容，未儲存"
        if memdb is None:
            return "這段是臨時對話，沒有記下來"
        note = memdb.add_note(text, tags=str(args.get("tags", "")), source="模型記下")
        if note is None:
            return "已經記得了"                         # 重複或敏感資料（密碼、卡號）：不寫入
        return f"已記住 [{note.id}]"

    specs = {sp.name: sp for sp in MemoryStore().tool_specs()}    # 和訓練時 system 裡的工具表一字不差
    reg.register(ToolDef(specs["mem_search"], mem_search, GREEN, "想起了"))
    reg.register(ToolDef(specs["mem_save"], mem_save, YELLOW, "記住了"))
    reg.register(ToolDef(CallSpec("now", (), desc="查詢現在的日期與時間"), lambda args: now_text(clock()), GREEN, "看了時間"))
    reg.register(ToolDef(CallSpec("calc", (ArgSpec("expr", "str", max_len=80),), desc="計算四則運算，例如 120*3+45"),
                         lambda args: calc(str(args.get("expr", ""))), GREEN, "算了一下"))
    return reg
