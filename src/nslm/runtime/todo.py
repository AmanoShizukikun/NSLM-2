from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from nslm.protocol.calls import ArgSpec, CallSpec
from nslm.protocol.render import PLAN_MARK

PENDING = "待辦"
STATUSES = ("完成", "失敗", "跳過")
MIN_STEPS, MAX_STEPS, STEP_CHARS = 2, 6, 40
ERR_STEPS = f"錯誤：計畫要 {MIN_STEPS} 到 {MAX_STEPS} 步，每一步用；分開"
ERR_NO_PLAN = "錯誤：還沒有計畫，先用 todo_write 列出步驟"
ERR_STATUS = "錯誤：status 只能是 完成、失敗、跳過"
ERR_STEP = "錯誤：step 要是 1 到 {n} 的步驟編號"
ERR_EVIDENCE = "錯誤：第 {id} 步「{text}」的操作沒有成功，不能標成完成。重做一次，或標成失敗"
CONTINUE = "計畫還沒做完：{line}。接著做。"
ALL_DONE = "全部做完了，把結果告訴使用者"
ALL_CLOSED = "都處理完了（{bad}），照實告訴使用者"
SAME_PLAN = "計畫已經列好了。現在做：{id} {text}"
NOTED = "已經記下了。"
RETRY = "第 {id} 步沒成功：重做，或用 todo_update 回報第 {id} 步失敗"
_SPLIT = re.compile(r"[；;\n]+")
_NUM = re.compile(r"^\s*(?:第\s*)?[0-9０-９一二三四五六]{1,2}\s*(?:步)?\s*[.．、:：)）]\s*")


@dataclass
class Step:
    text: str
    status: str = PENDING
    calls: List[Dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {"text": self.text, "status": self.status, "calls": [dict(c) for c in self.calls]}


class TodoList:
    def __init__(self) -> None:
        self.steps: List[Step] = []
        self.live = False

    def current(self) -> Optional[int]:
        return next((i + 1 for i, s in enumerate(self.steps) if s.status == PENDING), None)

    def pending(self) -> List[int]:
        return [i + 1 for i, s in enumerate(self.steps) if s.status == PENDING]

    def line(self) -> str:
        cur = self.current()
        mark = {"完成": "✓", "失敗": "✗", "跳過": "－"}
        parts = [f"{mark.get(s.status) or ('→' if i + 1 == cur else '·')}{i + 1} {s.text}" for i, s in enumerate(self.steps)]
        return PLAN_MARK + "｜".join(parts)

    def rest_line(self) -> str:
        cur = self.current()
        return "｜".join(f"{'→' if i + 1 == cur else '·'}{i + 1} {s.text}" for i, s in enumerate(self.steps) if s.status == PENDING)

    def view(self) -> List[Dict[str, Any]]:
        cur = self.current()
        return [{"id": i + 1, "text": s.text, "status": s.status, "current": i + 1 == cur, "calls": [dict(c) for c in s.calls]}
                for i, s in enumerate(self.steps)]

    def write(self, steps: Any) -> str:
        parts = []
        for raw in _SPLIT.split(str(steps or "")):
            text = _NUM.sub("", " ".join(raw.split())).strip(" 。，、")
            if text:
                parts.append(text[:STEP_CHARS])
        if not (MIN_STEPS <= len(parts) <= MAX_STEPS):
            return ERR_STEPS
        cur = self.current()
        self.live = True
        if cur is not None and parts == [s.text for s in self.steps]:
            return SAME_PLAN.format(id=cur, text=self.steps[cur - 1].text)
        self.steps = [Step(t) for t in parts]
        return f"已列出 {len(parts)} 步。現在做：1 {parts[0]}"

    def update(self, step: Any, status: Any) -> str:
        if not self.steps:
            return ERR_NO_PLAN
        if status not in STATUSES:
            return ERR_STATUS
        i = step if isinstance(step, int) and not isinstance(step, bool) else int(step) if str(step).strip().isdigit() else 0
        if not 1 <= i <= len(self.steps):
            return ERR_STEP.format(n=len(self.steps))
        item = self.steps[i - 1]
        if item.status == status:
            cur = self.current()
            return NOTED + (f"現在做：{cur} {self.steps[cur - 1].text}" if cur is not None else self._closing())
        if status == "完成" and item.calls and not any(c.get("ok") for c in item.calls):
            return ERR_EVIDENCE.format(id=i, text=item.text)
        item.status = status
        return self._closed_step(i, status)

    def _closing(self) -> str:
        bad = [f"第 {j + 1} 步{s.status}" for j, s in enumerate(self.steps) if s.status != "完成"]
        return ALL_CLOSED.format(bad="、".join(bad)) if bad else ALL_DONE

    def _closed_step(self, i: int, status: str) -> str:
        nxt = self.current()
        if nxt is not None:
            return f"{i} {status}。下一步：{nxt} {self.steps[nxt - 1].text}"
        return f"{i} {status}。" + self._closing()

    def record(self, name: str, ok: bool) -> None:
        cur = self.current()
        if cur is not None and len(self.steps[cur - 1].calls) < 12:
            self.steps[cur - 1].calls.append({"name": name, "ok": bool(ok)})

    def advance(self, name: str, ok: bool, done: bool) -> str:
        cur = self.current()
        self.record(name, ok)
        if cur is None or not self.live:
            return ""
        if not done:
            return PLAN_MARK + RETRY.format(id=cur)
        self.steps[cur - 1].status = "完成"
        return PLAN_MARK + self._closed_step(cur, "完成")

    def to_json(self) -> Dict[str, Any]:
        return {"steps": [s.to_json() for s in self.steps]}

    @classmethod
    def from_json(cls, obj: Any) -> "TodoList":
        out = cls()
        if isinstance(obj, dict):
            for s in obj.get("steps") or []:
                if isinstance(s, dict) and str(s.get("text") or "").strip():
                    st = s.get("status") if s.get("status") in STATUSES else PENDING
                    calls = [{"name": str(c.get("name", "")), "ok": bool(c.get("ok"))} for c in s.get("calls") or [] if isinstance(c, dict)]
                    out.steps.append(Step(str(s["text"])[:STEP_CHARS], st, calls[:12]))
            out.steps = out.steps[:MAX_STEPS]
        return out


def tool_specs() -> List[CallSpec]:
    return [
        CallSpec("todo_write", (ArgSpec("steps", "str", max_len=240),),
                 desc="要做三步以上的事先列計畫（一兩步、或幾件一下就好的小事直接做）：每一步寫一個動作，用；分開，2 到 6 步", json=True),
        CallSpec("todo_update", (ArgSpec("step", "int"), ArgSpec("status", "enum", choices=STATUSES)),
                 desc="回報計畫的第 step 步失敗或跳過；用工具做成功的步驟會自動記下，不用回報", json=True),
    ]
