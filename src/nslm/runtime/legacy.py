from __future__ import annotations

import datetime as _dt
from typing import Any, Callable, Dict

from nslm.protocol.calls import CallSpec

from .tools import GREEN, YELLOW, ToolDef, ToolRegistry, default_registry, now_result_text, step_done

TODO_TOOLS = ("todo_write", "todo_update")
LEGACY_TOOLS = ("now", "timer_set", "date_calc") + TODO_TOOLS + ("skill_load",)


class LegacyRegistry(ToolRegistry):
    uncounted = TODO_TOOLS

    def __init__(self) -> None:
        super().__init__()
        self.todo = None
        self.plan_hold = False
        self.skills = None

    def begin_turn(self, context: str = "") -> None:
        super().begin_turn(context)
        if self.todo is not None:
            self.todo.live = False

    def run(self, name: str, args: Dict[str, Any], direct: bool = False) -> str:
        if self.todo is None or name in TODO_TOOLS:
            return super().run(name, args, direct)
        n0 = len(self.log)
        result = super().run(name, args, direct)
        ok = self.log[-1].ok if len(self.log) > n0 else not result.startswith("錯誤")
        if direct or self.plan_hold:
            self.todo.record(name, ok)
            return result
        cue = self.todo.advance(name, ok, step_done(result))
        return f"{result}\n{cue}" if cue else result


def legacy_registry(memdb=None, clock: Callable[[], _dt.datetime] = _dt.datetime.now, reminders=None, device=None,
                    kb=None, web=None, todo=None, skills=None) -> LegacyRegistry:
    from . import datecalc
    from .reminders import timer_spec

    reg = default_registry(memdb, clock, reminders, device, kb, web, registry=LegacyRegistry())
    rem = reg.reminders
    now_v1 = CallSpec("now", (), desc="查詢現在的日期與時間")
    reg.register(ToolDef(CallSpec("now", (), desc="查現在的日期、星期與時間", json=True), lambda args: now_result_text(clock()), GREEN,
                         "看了時間", spec_v1=now_v1))
    reg.register(ToolDef(timer_spec(), lambda args: rem.timer(args.get("minutes"), args.get("label"), clock(), args.get("hours")),
                         YELLOW, "開始計時"))
    reg.register(ToolDef(datecalc.tool_spec_zh(), lambda args: datecalc.date_calc_any(args, clock()), GREEN, "算了日期",
                         spec_v2=datecalc.tool_spec()))
    if "device_status" in reg.tools:
        reg.tools["device_status"].spec = CallSpec("device_status", (), desc="查手機的電量、音量、網路、勿擾狀態", json=True)
    from .reminders import add_spec_v3
    reg.tools["remind_add"].spec = add_spec_v3()
    if todo is not None:
        from .todo import tool_specs as todo_specs
        reg.todo = todo
        tw, tu = todo_specs()
        reg.register(ToolDef(tw, lambda args: todo.write(args.get("steps")), GREEN, "列了計畫", cache=False))
        reg.register(ToolDef(tu, lambda args: todo.update(args.get("step"), args.get("status")), GREEN, "更新了計畫", cache=False))
    if skills is not None and len(skills):
        reg.skills = skills
        reg.register(ToolDef(skills.spec(), skills.load, GREEN, "載入了做法"))
    return reg


MAX_CONTINUE = 2
PLAN_ROUNDS = 12
SUB_ROUNDS, SUB_TOKENS, SUB_REPLY = 3, 96, 160
SUB_SYSTEM = "你是分身：只做交代的這一件事，需要就用工具查，做完用一兩句話回報結果。"
SUB_EXCLUDED = ("agent",) + TODO_TOOLS + ("skill_load",)
ERR_SUB = "錯誤：現在不能開分身"


def agent_spec() -> CallSpec:
    from nslm.protocol.calls import ArgSpec
    return CallSpec("agent", (ArgSpec("task", "str", max_len=160),),
                    desc="把一件要查的事交給分身去做，只拿回結果（分身只能查、不能改）", json=True)


def worked_on_plan(result: Any, left_before: int, todo: Any) -> bool:
    return any(c.get("name") in TODO_TOOLS for c in result.tool_calls) or len(todo.pending()) < left_before


def asking(text: str) -> bool:
    t = (text or "").rstrip(" 　\n～~🌸✨☺️😊")
    return t.endswith(("？", "?", "嗎", "呢"))
