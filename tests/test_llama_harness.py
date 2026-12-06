import datetime as dt
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
L = importlib.import_module("nslm.eval.llamaharness")

NOW = dt.datetime(2026, 12, 3, 14, 30)


def tool_message(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def say(text):
    return {"role": "assistant", "content": text}


class ScriptedModel:
    thinking = False
    max_tokens = 256

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, tools, tool_choice, max_tokens=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in tools], "choice": tool_choice})
        return self.replies.pop(0), 7


def chat_with(*replies, mode="auto"):
    model = ScriptedModel(*replies)
    return L.HarnessChat(model, L.build_registry(lambda: NOW, mode), lambda: NOW), model


def test_schema_keeps_types_choices_and_required_arguments():
    chat, _ = chat_with()
    schema = {s.name: L.tool_schema(s)["function"]["parameters"] for s in chat.specs()}
    add = schema["remind_add"]
    assert add["required"] == ["text", "hour"]
    assert add["properties"]["hour"] == {"type": "integer"}
    assert "下週三" in add["properties"]["day"]["enum"]
    assert schema["flashlight_set"]["properties"]["on"] == {"type": "boolean"}
    assert len(schema) == len(L.TABLE)


def test_model_call_runs_through_the_registry_and_result_goes_back():
    chat, model = chat_with(tool_message("now"), say("下午兩點半，星期四。"))
    record = chat.turn("現在幾點？")
    assert [(c.name, c.result) for c in record.calls()] == [("now", "現在：2026-12-03（星期四）14:30")]
    assert record.reply() == "下午兩點半，星期四。"
    assert model.requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c-now", "content": "現在：2026-12-03（星期四）14:30"}


def test_call_that_breaks_the_spec_gets_an_error_instead_of_running():
    chat, _ = chat_with(tool_message("remind_add", text="開會"), tool_message("volume_set", level="大聲"),
                        tool_message("send_message", to="小雨"), tool_message("remind_add", text="開會", hour=9, day="大後天"),
                        say("要幾點提醒你？"))
    record = chat.turn("提醒我開會")
    assert [c.result for c in record.calls()] == ["錯誤：少了 hour", "錯誤：level 要是整數", "錯誤：沒有 send_message 這個工具",
                                                  "錯誤：day=大後天 不在可以選的值裡"]
    assert "開會" not in chat.reg.reminders.list_text()


def test_unfinished_plan_gets_a_continue_event_until_every_step_is_closed():
    chat, model = chat_with(tool_message("todo_write", steps="查社費；看電量；算總額"), tool_message("kb_search", query="晨光棋社 社費"),
                            say("社費查到了，是 180 元。"), tool_message("device_status"), tool_message("calc", expr="180*3"),
                            say("都做完了：540 元。"))
    record = chat.turn("幫我查社費、看電量、算三個人的總額")
    assert record.passes == 2
    assert record.calls()[1].result.endswith("〔計畫〕1 完成。下一步：2 看電量")
    assert record.calls()[3].result == "180*3 = 540\n〔計畫〕3 完成。全部做完了，把結果告訴使用者"
    events = [m["content"] for m in chat.messages if m["role"] == "user" and m["content"].startswith(L.EVENT_MARK)]
    assert events == [L.EVENT_MARK + "計畫還沒做完：→2 看電量｜·3 算總額。接著做。"]
    assert record.plan == "〔計畫〕✓1 查社費｜✓2 看電量｜✓3 算總額"
    assert not model.replies


def test_question_to_the_user_stops_the_plan_from_being_continued():
    chat, _ = chat_with(tool_message("todo_write", steps="查集合地點；設提醒"), tool_message("kb_search", query="石橋散步團 集合地點"),
                        say("集合地點在桂花亭。提醒要設幾點？"))
    record = chat.turn("查集合地點，再設提醒叫我出門")
    assert record.passes == 1
    assert chat.reg.todo.pending() == [2]


def test_slash_with_a_sentence_forces_that_tool_on_the_first_response_only():
    chat, model = chat_with(tool_message("calc", expr="65*3"), say("195 元。"))
    record = chat.turn("/calc 一打雞蛋 65 元，買三打")
    assert (model.requests[0]["tools"], model.requests[0]["choice"]) == (["calc"], "required")
    assert (len(model.requests[1]["tools"]), model.requests[1]["choice"]) == (len(L.TABLE), "auto")
    assert record.calls()[0].result == "65*3 = 195"


def test_slash_with_explicit_arguments_runs_before_the_model_speaks():
    chat, model = chat_with(say("開始計時十分鐘。"))
    record = chat.turn("/timer_set minutes=10 label=泡茶")
    first = record.calls()[0]
    assert first.by_user and first.args == {"minutes": 10, "label": "泡茶"} and first.result.startswith("已開始計時")
    assert [m["role"] for m in model.requests[0]["messages"]] == ["system", "user", "assistant", "tool"]


def test_ask_mode_refuses_writes_the_user_did_not_confirm():
    chat, _ = chat_with(tool_message("flashlight_set", on=False), say("你沒有同意，所以沒有關。"), mode="ask")
    record = chat.turn("把手電筒關掉")
    assert record.calls()[0].result == "使用者沒有同意"


def test_sub_agent_gets_a_clean_context_with_read_only_tools():
    chat, model = chat_with(tool_message("agent", task="查藍染入門的上課教室"), tool_message("kb_search", query="藍染入門 上課教室"),
                            say("在拾光教室。"), say("分身查到了：拾光教室。"))
    record = chat.turn("請分身去查藍染入門在哪間教室上課")
    sub_request = model.requests[1]
    assert [m["role"] for m in sub_request["messages"]] == ["system", "user"]
    assert sub_request["messages"][0]["content"] == L.SUB_SYSTEM
    assert not {"remind_add", "mem_save", "flashlight_set", "agent", "todo_write", "skill_load"} & set(sub_request["tools"])
    call = record.calls()[0]
    assert call.result == "在拾光教室。" and [c.name for s in call.sub for c in s.calls] == ["kb_search"]
    assert chat.reg.mode == "auto"


def test_tool_budget_ends_with_a_response_that_cannot_call_tools():
    chat, model = chat_with(*[tool_message("device_status")] * L.PLAIN_ROUNDS, say("電量 37%。"))
    chat.table = tuple(n for n in L.TABLE if n not in ("todo_write", "todo_update"))
    chat.turn("電量多少？")
    assert [r["choice"] for r in model.requests] == ["auto"] * L.PLAIN_ROUNDS + ["none"]


def test_report_lists_each_scenario_with_its_calls():
    chat, _ = chat_with(tool_message("now"), say("星期四。"))
    scenario = L.Scenario("問時間", ("今天星期幾",))
    text = L.report([(scenario, [chat.turn("今天星期幾")])], "模型", "設定", "- `now()`")
    assert "| 1 | 問時間 | auto | now | 2 | 0 |" in text
    assert "- 呼叫 `now` {}" in text and "    - 結果：現在：2026-12-03（星期四）14:30" in text
