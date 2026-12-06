import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.protocol.calls import parse_call, render_tool_call, validate_call
from nslm.runtime.reminders import BAD_WHEN, ReminderStore, first_fire, fmt_when, next_fire, parse_when, tool_specs
from nslm.runtime.tools import TRAINED_TOOLS, YELLOW, default_registry

NOW = dt.datetime(2026, 11, 24, 15, 0)


def at(s):
    return parse_when(s)


def test_when_format():
    assert at("2026-11-25 08:00") == dt.datetime(2026, 11, 25, 8, 0)
    for bad in ("2026-11-25", "2026-11-25 8:00", "2026-02-30 08:00", "2026-13-01 08:00", "2026-11-25 24:00", "明天八點", "", None):
        assert at(bad) is None, bad
    assert fmt_when(at("2026-11-25 08:00")) == "11/25（三）08:00"
    assert fmt_when(at("2027-01-03 21:30")) == "1/3（日）21:30"


def test_next_and_first_fire():
    assert next_fire(at("2026-11-24 09:00"), "none", NOW) is None
    assert next_fire(at("2026-11-24 09:00"), "daily", NOW) == at("2026-11-25 09:00")
    assert next_fire(at("2026-11-01 09:00"), "daily", NOW) == at("2026-11-25 09:00")
    assert next_fire(at("2026-11-27 09:00"), "weekdays", at("2026-11-27 09:00")) == at("2026-11-30 09:00")
    assert first_fire(at("2026-11-24 15:00"), "none", NOW) is None
    assert first_fire(at("2026-11-28 10:00"), "weekdays", NOW) == at("2026-11-30 10:00")


def test_tools_add_list_cancel_texts():
    s = ReminderStore()
    assert s.list_text() == "（沒有提醒）"
    assert s.add("開會", "2026-11-25 08:30", "none", NOW) == "已設定 r1：11/25（三）08:30 開會"
    assert s.add("  吃　藥 ", "2026-11-24 09:00", "daily", NOW) == "已設定 r2：11/25（三）09:00 吃 藥（每天）"
    assert s.add("打卡", "2026-11-28 09:00", "weekdays", NOW) == "已設定 r3：11/30（一）09:00 打卡（平日）"
    assert s.add("開會", "2026-11-25 08:30", None, NOW) == "已經有這個提醒了 r1"
    assert s.add("", "2026-11-25 08:00", "none", NOW) == "沒有內容，未設定"
    assert s.add("x", "明天 08:00", "none", NOW) == BAD_WHEN
    assert s.add("x", "2026-02-30 08:00", "none", NOW) == "錯誤：沒有 2026-02-30 這一天"
    assert s.add("x", "2026-11-24 09:00", "none", NOW) == "錯誤：這個時間已經過了（現在 11/24（二）15:00）"
    assert s.add("x", "2026-11-25 09:00", "monthly", NOW) == "錯誤：repeat 只能是 none、daily、weekdays、weekly"
    assert s.list_text() == "r1 11/25（三）08:30 開會\nr2 11/25（三）09:00 吃 藥（每天）\nr3 11/30（一）09:00 打卡（平日）"
    assert s.cancel(" R3 ") == "已取消 r3：打卡"
    assert s.cancel("r3") == "錯誤：沒有 r3 這個提醒，先用 remind_list 查編號"
    assert s.cancel("開會") == "錯誤：沒有 開會 這個提醒，先用 remind_list 查編號"
    again = ReminderStore.from_json(s.to_json())
    assert again.to_json() == s.to_json()
    assert again.add("新的", "2026-11-26 10:00", "none", NOW).startswith("已設定 r4")


def test_list_is_capped_with_notice():
    s = ReminderStore()
    for k in range(7):
        s.add(f"第{k}件", f"2026-12-0{k + 1} 10:00", "none", NOW)
    lines = s.list_text().split("\n")
    assert len(lines) == 6 and lines[-1] == "（還有 2 個）" and lines[0] == "r1 12/1（二）10:00 第0件"
    full = ReminderStore()
    for k in range(50):
        assert full.add(f"第 {k}", "2026-12-01 10:00", "none", NOW).startswith("已設定")
    assert full.add("第 51 個", "2026-12-01 10:00", "none", NOW) == "錯誤：提醒太多了（最多 50 個），先取消幾個"


def test_fire_removes_one_off_and_advances_repeating():
    s = ReminderStore()
    s.add("開會", "2026-11-25 08:00", "none", NOW)
    s.add("吃藥", "2026-11-24 21:00", "daily", NOW)
    assert s.fire(NOW) == []
    fired = s.fire(at("2026-11-25 08:00"))
    assert [(f["id"], f["text"]) for f in fired] == [("r2", "吃藥"), ("r1", "開會")]
    assert s.list_text() == "r2 11/25（三）21:00 吃藥（每天）"
    assert s.fire(at("2026-11-25 08:00")) == []


def test_v2_specs_are_json_and_registry_versions():
    specs = list(tool_specs())
    assert [sp.name for sp in specs] == ["remind_add", "remind_list", "remind_cancel"] and all(sp.json for sp in specs)
    raw = render_tool_call("remind_add", {"text": "開會", "when": "2026-11-25 08:30"}, specs)
    assert raw == '{"name":"remind_add","arguments":{"text":"開會","when":"2026-11-25 08:30"}}'
    assert validate_call(parse_call(raw), specs).args == {"text": "開會", "when": "2026-11-25 08:30"}
    reg = default_registry(None, clock=lambda: NOW)
    five = ("mem_search", "mem_save", "remind_add", "remind_list", "remind_cancel")
    assert [sp.name for sp in reg.exposed(five, 2)] == list(five) and all(sp.json for sp in reg.exposed(five, 2))
    v1 = reg.exposed(TRAINED_TOOLS)
    assert [sp.name for sp in v1] == ["mem_search", "mem_save"] and not any(sp.json for sp in v1)
    assert [a.name for a in v1[0].args] == ["q", "k"]
    assert reg.exposed(five, 1) == v1
    assert reg.run("remind_add", {"text": "開會", "when": "2026-11-25 08:30"}) == "已設定 r1：11/25（三）08:30 開會"
    rec = reg.take_log()[-1]
    assert rec.risk == YELLOW and rec.undo == "r1" and rec.label == "設了提醒"
    assert reg.run("remind_list", {}) == "r1 11/25（三）08:30 開會"
    assert reg.run("remind_cancel", {"id": rec.undo}) == "已取消 r1：開會"
