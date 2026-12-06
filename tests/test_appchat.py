import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from _fake_agent import ScriptedEngine

from nslm.runtime import appchat as A
from nslm.runtime import harness
from nslm.runtime.service import ERR_TOOLS_OFF, PENDING, decide_tool
from nslm.runtime.session import Session
from nslm.runtime.tools import ERR_DENIED, LEGACY_MEMORY, MEMFILE_TOOLS

NOW = "2026-12-03 14:30"
TOOLS = ("current_time", "calc", "remind_add", "remind_list", "remind_cancel", "kb_search") + MEMFILE_TOOLS


def call(_tool, **args):
    return json.dumps({"name": _tool, "arguments": args}, ensure_ascii=False, separators=(",", ":"))


@pytest.fixture(scope="module")
def toks():
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    from nslm.paths import repo_path
    tdir = repo_path("models/tokenizer/bbpe32k-zh3")
    if not (tdir / "tokenizer.json").exists():
        pytest.skip("沒有正式的 tokenizer")
    return AutoTokenizer.from_pretrained(str(tdir)), Tokenizer.from_file(str(tdir / "tokenizer.json"))


class Client:
    def __init__(self, toks, tmp_path, conv_id="c1"):
        hf, raw = toks
        self.eng = ScriptedEngine(hf, Session._vocab_of(raw).token_bytes)
        caps = {"tools": list(TOOLS), "tool_protocol": 4, "tool_think": True, "tool_reflect": True}
        self.model = A.harness_model("fake", self.eng, raw, caps, False)
        self.app = A.AppChat(scratch=tmp_path)
        self.files = []
        self.reminders = {"seq": 0, "items": []}
        self.msgs = []
        self.overflow = []
        self.conv_id = conv_id
        self.compact = None
        self.autocompact = 0

    def body(self, text, role="user", tools=True, **options):
        return {"model": "fake", "messages": self.msgs + [{"role": role, "content": text}], "tools": tools, "now": NOW,
                "conv_id": self.conv_id, "reminders": self.reminders, "memory_files": self.files, "temperature": 0,
                "overflow": self.overflow, "options": {"tools": tools, "autocompact": self.autocompact, **options}}

    def turn(self, text, *scripts, role="user", tools=True, on_delta=None, **options):
        self.eng.play(*(scripts or [[("think", "想一下"), ("text", "嗯。")]]))
        deltas = []

        def emit(d):
            deltas.append(d)
            if on_delta:
                on_delta(d)

        out = self.app.chat(self.body(text, role, tools, **options), self.model, None, emit)
        for d in deltas:
            self.apply(d)
        if role == "user" and out.finish not in ("slash", "mention"):
            self.msgs += [{"role": "user", "content": text}, {"role": "assistant", "content": out.content}]
        return out, deltas

    def apply(self, d):
        rec = d.get("nslm_tool") or {}
        if "reminders" in rec:
            self.reminders = rec["reminders"]
        if rec.get("memfile"):
            f = rec["memfile"]
            self.files = [x for x in self.files if x["title"] != f["title"]]
            if isinstance(f["body"], str):
                self.files.insert(0, {"title": f["title"], "body": f["body"]})
        if d.get("nslm_setting", {}).get("key") == "autocompact":
            self.autocompact = d["nslm_setting"]["value"]
        if "nslm_compact" in d:
            self.compact = None if d["nslm_compact"].get("reset") else d["nslm_compact"]


def tools_of(deltas):
    return [d["nslm_tool"] for d in deltas if "nslm_tool" in d]


def text_of(deltas):
    return "".join(d.get("content", "") for d in deltas)


def test_memory_files_live_in_the_client(toks, tmp_path):
    c = Client(toks, tmp_path)
    c.files = [{"title": "飲食", "body": "- [stated] 對花生過敏"}]
    out, deltas = c.turn("我住在台中，幫我記著", [("think", "記下住處"), ("call", call("mem_write", title="住處", content="[stated] 住在台中")),
                                            ("text", "記好了。")])
    rec = tools_of(deltas)
    assert [r["name"] for r in rec] == ["mem_write"] and rec[0]["ok"] and rec[0]["result"].startswith("已儲存")
    assert rec[0]["memfile"] == {"title": "住處", "body": "- [stated] 住在台中", "before": None}
    assert out.content == "記好了。" and text_of(deltas) == "記好了。" and out.finish == "stop"
    assert [f["title"] for f in c.files] == ["住處", "飲食"]
    _, deltas = c.turn("我對什麼過敏？", [("think", "讀記憶"), ("call", call("mem_read", titles="飲食")), ("text", "花生。")])
    rec = tools_of(deltas)
    assert rec[0]["name"] == "mem_read" and "對花生過敏" in rec[0]["result"] and "memfile" not in rec[0]
    _, deltas = c.turn("忘掉住處", [("think", "刪掉"), ("call", call("mem_delete", title="住處")), ("text", "刪掉了。")])
    assert tools_of(deltas)[0]["memfile"] == {"title": "住處", "body": None, "before": "- [stated] 住在台中"}
    assert [f["title"] for f in c.files] == ["飲食"]
    assert not list(tmp_path.glob("nslm-turn-*"))


def test_reminders_come_back_as_the_whole_store(toks, tmp_path):
    c = Client(toks, tmp_path)
    _, deltas = c.turn("半小時後提醒我喝水", [("think", "設提醒"), ("call", call("remind_add", text="喝水", in_minutes=30)), ("text", "好。")])
    rec = tools_of(deltas)[0]
    assert rec["name"] == "remind_add" and rec["result"].startswith("已設定")
    assert [(r["text"], r["when"]) for r in c.reminders["items"]] == [("喝水", "2026-12-03 15:01")]
    _, deltas = c.turn("有哪些提醒", [("think", "看清單"), ("call", call("remind_list")), ("text", "一個。")])
    assert "reminders" not in tools_of(deltas)[0] and "喝水" in tools_of(deltas)[0]["result"]
    r = A.reminders_op("fire", c.reminders, {}, "2026-12-03 15:02")
    assert [f["text"] for f in r["out"]] == ["喝水"] and r["store"]["items"] == []
    r = A.reminders_op("add", r["store"], {"text": "睡覺", "when": "2026-12-03 23:00"}, NOW)
    assert r["out"].startswith("已設定") and len(r["store"]["items"]) == 1
    with pytest.raises(A.AppChatError):
        A.reminders_op("add", {}, {}, "明天")
    with pytest.raises(A.AppChatError):
        A.reminders_op("drop", {}, {}, NOW)


def test_slash_commands_answer_directly(toks, tmp_path):
    c = Client(toks, tmp_path)
    out, deltas = c.turn("/calc expr=12*3", [("think", "照做"), ("call", call("calc", expr="1+1")), ("text", "是 36。")])
    assert out.finish == "stop" and out.content == "是 36。"
    assert [(r["name"], r["args"], r["result"]) for r in tools_of(deltas)] == [("calc", {"expr": "12*3"}, "12*3 = 36")]
    c.model["tools"] = tuple(t for t in TOOLS if t != "calc")
    out, deltas = c.turn("/calc expr=12*3")
    assert (out.finish, out.slash, out.content) == ("slash", "call", "12*3 = 36")
    assert tools_of(deltas) == [{"name": "calc", "args": {"expr": "12*3"}, "result": "12*3 = 36", "label": "算了一下", "risk": "green",
                                 "ok": True, "direct": True}]
    out, deltas = c.turn("/autocompact 3k")
    assert out.slash == "harness" and c.autocompact == 3000 and "3000" in out.content
    out, _ = c.turn("/compact")
    assert out.content == harness.COMPACT_NOTHING
    out, _ = c.turn("/calc expr=1+1", tools=False)
    assert out.finish == "slash" and out.slash == "error"
    out, deltas = c.turn("@網頁 明天天氣", tools=False)
    assert (out.finish, out.content) == ("mention", ERR_TOOLS_OFF) and text_of(deltas) == ERR_TOOLS_OFF


def test_ask_mode_waits_for_the_client(toks, tmp_path):
    c = Client(toks, tmp_path)
    asked = []

    def answer(allow):
        def on_delta(d):
            if "nslm_confirm" in d:
                cf = d["nslm_confirm"]
                asked.append((cf["name"], cf["args"]))
                assert cf["id"] in PENDING
                threading.Thread(target=decide_tool, args=(cf["id"], allow, False)).start()
        return on_delta

    script = [("think", "記下來"), ("call", call("mem_write", title="寵物", content="[stated] 養了一隻貓")), ("text", "好。")]
    _, deltas = c.turn("我養了一隻貓", script, on_delta=answer(False), mode="ask")
    assert asked == [("mem_write", {"title": "寵物", "content": "[stated] 養了一隻貓"})]
    assert tools_of(deltas)[0]["result"] == ERR_DENIED and not tools_of(deltas)[0]["ok"] and c.files == []
    c.msgs = []
    _, deltas = c.turn("我養了一隻貓", script, on_delta=answer(True), mode="ask")
    assert len(asked) == 2 and tools_of(deltas)[0]["ok"] and [f["title"] for f in c.files] == ["寵物"]
    assert not PENDING


def test_compaction_follows_the_client_history(toks, tmp_path):
    c = Client(toks, tmp_path)
    for i in range(3):
        c.msgs += [{"role": "user", "content": f"第 {i + 1} 件事：我的車停在 B{i + 1} 車位"}, {"role": "assistant", "content": "記住了。"}]
    out, deltas = c.turn("/compact 車位")
    ev = c.compact
    assert out.slash == "harness" and ev["manual"] and (ev["folded"], ev["upto"]) == (4, 4)
    assert ev["summary"].startswith("重點：車位。") and "B1" in ev["summary"]
    _, deltas = c.turn("那第一件事是什麼？", [("think", "看摘要"), ("text", "車停在 B1。")])
    assert not any("nslm_compact" in d for d in deltas)
    c.msgs[3]["content"] = "重新生成過的回覆"
    _, deltas = c.turn("還記得嗎？", [("think", "想想"), ("text", "記得。")])
    assert {"nslm_compact": {"reset": True}} in deltas and c.compact is None
    c2 = Client(toks, tmp_path / "b", conv_id="c2")
    c2.autocompact = 600
    for i in range(14):
        c2.msgs += [{"role": "user", "content": f"第 {i + 1} 句"}, {"role": "assistant", "content": "嗯。"}]
    _, deltas = c2.turn("接著聊", [("think", "回應"), ("text", "好。")])
    ev = next(d["nslm_compact"] for d in deltas if "nslm_compact" in d)
    assert not ev["manual"] and ev["upto"] == ev["folded"] > 0 and c2.model["agent"] is None


def test_event_turn_reads_only(toks, tmp_path):
    c = Client(toks, tmp_path)
    c.msgs = [{"role": "user", "content": "三點提醒我喝水"}, {"role": "assistant", "content": "好。"}]
    out, deltas = c.turn("提醒時間到了：12/3（四）15:00 喝水", [("think", "提醒她"), ("text", "該喝水囉。")], role="event")
    assert out.content == "該喝水囉。" and out.finish == "stop" and len(c.msgs) == 2


def test_catalog_lists_the_board_tools(tmp_path):
    cat = A.AppChat(scratch=tmp_path).catalog(("calc",))
    names = {t["name"] for t in cat["tools"]}
    assert set(MEMFILE_TOOLS) <= names and {"current_time", "calc", "remind_add", "kb_search"} <= names
    assert not names & set(LEGACY_MEMORY) and "flashlight_set" not in names and "web_search" not in names
    assert [m["name"] for m in cat["commands"]] == ["compact", "autocompact"] and cat["trained"] == ["calc"]
    assert not list(tmp_path.iterdir())


def test_bad_requests():
    app = A.AppChat()
    for body in ({}, {"messages": []}, {"messages": [{"role": "assistant", "content": "嗨"}]},
                 {"messages": [{"role": "tool", "content": "x"}]}):
        with pytest.raises(A.AppChatError):
            app.chat(body, {}, None, lambda d: None)
