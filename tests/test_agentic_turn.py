import datetime as dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from _fake_agent import ScriptedEngine

from nslm.runtime import GenConfig
from nslm.runtime.device import SimDevice
from nslm.runtime.kb import KnowledgeBase
from nslm.runtime.memdb import MemoryDB
from nslm.runtime.session import Session
from nslm.runtime.tools import ERR_TAINTED, REPEAT_NOTE, default_registry
from nslm.runtime.web import WebSearch

NOW = dt.datetime(2026, 12, 2, 15, 0)
ALL = ("mem_search", "mem_save", "calc", "kb_search", "web_search", "volume_set")
WIKI = json.dumps({"query": {"pages": {"1": {"index": 1, "title": "玉山", "extract": "玉山是臺灣的最高峰，海拔3952公尺。"}}}}, ensure_ascii=False).encode()


def call(name, **args):
    return json.dumps({"name": name, "arguments": args}, ensure_ascii=False, separators=(",", ":"))


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from nslm.paths import repo_path
    tdir = repo_path("models/tokenizer/bbpe32k-zh3")
    if not (tdir / "tokenizer.json").exists():
        pytest.skip("沒有正式的 tokenizer")
    return AutoTokenizer.from_pretrained(str(tdir))


def make(tok, tmp_path, enabled=None, reflect=True, rounds=4):
    mem = MemoryDB(tmp_path / "mem")
    mem.add_note("使用者下個月要去爬玉山", tags="爬山 玉山")
    kb = KnowledgeBase()
    kb.add("登山須知", "玉山主峰線單程約 10.9 公里，一般安排兩天一夜。入園要先申請許可。")
    reg = default_registry(mem, clock=lambda: NOW, device=SimDevice(), kb=kb, web=WebSearch(fetch=lambda u: WIKI))
    vocab = Session._vocab_of(tok)
    eng = ScriptedEngine(tok, vocab.token_bytes)
    sess = Session(eng, tok, thinking=True, tools=reg.exposed(ALL, 2, enabled), tool_handlers=reg.handlers(), vocab=vocab,
                   max_tool_rounds=rounds, max_result_tokens=96, reflect=reflect,
                   gen=GenConfig(max_new_tokens=200, max_think_tokens=256, temperature=0.0, seed=0))
    return sess, eng, reg


def turn(sess, eng, reg, user, script):
    eng.play(script)
    reg.begin_turn(user)
    return sess.reply(user, thinking=True, tools=True).result


def test_multi_source_with_reflection(tok, tmp_path):
    sess, eng, reg = make(tok, tmp_path)
    r = turn(sess, eng, reg, "我要去的那座山有多高？要走多久？", [
        ("think", "先查記憶：使用者要去哪座山"),
        ("call", call("mem_search", query="爬山")),
        ("note", "是玉山。路程查知識庫"),
        ("call", call("kb_search", query="玉山 路程")),
        ("note", "還缺高度，查網頁"),
        ("call", call("web_search", query="玉山 海拔")),
        ("note", "資料齊了"),
        ("text", "玉山海拔 3952 公尺，主峰線單程約 10.9 公里，一般走兩天一夜。")])
    assert [c["name"] for c in r.tool_calls] == ["mem_search", "kb_search", "web_search"]
    assert "使用者下個月要去爬玉山" in r.tool_calls[0]["result"]
    assert r.tool_calls[1]["result"].startswith("- [登山須知] ") and "10.9 公里" in r.tool_calls[1]["result"]
    assert r.tool_calls[2]["result"] == "[w1] 玉山｜玉山是臺灣的最高峰，海拔3952公尺。（zh.wikipedia.org）"
    assert [c.get("think") for c in r.tool_calls] == ["是玉山。路程查知識庫", "還缺高度，查網頁", "資料齊了"]
    assert r.reasoning == "先查記憶：使用者要去哪座山" and r.final_text.startswith("玉山海拔 3952 公尺")
    msg = sess.history()[-1]
    assert [c.get("think") for c in msg["tool_calls"]] == ["是玉山。路程查知識庫", "還缺高度，查網頁", "資料齊了"]
    n0 = len(sess.tokens)
    out = sess.idle()
    assert out["think_dropped"] > 0 and len(sess.tokens) < n0
    r2 = turn(sess, eng, reg, "謝謝", [("think", "不需要工具。"), ("text", "不客氣。")])
    assert r2.tool_calls == [] and r2.final_text == "不客氣。"


def test_reflection_is_off_for_models_without_the_capability(tok, tmp_path):
    sess, eng, reg = make(tok, tmp_path, reflect=False, rounds=3)
    r = turn(sess, eng, reg, "我要去哪座山？", [
        ("think", "查記憶"), ("call", call("mem_search", query="爬山")), ("note", "這段不應該出現"), ("text", "你要去玉山。")])
    assert [c["name"] for c in r.tool_calls] == ["mem_search"] and "think" not in r.tool_calls[0]
    assert "這段不應該出現" not in (r.reasoning or "") and r.final_text


def test_round_limit_and_repeat(tok, tmp_path):
    sess, eng, reg = make(tok, tmp_path, rounds=2)
    r = turn(sess, eng, reg, "幫我算", [
        ("think", "算"), ("call", call("calc", expr="1+1")), ("call", call("calc", expr="1+1")), ("call", call("calc", expr="2+2")),
        ("text", "好了。")])
    assert [c["name"] for c in r.tool_calls] == ["calc", "calc"]
    assert r.tool_calls[0]["result"] == "1+1 = 2" and r.tool_calls[1]["result"].startswith(REPEAT_NOTE)
    assert r.stop_reason in ("eos", "length")


def test_a_repeated_call_closes_tools_so_the_turn_ends_with_a_reply(tok, tmp_path):
    sess, eng, reg = make(tok, tmp_path, rounds=6)
    r = turn(sess, eng, reg, "玉山多高", [
        ("think", "查玉山高度"), ("call", call("web_search", query="玉山")), ("note", "w1 寫 3952 公尺，再確認一次"),
        ("call", call("web_search", query="玉山")), ("note", "結果一樣，照 w1 回答"),
        ("call", call("web_search", query="玉山 海拔")), ("text", "玉山海拔 3952 公尺。")])
    assert [c["args"]["query"] for c in r.tool_calls] == ["玉山", "玉山"]
    assert r.tool_calls[1]["result"].startswith(REPEAT_NOTE) and r.tool_calls[1].get("think") == "結果一樣，照 w1 回答"
    assert r.final_text == "玉山海拔 3952 公尺。"


def test_web_result_locks_writes_for_the_rest_of_the_turn(tok, tmp_path):
    sess, eng, reg = make(tok, tmp_path)
    r = turn(sess, eng, reg, "查玉山然後把音量關掉", [
        ("think", "先查"), ("call", call("web_search", query="玉山")), ("call", call("volume_set", level=0)), ("text", "查好了。")])
    assert [c["name"] for c in r.tool_calls] == ["web_search", "volume_set"]
    assert r.tool_calls[1]["result"] == ERR_TAINTED and reg.tainted
    r = turn(sess, eng, reg, "把音量關掉", [("think", "調音量"), ("call", call("volume_set", level=0)), ("text", "關了。")])
    assert r.tool_calls[0]["result"] == "音量已調到 0%"


def test_disabled_tools_are_not_in_the_table_or_the_grammar(tok, tmp_path):
    sess, eng, reg = make(tok, tmp_path, enabled=["mem_search", "calc"])
    assert [s.name for s in sess.tools] == ["mem_search", "calc"]
    r = turn(sess, eng, reg, "查玉山多高", [("think", "查網頁"), ("call", call("web_search", query="玉山")), ("text", "查不到。")])
    assert all(c["name"] in ("mem_search", "calc") for c in r.tool_calls)
    assert r.tool_calls and "web_search" not in [c["name"] for c in r.tool_calls]


def test_context_parts_split_system_memory_and_chat(tok, tmp_path):
    sess, eng, reg = make(tok, tmp_path)
    sess.load_history([{"role": "memory", "content": "使用者喜歡爬山"}, {"role": "user", "content": "嗨"},
                       {"role": "assistant", "content": "嗨！"}])
    parts = sess.context_parts()
    system = sum(len(s.ids) for s in sess.segs if s.kind == "system")
    assert parts["system"] == system > 0
    assert 0 < parts["memory"] < sess.context_tokens - system


def test_a_reminder_without_a_time_gets_an_error_result_instead_of_ending_the_turn(tok):
    from nslm.runtime.reminders import ERR_NEED_HOUR, ReminderStore
    reg = default_registry(None, clock=lambda: NOW, reminders=ReminderStore())
    vocab = Session._vocab_of(tok)
    eng = ScriptedEngine(tok, vocab.token_bytes)
    sess = Session(eng, tok, thinking=True, tools=reg.exposed(("remind_add",), 4), tool_handlers=reg.handlers(), vocab=vocab,
                   max_tool_rounds=2, max_result_tokens=96, reflect=True,
                   gen=GenConfig(max_new_tokens=200, max_think_tokens=256, temperature=0.0, seed=0))
    r = turn(sess, eng, reg, "提醒我吃藥", [
        ("think", "他要我提醒吃藥，但沒說幾點"), ("call", call("remind_add", text="吃藥")),
        ("note", "沒有時間設不了，要問他幾點"), ("text", "要幾點提醒你吃藥呢？")])
    assert [c["result"] for c in r.tool_calls] == [ERR_NEED_HOUR] and r.final_text == "要幾點提醒你吃藥呢？"
