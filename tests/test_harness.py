import datetime as dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from _fake_agent import ScriptedEngine

from nslm.runtime import GenConfig, harness, slash
from nslm.runtime import compact as C
from nslm.runtime.agent import turn_now
from nslm.runtime.device import SimDevice
from nslm.runtime.kb import KnowledgeBase
from nslm.runtime.memdb import MemoryDB
from nslm.runtime.memfiles import MemoryFiles
from nslm.runtime.reminders import ReminderStore
from nslm.runtime.service import ChatRequest, prepare_turn
from nslm.runtime.session import Session
from nslm.runtime.sessions import SessionStore, safe_id
from nslm.runtime.todo import TodoList
from nslm.runtime.tools import ALWAYS, ERR_DENIED, ERR_LOOP, ERR_RULE_DENY, default_registry

NOW = dt.datetime(2026, 12, 3, 14, 30)
TOOLS = ("current_time", "calc", "mem_search", "mem_save", "kb_search", "remind_add")


def call(_tool, **args):
    return json.dumps({"name": _tool, "arguments": args}, ensure_ascii=False, separators=(",", ":"))


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from nslm.paths import repo_path
    tdir = repo_path("models/tokenizer/bbpe32k-zh3")
    if not (tdir / "tokenizer.json").exists():
        pytest.skip("沒有正式的 tokenizer")
    return AutoTokenizer.from_pretrained(str(tdir))


class World:
    def __init__(self, tok, tmp_path, tools=TOOLS, conv_id="c1"):
        vocab = Session._vocab_of(tok)
        self.eng = ScriptedEngine(tok, vocab.token_bytes)
        self.model = {"name": "fake", "engine": self.eng, "tok": tok, "vocab": vocab, "tools": tools, "tool_protocol": 4,
                      "tool_think": True, "tool_reflect": True}
        self.store = SessionStore(tmp_path / "sessions")
        self.mem = MemoryDB(tmp_path / "mem")
        self.kb = KnowledgeBase()
        self.kb.add("登山須知", "玉山主峰海拔 3952 公尺，單程約 10.9 公里。")
        self.conv_id = conv_id
        self.history = []
        self.gen = GenConfig(max_new_tokens=200, max_think_tokens=128, temperature=0.0, seed=0)

    def turn(self, text, *scripts, route=True, **options):
        req = ChatRequest.from_json({"message": text, "history": self.history, "conv_id": self.conv_id, "options": {"tools": True, **options}})
        conv = harness.Conversation(self.store, self.conv_id)
        reg = default_registry(self.mem, clock=lambda: NOW, reminders=ReminderStore(), device=SimDevice(), kb=self.kb)
        harness.attach(req, reg, conv)
        if route:
            mspecs = reg.exposed(self.model["tools"], 4, req.enabled_tools, req.mode)
            rt = slash.route(text, reg.specs(req.enabled_tools), list(reg.tools), mspecs, (), True)
            if rt is not None:
                assert rt.kind in ("force", "call"), rt
                harness.apply_route(req, rt, mspecs)
        prepare_turn(req, reg)
        events = []
        self.eng.play(*scripts)
        out = harness.run(self.model, req, reg, self.gen, events.append, True)
        out["events"] = events
        out["harness_events"] = harness.finish(req, conv, out["stats"], out["text"], reg.take_log(), max_len=self.eng.max_len,
                                               reasoning=out["reasoning"])
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": out["text"]}]
        sess = out["session"]
        out["scenes"] = [str(s.msg["content"]) for s in sess.segs if s.kind == "scene"]
        out["turns"] = sorted({s.turn for s in sess.segs if s.turn == sess.turn and s.kind in ("user", "assistant", "event")})
        out["idle"] = sess.idle()
        assert self.eng.hist == sess.tokens[:sess.fed] and sess.fed == len(self.eng.hist)
        assert not any(s.think or s.notes or s.volatile for s in sess.segs)
        self.req, self.reg, self.conv = req, reg, conv
        return out


def names(out):
    return [c["name"] for c in out["tool_calls"]]








def test_same_tool_cannot_spin(tok, tmp_path):
    w = World(tok, tmp_path)
    script = [("think", "一直算")] + [("call", call("calc", expr=f"{i}+1")) for i in range(1, 10)] + [("text", "算完了。")]
    out = w.turn("幫我算一堆", script)
    res = [c["result"] for c in out["tool_calls"] if c["name"] == "calc"]
    assert len(res) == harness.TOOL_ROUNDS and not any(r.startswith("錯誤") for r in res)
    reg = default_registry(None, clock=lambda: NOW)
    reg.begin_turn("幫我算一堆")
    got = [reg.run("calc", {"expr": f"{i}+1"}) for i in range(1, 9)]
    assert not any(r.startswith("錯誤") for r in got[:6]) and got[6:] == [ERR_LOOP, ERR_LOOP]


def test_todo_rules():
    t = TodoList()
    assert t.update(1, "完成").startswith("錯誤：還沒有計畫") and t.write("只有一步").startswith("錯誤：計畫要")
    assert t.write("1. 查社費；2、算總額\n第3步：設提醒") == "已列出 3 步。現在做：1 查社費"
    assert [s.text for s in t.steps] == ["查社費", "算總額", "設提醒"] and t.line() == "〔計畫〕→1 查社費｜·2 算總額｜·3 設提醒"
    assert t.update(1, "做完").startswith("錯誤：status") and t.update(4, "完成") == "錯誤：step 要是 1 到 3 的步驟編號"
    assert t.advance("kb_search", True, True) == "〔計畫〕1 完成。下一步：2 算總額"
    assert t.update(1, "完成") == "已經記下了。現在做：2 算總額" and t.current() == 2
    assert t.advance("calc", False, False) == "〔計畫〕第 2 步沒成功：重做，或用 todo_update 回報第 2 步失敗"
    assert t.update(2, "完成").startswith("錯誤：第 2 步「算總額」的操作沒有成功") and t.current() == 2
    assert t.advance("kb_search", True, False) == "〔計畫〕第 2 步沒成功：重做，或用 todo_update 回報第 2 步失敗"
    assert t.update(2, "完成") == "2 完成。下一步：3 設提醒"
    assert t.write("查社費；算總額；設提醒") == "計畫已經列好了。現在做：3 設提醒"
    back = TodoList.from_json(json.loads(json.dumps(t.to_json(), ensure_ascii=False)))
    assert back.line() == t.line() == "〔計畫〕✓1 查社費｜✓2 算總額｜→3 設提醒"
    assert back.advance("remind_add", True, True) == "" and back.current() == 3
    assert t.update(3, "跳過") == "3 跳過。都處理完了（第 3 步跳過），照實告訴使用者"
    assert t.update(3, "跳過") == "已經記下了。都處理完了（第 3 步跳過），照實告訴使用者"
    assert t.update(1, "失敗") == "1 失敗。都處理完了（第 1 步失敗、第 3 步跳過），照實告訴使用者"
    assert t.write("查社費；算總額；設提醒") == "已列出 3 步。現在做：1 查社費"


def test_only_a_successful_operation_in_the_planning_turn_closes_a_step():
    from nslm.runtime.legacy import legacy_registry
    todo = TodoList()
    reg = legacy_registry(None, clock=lambda: NOW, reminders=ReminderStore(), todo=todo)
    reg.begin_turn("算一年的社費、回想上次的事、看時間")
    reg.run("todo_write", {"steps": "算總額；回想上次的事；看時間"})
    assert reg.run("calc", {"expr": "300*12"}) == "300*12 = 3600\n〔計畫〕1 完成。下一步：2 回想上次的事"
    assert reg.log[-1].result == "300*12 = 3600"
    missed = "\n〔計畫〕第 2 步沒成功：重做，或用 todo_update 回報第 2 步失敗"
    assert reg.run("mem_search", {"query": "上次"}) == "（沒有相關記憶）" + missed
    assert reg.run("mem_search", {"query": "上次"}).endswith(missed) and todo.current() == 2
    reg.plan_hold = True
    assert "〔計畫〕" not in reg.run("now", {}) and todo.current() == 2
    reg.plan_hold = False
    assert reg.run("todo_update", {"step": 2, "status": "失敗"}) == "2 失敗。下一步：3 看時間"
    reg.begin_turn("先等一下，音量多少")
    assert "〔計畫〕" not in reg.run("now", {}) and todo.pending() == [3]
    assert [c["name"] for c in todo.steps[2].calls] == ["now"]


def test_plan_cue_is_kept_when_the_result_is_cut_short():
    from nslm.protocol.render import fit_tool_result
    cue = "\n〔計畫〕1 完成。下一步：2 算總額"
    cut = fit_tool_result("字" * 400 + cue, list, 20)
    assert cut.endswith("…" + cue) and len(cut) - len(cue) <= 20
    assert fit_tool_result("短" + cue, list, 20) == "短" + cue
    too_long_to_be_a_cue = fit_tool_result("字" * 30 + "\n〔計畫〕" + "字" * 200, list, 20)
    assert len(too_long_to_be_a_cue) <= 20 and "〔計畫〕" not in too_long_to_be_a_cue
    assert len(fit_tool_result("〔計畫〕" + "字" * 200, list, 20)) <= 20


def test_force_makes_the_first_call_that_tool(tok, tmp_path):
    w = World(tok, tmp_path)
    out = w.turn("/current_time 現在幾點了", [("think", "用計算機"), ("call", call("calc", expr="1+1")), ("text", "下午兩點半。")])
    assert names(out) == ["current_time"] and out["tool_calls"][0]["result"] == "現在：2026-12-03（星期四）14:30"
    assert out["text"] == "下午兩點半。"
    assert w.req.force == ("current_time", None) and w.req.message == "/current_time 現在幾點了"
    out = w.turn("/計算 一打雞蛋的三倍是幾顆", [("think", "12 乘 3"), ("call", call("calc", expr="12*3")), ("text", "是 36 顆。")])
    assert names(out) == ["calc"] and out["text"] == "是 36 顆。" and w.req.message == "/calc 一打雞蛋的三倍是幾顆"
    assert not out["rebuilt"]


def test_explicit_arguments_are_written_by_the_runtime(tok, tmp_path):
    w = World(tok, tmp_path)
    out = w.turn("/calc expr=120*3+45", [("think", "照做"), ("call", call("calc", expr="1+1")), ("text", "是 405。")])
    assert out["tool_calls"][0]["args"] == {"expr": "120*3+45"} and out["tool_calls"][0]["result"] == "120*3+45 = 405"
    assert w.req.force == ("calc", call("calc", expr="120*3+45")) and w.req.preauth == ("calc", {"expr": "120*3+45"})
    asked = []
    w2 = World(tok, tmp_path / "b", tools=TOOLS + ("mem_write",), conv_id="c2")
    req = ChatRequest.from_json({"message": '/mem_write {"title":"飲食","content":"[stated] 對花生過敏"}', "conv_id": "c2", "options": {"tools": True, "mode": "ask"}})
    conv = harness.Conversation(w2.store, "c2")
    files = MemoryFiles(tmp_path / "b" / "files")
    reg = default_registry(w2.mem, clock=lambda: NOW, memfiles=files)
    harness.attach(req, reg, conv)
    mspecs = reg.exposed(w2.model["tools"], 4, None, "ask")
    harness.apply_route(req, slash.route(req.message, reg.specs(), list(reg.tools), mspecs, (), True), mspecs)
    prepare_turn(req, reg)
    reg.confirm = lambda name, args, tool: asked.append((name, args)) or False
    w2.eng.play([("think", "記下來"), ("call", call("mem_write", title="飲食", content="別的")),
                 ("call", call("mem_write", title="工作", content="[stated] 再記一則")), ("text", "記好了。")])
    out = harness.run(w2.model, req, reg, w2.gen, lambda ev: None, True)
    assert [c["result"][:3] for c in out["tool_calls"]] == ["已儲存", ERR_DENIED[:3]]
    assert asked == [("mem_write", {"title": "工作", "content": "[stated] 再記一則"})]
    assert files.titles() == ["飲食"] and files.read("飲食").endswith("[stated] 對花生過敏")


def test_route_kinds():
    reg = default_registry(None, clock=lambda: NOW, reminders=ReminderStore())
    specs, known = reg.specs(), list(reg.tools)
    learned = reg.exposed(("calc", "remind_add", "current_time"), 4)

    def r(text, on=True, m=learned):
        return slash.route(text, specs, known, m, (), on)

    assert (r("/compact 車位").kind, r("/壓縮 車位").name, r("/壓縮 車位").rest) == ("harness", "compact", "車位")
    assert [r(t).name for t in ("/autocompact 3k", "/自動壓縮 關")] == ["autocompact", "autocompact"]
    assert r("/todo") is None and r("/skills") is None
    assert (r("/calc 一打的三倍").kind, r("/算 一打的三倍").message) == ("force", "/calc 一打的三倍")
    c = r("/calc expr=12*3")
    assert (c.kind, c.args, c.message) == ("call", {"expr": "12*3"}, "/calc expr=12*3")
    assert r('/calc {"expr":"12*3"}').kind == "call" and r("/時間").kind == "call" and r("/時間").args == {}
    assert r("/remind_cancel r1").kind == "direct" and r("/remind_cancel r1").args == {"id": "r1"}
    assert r("/calc 12*3", m=()).kind == "direct"
    assert r("/calc x=1 y=2").kind == "force" and r('/calc {"bad":1}').kind == "error"
    assert r("/shrug") is None and r("你好") is None and r("/calc 1+1\n第二行") is None
    for text in ("/calc 1+1", "/remind_cancel r1"):
        assert (r(text, on=False).kind, r(text, on=False).text) == ("error", slash.ERR_MASTER_OFF)
    assert r("/compact", on=False).kind == "harness"
    h = r("/help").text
    assert "/calc <expr>" in h and "/compact" in h and "/autocompact" in h and slash.ERR_MASTER_OFF in r("/help", on=False).text
    assert slash.canonical("／算 1+1", known) == "/calc 1+1" and slash.canonical("／時間", known) == "/current_time"
    assert slash.canonical("/shrug 好", known) == "/shrug 好" and slash.canonical("你好 /calc", known) == "你好 /calc"


def test_permission_rules_and_hooks(tmp_path):
    mem = MemoryDB(tmp_path / "mem")
    reg = default_registry(mem, clock=lambda: NOW, reminders=ReminderStore())
    asked, seen = [], []
    reg.confirm = lambda name, args, tool: asked.append(name) or answer[0]
    reg.on("before_tool", lambda name, args: seen.append(("before", name)))
    reg.on("after_tool", lambda name, args, result, ok, record: seen.append(("after", name, ok)))
    reg.on("after_tool", lambda **kw: 1 / 0)
    answer = [True]
    reg.set_rules({"calc": "ask", "mem_save": "allow", "remind_add": "deny", "bogus": "always", "now": "whatever"})
    assert reg.rules == {"calc": "ask", "mem_save": "allow", "remind_add": "deny"}
    reg.mode = "auto"
    assert reg.run("calc", {"expr": "1+1"}) == "1+1 = 2" and asked == ["calc"]
    reg.mode = "ask"
    assert reg.run("mem_save", {"text": "喜歡喝無糖綠茶"}).startswith("已記住") and asked == ["calc"]
    assert reg.run("remind_add", {"text": "開會"}) == ERR_RULE_DENY
    assert "remind_add" not in [s.name for s in reg.exposed(("calc", "remind_add", "mem_save"), 3)]
    assert reg.run("remind_add", {"text": "開會"}, direct=True) == ERR_RULE_DENY
    assert seen[:2] == [("before", "calc"), ("after", "calc", True)] and ("after", "remind_add", False) in seen
    reg.set_rules({})
    kept = []
    reg.on_allow = kept.append
    answer[0] = ALWAYS
    reg.begin_turn("")
    assert reg.run("mem_save", {"text": "車牌 ABC-1234"}).startswith("已記住") and asked[-1] == "mem_save" and kept == ["mem_save"]
    n = len(asked)
    answer[0] = False
    assert reg.run("mem_save", {"text": "生日是五月三日"}).startswith("已記住") and len(asked) == n
    assert reg.run("remind_add", {"text": "泡麵", "in_minutes": 3}) == ERR_DENIED
    store = SessionStore(tmp_path / "s")
    conv = harness.Conversation(store, "c9")
    conv.permit("mem_save")
    req = ChatRequest.from_json({"message": "hi", "conv_id": "c9", "options": {"rules": {"calc": "deny", "x": "nope"}}})
    reg2 = default_registry(mem, clock=lambda: NOW)
    harness.attach(req, reg2, harness.Conversation(store, "c9"))
    assert reg2.session_allow == {"mem_save"} and reg2.rules == {"calc": "deny"}
    assert [r["kind"] for r in store.read("c9")] == ["permit"]


def chat(n):
    out = []
    for i in range(n):
        out += [{"role": "user", "content": f"第 {i + 1} 件事：我的車停在 B{i + 1} 車位"}, {"role": "assistant", "content": f"好，記得是 B{i + 1}。"}]
    return out


def test_compact_state_split_and_invalidation(tmp_path):
    hist = chat(4)
    assert C.cut_point(hist, 2) == 4 and C.cut_point(hist, 1) == 6 and C.cut_point(hist[:4], 2) == 0 and C.cut_point(hist, 0) == 8
    st = C.new_state(hist, 4, "使用者說過：車停在 B1；車停在 B2")
    folded, live, summary = C.split(hist, st)
    assert (len(folded), len(live), summary) == (4, 4, st["summary"])
    edited = [dict(m) for m in hist]
    edited[3]["content"] = "改過的回覆"
    assert C.split(edited, st) == ([], edited, "") and C.split(hist[:3], st)[2] == "" and C.split(hist, {}) == ([], hist, "")
    text = C.extractive(hist[:4], prev="之前：使用者住台中", focus="車位", tool_results=["已設定 r1：明天 08:00 開會", "1+1 = 2"])
    assert text.startswith("重點：車位。之前：使用者住台中。使用者說過：第 1 件事：我的車停在 B1 車位；第 2 件事")
    assert text.endswith("做過：已設定 r1：明天 08:00 開會") and "1+1" not in text
    long = C.extractive(chat(40), focus="車位")
    assert len(long) <= C.SUMMARY_CHARS and long.startswith("重點：車位。使用者說過：第") and "第 40 件事" in long and "第 1 件事：" not in long
    again = C.extractive(chat(2), prev="重點：車位。使用者說過：甲；乙。做過：已設定 r1")
    assert again == "重點：車位。使用者說過：甲；乙；第 1 件事：我的車停在 B1 車位；第 2 件事：我的車停在 B2 車位。做過：已設定 r1"
    assert C.extractive([{"role": "user", "content": "先買菜。再煮飯；最後洗碗"}]) == "使用者說過：先買菜，再煮飯，最後洗碗"
    assert C.limit_tokens(8192, 0) == 6144 and C.limit_tokens(8192, -1) is None and C.limit_tokens(8192, 3000) == 3000
    assert C.limit_tokens(8192, 100) == C.MIN_LIMIT and C.limit_tokens(2048, 99999) == 1843
    assert [C.parse_setting(t) for t in ("3000", "3k", "關", "off", "預設", "auto", "很多", "")] == [3000, 3000, -1, -1, 0, 0, None, None]
    assert "3000 token" in C.describe_setting(3000, 8192) and "預設" in C.describe_setting(0, 8192) and "關" in C.describe_setting(-1, 8192)


def test_auto_and_manual_compaction_through_the_harness(tmp_path):
    store = SessionStore(tmp_path / "s")
    hist = chat(3)

    def request(history, **options):
        req = ChatRequest.from_json({"message": "那第一件事是什麼？", "history": history, "conv_id": "c1", "options": options})
        conv = harness.Conversation(store, "c1")
        reg = default_registry(None, clock=lambda: NOW)
        harness.attach(req, reg, conv)
        return req, conv

    req, conv = request(hist, autocompact=600)
    assert harness.finish(req, conv, {"context_tokens": 500}, "第一件事是車停在 B1。", (), max_len=8192) == []
    ev = harness.finish(req, conv, {"context_tokens": 700}, "第一件事是車停在 B1。", (), max_len=8192)
    assert [(e["t"], e["folded"], e["upto"], e["manual"]) for e in ev] == [("compact", 4, 4, False)]
    assert ev[0]["summary"] == "使用者說過：第 1 件事：我的車停在 B1 車位；第 2 件事：我的車停在 B2 車位"
    hist2 = hist + [{"role": "user", "content": "那第一件事是什麼？"}, {"role": "assistant", "content": "第一件事是車停在 B1。"}]
    req, conv = request(hist2, autocompact=600)
    assert (len(req.folded), len(req.history), len(req.raw_history)) == (4, 4, 8) and req.summary == ev[0]["summary"]
    assert req.memory[-1]["source"] == "對話摘要" and req.memory[-1]["text"] == req.summary
    reg = default_registry(None, clock=lambda: NOW)
    prepare_turn(req, reg)
    assert "B1" in reg.run("mem_search", {"query": "車位 B1"})
    text, events = harness.command("compact", "車位", req, conv)
    assert events[0]["manual"] and (events[0]["folded"], events[0]["upto"]) == (2, 6) and text.startswith("已整理 2 則較早的訊息。")
    assert events[0]["summary"].startswith("重點：車位。使用者說過：第 1 件事") and "第 3 件事" in events[0]["summary"]
    assert harness.command("compact", "", *request(hist2[:2]))[0] == harness.COMPACT_NOTHING
    changed = [dict(m) for m in hist2]
    changed[5]["content"] = "使用者重新生成了這一則"
    req, conv = request(changed)
    assert req.summary == "" and req.folded == [] and len(req.history) == 8 and conv.compact == {}
    assert store.state("c1")["compact"] == {}
    req, conv = request(hist, autocompact=-1)
    assert harness.finish(req, conv, {"context_tokens": 8000}, "好。", (), max_len=8192) == []
    req, conv = request(chat(5))
    req.history_turns = 6
    ev = harness.finish(req, conv, {"context_tokens": 100}, "好。", (), max_len=8192)
    assert ev and ev[0]["folded"] == 6
    assert harness.command("autocompact", "3k", req, conv)[1] == [{"t": "setting", "key": "autocompact", "value": 3000}]
    assert harness.command("autocompact", "關", req, conv)[1][0]["value"] == -1 and harness.command("autocompact", "多一點", req, conv)[1] == []
    assert "預設" in harness.command("autocompact", "", req, conv, max_len=8192)[0]
    kinds = [r["kind"] for r in store.read("c1")]
    assert kinds.count("compact") == 3 and kinds.count("turn") == 4


def test_micro_compaction_shrinks_old_tool_results(tok, tmp_path):
    w = World(tok, tmp_path)
    w.turn("玉山多高", [("think", "查"), ("call", call("kb_search", query="玉山 海拔")), ("text", "3952 公尺。")])
    w.turn("謝謝", [("think", "不用"), ("text", "不客氣。")])
    out = w.turn("晚安", [("think", "不用"), ("text", "晚安。")])
    sess = out["session"]
    old = [m for m in sess.history() if m.get("tool_calls")][0]["tool_calls"][0]["result"]
    assert "3952" in old and sess.micro_compact() is None
    sess.MICRO_RATIO = 0.0
    n0 = len(sess.tokens)
    stats = sess.idle()
    assert stats.get("micro_compacted") == 1 and len(sess.tokens) < n0
    assert [m for m in sess.history() if m.get("tool_calls")][0]["tool_calls"][0]["result"] == Session.OLD_RESULT
    out = w.turn("早安", [("think", "不用"), ("text", "早安。")])
    assert out["text"] == "早安。" and not out["rebuilt"]


def test_session_store(tmp_path):
    s = SessionStore(tmp_path / "s")
    assert safe_id("abc-123_x") == "abc-123_x" and safe_id("../etc") == "" and safe_id("a/b") == "" and safe_id("") == ""
    s.append("c1", {"kind": "turn", "user": "嗨", "reply": "你好"})
    s.append("c1", {"kind": "turn", "user": "x" * 30000, "reply": "y"})
    s.append("../oops", {"kind": "turn"})
    rows = s.read("c1")
    assert [r["kind"] for r in rows] == ["turn", "turn"] and rows[1].get("truncated") and "ts" in rows[0]
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["c1.jsonl"] and s.export("c1").count("\n") == 2
    s.save_state("c1", {"todo": {"steps": [{"text": "查社費", "status": "完成"}]}, "allow": ["calc"]})
    assert s.state("c1")["allow"] == ["calc"] and s.state("nope") == {}
    assert s.list()[0]["id"] == "c1" and s.list()[0]["turns"] == 2
    assert s.fork("c1", "c2") and not s.fork("c1", "c2") and s.state("c2") == s.state("c1") and len(s.read("c2")) == 2
    assert s.delete("c1") and not s.delete("c1") and s.read("c1") == [] and s.read("c2")
    temp = harness.Conversation(s, "t1", temp=True)
    temp.allow.add("calc")
    temp.urls.add_ref("https://a.example/x")
    temp.save()
    temp.log("turn", user="不應該寫下來")
    again = harness.Conversation(s, "t1", temp=True)
    assert again.allow == {"calc"} and again.urls.resolve("w1") == "https://a.example/x"
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["c2.jsonl", "c2.state.json"]
    assert SessionStore(None).list() == [] and SessionStore(None).read("c1") == []


SKILLS = [{"name": "週報", "desc": "寫每週回報", "body": "先列這週完成的三件事，再寫下週要做的，最後寫卡住的地方。"},
          {"name": "訂位", "desc": "幫忙訂餐廳", "body": "先問人數與時間，再查記憶裡的忌口。"}]


def test_skill_set_lists_names_and_loads_bodies():
    from nslm.runtime.skills import SkillSet
    sk = SkillSet.from_json(SKILLS + [{"name": "有 空白", "body": "x"}, {"name": "週報", "body": "重複"}, {"name": "空的", "body": ""}, "亂"])
    assert sk.names() == ["週報", "訂位"] and sk.spec().desc == "需要照固定做法時先載入：週報＝寫每週回報；訂位＝幫忙訂餐廳"
    assert sk.load({"name": "週報"}).startswith("〔週報的做法〕先列這週完成的三件事") and sk.load({"name": "沒有"}).startswith("錯誤")
    assert len(SkillSet.from_json([{"name": f"s{i}", "body": "x"} for i in range(20)])) == 8


def test_current_time_is_a_tool_the_model_calls(tok, tmp_path):
    reg = default_registry(None, clock=lambda: NOW)
    assert reg.run("current_time", {}) == "現在：2026-12-03（星期四）14:30"
    assert "now" not in reg.tools and "date_calc" not in reg.tools
    from nslm.runtime.legacy import legacy_registry
    old = legacy_registry(None, clock=lambda: NOW)
    assert old.run("now", {}) == "現在：2026-12-03（星期四）14:30" and old.run("date_calc", {"day": "下週三"}) == "2026-12-09（星期三），還有 6 天"
    req = ChatRequest.from_json({"message": "幾點了", "now": "現在是 2026 年 12 月 3 日（星期四）下午 2:30", "options": {"tools": True}})
    learned = {"tools": ("current_time", "remind_add"), "tool_protocol": 4}
    assert turn_now(learned, req, True) is None
    old_model = {"tools": ("now", "remind_add"), "tool_protocol": 3}
    assert turn_now(old_model, req, True) is None and turn_now(old_model, req, True, list(old.tools)) is None
    assert turn_now(old_model, req, True, list(reg.tools)) == "現在：2026-12-03（四）14:30"
    assert turn_now({"tools": ("remind_add",), "tool_protocol": 4}, req, True) == "現在：2026-12-03（四）14:30"
    off = ChatRequest.from_json({"message": "幾點了", "now": req.now_text, "options": {"tools": True, "enabled_tools": ["remind_add"]}})
    assert turn_now(learned, off, True) == "現在：2026-12-03（四）14:30"
    w = World(tok, tmp_path)
    out = w.turn("現在幾點？", [("think", "查時間"), ("call", call("current_time")), ("text", "下午兩點半。")])
    assert names(out) == ["current_time"] and out["scenes"] == []
