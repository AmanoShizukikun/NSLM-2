import datetime as dt
import hashlib
import json
import os
import string
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from nslm.protocol import TOKEN_TO_ID
from nslm.runtime import compact as C, datecalc, slash
from nslm.runtime.fsm import TurnConfig, TurnFSM
from nslm.runtime.grammar import VocabTables
from nslm.runtime.memfiles import MemoryFiles
from nslm.runtime.session import Session
from nslm.runtime.tools import ALWAYS, default_registry
from test_harness import World, call

NOW = dt.datetime(2026, 12, 3, 14, 30)
MEMORY_FILES = [{"title": "飲食", "body": "- [stated] 不吃香菜", "updated": "2026-12-02 09:00"},
                {"title": "工作", "body": "- [stated] 週五要交報告", "updated": "2026-12-01 09:00"}]


def compression():
    hist = [{"role": role, "content": text} for role, text in [
        ("user", [{"type": "text", "text": "記得\n"}, {"type": "image_url"}, {"type": "text", "text": "帶傘"}]),
        ("assistant", "好。"), ("user", "/todo"), ("assistant", "計畫"), ("user", "早上， 設鬧鐘；好。"),
        ("assistant", "可以。"), ("user", "長" * 60)]]
    results = ["已設定 r1：開會", "錯誤：x", "已記住 [n1]"]
    prev = "重點：原本。其他。使用者說過：舊事。做過：提醒"
    cases = []
    for upto in [0, 1, 2, 5, len(hist), len(hist) + 1]:
        summary = C.extractive(hist[:upto], prev, "這次；摘要", results)
        st = C.new_state(hist, upto, summary)
        cases.append(dict(upto=upto, state=st, split=C.split(hist, st), summary=summary, memory=C.memory_item(summary, "今天")))
    return dict(history=hist, results=results, prev=prev, cases=cases,
                cut=[C.cut_point(hist, k) for k in range(7)],
                settings=[[s, C.parse_setting(s)] for s in ("0", "預設", "on", "off", "3K Tokens", "3.5k", "17", "1234567", "關閉", "")],
                limits=[[n, v, C.limit_tokens(n, v), C.describe_setting(v, n)] for n in (384, 8192) for v in (-1, 0, 32, 1300, 99000)])


def permissions(tmp: Path):
    reg = default_registry(clock=lambda: NOW, memfiles=MemoryFiles(tmp / "perm-mem"))
    reg.set_rules({"current_time": "ask", "calc": "ask", "remind_add": "deny", "mem_write": "allow"})
    reg.mode = "ask"
    asked, permitted, rows = [], [], []
    reg.confirm = lambda name, *_: asked.append(name) or (ALWAYS if name == "current_time" else False)
    reg.on_allow = permitted.append
    reg.begin_turn("")
    reg.preauthorized.add(reg._key("calc", {"expr": "1+1"}))
    for name, args, direct in [("calc", {"expr": "1+1"}, False), ("calc", {"expr": "1+2"}, False), ("current_time", {}, False),
                               ("current_time", {}, False), ("remind_add", {}, True),
                               ("mem_write", {"title": "飲食", "content": "[stated] 對花生過敏"}, False),
                               ("mem_delete", {"title": "飲食"}, False), ("mem_read", {"titles": "飲食"}, False), ("current_time", {}, False)] + [
                                   ("calc", {"expr": str(i)}, False) for i in range(8)]:
        result = reg.run(name, args, direct)
        rows.append(dict(name=name, args=args, direct=direct, result=result, ok=[r.ok for r in reg.take_log()], asked=list(asked),
                         permit=list(permitted)))
    return rows


def machine():
    import numpy as np
    reg = default_registry()
    vocab = VocabTables([None] * 64 + [bytes([b]) for b in range(256)])
    cfg = TurnConfig(tools=reg.exposed(["current_time", "calc"], 4), force_tool="calc", max_new_tokens=90)
    fsm = TurnFSM(vocab, cfg)
    raw = call("calc", expr="1+" * 35 + "1")
    seq = [TOKEN_TO_ID["<|tool_call|>"], *(b + 64 for b in raw.encode()), TOKEN_TO_ID["<|tool_result|>"],
           *(64 + ord(c) for c in (string.ascii_letters * 2)[:89]), TOKEN_TO_ID["<|im_end|>"]]
    rows = []
    for tid in seq:
        mask = hashlib.sha256(np.flatnonzero(fsm.allowed()).astype("<u4").tobytes()).hexdigest()[:16]
        fsm.push(tid)
        rows.append([tid, mask, fsm.spent])
        if fsm.waiting_tool:
            fsm.feed_tool_result()
    return rows


def generations():
    from transformers import AutoTokenizer

    import test_harness
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/tokenizer/bbpe32k-zh3"), local_files_only=True)
    out = []
    look = ("call", call("current_time"))
    add = ("call", call("calc", expr="1+1"))
    base = ("calc", "current_time")
    mem = ("calc", "current_time", "mem_write", "mem_read", "mem_edit")
    cases = [
        ("現在幾點", [[look, ("text", "下午兩點半。")]], base, False),
        ("算一下再看時間", [[add, look, ("text", "都好了。")]], base, False),
        ("一直算", [[*[("call", call("calc", expr=f"{i}+1")) for i in range(1, 10)], ("text", "算完了。")]], base, False),
        ("另外問個問題", [[("text", "收到。")]], base, False),
        ("／算 expr=12*3", [[add, ("text", "是 36。")]], base, False),
        ("/current_time 幾點了", [[add, ("text", "下午兩點半。")]], base, False),
        ("我對花生過敏", [[("call", call("mem_write", title="飲食", content="[stated] 對花生過敏；[stated] 不吃香菜")), ("text", "好，我會注意。")]],
         mem, True),
        ("我吃什麼要注意", [[("call", call("mem_read", titles="飲食、工作")), ("text", "你不吃香菜。")]], mem, True),
        ("其實我可以吃香菜了", [[("call", call("mem_edit", title="飲食", old="- [stated] 不吃香菜", new="")),
                          ("call", call("mem_read", titles="飲食")), ("text", "了解。")]], mem, True),
        ("記一下", [[("call", call("mem_write", title="興趣", content="喜歡爬山")), ("text", "好。")]], mem, False),
    ]
    for text, scripts, tools, with_files in cases:
        with tempfile.TemporaryDirectory() as tmp:
            files = MemoryFiles(Path(tmp) / "memfiles")
            for f in MEMORY_FILES if with_files else ():
                files.write(f["title"], f["body"])
                stamp = dt.datetime.strptime(f["updated"], "%Y-%m-%d %H:%M").timestamp()
                os.utime(files.root / f"{f['title']}.md", (stamp, stamp))
            index = files.index_text()
            real_registry, real_prepare = test_harness.default_registry, test_harness.prepare_turn

            def registry(*a, _files=files, **k):
                return real_registry(*a, memfiles=_files, **k)

            def prepare(req, reg, _files=files):
                req.memory_index = _files.index_text()
                return real_prepare(req, reg)

            world = World(tok, Path(tmp), tools=tools)
            streams = []
            original = Session.reply

            def capture(sess, *args, **kwargs):
                answer = original(sess, *args, **kwargs)
                seg = next(s for s in reversed(sess.segs) if s.kind == "assistant")
                streams.append(list(map(int, seg.ids)))
                return answer

            with patch.object(Session, "reply", capture), patch("test_harness.default_registry", registry), \
                    patch("test_harness.prepare_turn", prepare):
                res = world.turn(text, *[[("think", "查一下"), *script] for script in scripts])
            prompt = tok.decode(res["session"].tokens)
            if index and index not in prompt:
                raise SystemExit(f"Python 的提示裡沒有記憶檔索引：{text}")
            out.append(dict(message=text, streams=streams, passes=res["passes"], reply=res["text"], tools=list(tools),
                            memory_files=MEMORY_FILES if with_files else [], scenes=res["scenes"],
                            stats={k: res["stats"][k] for k in ("passes", "gen_tokens", "think_tokens", "stop_reason")},
                            forced=(world.req.force or [None])[0], calls=[[c["name"], c["result"]] for c in res["tool_calls"]],
                            index=index, files_after=sorted(files.titles())))
    return out


def main():
    with tempfile.TemporaryDirectory() as tmp:
        reg = default_registry(clock=lambda: NOW, memfiles=MemoryFiles(Path(tmp) / "routes-mem"))
        model = reg.exposed(["current_time", "calc", "remind_add", "mem_write"], 4)
        routes = []
        for t in ["/help", "／計畫", "/壓縮　偏好", "/技能", "/自動壓縮 3k", "/算 兩打", '/計算 {"expr":"1+1"}', "/calc expr=8",
                  "/calc", "/calc unknown=x", "/current_time", "/時間", "/now", "/timer_set 3 泡 麵", "/週報  本週", "/shrug", "/calc x\n下一句",
                  "/Calc", "/提醒 hour=8 text=來電", "/記住 飲食 [stated] 對花生過敏", "/讀記憶 飲食", "/mem_read", "你好"]:
            for on in [True, False]:
                rt = slash.route(t, reg.specs(), list(reg.tools), model, (), on)
                routes.append([t, on, asdict(rt) if rt else None, slash.canonical(t, list(reg.tools))])
        dates = [{"day": x} for x in datecalc.DAY_ZH] + [{"day": "today"}, {"days": 0}, {"days": 3}, {"date": "02-29"},
                 {"days": -2}, {"day": "明天", "hour": 2, "period": "下午"}, {"date": "x"}, {"hour": 2, "period": "am"}]
        data = dict(compact=compression(), routes=routes, dates=[[a, datecalc.date_calc_any(a, NOW)] for a in dates],
                    permissions=permissions(Path(tmp)), fsm=machine(), generations=generations())
    (APP / "crates/nslm-core/tests/fixtures/harness.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
