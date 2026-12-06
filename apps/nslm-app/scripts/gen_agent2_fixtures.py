#!/usr/bin/env python3
from __future__ import annotations

import datetime as dt
import json
import random
import sys
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.runtime import mention, recall
from nslm.runtime import web as W
from nslm.runtime.device import SimDevice
from nslm.runtime.kb import KnowledgeBase
from nslm.runtime.memdb import MemoryDB
from nslm.runtime.reminders import DAY_ZH, PERIOD_ZH, REPEAT_V3, ReminderStore
from nslm.runtime.tools import ERR_DENIED, ERR_READONLY, default_registry

NOW = dt.datetime(2026, 12, 2, 15, 0)
TODAY = "2026-12-02"
rng = random.Random(20261203)
ALL = ["mem_search", "mem_save", "remind_add", "remind_list", "remind_cancel", "current_time", "calc", "device_status", "flashlight_set",
       "volume_set", "kb_search", "web_search"]
WIKI = {"query": {"pages": {"1": {"index": 1, "title": "臺北101", "extract": "臺北101是位於臺灣臺北市信義區的摩天大樓。樓高509.2公尺，地上101層。"}}}}
TITLES = ["請假規定", "報帳", "知識庫手冊", "RK3399", "有 空白 的標題"]

PARSE_TEXTS = [
    "@知識庫 病假怎麼請", "@請假規定 特休幾天", "@知識庫手冊 第三章講什麼", "@網頁 台北101", "@網頁(台北101 高度) 它多高", "@網頁（台北101 高度）它多高",
    "@網頁:玉山 它在哪", "@網頁：玉山　它在哪", "@web(Mount Fuji height) 多高", "@WEB:Fuji 多高", "@Kb 音量怎麼調", "@kbd 你好", "@kb.設定 你好", "@kb_x 你好",
    "寄信給 a@kb.com 好嗎", "寄信給a@記憶 好嗎", "帳號是 user_1@web 喔", "幫我看一下@知識庫 的規定", "幫我看一下 ＠知識庫 的規定", "中文後面@記憶直接接字",
    "@記憶:過敏 晚餐吃什麼好", "@記憶(花生 過敏) 晚餐吃什麼好", "@mem 我對什麼過敏", "@對話 我上次說車停哪", "@chat:車位 我車停哪",
    "@提醒 @手機 今天還有什麼事", "@remind @status 現在狀況", "@提醒", "@手機", "  @手機  ", "@記憶 @知識庫 @網頁(天氣) @提醒 太多了", "@記憶 @知識庫 @提醒 三個剛好",
    "@網頁(沒有關括號 它多高", "@網頁() 空的括號", "@網頁: 冒號後面是空白", "@記憶:", "@ 記憶 有空白", "@", "@@記憶 兩個小老鼠", "你好", "", "   ",
    "@RK3399 這顆晶片幾核", "@rk3399 這顆晶片幾核", "@RK3399s 不是文件", "@有 空白 的標題 不能用", "問題在前面 @知識庫", "前後都有 @知識庫 字 @提醒 尾巴",
    "@記憶:" + "很長的查詢" * 30 + " 問題", "@網頁(" + "長" * 80 + ") 問題", "@知識庫:型號A-12 這台多少錢", "@知識庫(型號 A-12；保固) 兩件事",
    "換行\n@知識庫 第二行", "@知識庫\t定位字元", "@記憶，逗號接著", "@記憶。句號接著",
]


def parse_cases():
    out = []
    for t in PARSE_TEXTS:
        p = mention.parse(t, TITLES)
        out.append({"text": t, "rest": p.rest, "error": p.error, "strip": mention.strip(t, TITLES),
                    "mentions": [{"kind": m.kind, "name": m.name, "query": m.query, "title": m.title} for m in p.mentions]})
    return out


NOTES = [("n1", "使用者對花生過敏", "過敏 飲食", "2026-11-18"), ("n2", "使用者養了一隻叫麻糬的貓", "寵物 貓", "2026-10-01"),
         ("n3", "使用者的車牌是 ABC-1234", "車", "2026-12-01"), ("n4", "使用者在台南出差到週五", "工作 出差", "2026-11-30")]
OVERFLOW = [
    {"role": "user", "content": "我的車停在 B2-37 號車位"}, {"role": "assistant", "content": "好的，記得是 B2-37 號車位，離電梯很近。"},
    {"role": "user", "content": "好"}, {"role": "assistant", "content": "嗯嗯"},
    {"role": "user", "content": "/calc 37*2", "slash": True}, {"role": "assistant", "content": "37*2 = 74", "slash": True},
    {"role": "user", "content": "我的提款卡密碼是 1234"}, {"role": "assistant", "content": "這種資料我不會記下來，請自己保管好。"},
    {"role": "user", "content": "週末想去陽明山走走，妳覺得哪條步道好？"},
    {"role": "assistant", "content": "擎天崗的環形步道很平緩，適合散步；想看海芋的話竹子湖比較好。" + "記得帶外套，山上風大。" * 30},
    {"role": "memory", "content": "不是對話"}, "壞掉的項目", {"role": "assistant", "content": "沒有前面那一句的回覆也可以收"},
]
ARCHIVE = [
    {"id": "a1", "time": "2026-11-29T10:00:00", "card": "", "adult": False, "messages": [
        {"role": "user", "content": "我週五要去台南出差"}, {"role": "assistant", "content": "台南的行程排在週五，記得帶傘。"},
        {"role": "user", "content": "台南有什麼好吃的"}, {"role": "assistant", "content": "牛肉湯和碗粿都很有名，早上去比較不用排隊。"}]},
    {"id": "a2", "time": "2026-11-20", "card": "rp", "adult": False, "messages": [{"role": "user", "content": "我週五要去台南找小林決鬥"}]},
    {"id": "a3", "time": "2026-11-21", "card": "", "adult": True, "messages": [{"role": "user", "content": "台南的旅館訂好了嗎"}]},
    {"id": "a4", "time": "2026-11-22", "card": "", "adult": False, "temp": True, "messages": [{"role": "user", "content": "臨時對話裡說台南很熱"}]},
    {"id": "cur", "time": "2026-12-02", "card": "", "adult": False, "messages": [{"role": "user", "content": "這是現在這段對話在存檔裡的樣子，台南"}]},
    {"id": "a5", "time": "2026-10-05", "card": "", "adult": False, "messages": [
        {"role": "user", "content": "麻糬昨天把花瓶打破了"}, {"role": "assistant", "content": "貓咪就是這樣，花瓶放高一點比較安全。"}]},
    "不是物件", {"id": "a6", "time": "2026-11-01", "card": "", "adult": False, "messages": "不是清單"},
]
RECALL_QUERIES = ["車位", "車 停 哪裡", "台南", "台南；車位", "花生 過敏", "貓", "麻糬 花瓶", "密碼", "37*2", "陽明山 步道", "外套", "不存在的東西 XYZ",
                  "", "；；", "ABC-1234", "台南 出差；貓；車位；多的子查詢", "嗯嗯", "決鬥", "旅館", "很熱"]


def recall_cases():
    out = []
    settings = [
        {"name": "全部", "notes": True, "overflow": True, "archive": True, "card": "", "adult": False, "current": "cur"},
        {"name": "只有筆記", "notes": True, "overflow": False, "archive": False, "card": "", "adult": False, "current": ""},
        {"name": "沒有筆記", "notes": False, "overflow": True, "archive": True, "card": "", "adult": False, "current": "cur"},
        {"name": "角色卡 rp", "notes": True, "overflow": False, "archive": True, "card": "rp", "adult": False, "current": ""},
        {"name": "成人模式", "notes": False, "overflow": False, "archive": True, "card": "", "adult": True, "current": ""},
    ]
    for st in settings:
        notes = NOTES if st["notes"] else []
        rc = recall.Recall(OVERFLOW if st["overflow"] else [], ARCHIVE if st["archive"] else [], st["card"], st["adult"], st["current"])
        turns = [{"ex": t.ex, "role": t.role, "text": t.text, "day": t.day, "conv": t.conv} for t in rc.turns]
        runs = []
        for q in RECALL_QUERIES:
            for k, chat_only, ctx in ((3, False, ""), (1, False, ""), (3, True, ""), (3, False, "我那台 ABC-1234 停哪")):
                hits = recall.search(notes, rc, q, k, context=ctx, today=TODAY, chat_only=chat_only)
                runs.append({"query": q, "k": k, "chat_only": chat_only, "context": ctx, "out": recall.render(hits), "items": recall.items(hits)})
        out.append({**st, "turns": turns, "runs": runs})
    return {"notes": [list(n) for n in NOTES], "overflow": OVERFLOW, "archive": ARCHIVE, "today": TODAY, "no_result": recall.NO_RESULT, "cases": out}


def make_registry(tmp: Path, name: str, device: bool = True, kb_docs: bool = True, web: bool = True, memory: bool = True):
    mem = None
    if memory:
        mem = MemoryDB(tmp / name)
        for _, text, tags, _ in NOTES:
            mem.add_note(text, tags=tags)
        for i, n in enumerate(mem.notes):
            n.id, n.time = NOTES[i][0], NOTES[i][3] + "T08:00:00"
    kb = None
    if kb_docs:
        kb = KnowledgeBase()
        kb.add("請假規定", "病假要在三天內補假單。事假要提前兩天申請。特休一年十天，用不完可以折現。")
        kb.add("報帳", "計程車資超過五百元要附收據。出差的住宿費一晚上限三千元。")
        kb.add("RK3399", "RK3399 是六核心的處理器：兩顆 A72 加四顆 A53。")
    ws = W.WebSearch(fetch=lambda url: json.dumps(WIKI, ensure_ascii=False).encode("utf-8"), clock=lambda: 0.0) if web else None
    return default_registry(mem, clock=lambda: NOW, reminders=ReminderStore(), device=SimDevice() if device else None, kb=kb, web=ws)


RESOLVE_TEXTS = [
    "@記憶 我對什麼過敏", "@記憶:貓 牠叫什麼", "@對話 我車停哪", "@記憶 完全無關的問題 XYZ", "@知識庫 病假怎麼請", "@請假規定 特休幾天", "@報帳 特休幾天",
    "@RK3399 幾核心", "@網頁(台北101 高度) 它多高", "@網頁 台北101 多高", "@提醒 今天有什麼事", "@手機 還有電嗎", "@提醒 @手機 @記憶 我的車",
    "@知識庫 @網頁(台北101) 兩個來源", "@知識庫(病假；特休) 兩件事",
]


def resolve_cases(tmp: Path):
    out = []
    setups = [
        {"name": "全部都有", "enabled": None, "kw": {}},
        {"name": "網頁關著", "enabled": [t for t in ALL if t != "web_search"], "kw": {}},
        {"name": "記憶關著", "enabled": [t for t in ALL if t != "mem_search"], "kw": {}},
        {"name": "沒有裝置與知識庫", "enabled": None, "kw": {"device": False, "kb_docs": False}},
        {"name": "臨時對話", "enabled": None, "kw": {"memory": False}},
    ]
    for si, st in enumerate(setups):
        for ti, text in enumerate(RESOLVE_TEXTS):
            reg = make_registry(tmp, f"r{si}_{ti}", **st["kw"])
            reg.run("remind_add", {"text": "開會", "when": "2026-12-03 09:00"}, direct=True)
            reg.take_log()
            reg.begin_turn(text)
            reg.recall = recall.Recall(OVERFLOW, ARCHIVE, "", False, "cur")
            titles = reg.kb.titles() if reg.kb is not None else []
            p = mention.parse(text, titles)
            res = mention.resolve(p.mentions, reg, p.rest, st["enabled"]) if not p.error else mention.Resolved(error=p.error)
            tainted = reg.tainted
            log = [{"name": r.name, "args": r.args, "result": r.result, "by_user": r.by_user} for r in reg.take_log()]
            after = [{"name": n, "args": a, "out": reg.run(n, a)} for n, a in (
                ("mem_search", {"query": p.rest}), ("kb_search", {"query": p.rest}), ("remind_add", {"text": "泡麵", "in_minutes": 3}),
                ("web_search", {"query": "台北101 高度"}), ("remind_add", {"text": "煮蛋", "in_minutes": 4}), ("calc", {"expr": "1+1"}))]
            out.append({"setup": st["name"], "enabled": st["enabled"], "kw": st["kw"], "text": text, "rest": p.rest,
                        "items": res.items, "scene": res.scene, "error": res.error, "tainted": tainted, "log": log,
                        "after": after,
                        "catalog": mention.catalog(reg, st["enabled"], titles)})
    return out


def remind_cases():
    out = []
    edge = [dt.datetime(2026, 12, 31, 23, 59), dt.datetime(2027, 1, 1, 0, 0), dt.datetime(2028, 2, 28, 12, 0), dt.datetime(2026, 12, 2, 15, 7),
            dt.datetime(2026, 12, 6, 12, 0), dt.datetime(2026, 11, 30, 0, 1)]
    for i in range(500):
        now = rng.choice(edge) if i % 5 == 0 else dt.datetime(2026, 1, 1) + dt.timedelta(minutes=rng.randrange(0, 3 * 366 * 24 * 60))
        a: dict = {"text": rng.choice(["開會", "吃藥", "  倒垃圾  ", "和小晴 吃飯", ""]) if rng.random() < 0.95 else None}
        if rng.random() < 0.93:
            a["hour"] = rng.randint(0, 23) if rng.random() < 0.4 else rng.randint(1, 12)
        if rng.random() < 0.45:
            a["minute"] = rng.choice([0, 5, 15, 30, 45, 59, 60])
        if rng.random() < 0.55:
            a["period"] = rng.choice(PERIOD_ZH + ("晚上", "pm"))
        k = rng.choice(["day", "day", "day", "days", "date", "none", "none", "two"])
        if k in ("day", "two"):
            a["day"] = rng.choice(DAY_ZH + ("大後天", "tomorrow"))
        if k in ("days", "two"):
            a["days"] = rng.choice([1, 2, 3, 7, 30, 366, 0, 367])
        if k == "date":
            a["date"] = rng.choice(["12-05", "01-01", "02-29", "02-30", "13-01", "1-5", f"{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"])
        if rng.random() < 0.3:
            a["repeat"] = rng.choice(REPEAT_V3 + ("每月", "daily"))
        a = {k2: v for k2, v in a.items() if v is not None}
        store = ReminderStore()
        res = [store.add_fields(a, now), store.add_fields(a, now)]
        out.append({"now": now.strftime("%Y-%m-%d %H:%M"), "args": a, "out": res, "store": store.to_json()})
    return out


def device_cases():
    out = []
    for steps, index in ((30, 13), (15, 7), (15, 0), (15, 15), (7, 3), (100, 50)):
        for args in ({"delta": 15}, {"delta": -15}, {"delta": 1}, {"delta": -1}, {"delta": 100}, {"delta": -100}, {"delta": 0}, {"delta": 101},
                     {"delta": "15"}, {"delta": "大"}, {"delta": True}, {"level": 30}, {"level": 30, "delta": 5}, {}, {"level": "30"}, {"level": 101},
                     {"delta": 1.5}):
            d = SimDevice(volume_steps=steps, volume_index=index)
            out.append({"steps": steps, "index": index, "args": args, "out": d.run("volume_set", dict(args)), "after": d.volume_index})
    d = SimDevice(battery=78, charging=True, dnd=True)
    status = [{"args": a, "out": d.run("device_status", dict(a))} for a in ({}, {"scope": "battery"})]
    fixed = [{"kind": k, "args": a, "out": SimDevice(**{k: True}).run("volume_set", dict(a))}
             for k in ("volume_fixed", "volume_denied") for a in ({"delta": 15}, {"delta": 0}, {"level": 10})]
    return {"volume": out, "status": status, "fixed": fixed}


def mode_cases(tmp: Path):
    out = []
    plan = [("mem_search", {"query": "過敏"}), ("remind_add", {"text": "開會", "hour": 9, "day": "明天"}),
            ("remind_list", {}), ("remind_add", {"text": "泡麵", "in_minutes": 5}), ("volume_set", {"delta": 15}), ("flashlight_set", {"on": True}),
            ("device_status", {}), ("calc", {"expr": "2*3"}), ("kb_search", {"query": "病假"}), ("web_search", {"query": "台北101 高度"}),
            ("web_search", {"query": "台北101 高度"}), ("remind_cancel", {"id": "r1"}), ("calc", {"expr": "2*3"})]
    for mode, answers in (("auto", None), ("readonly", None), ("ask", "yes"), ("ask", "no"), ("ask", "alternate"), ("ask", "none")):
        reg = make_registry(tmp, f"m{len(out)}")
        reg.mode = mode
        asked = []

        def confirm(name, args, tool, _asked=asked, _answers=answers):
            ok = _answers == "yes" or (_answers == "alternate" and len(_asked) % 2 == 0)
            _asked.append({"name": name, "args": args, "risk": tool.risk, "label": tool.label, "external": tool.external, "allow": ok})
            return ok

        if answers != "none" and mode == "ask":
            reg.confirm = confirm
        reg.begin_turn("")
        steps = [{"name": n, "args": a, "out": reg.run(n, a)} for n, a in plan]
        direct = reg.run("remind_add", {"text": "斜線指令不受模式限制", "in_minutes": 7}, direct=True)
        out.append({"mode": mode, "answers": answers, "steps": steps, "asked": asked, "direct": direct,
                    "tables": {str(v): [s.name for s in reg.exposed(ALL, v)] for v in (1, 2, 3, 4)},
                    "table_readonly": [s.name for s in reg.exposed(ALL, 3, None, "readonly")]})
    return {"err_denied": ERR_DENIED, "err_readonly": ERR_READONLY, "cases": out}


def spec_lines(tmp: Path):
    reg = make_registry(tmp, "specs")
    line = lambda s: s.signature() + ("：" + s.desc if s.desc else "")
    return {str(v): [line(s) for s in reg.exposed(ALL, v)] for v in (2, 3, 4)} | {
        "user": [line(s) for s in reg.specs()], "catalog": reg.catalog()}


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out = {"titles": TITLES, "now": NOW.strftime("%Y-%m-%d %H:%M"), "tools": ALL,
               "mention": {"sources": [list(x) for x in mention.SOURCES], "tool_of": mention.TOOL_OF, "label": mention.LABEL, "desc": mention.DESC,
                           "errors": {"too_many": mention.ERR_TOO_MANY, "paren": mention.ERR_PAREN, "no_question": mention.ERR_NO_QUESTION,
                                      "web_query": mention.ERR_WEB_QUERY, "need_query": mention.ERR_NEED_QUERY,
                                      "off": mention.err_off("網頁"), "missing": mention.err_missing("手機")},
                           "parse": parse_cases(), "resolve": resolve_cases(tmp)},
               "recall": recall_cases(), "remind_fields": remind_cases(), "device": device_cases(), "modes": mode_cases(tmp),
               "specs": spec_lines(tmp), "wiki": WIKI}
    fx = APP / "crates" / "nslm-core" / "tests" / "fixtures" / "agent2.json"
    fx.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
    m = out["mention"]
    print(f"提及解析 {len(m['parse'])}、取資料 {len(m['resolve'])}、回想 {sum(len(c['runs']) for c in out['recall']['cases'])}、"
          f"設提醒 {len(out['remind_fields'])}、音量 {len(out['device']['volume'])}、模式 {len(out['modes']['cases'])} → {fx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
