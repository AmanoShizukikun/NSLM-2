#!/usr/bin/env python3
from __future__ import annotations

import datetime as dt
import json
import random
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.runtime import datecalc, device
from nslm.runtime.datecalc import date_calc
from nslm.runtime.numerals import normalize_numbers, parse_numeral
from nslm.runtime.reminders import ReminderStore, iso
from nslm.runtime.tools import calc

rng = random.Random(20261202)


def rand_now() -> dt.datetime:
    return dt.datetime(2026, 1, 1) + dt.timedelta(minutes=rng.randrange(0, 4 * 366 * 24 * 60))


def date_cases():
    out = []
    edge_nows = [dt.datetime(2026, 12, 31, 23, 59), dt.datetime(2027, 1, 1, 0, 0), dt.datetime(2028, 2, 28, 12, 0), dt.datetime(2028, 2, 29, 23, 30),
                 dt.datetime(2027, 2, 28, 8, 0), dt.datetime(2026, 12, 2, 15, 7), dt.datetime(2026, 11, 30, 0, 1), dt.datetime(2026, 12, 6, 12, 0)]
    for i in range(900):
        now = rng.choice(edge_nows) if i % 6 == 0 else rand_now()
        a = {}
        k = rng.choice(["day", "day", "day", "days", "date", "none", "two"])
        if k in ("day", "two"):
            a["day"] = rng.choice(datecalc.DAYS)
        if k in ("days", "two"):
            a["days"] = rng.choice([1, 2, 3, 5, 7, 10, 30, 31, 60, 365, 366])
        if k == "date":
            a["date"] = f"{rng.randint(1, 12):02d}-{rng.randint(1, 31):02d}"
        if rng.random() < 0.85:
            a["hour"] = rng.randint(0, 23) if rng.random() < 0.5 else rng.randint(1, 12)
            if rng.random() < 0.5:
                a["minute"] = rng.choice([0, 5, 10, 15, 30, 45, 59])
            if rng.random() < 0.5:
                a["period"] = rng.choice(datecalc.PERIODS)
        out.append({"now": iso(now), "args": a, "out": date_calc(a, now)})
    bad = [{}, {"minute": 30}, {"period": "pm"}, {"day": "someday"}, {"day": "today", "date": "12-05"}, {"days": 0}, {"days": 367}, {"days": "三"},
           {"date": "12/5"}, {"date": "13-40"}, {"date": "02-30"}, {"date": "1205"}, {"hour": 24}, {"hour": -1}, {"hour": 3, "minute": 60},
           {"hour": 0, "period": "am"}, {"hour": 13, "period": "pm"}, {"hour": 3, "period": "night"}, {"day": "tomorrow", "hour": "8"},
           {"day": "tomorrow", "hour": 8, "minute": "30"}, {"date": "02-29", "hour": 10, "period": "am"}, {"date": "02-29"}]
    for a in bad:
        for now in (dt.datetime(2026, 12, 2, 15, 7), dt.datetime(2028, 2, 29, 23, 30)):
            out.append({"now": iso(now), "args": a, "out": date_calc(a, now)})
    return out


def timer_cases():
    out = []
    for _ in range(60):
        now = rand_now()
        store = ReminderStore()
        steps = []
        for _ in range(rng.randint(1, 4)):
            m = rng.choice([1, 3, 5, 10, 25, 30, 45, 60, 90, 120, 600, 1440, 0, -5, 1441, 100000, "10", "很久", "", None, None])
            h = rng.choice([None, None, None, None, None, 1, 2, 3, 12, 24, 25, 0, -1, "2", "兩", 100000, True, 1.5])
            label = rng.choice(["", "", "泡麵", "煮蛋", " 洗衣服 ", "專心  讀書"])
            steps.append({"minutes": m, "hours": h, "label": label, "out": store.timer(m, label, now, h)})
        out.append({"now": iso(now), "steps": steps, "list": store.list_text(), "store": store.to_json()})
    return out


NUMERAL_WORDS = ["十", "十五", "二十", "二十五", "四十", "九十九", "一百", "一百零五", "一百二十", "兩百五", "三千六百", "兩千五", "一萬四千", "一萬四",
                 "三萬零五十", "十二萬", "兩", "零", "一", "萬", "一萬萬", "十十", "百千", "二二", "零十", "三千三千", "一百一", "千", "〇", "一千零一",
                 "九千九百九十九萬九千九百九十九", "萬一", "一萬零", "兩萬兩", "", "甲", "12"]
NUMERAL_SENTENCES = [
    "二十五分鐘後叫我，我要專心寫報告", "我想小睡一下，四十分鐘後叫我起來", "兩小時後叫我", "兩個小時後叫我", "三個鐘頭後叫我", "計時十分鐘",
    "太吵了，音量調到百分之十", "房租 14000 三個人平分，一個人要付多少", "低於三成的話把音量調到 20 省電", "三千六百除以十二是多少",
    "一百加二十減五", "365 乘以二十四是多少", "一萬四千元三個人分", "打八折之後多少", "一個半小時後提醒我去收衣服", "半小時後叫我",
    "燉湯要兩個半鐘頭，幫我計時", "再過半個小時叫我", "3個半小時後叫我", "3 個半小時後叫我", "１２個半小時", "1234567890個半小時", "萬萬個半小時",
    "下半場開始了", "再大聲一點", "聲音有點小，幫我調大聲一點", "我一個人去看電影", "等我一下", "今天十分開心", "一加一等於二這種事誰不知道啦",
    "萬一下雨怎麼辦", "明天下午三點提醒我開會", "下週三早上七點半叫我", "我有三個哥哥", "給我一塊蛋糕", "幫我計時 12 分鐘，我在蒸蛋", "參加三次了", "",
    "一塊錢", "一塊", "兩塊", "十個人", "一個人", "一公里", "一 分鐘", "三　分鐘後", "三\t小時", "三\x1c分鐘", "走了五公里又跑了三公里", "百分之百", "百分之一百二十",
    "百分之甲", "十加十", "一加二", "十二乘三", "12 加 3", "1.5 乘以二", "三千減一千五再除以二 等於多少", "二十減掉五元", "買了三十五元的麵包和二十元的飲料",
    "/timer_set 二十分鐘後叫我", "叫我  二十五分鐘後  ", "五成", "打七五折", "七折八扣", "二十分鐘。 ", " 三十秒", "三十秒鐘", "一千五百公克等於幾公斤",
    "半小時半小時", "一個半小時又半小時", "兩百五十元除以五個人", "100 除以四", "四 除以 2", "十乘以十乘以十後面", "兩萬兩千塊", "十萬元", "兩個半", "半個月",
]


def numeral_cases():
    parts = ["二十五分鐘", "兩個小時", "半小時", "一個半鐘頭", "百分之三十", "三百加四十", "100 乘以 三", "，", " ", "後叫我", "三成", "我", "一塊", "十個人", "。"]
    sentences = list(NUMERAL_SENTENCES) + ["".join(rng.choice(parts) for _ in range(rng.randint(1, 5))) for _ in range(200)]
    return {"parse": [{"in": w, "out": parse_numeral(w)} for w in NUMERAL_WORDS],
            "normalize": [{"in": s, "out": normalize_numbers(s)} for s in sentences]}


def calc_cases():
    exprs = ["120*3+45", "1+1", "7-10", "2*3.5", "10/4", "10/3", "2/3", "1/3*3", "0.1+0.2", "100/7", "7//2", "-7//2", "7%3", "-7%3", "7.5%2", "2**10",
             "2**0.5", "2**-1", "(1+2)*3", "((2))", "-(3+4)", "+5", "3*-2", "1e3", "1_000", "1/0", "5%0", "5//0", "2**65", "9**20", "10**15", "10**15+1",
             "999999999999999*10", "0.000001", "0.0000001", "1/1000000", "1/100000", "0.00001*1", "123456789.123456789", "1000000*1000000", "3.0", "6/2",
             "１２０×３＋４５", "（1＋2）×3", "100÷4", "50％3", "1,000+1", "3 + 4", "2^3", "5=", "abc", "1+", "", "()", "1 2", "__import__('os')", "1;2", "a+1",
             "9" * 81, "1.5e308*10", "0.1*3", "1.005*1000", "22/7", "355/113", "1/7", "99.99*100", "0.5+0.25", "4**0.5", "(-8)**(1/3)", "0**0", "0/5", "-0.0",
             "1e-7", "12345678901234", "1234567890123456", "3.14159265358979", "2.5//1", "1e15", "1e15+1", "-1e15", "-1e15-1", "0.1+0.7", "8-6.4", "3*0.1",
             "三千六百除以十二", "一百加二十減五", "365 乘以二十四", "3600 除以 12", "（三加四）乘五", "一萬四除以三", "兩百五減掉五十", "十", "一百除以零",
             "十十加一", "三點五加一", "二的三次方", "百分之十乘以五", "九千九百九十九萬九千九百九十九乘以九千九百九十九萬九千九百九十九", "一萬萬", "零五加上三",
             "１２加三", "三 加 四 減去 二", "加", "二十乘", "萬加一"]
    return [{"expr": e, "out": calc(e)} for e in exprs]


def spec_lines():
    def line(s):
        return s.signature() + ("：" + s.desc if s.desc else "")
    return [line(s) for s in device.tool_specs()]


def gating():
    import tempfile

    from nslm.runtime.memfiles import MemoryFiles
    from nslm.runtime.tools import default_registry

    now = dt.datetime(2026, 12, 2, 15, 7)
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        reg = default_registry(clock=lambda: now, reminders=ReminderStore(), memfiles=MemoryFiles(Path(tmp)))
        for name, args in [("remind_add", {"text": "泡麵", "in_minutes": 5}),
                           ("remind_add", {"text": "開會", "day": "明天", "hour": 2, "minute": 30, "period": "下午"}),
                           ("remind_add", {"text": "整點", "in_hours": 2, "hour": 3}), ("current_time", {}), ("calc", {"expr": "120*3+45"}),
                           ("mem_write", {"title": "飲食", "content": "[stated] 對花生過敏"}), ("remind_list", {})]:
            runs.append({"name": name, "args": args, "out": reg.run(name, args), "reminders": reg.reminders.to_json()})
    return {"now": iso(now), "runs": runs}


def main() -> int:
    out = {"date_calc": date_cases(), "timer": timer_cases(), "calc": calc_cases(), "specs": spec_lines(), "numerals": numeral_cases(), "gating": gating()}
    dst = APP / "crates" / "nslm-core" / "tests" / "fixtures" / "agent_tools.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    errs = sum(1 for c in out["date_calc"] if c["out"].startswith("錯誤"))
    print(f"date_calc {len(out['date_calc'])}（其中錯誤 {errs}）、timer {len(out['timer'])}、calc {len(out['calc'])} → {dst}")
    for s in out["specs"]:
        print("  ", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
