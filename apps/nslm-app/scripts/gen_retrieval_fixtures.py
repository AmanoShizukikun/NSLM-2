#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.runtime import retrieval as R

rng = random.Random(20261202)

TEXTS = [
    "ＲＫ－３３９９　的 Ｗｉ-Ｆｉ　臺灣", "rk-3399 和 a_12 還有 3.5 mm、wi-fi", "國家 考試，rk3399 板", "", "  ", "ABC-def_GHI.jkl", "v1.2.3-beta", "…。！", "3.", ".5", "a--b",
    "我想帶毛孩去看診", "ひらがな カタカナ 漢字", "한국어 테스트", "emoji 😀 測試", "裏面的牀和麪", "１２３４５６７８９０", "RK3399／RK3588", "下週三 14:30 開會",
    "使用者養了一隻叫黑糖的兔子", "E-mail：someone@example.com", "100%、50 元、3,000 公尺", "𠮷野家", "ａ　ｂ\tｃ\nｄ",
]

MEMORY = [
    ("使用者養了一隻叫黑糖的兔子", "寵物 兔子", "2026-08-27"), ("使用者最怕蜘蛛", "害怕 最怕", "2026-09-19"), ("使用者是處女座", "星座", "2026-08-19"),
    ("使用者每週二下午要上日文課", "課程 週二", "2026-09-13"), ("使用者十二月要考國考", "考試 計畫", "2026-10-02"), ("使用者在新竹當工程師", "工作 職業", "2026-06-11"),
    ("使用者每天騎單車通勤", "通勤", "2026-07-01"), ("使用者家裡有一隻喵星人叫麻糬", "", "2026-07-21"), ("使用者對花生過敏", "過敏 花生", "2026-05-05"),
    ("使用者吃花生醬會起疹子", "", "2026-05-06"), ("使用者的生日是三月九日", "生日", "2026-03-01"), ("使用者喜歡喝無糖綠茶", "飲料", "2026-11-23"),
    ("使用者喜歡喝無糖綠茶", "", "2026-11-24"), ("使用者的開發板是 RK3399，記憶體 2 GB", "開發板", "2026-11-01"), ("使用者的另一塊板子是 RK3588，記憶體 8 GB", "開發板", "2026-11-02"),
    ("使用者的筆電顯示卡是 GTX 1660 Ti", "筆電 顯示卡", "2026-10-20"), ("使用者的 Wi-Fi 密碼提示是老家的門牌", "wifi", "2026-10-21"), ("使用者下個月 12 號要去東京出差", "出差 東京", "2026-11-20"),
    ("使用者的車牌是 ABC-1234", "車牌", "2026-04-04"), ("使用者的行動電源放在背包的前袋", "", "2026-09-30"), ("使用者上個月搬到台中", "住處", "2026-10-15"),
    ("使用者的媽媽下週要來住三天", "家人", "2026-11-28"), ("使用者在學吉他，現在練到 F 和弦", "樂器", "2026-08-08"), ("使用者的訂單編號是 A-20261120-7", "訂單", "2026-11-20"),
]
LORE = [
    ("常夜界", "常夜界是她的故鄉，終年被夜色籠罩。那裡的居民靠神樹的光生活。神樹在大侵蝕之後開始枯萎，族人因此四散。直到現在仍有人守在樹下等待它再次發光。"),
    ("神樹", "神樹立在常雪原的中央，樹冠能遮住半個天空。它的光曾經是整個常夜界唯一的光源，族人把它當成母親一樣敬重，每年冬天都會在樹下點燈。"),
    ("黑鐵巨劍", "黑鐵巨劍是她隨身的武器，比她的人還高。劍身上刻著御影之子的印記，只有被神樹承認的人才能舉起它。"),
    ("使用手冊：音量", "設定媒體音量時用 0 到 100 的數字；數字越大越大聲。把音量設成 0 就是靜音。裝置的音量級數是 15 級或 30 級，所以設定值會被換成最接近的一級。"),
    ("使用手冊：提醒", "提醒要有內容和時間。時間寫成 YYYY-MM-DD HH:MM。重複的提醒可以選每天、每週或每月。取消提醒要用它的編號，例如 r3。"),
]
QUERIES = [
    "寵物 名字 兔子", "考試 計畫 國家考試", "貓咪 名字", "腳踏車", "職業", "花生 過敏", "花生 過敏；生日", "生日｜花生 過敏", "花生；生日；過敏；不會用到的第四個", "無糖綠茶",
    "RK3588 記憶體", "RK-3399 記憶體", "rk３３９９", "顯示卡", "開發板 記憶體", "wifi 密碼", "無線網路", "車牌 abc1234", "尿袋 放哪", "充電寶", "搬家 住哪", "媽媽 來住",
    "樂器 練習", "訂單 編號", "a202611207", "下週的考試範圍", "明天的天氣", "的", "", "　", "；；", "東京 出差 幾號", "12 號", "星座", "日文課 星期幾", "害怕 什麼", "毛孩",
    "神樹 枯萎", "故鄉 夜色", "武器 印記", "音量 靜音", "提醒 編號 取消", "時間 格式", "冬天 點燈",
]
CONTEXTS = ["", "", "", "我那塊 3399 的板子", "RK3588 那塊板子記憶體多大", "我那台 1660 的筆電", "訂單 A-20261120-7 到了嗎", "ABC-1234 這台車", "今天好累"]


def hit_json(h: R.Hit) -> dict:
    return {"index": h.index, "id": h.doc.id, "rel": h.rel, "exact": h.exact, "alias": h.alias, "evidence": h.evidence}


def store_cases(name: str, docs, aliases=None) -> dict:
    idx = R.Index(docs, aliases)
    cases = []
    for q in QUERIES:
        for k in (1, 3):
            ctx = rng.choice(CONTEXTS)
            cases.append({"query": q, "context": ctx, "k": k, "min_score": R.MIN_SCORE,
                          "hits": [hit_json(h) for h in idx.search(q, k, context=ctx)]})
    for q in rng.sample(QUERIES, 12):
        cases.append({"query": q, "context": "", "k": 5, "min_score": 0.0, "hits": [hit_json(h) for h in idx.search(q, 5, min_score=0.0)]})
    return {"name": name, "aliases": aliases is None,
            "docs": [{"id": d.id, "text": d.text, "tags": d.tags, "time": d.time, "title": d.title} for d in docs], "cases": cases}


def main() -> int:
    al = R.default_aliases()
    mem = [R.Doc(f"m{i + 1}", t, g, d) for i, (t, g, d) in enumerate(MEMORY)]
    lore = [R.Doc(f"k{i + 1}", t, "", "?", title) for i, (title, t) in enumerate(LORE)]
    small = mem[:3]
    out = {
        "normalize": [{"in": t, "out": R.normalize(t)} for t in TEXTS],
        "codes": [{"in": R.normalize(t), "out": R.codes(R.normalize(t))} for t in TEXTS],
        "units": [{"in": R.normalize(t), "out": R.units(R.normalize(t))} for t in TEXTS],
        "surface": [{"in": R.normalize(t), "out": {str(g): sorted(v) for g, v in sorted(al.surface(R.normalize(t)).items())}}
                    for t in TEXTS + [m[0] for m in MEMORY] + QUERIES],
        "stores": [store_cases("memory", mem), store_cases("lore", lore), store_cases("mixed", mem + lore), store_cases("small", small),
                   store_cases("memory-no-aliases", mem, R.AliasTable([])), store_cases("empty", [])],
        "evidence": [{"text": t, "query": R.normalize(q), "out": R.evidence(t, R.normalize(q))}
                     for t in [x[1] for x in LORE] + ["短的一句", "沒有標點的很長一段" * 20, ""] for q in ("神樹 枯萎", "音量 靜音", "編號", "")],
    }
    fx = APP / "crates" / "nslm-core" / "tests" / "fixtures" / "retrieval.json"
    fx.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
    data = APP / "crates" / "nslm-core" / "data"
    data.mkdir(exist_ok=True)
    (data / "aliases.json").write_bytes(R.ALIASES_FILE.read_bytes())
    n = sum(len(s["cases"]) for s in out["stores"])
    nh = sum(len(c["hits"]) for s in out["stores"] for c in s["cases"])
    print(f"樣本 {len(TEXTS)}、庫 {len(out['stores'])} 個、查詢 {n} 筆（共 {nh} 個命中）、證據句 {len(out['evidence'])} 筆 → {fx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
