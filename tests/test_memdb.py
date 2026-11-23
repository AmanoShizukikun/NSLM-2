"""記憶庫 v2（nslm.runtime.memdb）：規則抽取、雙時間戳更新、敏感資料不記、筆記召回、帳本。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_extract_rules():
    from nslm.runtime.memdb import extract
    got = extract("我住在台中，我對花生過敏，我最喜歡吃拉麵")
    keys = {k for k, _, _ in got["facts"]}
    assert {"住處", "過敏:花生", "喜歡:拉麵"} <= keys
    assert any(t == "使用者住在台中" for _, _, t in got["facts"])
    assert extract("我的生日是 3 月 14 日")["facts"][0][:2] == ("生日", "3月14日")
    assert extract("幫我記住明天要帶傘")["notes"] == ["使用者要記住：明天要帶傘"]                 # 不會再多記一則約定
    assert extract("你喜歡什麼？") == {"facts": [], "notes": []}                    # 問句不是陳述
    assert extract("我的密碼是 abc123，幫我記住") == {"facts": [], "notes": []}      # 敏感資料不記
    assert extract("記住我的電話 0912-345-678") == {"facts": [], "notes": []}
    assert any("下週三" in n for n in extract("下週三我要去面試，好緊張")["notes"])


def test_bitemporal_and_view(tmp_path):
    from nslm.runtime.memdb import MemoryDB
    db = MemoryDB(tmp_path)
    db.learn("我住在台北")
    assert [f.text for f in db.current_facts()] == ["使用者住在台北"]
    db.learn("我搬到台中了")
    cur = db.current_facts()
    assert [f.text for f in cur] == ["使用者住在台中"]
    old = [f for f in db.facts if f.key == "住處" and f.valid_to]
    assert len(old) == 1 and old[0].value == "台北" and old[0].valid_to == cur[0].valid_from     # 舊值在新值開始時結束
    db.learn("我住在台中")                                                                         # 一樣的事不重複記
    assert len([f for f in db.facts if f.key == "住處"]) == 2
    db.learn("我喜歡香菜")
    db.learn("我討厭香菜")
    assert {f.key for f in db.current_facts()} == {"住處", "討厭:香菜"}                            # 喜歡與討厭互斥
    db2 = MemoryDB(tmp_path)                                                                       # 重新載入
    assert {f.key for f in db2.current_facts()} == {"住處", "討厭:香菜"}
    events = [json.loads(l)["event"] for l in open(tmp_path / "ledger.jsonl", encoding="utf-8")]
    assert events.count("fact") == 4


def test_notes_search_and_forget(tmp_path):
    from nslm.runtime.memdb import MemoryDB
    db = MemoryDB(tmp_path)
    a = db.add_note("使用者下週三要去台積電面試")
    db.add_note("使用者的貓叫麻糬")
    assert db.add_note("使用者下週三要去台積電面試") is None                                       # 幾乎一樣的不重複
    hits = db.search("面試準備得怎麼樣", k=2)
    assert hits and hits[0].id == a.id and hits[0].uses == 1
    assert db.search("今天天氣不錯") == [] or all("面試" not in n.text for n in db.search("今天天氣不錯"))
    items = db.context_items("我的貓呢")
    assert any("麻糬" in i["text"] for i in items)
    assert db.forget(a.id) and not db.forget(a.id)
    assert db.add_note("我的卡號是 1234 5678 9012 3456") is None
