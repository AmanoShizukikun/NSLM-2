import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nslm.runtime import retrieval as R


def docs(*items):
    return [R.Doc(f"d{i + 1}", *(it if isinstance(it, tuple) else (it,))) for i, it in enumerate(items)]


def ids(hits):
    return [h.doc.id for h in hits]


def test_normalize_units_codes():
    assert R.normalize("ＲＫ－３３９９　的 Ｗｉ-Ｆｉ　臺灣") == "rk-3399 的 wi-fi 台灣"
    assert R.codes("rk-3399 和 a_12 還有 3.5 mm、wi-fi") == ["rk3399", "a12", "3.5", "mm", "wifi"]
    assert R.units("國家 考試，rk3399 板") == ["國", "家", "考", "試", "國家", "家考", "考試", "板", "#rk3399"]
    assert R.units("") == []


def test_exact_codes_separate_model_numbers():
    idx = R.Index(docs("開發板 RK3399 的記憶體是 2 GB", "開發板 RK3588 的記憶體是 8 GB", "筆電的顯示卡是 GTX 1660 Ti"))
    assert ids(idx.search("RK3588 記憶體", 1)) == ["d2"]
    assert ids(idx.search("RK-3399 記憶體", 1)) == ["d1"]
    assert ids(idx.search("rk３３９９", 1)) == ["d1"]
    assert ids(idx.search("顯示卡", 1, context="我那台 1660 的筆電")) == ["d3"]
    assert ids(idx.search("開發板 記憶體", 1, context="RK3588 那塊板子記憶體多大")) == ["d2"]
    assert idx.search("開發板 記憶體", 1)[0].exact == 0


def test_alias_matches_other_names_for_the_same_thing():
    idx = R.Index(docs("使用者在新竹當工程師", "使用者每天騎單車通勤", "使用者家裡有一隻喵星人叫麻糬"))
    hit = idx.search("貓咪 名字", 3)
    assert ids(hit) == ["d3"] and hit[0].alias == 1 and hit[0].rel == 0.0
    assert ids(idx.search("腳踏車", 3)) == ["d2"]
    assert R.Index(docs("使用者家裡有一隻喵星人叫麻糬"), R.AliasTable([])).search("貓咪", 3) == []
    assert R.Index(docs("使用者每天搭公車上班")).search("職業", 3) == []


def test_gate_rejects_unrelated():
    idx = R.Index(docs(("使用者養了一隻叫黑糖的兔子", "寵物 兔子"), ("使用者最怕蜘蛛", "害怕 最怕")))
    assert ids(idx.search("寵物 名字 兔子", 3)) == ["d1"]
    assert idx.search("下週的考試範圍", 3) == []
    assert idx.search("", 3) == [] and R.Index([]).search("兔子") == []


def test_tags_count_and_newer_wins_ties():
    idx = R.Index(docs(("使用者喜歡喝無糖綠茶", ""), ("使用者喜歡喝無糖綠茶", "")))
    assert ids(idx.search("無糖綠茶", 2)) == ["d2", "d1"]
    tagged = R.Index(docs(("使用者十二月要考國考", "考試 計畫"), ("使用者上個月考過多益", "")))
    assert ids(tagged.search("考試 計畫", 1)) == ["d1"]


def test_subqueries_each_get_a_slot():
    idx = R.Index(docs("使用者對花生過敏", "使用者對花生醬也過敏", "使用者吃花生會起疹子", "使用者的生日是三月九日"))
    one = idx.search("花生 過敏", 2)
    assert "d4" not in ids(one)
    both = idx.search("花生 過敏；生日", 2)
    assert len(both) == 2 and "d4" in ids(both)
    assert ids(idx.search("生日｜花生 過敏", 2))[0] == "d4"
    many = idx.search("花生；生日；過敏；不會用到的第四個", 4)
    assert len(many) <= 4


def test_evidence_picks_the_answering_sentence():
    long = "常夜界是長門櫻的故鄉，終年被夜色籠罩。那裡的居民靠神樹的光生活。神樹在大侵蝕之後開始枯萎，族人因此四散。" * 2
    idx = R.Index(docs(long, "短的一句"))
    h = idx.search("神樹 枯萎", 1)[0]
    assert h.evidence.startswith("神樹在大侵蝕之後開始枯萎") and len(h.evidence) <= 90
    assert R.evidence("短的一句", "短") == "短的一句"
    assert R.evidence("沒有標點的很長一段" * 20, "標點").endswith("…")


def test_default_alias_table_is_clean():
    t = R.default_aliases()
    terms = [x for x, _ in t.terms]
    assert len(terms) == len(set(terms)) and all(len(x) >= 2 for x in terms) and len({g for _, g in t.terms}) >= 100
    assert len(t.surface("我想帶毛孩去看診")) == 2 and R.alias_hits({1: frozenset({"單車"})}, {1: frozenset({"單車"})}) == []
    assert R.alias_hits({1: frozenset({"單車"})}, {1: frozenset({"腳踏車"})}) == [1]


def test_memory_store_uses_engine():
    from nslm.runtime.memory import NO_RESULT, MemoryStore
    s = MemoryStore(clock=lambda: "2026-12-02")
    s.save("使用者的開發板是 RK3399", tags="開發板")
    s.save("使用者的另一塊板子是 RK3588", tags="開發板")
    assert [i.id for i in s.search("開發板 RK3588", 1)] == ["m2"]
    s.context = "我那塊 3399 的板子"
    assert s.tool_handlers()["mem_search"]({"query": "開發板"}).startswith("- m1")
    assert s.tool_handlers()["mem_search"]({"query": "明天的天氣"}) == NO_RESULT
