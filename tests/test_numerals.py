import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nslm.runtime.numerals import normalize_numbers, parse_numeral
from nslm.runtime.tools import calc

SPOKEN_MATH = [("三千六百除以十二", 300), ("一百加二十減五", 115), ("365 乘以二十四", 8760), ("3600 除以 12", 300), ("（三加四）乘五", 35),
               ("一萬四除以三", "4666.666667"), ("兩百五減掉五十", 200), ("十", 10)]
SPOKEN_MATH_REJECTED = ["一百除以零", "十十加一", "三點五加一", "二的三次方", "百分之十乘以五"]

NUMERALS = [("十", 10), ("十五", 15), ("二十", 20), ("二十五", 25), ("四十", 40), ("九十九", 99), ("一百", 100), ("一百零五", 105),
            ("一百二十", 120), ("兩百五", 250), ("三千六百", 3600), ("兩千五", 2500), ("一萬四千", 14000), ("一萬四", 14000),
            ("三萬零五十", 30050), ("十二萬", 120000), ("兩", 2), ("零", 0)]
NOT_NUMERALS = ["", "十十", "百千", "二三", "萬", "一萬二萬"]

REWRITTEN = [
    ("二十五分鐘後叫我，我要專心寫報告", "25 分鐘後叫我，我要專心寫報告"),
    ("我想小睡一下，四十分鐘後叫我起來", "我想小睡一下， 40 分鐘後叫我起來"),
    ("兩小時後叫我，洗衣機那時候應該好了", "2 小時後叫我，洗衣機那時候應該好了"),
    ("兩個小時後叫我", "2 小時後叫我"),
    ("計時十分鐘", "計時 10 分鐘"),
    ("太吵了，音量調到百分之十", "太吵了，音量調到 10%"),
    ("房租 14000 三個人平分，一個人要付多少", "房租 14000 3 個人平分，一個人要付多少"),
    ("低於三成的話把音量調到 20 省電", "低於 3 成的話把音量調到 20 省電"),
    ("三千六百除以十二是多少", "3600 除以 12 是多少"),
    ("一百加二十減五", "100 加 20 減 5"),
    ("365 乘以二十四是多少", "365 乘以 24 是多少"),
    ("一萬四千元三個人分", "14000 元 3 個人分"),
    ("打八折之後多少", "打 8 折之後多少"),
    ("一個半小時後提醒我去收衣服", "90 分鐘後提醒我去收衣服"),
    ("半小時後叫我", "30 分鐘後叫我"),
    ("燉湯要兩個半鐘頭，幫我計時", "燉湯要 150 分鐘，幫我計時"),
    ("再過半個小時叫我", "再過 30 分鐘叫我"),
    ("3個半小時後叫我", "210 分鐘後叫我"),
]
UNTOUCHED = [
    "下半場開始了", "再大聲一點", "聲音有點小，幫我調大聲一點", "我一個人去看電影", "等我一下", "今天十分開心",
    "一加一等於二這種事誰不知道啦", "萬一下雨怎麼辦", "明天下午三點提醒我開會", "下週三早上七點半叫我", "我有三個哥哥", "給我一塊蛋糕",
    "幫我計時 12 分鐘，我在蒸蛋", "參加三次了", "",
]


@pytest.mark.parametrize("text,value", NUMERALS)
def test_parse_numeral(text, value):
    assert parse_numeral(text) == value


@pytest.mark.parametrize("text", NOT_NUMERALS)
def test_parse_rejects_malformed(text):
    assert parse_numeral(text) is None


@pytest.mark.parametrize("before,after", REWRITTEN)
def test_quantities_become_digits(before, after):
    assert normalize_numbers(before) == after


@pytest.mark.parametrize("text", UNTOUCHED)
def test_non_quantities_and_clock_times_are_left_alone(text):
    assert normalize_numbers(text) == text


@pytest.mark.parametrize("expr,value", SPOKEN_MATH)
def test_calc_reads_spoken_math(expr, value):
    assert calc(expr) == f"{expr} = {value}"


@pytest.mark.parametrize("expr", SPOKEN_MATH_REJECTED)
def test_calc_still_rejects_what_it_cannot_read(expr):
    assert calc(expr).startswith("錯誤")


def test_normalizing_twice_changes_nothing():
    for before, after in REWRITTEN:
        assert normalize_numbers(after) == after
