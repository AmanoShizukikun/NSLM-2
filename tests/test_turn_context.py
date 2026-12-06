import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nslm.runtime.service import TIME_Q, ChatRequest, dialog_note

NOW = "現在是 2026 年 11 月 14 日（星期六）下午 5:55"
CARD = {"name": "長門櫻", "self_ref": "長門櫻", "user_ref": "主人"}


def _roles(req):
    return [(m["role"], m["content"] if isinstance(m["content"], str) else [x["text"] for x in m["content"]]) for m in req.context_messages()]


def test_time_scene_only_when_asked():
    for q in ("現在幾點了？", "今天幾月幾號？", "明天星期幾啊？", "今年是哪一年", "還有幾天才放週末", "現在是早上還是晚上", "昨天是幾號"):
        assert ChatRequest(message=q, now_text=NOW).turn_now() == NOW, q
    for q in ("你是誰?", "我剛剛說了甚麼?", "妳喜歡吃什麼？", "我現在好累", "今天過得怎麼樣", "推薦我一部動畫", "台灣最高的山是哪一座？"):
        assert ChatRequest(message=q, now_text=NOW).turn_now() is None, q
    assert ("scene", NOW) not in _roles(ChatRequest(message="你是誰?", now_text=NOW))
    assert _roles(ChatRequest(message="現在幾點？", now_text=NOW))[-1] == ("scene", NOW)
    hist = [{"role": "user", "content": "昨天是幾號？"}, {"role": "assistant", "content": "昨天是 13 號喔"}]
    assert ChatRequest(message="想不起來了，要補記帳本", history=hist, now_text=NOW).turn_now() == NOW
    assert ChatRequest(message="現在幾點？").turn_now() is None
    assert not TIME_Q.search("我想吃拉麵")


def test_dialog_note_for_what_did_i_say():
    hist = [{"role": "user", "content": "你是誰?"}, {"role": "assistant", "content": "長門櫻是主人的女僕喔🌸"}]
    n = dialog_note("我剛剛說了甚麼?", hist, CARD)
    assert n == [{"source": "對話紀錄", "text": "主人上一句說的是：「你是誰?」"}]
    assert dialog_note("妳剛才說什麼？", hist, CARD)[0]["text"] == "長門櫻上一句說的是：「長門櫻是主人的女僕喔🌸」"
    assert len(dialog_note("我們剛剛聊到哪？", hist, CARD)) == 2
    assert dialog_note("我上一句說了什麼", hist, None)[0]["text"].startswith("使用者上一句說的是")
    assert dialog_note("你是誰?", hist, CARD) == [] and dialog_note("我剛剛說了什麼", [], CARD) == []
    req = ChatRequest(message="我剛剛說了甚麼?", history=hist, card=CARD, now_text=NOW,
                      recall=[{"id": "m1", "source": "使用者新增", "time": "2026-11-01", "text": "喜歡無糖綠茶"}])
    roles = _roles(req)
    assert roles[-1] == ("memory", ["喜歡無糖綠茶", "主人上一句說的是：「你是誰?」"]) and all(r != "scene" for r, _ in roles)
    assert [m["id"] for m in req.turn_recall()] == ["m1", "m2"]
    long = [{"role": "user", "content": "啊" * 300}]
    assert len(dialog_note("我剛剛說了什麼", long, CARD)[0]["text"]) < 150
