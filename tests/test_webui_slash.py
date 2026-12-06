import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.datagen.personas import NAGATO_SAKURA
from nslm.runtime import reminders as R
from nslm.runtime import service as S
from nslm.runtime.memdb import MemoryDB
from nslm.runtime.slash import ERR_DISABLED
from nslm.runtime.web import WebSearch

_spec = importlib.util.spec_from_file_location("nslm_webui_app_slash", ROOT / "webui" / "app.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

WIKI = json.dumps({"query": {"pages": {"1": {"index": 1, "title": "玉山", "extract": "玉山是臺灣的最高峰，海拔3952公尺。"}}}}, ensure_ascii=False).encode()


def _setup(tmp_path, monkeypatch, mem=True):
    reg = S.ModelRegistry(ROOT, ["models/NSLM-2-90M-r3"], None, idle_unload=0, remotes_file=tmp_path / "remotes.json", cache_dir=tmp_path / "cache")
    monkeypatch.setattr(W, "REG", reg)
    monkeypatch.setattr(W, "MEM", MemoryDB(tmp_path / "memory") if mem else None)
    monkeypatch.setattr(W, "REM_FILE", tmp_path / "cache" / "reminders.json")
    monkeypatch.setattr(W, "REMS", R.ReminderStore())
    monkeypatch.setattr(W, "KB_DIR", tmp_path / "kb")
    monkeypatch.setattr(W, "_KB_CACHE", {})
    from nslm.runtime.fetch import Page, WebFetch
    from nslm.runtime.memfiles import MemoryFiles
    from nslm.runtime.sessions import SessionStore
    monkeypatch.setattr(W, "SESS", SessionStore(tmp_path / "sessions"))
    calls = []
    monkeypatch.setattr(W, "WEB", WebSearch(fetch=lambda u: (calls.append(u), WIKI)[1]))
    monkeypatch.setattr(W, "FETCH", WebFetch(fetch=lambda u: Page(200, "text/html", "<title>玉山</title><p>內文</p>".encode())))
    monkeypatch.setattr(W, "MEMFILES", MemoryFiles(tmp_path / "memory" / "files"))
    monkeypatch.setattr(W, "PC_DEVICE", [None])

    def no_model(*a, **k):
        raise AssertionError("斜線指令不應該載入模型")
    monkeypatch.setattr(reg, "get", no_model)
    return W.app.test_client(), calls


def post(c, message, **options):
    r = c.post("/api/chat", json={"message": message, "model": "NSLM-2-90M-r3", "card": NAGATO_SAKURA, "now": "現在是 2026 年 12 月 2 日（星期三）下午 3:00",
                                  "options": {"tools": True, **options}})
    return [json.loads(x) for x in r.get_data(as_text=True).splitlines() if x.strip()]


def test_slash_runs_the_tool_without_the_model(tmp_path, monkeypatch):
    c, _ = _setup(tmp_path, monkeypatch)
    ev = post(c, "/calc 120*3+45")
    assert [e["t"] for e in ev] == ["tool", "text", "done"]
    assert ev[0]["name"] == "calc" and ev[0]["direct"] and ev[0]["args"] == {"expr": "120*3+45"} and ev[0]["label"] == "算了一下"
    assert ev[1]["d"] == "120*3+45 = 405" and ev[2]["text"] == "120*3+45 = 405"
    assert ev[2]["stats"]["stop"] == "slash" and ev[2]["stats"]["tokens"] == 0 and ev[2]["stats"]["tools"][0]["name"] == "calc"
    assert post(c, "/mem_save 我對花生過敏 tags=過敏")[0]["d"] == ERR_DISABLED and W.MEM.notes == []
    assert post(c, "/mem_search 花生")[0]["d"] == ERR_DISABLED
    ledger = [json.loads(x) for x in (tmp_path / "memory" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["event"] for x in ledger].count("slash") == 1
    ev = post(c, "/記住 飲食 [stated] 對花生過敏")
    assert ev[0]["name"] == "mem_write" and ev[0]["label"] == "已儲存記憶" and ev[0]["undo"].startswith("mf") and ev[1]["d"] == "已儲存記憶：飲食"
    assert post(c, "/讀記憶 飲食")[1]["d"] == "## 飲食\n- [stated] 對花生過敏"
    assert c.delete(f"/api/memory/{ev[0]['undo']}").get_json()["forgot"]
    assert W.MEMFILES.titles() == []
    post(c, "/記住 工作 [stated] 週五要交報告")
    assert c.get("/api/memory").get_json()["files"] == [{"title": "工作", "body": "- [stated] 週五要交報告"}]
    assert c.delete("/api/memory/file/工作").get_json()["forgot"]
    assert not c.delete("/api/memory/file/工作").get_json()["forgot"]
    assert c.get("/api/memory").get_json()["files"] == []


def test_slash_reminders_are_saved(tmp_path, monkeypatch):
    c, _ = _setup(tmp_path, monkeypatch)
    out = post(c, "/remind_add 開週會 2026-12-03 09:00 weekly")[1]["d"]
    assert out.startswith("已設定 r1：")
    saved = json.loads((tmp_path / "cache" / "reminders.json").read_text(encoding="utf-8"))
    assert saved["items"][0]["text"] == "開週會"
    assert "r1" in post(c, "/提醒清單")[1]["d"]


def test_slash_help_errors_and_disabled(tmp_path, monkeypatch):
    c, _ = _setup(tmp_path, monkeypatch)
    h = post(c, "/help")
    assert [e["t"] for e in h] == ["text", "done"] and "/calc <expr>" in h[0]["d"] and h[1]["stats"]["slash"] == "help"
    e = post(c, "/remind_add 開會 很久")
    assert e[0]["t"] == "text" and "用法：/remind_add <text> <when> [repeat]" in e[0]["d"] and e[1]["stats"]["slash"] == "error"
    off = post(c, "/calc 1+1", enabled_tools=["mem_search"])
    assert off[0]["d"] == "這個工具目前是關閉的，到設定裡打開才能用"
    assert "/calc" not in post(c, "/help", enabled_tools=["mem_search"])[0]["d"]


def test_kb_and_web_are_registered(tmp_path, monkeypatch):
    c, calls = _setup(tmp_path, monkeypatch)
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb" / "手冊.md").write_text("音量用 0 到 100 的數字。", encoding="utf-8")
    assert post(c, "/知識庫 音量")[1]["d"] == "- [手冊] 音量用 0 到 100 的數字。"
    assert "神樹" in post(c, "/kb_search 神樹")[1]["d"]
    web = chat(c, "/查網頁 玉山 海拔")
    assert web[1]["d"] == "[w1] 玉山｜玉山是臺灣的最高峰，海拔3952公尺。（zh.wikipedia.org）" and len(calls) == 1 and "gsrsearch=" in calls[0]
    from nslm.runtime.fetch import ERR_NOT_SEEN
    assert chat(c, "/讀網頁 w1")[1]["d"] == "玉山\n內文" and post(c, "/讀網頁 w1")[1]["d"] == ERR_NOT_SEEN
    assert post(c, "/讀網頁 https://example.com/a")[1]["d"] == "玉山\n內文"
    cat = c.get("/api/tools?model=NSLM-2-90M-r3").get_json()
    names = [t["name"] for t in cat["tools"]]
    assert {"calc", "current_time", "kb_search", "web_search", "web_fetch", "mem_write"} <= set(names)
    assert not {"mem_search", "mem_save"} & set(names)
    assert "device_status" not in names and "timer_set" not in names
    assert cat["trained"] == list(S.model_tools(W.REG.models["NSLM-2-90M-r3"])) and cat["model"] == "NSLM-2-90M-r3"
    assert next(t for t in cat["tools"] if t["name"] == "calc")["usage"] == "/calc <expr>"


def chat(c, message, history=(), conv="c1", **options):
    r = c.post("/api/chat", json={"message": message, "model": "NSLM-2-90M-r3", "card": NAGATO_SAKURA, "history": list(history), "conv_id": conv,
                                  "options": {"tools": True, **options}})
    return [json.loads(x) for x in r.get_data(as_text=True).splitlines() if x.strip()]


def test_master_switch_and_readonly(tmp_path, monkeypatch):
    c, _ = _setup(tmp_path, monkeypatch)
    off = chat(c, "/calc 1+1", tools=False)
    assert off[0]["d"] == "工具的總開關是關的，到設定裡打開才能用工具指令" and off[1]["stats"]["slash"] == "error"
    assert chat(c, "@記憶 我對什麼過敏", tools=False)[0]["d"] == "工具的總開關是關的，到設定裡打開才能用 @來源"
    assert "/compact" in chat(c, "/help", tools=False)[0]["d"]
    ro = chat(c, "/記住 飲食 [stated] 對花生過敏", mode="readonly")
    assert ro[0]["d"] == "錯誤：現在是唯讀模式，不能做會改變東西的操作" and W.MEMFILES.titles() == []
    assert chat(c, "/mem_save 我對花生過敏", mode="readonly")[0]["d"] == ERR_DISABLED and W.MEM.notes == []
    assert chat(c, "/calc 1+1", mode="readonly")[1]["d"] == "1+1 = 2"
    assert chat(c, "/calc 1+1", rules={"calc": "deny"})[1]["d"] == "錯誤：這個工具被設定成不允許"


def test_harness_commands_and_session_state(tmp_path, monkeypatch):
    c, _ = _setup(tmp_path, monkeypatch)
    hist = []
    for i in range(3):
        hist += [{"role": "user", "content": f"我的第 {i + 1} 台車停在 B{i + 1}"}, {"role": "assistant", "content": f"好，B{i + 1}。"}]
    assert chat(c, "/compact", hist[:2])[0]["d"] == "對話還很短，沒有需要整理的。"
    ev = chat(c, "/壓縮 車位", hist)
    assert [e["t"] for e in ev] == ["compact", "text", "done"] and (ev[0]["folded"], ev[0]["upto"], ev[0]["manual"]) == (4, 4, True)
    assert ev[1]["d"].startswith("已整理 4 則較早的訊息。\n摘要：重點：車位。使用者說過：我的第 1 台車停在 B1") and ev[2]["stats"]["slash"] == "harness"
    st = c.get("/api/session/c1").get_json()
    assert st["compact"]["upto"] == 4 and st["compact"]["summary"] == ev[0]["summary"] and "plan" not in st and st["allow"] == []
    assert c.post("/api/session/c1", json={"op": "fork", "to": "c2"}).get_json()["ok"]
    assert c.get("/api/session/c2").get_json()["compact"]["upto"] == 4
    gone = chat(c, "/自動壓縮", hist[:3])
    assert gone[0] == {"t": "compact", "reset": True} and c.get("/api/session/c1").get_json()["compact"] == {}
    ac = chat(c, "/autocompact 3k")
    assert ac[0] == {"t": "setting", "key": "autocompact", "value": 3000} and "3000 token" in ac[1]["d"]
    assert "預設" in chat(c, "/自動壓縮")[0]["d"]
    assert [x["id"] for x in c.get("/api/sessions").get_json()["sessions"]] and "command" in c.get("/api/session/c1/export").get_data(as_text=True)
    assert c.delete("/api/session/c1").get_json()["deleted"] and c.get("/api/session/c1").get_json()["compact"] == {}


def test_catalog_lists_harness_tools_and_commands(tmp_path, monkeypatch):
    c, _ = _setup(tmp_path, monkeypatch)
    cat = c.get("/api/tools?model=NSLM-2-90M-r3").get_json()
    names = [t["name"] for t in cat["tools"]]
    assert {"current_time", "remind_add", "remind_list", "remind_cancel", "mem_write", "mem_read", "mem_edit", "mem_delete"} <= set(names)
    assert not {"now", "timer_set", "date_calc", "todo_write", "todo_update", "skill_load", "agent"} & set(names)
    assert [x["name"] for x in cat["commands"]] == ["compact", "autocompact"] and cat["commands"][0]["aliases"] == ["壓縮"]
