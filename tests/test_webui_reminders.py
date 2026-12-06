import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.runtime import reminders as R
from nslm.runtime import service as S

_spec = importlib.util.spec_from_file_location("nslm_webui_app", ROOT / "webui" / "app.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

FIVE = ("mem_search", "mem_save", "remind_add", "remind_list", "remind_cancel")


def _setup(tmp_path, monkeypatch):
    reg = S.ModelRegistry(ROOT, ["models/NSLM-2-90M-r3"], None, idle_unload=0, remotes_file=tmp_path / "remotes.json",
                          cache_dir=tmp_path / "cache")
    monkeypatch.setattr(W, "REG", reg)
    monkeypatch.setattr(W, "MEM", None)
    monkeypatch.setattr(W, "REM_FILE", tmp_path / "cache" / "reminders.json")
    monkeypatch.setattr(W, "REMS", R.ReminderStore())
    return reg, W.app.test_client()


def test_fire_carries_the_event_line_and_saves(tmp_path, monkeypatch):
    _, c = _setup(tmp_path, monkeypatch)
    out = c.post("/api/reminders", json={"op": "add", "args": {"text": "開週會", "when": "2026-11-25 09:00", "repeat": "weekly"},
                                         "now": "2026-11-24 08:00"}).get_json()
    assert out["out"] == "已設定 r1：11/25（三）09:00 開週會（每週）"
    saved = json.loads((tmp_path / "cache" / "reminders.json").read_text(encoding="utf-8"))
    assert saved["items"][0]["text"] == "開週會"
    fired = c.post("/api/reminders", json={"op": "fire", "now": "2026-11-25 09:00"}).get_json()["out"]
    assert fired == [{"id": "r1", "text": "開週會", "when": "2026-11-25 09:00", "repeat": "weekly", "line": "11/25（三）09:00 開週會（每週）"}]
    assert c.get("/api/reminders").get_json()["store"]["items"][0]["when"] == "2026-12-02 09:00"


def test_info_lists_the_tools_each_model_learned(tmp_path, monkeypatch):
    reg, c = _setup(tmp_path, monkeypatch)
    models = {m["name"]: m for m in c.get("/api/info").get_json()["models"]}
    assert models["NSLM-2-90M-r3"]["tools"] == list(S.model_tools(reg.models["NSLM-2-90M-r3"]))


def test_event_goes_to_the_model_only_when_it_learned_reminders(tmp_path, monkeypatch):
    reg, c = _setup(tmp_path, monkeypatch)
    ev = {"event": "提醒時間到了：11/25（三）09:00 開週會", "model": "NSLM-2-90M-r3"}
    monkeypatch.setattr(reg, "tools_of", lambda name: ("mem_search", "mem_save"))
    assert c.post("/api/chat", json={**ev, "options": {"tools": True}}).get_json() == {"fallback": True}
    monkeypatch.setattr(reg, "tools_of", lambda name: FIVE)
    assert c.post("/api/chat", json=ev).get_json() == {"fallback": True}
    def no_load(*a, **k):
        raise S.NeedConfirm({"kind": "low_vram", "msg": "GPU 不夠"})
    monkeypatch.setattr(reg, "get", no_load)
    r = c.post("/api/chat", json={**ev, "options": {"tools": True}})
    lines = [json.loads(x) for x in r.get_data(as_text=True).splitlines() if x.strip()]
    assert lines == [{"t": "fallback"}]
    assert c.post("/api/chat", json={"model": "NSLM-2-90M-r3"}).status_code == 400
