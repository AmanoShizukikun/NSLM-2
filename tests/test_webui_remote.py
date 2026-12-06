import importlib.util
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nslm.runtime import service as S

_spec = importlib.util.spec_from_file_location("test_nslm_server_mod", ROOT / "tests" / "test_nslm_server.py")
tns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tns)


def _registry(tmp_path):
    return S.ModelRegistry(ROOT, ["models/NSLM-2-90M-1112-r3"], None, idle_unload=0, remotes_file=tmp_path / "remotes.json",
                           cache_dir=tmp_path / "cache")


def test_remote_server_flow(tmp_path):
    models, srv, base = tns.start(n_models=2)
    reg = _registry(tmp_path)
    st = S.probe_server(base.replace("http://", "") + "/v1")
    assert st["ok"] and [m["id"] for m in st["models"]] == ["fake0", "fake1"]
    assert not S.probe_server("http://127.0.0.1:9")["ok"]
    s = reg.remotes.upsert("開發板", base, None)
    reg.refresh_remotes()
    names = [m["name"] for m in reg.info() if m["kind"] == "remote"]
    assert names == [f"remote:{s['id']}/fake0", f"remote:{s['id']}/fake1"]
    assert reg.remote_servers()[0]["ok"] and (tmp_path / "remotes.json").exists()
    reg2 = _registry(tmp_path)
    assert reg2.remotes.servers[0]["url"] == base
    req = S.ChatRequest(message="長門櫻妳好", model=names[0], card=dict(S.NAGATO_SAKURA) if hasattr(S, "NAGATO_SAKURA") else None,
                        gen={"greedy": True})
    evs = list(S.stream_reply(reg, req, threading.Event()))
    done = [e for e in evs if e["t"] == "done"]
    assert done and done[0]["text"] == tns.REPLY, evs
    assert (tmp_path / "cache" / "remote" / s["id"] / "fake0" / "tokenizer.json").exists()
    assert reg.device_label().startswith("遠端 · 開發板")
    with S.GEN_LOCK:
        reg.forget_remote(s["id"])
    assert reg.remotes.delete(s["id"]) and not [m for m in reg.info() if m["kind"] == "remote"]
    srv.shutdown()


def test_low_vram_asks_instead_of_blocking(tmp_path, monkeypatch):
    reg = _registry(tmp_path)
    monkeypatch.setattr(S, "gpu_list", lambda: [{"index": 0, "name": "RTX 3070", "free_mb": 964, "total_mb": 8192}])
    devs = reg.devices()
    assert [d["id"] for d in devs] == ["auto", "cuda:0", "cpu"] and devs[1]["free_mb"] == 964
    assert reg._resolve_device("auto") == "cuda:0" and reg._resolve_device("cpu") == "cpu"
    try:
        reg.get("NSLM-2-90M-1112-r3", device="auto")
        raise AssertionError("應該先詢問")
    except S.NeedConfirm as e:
        assert e.info["kind"] == "low_vram" and e.info["free_mb"] == 964 and "顯示驅動" in e.info["msg"]
    try:
        reg.get("NSLM-2-90M-1112-r3", device="cuda:3")
        raise AssertionError("沒有這張卡應該詢問")
    except S.NeedConfirm as e:
        assert e.info["kind"] == "no_gpu"
    evs = list(S.stream_reply(reg, S.ChatRequest(message="嗨", model="NSLM-2-90M-1112-r3", device="cuda:0"), threading.Event()))
    assert evs == [{"t": "status", "msg": "loading"}, {"t": "confirm", **{k: v for k, v in evs[1].items() if k != "t"}}]
    assert evs[1]["kind"] == "low_vram" and not reg.loaded


def test_remote_context_length_reaches_server(tmp_path):
    models, srv, base = tns.start()
    reg = _registry(tmp_path)
    s = reg.remotes.upsert("開發板", base, None)
    reg.refresh_remotes()
    name = f"remote:{s['id']}/fake0"
    for ctx, want in ((0, None), (16384, 16384), (16384, 16384)):
        req = S.ChatRequest(message="妳好", model=name, gen={"greedy": True}, ctx=ctx)
        evs = list(S.stream_reply(reg, req, threading.Event()))
        assert [e for e in evs if e["t"] == "done"], evs
        assert models.hub.ctx == want
    with S.GEN_LOCK:
        reg.forget_remote(s["id"])
    srv.shutdown()


def test_remote_model_uses_server_capabilities(tmp_path):
    import json
    import shutil
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(tns.TOKDIR / f, model_dir / f)
    (model_dir / "capabilities.json").write_text(json.dumps({"tools": ["calc", "current_time"], "tool_protocol": 4, "tool_think": True}))
    models = tns.ns.Models({"v4": model_dir, "plain": tns.TOKDIR}, engine_factory=lambda p, n: tns.ScriptEngine())
    srv = tns.ns.make_server(models, "127.0.0.1", 0, device="test")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    reg = _registry(tmp_path)
    s = reg.remotes.upsert("開發板", f"http://127.0.0.1:{srv.server_address[1]}", None)
    reg.refresh_remotes()
    v4, plain = f"remote:{s['id']}/v4", f"remote:{s['id']}/plain"
    assert reg.tools_of(v4) == ("calc", "current_time")
    assert reg.tool_protocol_of(v4)["tool_protocol"] == 4 and reg.tool_protocol_of(v4)["tool_think"]
    assert reg.tool_protocol_of(plain)["tool_protocol"] == 1
    assert reg.tools_of("NSLM-2-90M-1112-r3") == S.model_tools(reg.models["NSLM-2-90M-1112-r3"])
    srv.shutdown()
