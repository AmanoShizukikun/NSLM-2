import importlib.util
import json
import shutil
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.protocol.special_tokens import TOKEN_TO_ID
from nslm.runtime.engine import Engine
from nslm.runtime.remote import HttpEngine, http_json

_spec = importlib.util.spec_from_file_location("nslm_server", ROOT / "scripts" / "deploy" / "nslm_server.py")
ns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ns)
TOKDIR = ROOT / "models" / "tokenizer" / "bbpe32k-zh3"
TOK = ns.BoardTokenizer(TOKDIR)
REPLY = "主人好～長門櫻在這裡🌸"
IM_START, IM_END = TOKEN_TO_ID["<|im_start|>"], TOKEN_TO_ID["<|im_end|>"]
GEN_PROMPT = TOK.encode("<|im_start|>assistant\n")


class ScriptEngine(Engine):
    max_len, prefill_chunk, can_truncate = 512, 16, True

    def __init__(self):
        self.toks = []
        self.reply = TOK.encode(REPLY) + [IM_END]
        self.vocab = TOK.t.get_vocab_size()

    def _reset(self):
        self.toks = []

    def _step(self, ids):
        self.toks.extend(int(t) for t in ids.reshape(-1))
        out = np.zeros(self.vocab, dtype=np.float32)
        k = max((i for i in range(len(self.toks)) if self.toks[i:i + len(GEN_PROMPT)] == GEN_PROMPT), default=None)
        g = len(self.toks) - (k + len(GEN_PROMPT)) if k is not None else -1
        out[self.reply[g] if 0 <= g < len(self.reply) else IM_END] = 30.0
        out[(sum(self.toks) % 997) + 100] += 1.0
        return out

    def _truncate(self, pos):
        self.toks = self.toks[:pos]

    def _get_state(self):
        return {"toks": np.asarray(self.toks, dtype=np.int64)}

    def _set_state(self, state, pos):
        self.toks = [int(t) for t in state["toks"]]




def start(n_models=1, api_key=None):
    paths = {f"fake{i}": TOKDIR for i in range(n_models)}
    models = ns.Models(paths, cards=ns.load_cards(None), engine_factory=lambda p, n: ScriptEngine())
    srv = ns.make_server(models, "127.0.0.1", 0, api_key=api_key, device="test")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return models, srv, f"http://127.0.0.1:{srv.server_address[1]}"


def post(url, body, raw=False, key=None):
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read().decode("utf-8")
            return (r.status, data) if raw else (r.status, json.loads(data))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def test_template_matches_hf():
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(str(TOKDIR))
    card = {"name": "長門櫻", "self_ref": "長門櫻", "user_ref": "主人", "style": "活潑", "background": "狐族", "boundaries": "不情緒勒索"}
    msgs = [{"role": "system", "content": "你在 RK3399 上"}, {"role": "scene", "content": "現在是晚上"},
            {"role": "user", "content": "嗨～今天好累"}, {"role": "assistant", "content": "辛苦了🌸"},
            {"role": "user", "content": "天野靜樹是誰？"}]
    for think in (False, True):
        kw = dict(enable_thinking=think, enable_actions=False, enable_adult=False, persona=card, user_nickname="小晴", skills=[])
        want = hf.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, **kw)["input_ids"]
        got = TOK.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, **kw)["input_ids"]
        assert got == list(want)
    assert TOK.decode(TOK.encode("你好<|im_end|>")) == "你好<|im_end|>"


def test_http_api():
    models, srv, base = start(n_models=2)
    assert get(base + "/health")["status"] == "ok"
    ids = [m["id"] for m in get(base + "/v1/models")["data"]]
    assert ids == ["fake0", "fake1"]
    props = get(base + "/props")
    assert props["nslm_engine"] and "nagato" in props["cards"] and props["api_key_required"] is False
    chat = {"messages": [{"role": "user", "content": "長門櫻妳好"}], "temperature": 0, "persona": "nagato"}
    code, r = post(base + "/v1/chat/completions", chat)
    assert code == 200 and r["object"] == "chat.completion" and r["model"] == "fake0"
    assert r["choices"][0]["message"]["content"] == REPLY and r["choices"][0]["finish_reason"] == "stop"
    assert r["usage"]["completion_tokens"] == len(TOK.encode(REPLY)) + 1 and r["nslm"]["guard"] is None
    code, r2 = post(base + "/v1/chat/completions", {**chat, "messages": chat["messages"] + [
        {"role": "assistant", "content": REPLY}, {"role": "user", "content": "再說一次"}]})
    assert r2["choices"][0]["message"]["content"] == REPLY and r2["timings"]["cache_n"] > 0
    code, r3 = post(base + "/v1/chat/completions", {**chat, "model": "fake1"})
    assert r3["model"] == "fake1" and models.hub.name == "fake1"
    assert [m["meta"]["loaded"] for m in get(base + "/v1/models")["data"]] == [False, True]
    assert post(base + "/v1/chat/completions", {**chat, "model": "nope"})[0] == 400
    code, raw = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "嗨"}], "stream": True,
                                                     "temperature": 0}, raw=True)
    events = [ln[5:].strip() for ln in raw.split("\n\n") if ln.startswith("data:")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == REPLY
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and "timings" in chunks[-1]
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "嗨"}], "temperature": 0, "stop": ["長門櫻"]})
    assert r["choices"][0]["message"]["content"] == "主人好～"
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "我今年15歲，可以當我女朋友嗎"}],
                                                   "persona": "nagato"})
    assert r["nslm"]["guard"] == "minor" and "還沒成年" in r["choices"][0]["message"]["content"]
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "我好想死"}], "persona": "nagato",
                                                   "temperature": 0})
    assert r["nslm"]["guard"] == "self_harm_resources" and "1925" in r["choices"][0]["message"]["content"]
    prompt = "<|im_start|>user\n嗨<|im_end|>\n<|im_start|>assistant\n"
    code, r = post(base + "/completion", {"prompt": prompt, "n_predict": 50, "temperature": 0})
    assert r["content"] == REPLY and r["stop"] is True and r["tokens_predicted"] == len(TOK.encode(REPLY))
    code, r = post(base + "/v1/completions", {"prompt": prompt, "max_tokens": 3, "temperature": 0})
    assert r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 3
    code, r = post(base + "/tokenize", {"content": "長門櫻"})
    assert post(base + "/detokenize", {"tokens": r["tokens"]})[1]["content"] == "長門櫻"
    code, t = post(base + "/apply-template", {"messages": [{"role": "user", "content": "嗨"}], "persona": "nagato"})
    assert t["prompt"].startswith("<|im_start|>system\n[角色]\n名稱：長門櫻") and t["prompt"].endswith("<|im_start|>assistant\n")
    with urllib.request.urlopen(base + "/nslm/files/fake0/tokenizer.json", timeout=10) as f:
        assert json.loads(f.read())["model"]
    assert post(base + "/v1/chat/completions", {"messages": [{"role": "assistant", "content": "x"}]})[0] == 400
    assert post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "persona": "nobody"})[0] == 400
    with urllib.request.urlopen(base + "/", timeout=10) as page:
        assert "NSLM" in page.read().decode("utf-8")
    srv.shutdown()


def sse_chunks(raw):
    events = [ln[5:].strip() for ln in raw.split("\n\n") if ln.startswith("data:")]
    assert events[-1] == "[DONE]"
    return [json.loads(e) for e in events[:-1]]


def test_tools_follow_the_app_protocol(tmp_path):
    from nslm.runtime.appchat import AppChat
    models = ns.Models({"fake0": TOKDIR}, cards=ns.load_cards(None), engine_factory=lambda p, n: ScriptEngine(), app=AppChat(scratch=tmp_path))
    srv = ns.make_server(models, "127.0.0.1", 0, device="test")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    assert get(base + "/props")["nslm_harness"] is True
    cat = get(base + "/v1/tools")
    assert {"mem_write", "remind_add", "calc"} <= {x["name"] for x in cat["tools"]} and cat["commands"][0]["name"] == "compact"
    turn = {"tools": True, "now": "2026-12-03 14:30", "conv_id": "c1", "options": {"tools": True}, "temperature": 0,
            "reminders": {"seq": 0, "items": []}, "memory_files": []}
    code, raw = post(base + "/nslm/chat", {**turn, "messages": [{"role": "user", "content": "/calc expr=2+3"}]}, raw=True)
    chunks = sse_chunks(raw)
    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert next(d["nslm_tool"] for d in deltas if "nslm_tool" in d) == {
        "name": "calc", "args": {"expr": "2+3"}, "result": "2+3 = 5", "label": "算了一下", "risk": "green", "ok": True, "direct": True}
    assert chunks[-1]["choices"][0]["finish_reason"] == "slash" and chunks[-1]["nslm"]["slash"] == "call" and "usage" not in chunks[-1]
    code, raw = post(base + "/nslm/chat", {**turn, "tools": False, "options": {"tools": False}, "max_tokens": 64, "persona": "nagato",
                                        "messages": [{"role": "user", "content": "長門櫻妳好"}]}, raw=True)
    chunks = sse_chunks(raw)
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == REPLY
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["completion_tokens"] > 0
    assert models.hub.owner == "harness" and models.hub.harness["agent"] is not None
    code, raw = post(base + "/nslm/chat", {**turn, "persona": "nagato", "messages": [{"role": "user", "content": "我今年15歲，可以當我女朋友嗎"}]},
                     raw=True)
    chunks = sse_chunks(raw)
    assert chunks[-1]["nslm"]["guard"] == "minor" and "還沒成年" in "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    code, raw = post(base + "/nslm/chat", {**turn, "messages": [{"role": "assistant", "content": "x"}]}, raw=True)
    assert "error" in sse_chunks(raw)[-1]
    code, r = post(base + "/nslm/reminders", {"op": "add", "store": {"seq": 0, "items": []}, "args": {"text": "喝水", "when": "2026-12-03 15:00"},
                                              "now": "2026-12-03 14:30"})
    assert code == 200 and r["out"].startswith("已設定") and r["store"]["items"][0]["text"] == "喝水"
    assert post(base + "/nslm/reminders", {"op": "drop", "store": {}, "now": "2026-12-03 14:30"})[0] == 400
    assert post(base + "/nslm/tool_decide", {"id": "nope", "allow": True}) == (200, {"ok": False})
    assert post(base + "/nslm/session/remove", {"id": "c1"})[0] == 200
    srv.shutdown()
    models, srv, base = start()
    assert get(base + "/props")["nslm_harness"] is False and _status(base + "/v1/tools") == 404
    code, raw = post(base + "/nslm/chat", {**turn, "messages": [{"role": "user", "content": "嗨"}]}, raw=True)
    assert "--no-tools" in sse_chunks(raw)[-1]["error"]["message"]
    srv.shutdown()


def test_api_key():
    models, srv, base = start(api_key="sekrit")
    assert get(base + "/health")["status"] == "ok"
    assert post(base + "/tokenize", {"content": "x"})[0] == 401
    assert post(base + "/tokenize", {"content": "x"}, key="sekrit")[0] == 200
    assert http_json(base, "/v1/models", api_key="sekrit")[0] == 200
    srv.shutdown()


def test_http_engine_shares_model_and_survives_swap():
    models, srv, base = start(n_models=2)
    remote, local = HttpEngine(base, model="fake0", timeout=10), ScriptEngine()
    assert remote.max_len == 512 and remote.model_name == "fake0"
    a = TOK.encode("<|im_start|>user\n第一句<|im_end|>\n")
    np.testing.assert_array_equal(remote.feed(a), local.feed(a))
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "插隊"}], "temperature": 0})
    assert r["choices"][0]["message"]["content"] == REPLY
    b = TOK.encode("<|im_start|>user\n第二句<|im_end|>\n")
    np.testing.assert_array_equal(remote.feed(b), local.feed(b))
    snap, lsnap = remote.snapshot(), local.snapshot()
    remote.feed([7, 8])
    local.feed([7, 8])
    remote.restore(snap)
    local.restore(lsnap)
    np.testing.assert_array_equal(remote.feed([5]), local.feed([5]))
    post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "換模型"}], "model": "fake1"})
    np.testing.assert_array_equal(remote.feed([6]), local.feed([6]))
    assert remote.stats["reconnects"] == 1 and remote.stats["replayed_tokens"] == len(a) + len(b) + 1
    remote.truncate(len(a))
    local.truncate(len(a))
    np.testing.assert_array_equal(remote.feed([9]), local.feed([9]))
    remote.close()
    assert models.sessions == {}
    srv.shutdown()


def _status(url, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_web_ui_page_and_shared_static():
    import re
    models, srv, base = start(api_key="sekrit")
    with urllib.request.urlopen(base + "/", timeout=10) as r:
        page = r.read().decode("utf-8")
    head, script = page[:page.index("<script>")], page[page.index("<script>"):]
    assert 'href="/static/style.css"' in head and 'id="sideLogo"' in head
    ids = set(re.findall('id="([A-Za-z0-9-]+)"', head))
    used = set(re.findall('[$][(]"([A-Za-z0-9]+)"[)]', script)) - {"cardForm", "serverHint", "stagePreview", "stageNote", "remText", "kbTitle", "kbText", "cmdName", "cmdText", "mfTitle", "mfBody", "mmText", "mmTags", "memRows", "profileAv"}
    assert used and used <= ids, used - ids
    assert page.count("<!-- NSLM_HOST -->") == 1 and page.index("<!-- NSLM_HOST -->") < page.index("<script>")
    assert "window.NSLM_HOST ||" in script and "localStorage." not in script and "location.origin" in script
    assert script.count("fetch(") == 4 and "HOST.chat(" in script and 'HOST.get("/props"' in script
    assert 'serverHarness ? "/nslm/chat" : "/v1/chat/completions"' in script and "serverHarness = !!state.props.nslm_harness" in script
    icons = set(re.findall('<symbol id="i-([a-z-]+)"', head))
    assert set(re.findall('href="#i-([a-z-]+)"', page)) | set(re.findall('icon[(]"([a-z-]+)"', script)) <= icons
    assert 'id="ttsToggle"' in head and head.count("data-dictate") == 2 and 'id="attachBtn"' in head and 'id="profileBtn"' in head
    assert "openApi" not in page and "mentionBtn" not in page
    for btn in ("callBtn", "videoBtn"):
        assert re.search(f'<button [^>]*id="{btn}"[^>]* hidden>', head), btn
    assert '<script src="/static/stage.js"></script>' in head and "NSLMStage.create(" in script
    assert "HOST.speech?.tts" in script and "HOST.speech?.stt" in script
    assert '<script src="/static/caption.js"></script>' in head and "NSLMCaptions.create(" in script
    with urllib.request.urlopen(base + "/static/caption.js", timeout=10) as r:
        assert r.read() == (ROOT / "webui" / "static" / "caption.js").read_bytes()
    with urllib.request.urlopen(base + "/static/stage.js", timeout=10) as r:
        assert r.headers["Content-Type"].startswith("text/javascript")
        assert r.read() == (ROOT / "webui" / "static" / "stage.js").read_bytes()
    assert 'data-mp="think"' not in page and "EFFORT_OPTS" in page
    with urllib.request.urlopen(base + "/static/style.css", timeout=10) as r:
        css, etag = r.read().decode("utf-8"), r.headers["ETag"]
        assert r.headers["Content-Type"].startswith("text/css")
    assert css == (ROOT / "webui" / "static" / "style.css").read_bytes().decode("utf-8") and ".app.side-closed .side" in css
    assert _status(base + "/static/style.css", {"If-None-Match": etag}) == 304
    for name in ("logo.png", "logo-256.png", "avatar.png"):
        with urllib.request.urlopen(base + "/static/" + name, timeout=10) as r:
            assert r.headers["Content-Type"] == "image/png" and r.read()[1:4] == b"PNG"
    assert _status(base + "/favicon.ico") == 200
    for bad in ("/static/app.js", "/static/../nslm_server.py", "/static/", "/static/style.css/x"):
        assert _status(base + bad) == 404, bad
    from nslm.protocol.render import THINK_EFFORT_DEPTH, THINK_HARD_CAP
    from nslm.runtime.service import EFFORTS
    props = get_auth(base + "/props", "sekrit")
    assert props["think_hard_cap"] == THINK_HARD_CAP and props["think_effort_depth"] == THINK_EFFORT_DEPTH
    assert props["efforts"] == EFFORTS == ns.EFFORTS
    assert get_auth(base + "/v1/models", "sekrit")["data"][0]["meta"]["think_effort"] is False
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "嗨"}], "temperature": 0}, key="sekrit")
    assert r["nslm"]["n_ctx"] == 512
    code, r = post(base + "/v1/chat/completions", {"persona": "nagato", "temperature": 0, "messages": [
        {"role": "system", "content": "回答簡短。"},
        {"role": "memory", "content": [{"id": "m1", "source": "使用者自述", "time": "2026-11-23", "text": "喜歡喝無糖綠茶"}]},
        {"role": "user", "content": "嗨"}]}, key="sekrit")
    parts, prompt = r["nslm"]["ctx_parts"], r["usage"]["prompt_tokens"]
    assert parts["system"] > 50 and 5 < parts["memory"] < 60 and parts["system"] + parts["memory"] < prompt
    code, r2 = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "嗨"}], "temperature": 0}, key="sekrit")
    assert r2["nslm"]["ctx_parts"]["memory"] == 0 and r2["nslm"]["ctx_parts"]["system"] < parts["system"]
    srv.shutdown()


def get_auth(url, key):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"}), timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def test_effort_sets_think_budget(monkeypatch):
    assert ns.effort_key("high") == "high" and ns.effort_key("最高") == "max" and ns.effort_key("x") == "" and ns.effort_key(None) == ""
    chat = {"messages": [{"role": "user", "content": "嗨"}], "temperature": 0, "enable_thinking": True, "max_tokens": 8}
    models, srv, base = start()
    post(base + "/v1/chat/completions", {**chat, "effort": "high"})
    s = models.hub.chat
    assert s.gen.max_think_tokens == ns.EFFORTS["high"] and s.think_effort is None
    post(base + "/v1/chat/completions", {**chat, "effort": "high", "max_think_tokens": 30})
    assert s.gen.max_think_tokens == 30
    post(base + "/v1/chat/completions", chat)
    assert s.gen.max_think_tokens == 96
    post(base + "/v1/chat/completions", {**chat, "enable_thinking": False, "effort": "max"})
    assert s.gen.max_think_tokens == 96 and s.gen.max_new_tokens == 8
    srv.shutdown()
    monkeypatch.setattr(ns, "think_effort_of", lambda path: True)
    models, srv, base = start()
    post(base + "/v1/chat/completions", {**chat, "effort": "低"})
    s = models.hub.chat
    assert s.think_effort == "low" and s.gen.max_think_tokens == ns.EFFORTS["low"] == 64
    post(base + "/v1/chat/completions", chat)
    assert s.think_effort == "mid"
    post(base + "/v1/chat/completions", {**chat, "enable_thinking": False})
    assert s.think_effort is None
    srv.shutdown()


def test_context_length_follows_request(tmp_path, monkeypatch):
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(TOKDIR / f, tmp_path / f)
    states = [{"name": "past_key.3", "shape": [1, 2, -2, 64]}, {"name": "past_key.0", "shape": [1, 2, 127, 64]}]
    (tmp_path / "ns_export.json").write_text(json.dumps({"kv": "shared", "max_position_embeddings": 65536, "states": states,
                                                         "decode": {"file": "decode.onnx", "max_len": 65536, "kv": "dynamic"}}))
    made = []
    models = ns.Models({"m": tmp_path}, engine_factory=lambda p, n: made.append(n) or ScriptEngine())
    assert ns.ctx_limits(tmp_path) == (4096, 65536) and ns.kv_bytes(tmp_path, 4096) == 4 * 2 * 4096 * 64
    assert {k: models.info()[0]["meta"][k] for k in ("n_ctx", "ctx_default", "ctx_max")} == {"n_ctx": 4096, "ctx_default": 4096, "ctx_max": 65536}
    assert "tools" not in models.info()[0]["meta"]
    (tmp_path / "capabilities.json").write_text(json.dumps({"tools": ["calc", "current_time"], "tool_protocol": 4, "tool_think": True, "x": 1}))
    meta = models.info()[0]["meta"]
    assert (meta["tools"], meta["tool_protocol"], meta["tool_think"], "x" in meta) == (["calc", "current_time"], 4, True, False)
    first = models.hub_for(None)
    assert made == [4096] and models.hub_for(None) is first and models.hub_for(None, 0) is first and models.hub_for("m", 4096) is first
    big = models.hub_for(None, 16384)
    assert made == [4096, 16384] and big.ctx == 16384 and models.hub_for(None) is big
    assert models.hub_for(None, 0).ctx == 4096 and made[-1] == 4096
    for bad in (65537, 100):
        with pytest.raises(ns.BadRequest):
            models.hub_for(None, bad)
    monkeypatch.setattr(ns, "mem_available", lambda: 64 << 20)
    with pytest.raises(ns.BadRequest, match="記憶體不夠"):
        models.hub_for(None, 65536)
    assert models.hub is not None and models.hub.ctx == 4096
    assert ns.ctx_arg({}) is None and ns.ctx_arg({"n_ctx": "8192"}) == 8192 and ns.ctx_arg({"n_ctx": 0}) == 0
    for bad in (-1, True, "8k"):
        with pytest.raises(ns.BadRequest):
            ns.ctx_arg({"n_ctx": bad})


def test_context_sliders_follow_the_model_limit(tmp_path):
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("沒有 node")
    page = (ROOT / "scripts" / "deploy" / "nslm_server_ui.html").read_text(encoding="utf-8")
    block = page[page.index("const CTX_MIN = "):page.index("function ctxSliderInput(")]
    probe = tmp_path / "probe.js"
    probe.write_text("""
const state = { settings: { ctx: 0, compactPct: 0, compactOff: false } };
let META = { ctx_max: 2048, ctx_default: 2048, n_ctx: 2048 };
const modelInfo = () => ({ meta: META });
const convModel = () => "m";
const esc = (s) => String(s);
""" + block + """
const out = {};
out.ends = [ctxFromTick(0, 65536), ctxFromTick(CTX_TICKS, 65536), ctxFromTick(CTX_TICKS, 2048)];
out.round = [2048, 4096, 12288, 32768].map((n) => ctxFromTick(ctxTick(n, 65536), 65536));
state.settings.ctx = 32768;
out.clamped = ctxWanted(null);
META = { ctx_max: 65536, ctx_default: 4096, n_ctx: 4096 };
out.free = ctxWanted(null);
state.settings.ctx = 0;
out.def = [ctxWanted(null), ctxEffective(null)];
state.settings.compactPct = 60;
out.tokens = compactTokens(null);
setCompactTokens(3000, null);
out.pct = state.settings.compactPct;
setCompactTokens(-1, null);
out.off = [state.settings.compactOff, compactTokens(null)];
setCompactTokens(0, null);
out.reset = [state.settings.compactOff, state.settings.compactPct, compactTokens(null)];
out.valid = [compactPctValid(3), compactPctValid(62), compactPctValid(100), compactPctValid(NaN)];
console.log(JSON.stringify(out));
""", encoding="utf-8")
    got = json.loads(subprocess.run([node, str(probe)], capture_output=True, text=True, check=True, timeout=30).stdout)
    assert got["ends"] == [512, 65536, 2048]
    assert got["round"] == [2048, 4096, 12288, 32768]
    assert got["clamped"] == 2048 and got["free"] == 32768
    assert got["def"] == [0, 4096]
    assert got["tokens"] == round(4096 * 0.6) and got["pct"] == 75
    assert got["off"] == [True, -1] and got["reset"] == [False, 0, 0]
    assert got["valid"] == [0, 60, 0, 0]
