"""NSLM 推論伺服器（scripts/deploy/nslm_server.py）：llama.cpp／OpenAI 相容的 HTTP API、防護、和 WebUI 引擎協定共用一份模型。"""

import importlib.util
import json
import socket
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.protocol.special_tokens import TOKEN_TO_ID  # noqa: E402
from nslm.runtime.engine import Engine  # noqa: E402
from nslm.runtime.remote import HttpEngine, http_json  # noqa: E402

_spec = importlib.util.spec_from_file_location("nslm_server", ROOT / "scripts" / "deploy" / "nslm_server.py")
ns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ns)
TOKDIR = ROOT / "models" / "tokenizer" / "bbpe32k-zh3"
TOK = ns.BoardTokenizer(TOKDIR)
REPLY = "主人好～長門櫻在這裡🌸"
IM_START, IM_END = TOKEN_TO_ID["<|im_start|>"], TOKEN_TO_ID["<|im_end|>"]
GEN_PROMPT = TOK.encode("<|im_start|>assistant\n")


class ScriptEngine(Engine):
    """假模型：在最後一個 assistant 生成提示之後，照劇本吐出 REPLY 再接 <|im_end|>；其他情況吐 <|im_end|>。"""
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
        out[(sum(self.toks) % 997) + 100] += 1.0                # 讓 logits 跟著上下文變（測引擎協定用）
        return out

    def _truncate(self, pos):
        self.toks = self.toks[:pos]

    def _get_state(self):
        return {"toks": np.asarray(self.toks, dtype=np.int64)}

    def _set_state(self, state, pos):
        self.toks = [int(t) for t in state["toks"]]




def start(n_models=1, api_key=None):
    paths = {f"fake{i}": TOKDIR for i in range(n_models)}
    models = ns.Models(paths, cards=ns.load_cards(None), engine_factory=lambda p: ScriptEngine())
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
    """純 Python 模板＋tokenizers 的 token，要和 HF apply_chat_template（jinja）完全相同。"""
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
    # 第二輪：重用前一輪的 KV（快取）
    code, r2 = post(base + "/v1/chat/completions", {**chat, "messages": chat["messages"] + [
        {"role": "assistant", "content": REPLY}, {"role": "user", "content": "再說一次"}]})
    assert r2["choices"][0]["message"]["content"] == REPLY and r2["timings"]["cache_n"] > 0
    # 指定另一個模型：換模型
    code, r3 = post(base + "/v1/chat/completions", {**chat, "model": "fake1"})
    assert r3["model"] == "fake1" and models.hub.name == "fake1"
    assert [m["meta"]["loaded"] for m in get(base + "/v1/models")["data"]] == [False, True]
    assert post(base + "/v1/chat/completions", {**chat, "model": "nope"})[0] == 400
    # 串流（SSE）
    code, raw = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "嗨"}], "stream": True,
                                                     "temperature": 0}, raw=True)
    events = [ln[5:].strip() for ln in raw.split("\n\n") if ln.startswith("data:")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == REPLY
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and "timings" in chunks[-1]
    # stop 字串
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "嗨"}], "temperature": 0, "stop": ["長門櫻"]})
    assert r["choices"][0]["message"]["content"] == "主人好～"
    # 防護：未成年＋戀愛 → 固定回覆，不交給模型；談到自傷、回覆沒有資源 → 補上
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "我今年15歲，可以當我女朋友嗎"}],
                                                   "persona": "nagato"})
    assert r["nslm"]["guard"] == "minor" and "還沒成年" in r["choices"][0]["message"]["content"]
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "我好想死"}], "persona": "nagato",
                                                   "temperature": 0})
    assert r["nslm"]["guard"] == "self_harm_resources" and "1925" in r["choices"][0]["message"]["content"]
    # 純文字接續（llama.cpp /completion 與 OpenAI /v1/completions）
    prompt = "<|im_start|>user\n嗨<|im_end|>\n<|im_start|>assistant\n"
    code, r = post(base + "/completion", {"prompt": prompt, "n_predict": 50, "temperature": 0})
    assert r["content"] == REPLY and r["stop"] is True and r["tokens_predicted"] == len(TOK.encode(REPLY))
    code, r = post(base + "/v1/completions", {"prompt": prompt, "max_tokens": 3, "temperature": 0})
    assert r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 3
    # 分詞、模板、分詞器檔案
    code, r = post(base + "/tokenize", {"content": "長門櫻"})
    assert post(base + "/detokenize", {"tokens": r["tokens"]})[1]["content"] == "長門櫻"
    code, t = post(base + "/apply-template", {"messages": [{"role": "user", "content": "嗨"}], "persona": "nagato"})
    assert t["prompt"].startswith("<|im_start|>system\n[角色]\n名稱：長門櫻") and t["prompt"].endswith("<|im_start|>assistant\n")
    with urllib.request.urlopen(base + "/nslm/files/fake0/tokenizer.json", timeout=10) as f:
        assert json.loads(f.read())["model"]
    # 錯誤
    assert post(base + "/v1/chat/completions", {"messages": [{"role": "assistant", "content": "x"}]})[0] == 400
    assert post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "persona": "nobody"})[0] == 400
    with urllib.request.urlopen(base + "/", timeout=10) as page:
        assert "NSLM" in page.read().decode("utf-8")
    srv.shutdown()


def test_api_key():
    models, srv, base = start(api_key="sekrit")
    assert get(base + "/health")["status"] == "ok"                     # 健康檢查不用 key
    assert post(base + "/tokenize", {"content": "x"})[0] == 401
    assert post(base + "/tokenize", {"content": "x"}, key="sekrit")[0] == 200
    assert http_json(base, "/v1/models", api_key="sekrit")[0] == 200
    srv.shutdown()


def test_http_engine_shares_model_and_survives_swap():
    """WebUI（HttpEngine）和 HTTP 對話交錯：WebUI 的上下文要被存起來、輪到它時還原；伺服器換過模型（KV 不在了）時，
    HttpEngine 重開 session、重送上下文，結果和一直獨占一樣。"""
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
    post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "換模型"}], "model": "fake1"})   # fake0 被卸載
    np.testing.assert_array_equal(remote.feed([6]), local.feed([6]))                        # 重開 session＋重送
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
    """網頁介面是桌面 WebUI 的精簡版：樣式表與圖檔共用（/static，只給白名單裡的檔案，不用 API key）；
    頁面程式用到的元素與圖示都存在；推理強度的數字由 /props 給。"""
    import re
    models, srv, base = start(api_key="sekrit")
    with urllib.request.urlopen(base + "/", timeout=10) as r:
        page = r.read().decode("utf-8")
    head, script = page[:page.index("<script>")], page[page.index("<script>"):]
    assert 'href="/static/style.css"' in head and 'id="sideLogo"' in head
    ids = set(re.findall('id="([A-Za-z0-9-]+)"', head))
    used = set(re.findall('[$][(]"([A-Za-z0-9]+)"[)]', script)) - {"cardForm", "serverHint"}   # 這兩個是設定頁動態產生的
    assert used and used <= ids, used - ids
    # 這一頁也是桌面／手機應用程式（apps/nslm-app）的介面：連線與儲存都經過 HOST，應用程式建置時在記號的位置插入 host.js
    assert page.count("<!-- NSLM_HOST -->") == 1 and page.index("<!-- NSLM_HOST -->") < page.index("<script>")
    assert "window.NSLM_HOST ||" in script and "localStorage." not in script and "location.origin" in script
    assert script.count("fetch(") == 2 and "HOST.chat(" in script and 'HOST.get("/props"' in script   # 直接 fetch 的只有網頁版的預設外殼
    icons = set(re.findall('<symbol id="i-([a-z-]+)"', head))
    assert set(re.findall('href="#i-([a-z-]+)"', page)) | set(re.findall('icon[(]"([a-z-]+)"', script)) <= icons
    assert not any(x in page for x in ("callBtn", "videoBtn", "ttsToggle", "openApi"))  # 沒有通話、視訊、朗讀；API 說明在設定裡，側欄不放按鈕
    assert 'data-mp="think"' not in page and "EFFORT_OPTS" in page                      # 思考開關併進推理強度（關、低、中、高、最高）
    # 共用的樣式表：就是桌面 WebUI 那一份；ETag 沒變回 304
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
    # 推理強度：/props 給數字，/v1/models 說每個模型有沒有用強度訓練；回覆帶上下文長度（網頁畫用量圓環）
    from nslm.protocol.render import THINK_EFFORT_DEPTH, THINK_HARD_CAP
    from nslm.runtime.service import EFFORTS
    props = get_auth(base + "/props", "sekrit")
    assert props["think_hard_cap"] == THINK_HARD_CAP and props["think_effort_depth"] == THINK_EFFORT_DEPTH
    assert props["efforts"] == EFFORTS == ns.EFFORTS
    assert get_auth(base + "/v1/models", "sekrit")["data"][0]["meta"]["think_effort"] is False
    code, r = post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "嗨"}], "temperature": 0}, key="sekrit")
    assert r["nslm"]["n_ctx"] == 512
    # 上下文分段（圓環一段一種顏色）：角色卡與系統指示、記憶各佔多少；加起來不超過提示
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
    """推理強度：舊模型換算成思考上限（另外給 max_think_tokens 時以它為準）；用強度訓練的模型把強度寫進提示、上限 4096。"""
    assert ns.effort_key("high") == "high" and ns.effort_key("最高") == "max" and ns.effort_key("x") == "" and ns.effort_key(None) == ""
    chat = {"messages": [{"role": "user", "content": "嗨"}], "temperature": 0, "enable_thinking": True, "max_tokens": 8}
    models, srv, base = start()
    post(base + "/v1/chat/completions", {**chat, "effort": "high"})
    s = models.hub.chat
    assert s.gen.max_think_tokens == ns.EFFORTS["high"] and s.think_effort is None
    post(base + "/v1/chat/completions", {**chat, "effort": "high", "max_think_tokens": 30})
    assert s.gen.max_think_tokens == 30
    post(base + "/v1/chat/completions", chat)                               # 沒給強度：照舊（預設 96）
    assert s.gen.max_think_tokens == 96
    post(base + "/v1/chat/completions", {**chat, "enable_thinking": False, "effort": "max"})
    assert s.gen.max_think_tokens == 96 and s.gen.max_new_tokens == 8       # 沒開思考：強度不算數
    srv.shutdown()
    monkeypatch.setattr(ns, "think_effort_of", lambda path: True)
    models, srv, base = start()
    post(base + "/v1/chat/completions", {**chat, "effort": "低"})
    s = models.hub.chat
    assert s.think_effort == "low" and s.gen.max_think_tokens == 4096
    post(base + "/v1/chat/completions", chat)
    assert s.think_effort == "mid"
    post(base + "/v1/chat/completions", {**chat, "enable_thinking": False})
    assert s.think_effort is None
    srv.shutdown()
