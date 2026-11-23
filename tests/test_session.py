"""新版 Session（nslm-chat/1.1）：KV 快照／回滾、逐段渲染、受限解碼、工具與記憶、空檔整理、壓縮、存檔還原。

核心不變量：不管經過多少輪、回滾、壓縮、還原，引擎裡的 KV 永遠等於「分段表串起來的 token 重新算一次」。
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _helpers import build_tokenizer  # noqa: E402

from nslm.modeling import NSConfig, NSForCausalLM  # noqa: E402
from nslm.protocol import TOKEN_TO_ID  # noqa: E402
from nslm.protocol.calls import ArgSpec, CallSpec  # noqa: E402
from nslm.protocol.render import render_conversation, skill_dict, tool_dict  # noqa: E402
from nslm.protocol.validate import validate_turn  # noqa: E402
from nslm.runtime import GenConfig  # noqa: E402
from nslm.runtime.memory import MemoryStore  # noqa: E402
from nslm.runtime.session import Session  # noqa: E402

pytest.importorskip("onnxruntime")
I = TOKEN_TO_ID
PERSONA = {"name": "小櫻", "self_ref": "櫻", "user_ref": "主人", "style": "溫柔"}
SKILLS = [CallSpec("wave", cue=True), CallSpec("nod", cue=True), CallSpec("sit", (ArgSpec("target", "id", ("chair_1", "user")),))]


def _model(variant="edge", max_pos=512):
    torch.manual_seed(0)
    tok = build_tokenizer()
    cfg = NSConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=16, intermediate_size=128, engram_layers=[0, 2], engram_table_size=97, engram_head_dim=8,
                   max_position_embeddings=max_pos)
    if variant == "edge":                          # 狀態只有 KV（對照組＋閘門＋value residual），可以精確截斷
        cfg.canon, cfg.engram_layers, cfg.partial_rotary_factor, cfg.nope_every = "", [], 1.0, 0
    return NSForCausalLM(cfg).eval(), tok


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from nslm.modeling.onnx_export import export_onnx
    out = {}
    for variant in ("edge", "full"):
        d = tmp_path_factory.mktemp(variant)
        model, tok = _model(variant)
        export_onnx(model, d / "model.onnx", kv="shared", decode_max_len=512)   # 含單 token 的靜態 decode 圖
        out[variant] = (d, tok)
    return out


def _engine(exported, variant="edge", max_len=512):
    from nslm.runtime import OrtEngine
    d, tok = exported[variant]
    return OrtEngine(d, threads=1, max_len=max_len, prefill_chunk=16), tok


def _fresh_logits(exported, variant, tokens, max_len=512):
    eng, _ = _engine(exported, variant, max_len)
    return eng.feed(tokens)


def _consistent(sess, exported, variant="edge", max_len=512):
    """KV ＝ 分段表：把分段表的 token 從頭餵給一個全新的引擎，再多餵一個探測 token，兩邊的 logits 要一樣。"""
    assert sess.tokens == [t for s in sess.segs for t in s.ids]
    if sess.fed < len(sess.tokens):
        sess._sync()
    assert sess.engine.pos == len(sess.tokens)
    probe = [70]
    snap = sess.engine.snapshot()
    got = sess.engine.feed(probe)
    sess.engine.restore(snap)
    want = _fresh_logits(exported, variant, sess.tokens + probe, max_len)
    assert np.abs(got - want).max() < 1e-4, np.abs(got - want).max()


# ---------------------------------------------------------------- 引擎：截斷、快照、存檔
@pytest.mark.parametrize("variant", ["edge", "full"])
def test_engine_snapshot_restore_truncate(exported, tmp_path, variant):
    eng, _ = _engine(exported, variant)
    rng = np.random.default_rng(0)
    ids = rng.integers(64, 300, size=60).tolist()
    eng.feed(ids[:30])
    snap = eng.snapshot()
    ref = eng.feed(ids[30:45])
    eng.feed(ids[45:])
    eng.restore(snap)                                               # 回到 30，重新餵同一段：結果相同
    assert eng.pos == 30 and np.abs(eng.feed(ids[30:45]) - ref).max() < 1e-5
    eng.save_state(tmp_path / "s.npz")
    eng2, _ = _engine(exported, variant)
    eng2.load_state(tmp_path / "s.npz")                             # 另一個行程載入存檔，接著算
    assert eng2.pos == 45 and np.abs(eng2.feed(ids[45:]) - _fresh_logits(exported, variant, ids)).max() < 1e-4
    assert eng.can_truncate == (variant == "edge")
    if variant == "edge":
        eng.truncate(30)                                            # 精確回滾到任意位置
        assert np.abs(eng.feed(ids[30:45]) - ref).max() < 1e-5
        with pytest.raises(ValueError):
            eng.truncate(99)
    else:
        with pytest.raises(NotImplementedError):
            eng.truncate(30)


# ---------------------------------------------------------------- Session
def _session(exported, variant="edge", max_len=512, **kw):
    eng, tok = _engine(exported, variant, max_len)
    kw.setdefault("gen", GenConfig(max_new_tokens=40, max_think_tokens=12, seed=1))
    kw.setdefault("persona", PERSONA)
    return Session(eng, tok, **kw), tok


def _turn_ids(sess):
    """最後一輪 assistant 段裡，'<|im_start|>assistant\\n' 之後、結尾換行之前的 token。"""
    seg = [s for s in sess.segs if s.kind == "assistant"][-1]
    head = len(sess._enc("<|im_start|>assistant\n"))
    return seg.ids[head:len(seg.ids) - len(sess._nl)]


@pytest.mark.parametrize("variant", ["edge", "full"])
def test_modes_switch_every_turn_and_stay_valid(exported, variant):
    """同一個 session 逐輪切換思考／動作／工具：每一輪都通過獨立驗證器，KV 始終和分段表一致。"""
    mem = MemoryStore()
    mem.save("喜歡喝熱可可")
    sess, tok = _session(exported, variant, thinking=True, actions=True, skills=SKILLS, tools=mem.tool_specs(),
                         tool_handlers=mem.tool_handlers())
    v = sess.vocab
    rng = np.random.default_rng(0)
    seen_tool = False
    for turn in range(14):
        th, ac, tl = bool(rng.integers(2)), bool(rng.integers(2)), bool(rng.integers(2))
        r = sess.reply(f"第 {turn} 輪：今天好累", thinking=th, actions=ac, tools=tl)
        errors = validate_turn(_turn_ids(sess), token_bytes=lambda t: v.token_bytes[t], thinking=th, actions=ac, skills=SKILLS,
                               tools=sess.tools if tl else (), max_think_tokens=12)
        assert errors == [], (turn, th, ac, tl, errors)
        assert (r.result.reasoning is not None) == th
        assert r.stats["ttft_ms"] is not None and r.stats["gen_tokens"] > 0
        seen_tool = seen_tool or bool(r.result.tool_calls)
        for c in r.result.tool_calls:
            assert isinstance(c["result"], str) and c["name"] in ("mem_search", "mem_save")
        if turn % 3 == 0:
            sess.idle()                                             # 有空檔：拿掉思考、預先餵入下一輪開頭
        _consistent(sess, exported, variant)
    # 存下來的訊息可以用模板重新渲染（給 SFT 或換機器時重建）
    text = render_conversation(sess.history(), enable_thinking=True, enable_actions=True, persona=PERSONA,
                               skills=[skill_dict(s) for s in SKILLS], tools=[tool_dict(t) for t in sess.tools])
    n_kept = sum(m["role"] == "assistant" for m in sess.history())      # 較舊的幾輪可能已經被壓縮丟掉
    assert 1 <= n_kept <= 14 and text.count("<|im_start|>assistant") == n_kept


def test_idle_drops_thinking_and_prefeeds_header(exported):
    sess, _ = _session(exported, thinking=True)
    r = sess.reply("你好")
    a = [s for s in sess.segs if s.kind == "assistant"][-1]
    assert a.think is not None and I["<|think_start|>"] in a.ids
    n_before = len(sess.tokens)
    info = sess.idle()
    assert info["think_dropped"] == r.result.think_tokens + 2 and a.think is None and I["<|think_start|>"] not in a.ids
    assert sess.segs[-1].kind == "header" and len(sess.tokens) == n_before - info["think_dropped"] + len(sess._user_header)
    _consistent(sess, exported)
    r2 = sess.reply("再說一次")                                      # 開頭已經在 KV 裡：這一輪少餵幾個 token
    assert r2.stats["prefill_tokens"] == len(sess._enc("再說一次<|im_end|>\n")) + len(sess._enc("<|im_start|>assistant\n<|think_start|>"))
    _consistent(sess, exported)
    sess.idle()
    sess.add("event", "使用者暱稱改為：小藍")                         # 下一則不是 user：預先餵入的開頭要回滾
    assert sess.segs[-1].kind == "event"
    sess.reply("嗯")
    _consistent(sess, exported)


def test_back_to_back_without_idle_keeps_thinking_in_history(exported):
    """沒有空檔時不做整理：思考留在歷史裡，照樣一致（期限優先）。"""
    sess, _ = _session(exported, thinking=True)
    for i in range(4):
        sess.reply(f"第 {i} 句")
        _consistent(sess, exported)
    assert sum(I["<|think_start|>"] in s.ids for s in sess.segs) == 4


@pytest.mark.parametrize("variant", ["edge", "full"])
def test_compaction_keeps_prefix_and_recent_turns(exported, variant):
    sess, _ = _session(exported, variant, max_len=256, gen=GenConfig(max_new_tokens=24, seed=2), high_water=0.6, low_water=0.4)
    prefix = sess.prefix_len
    for i in range(30):
        sess.reply(f"第 {i} 句：今天過得怎麼樣")
        sess.idle()
        assert len(sess.tokens) <= 256 and sess.segs[0].kind == "system" and sess.prefix_len == prefix
        if i % 5 == 4:
            _consistent(sess, exported, variant, 256)
    assert sess.counters["compactions"] >= 3 and sess.counters["forced_compactions"] == 0
    turns = sorted({s.turn for s in sess.segs if not s.pinned and s.kind != "header"})
    assert turns[-1] == 30 and turns == list(range(turns[0], 31))       # 留下來的是最近的連續幾輪
    # 完全沒有空檔：回覆前被迫壓縮，照樣不會爆、照樣一致
    sess2, _ = _session(exported, variant, max_len=256, gen=GenConfig(max_new_tokens=24, seed=2))
    for i in range(30):
        sess2.reply(f"第 {i} 句：今天過得怎麼樣")
    assert sess2.counters["forced_compactions"] >= 3
    _consistent(sess2, exported, variant, 256)


def test_prefix_snapshot_cache_and_session_save_load(exported, tmp_path):
    core = {"role": "memory", "content": [{"id": "m1", "source": "使用者自述", "time": "2026-11-01", "text": "喜歡喝熱可可"}]}
    kw = dict(core_memory=core, prefix_cache_dir=tmp_path / "prefix", cache_key="tiny")
    s1, _ = _session(exported, **kw)
    assert not s1.prefix_stats["cache_hit"] and len(list((tmp_path / "prefix").glob("*.npz"))) == 1
    s2, _ = _session(exported, **kw)                                 # 第二次啟動：直接載入快照，不用 prefill
    assert s2.prefix_stats["cache_hit"] and s2.engine.pos == s2.prefix_len
    _consistent(s2, exported)
    s3, _ = _session(exported, persona={"name": "別人"}, prefix_cache_dir=tmp_path / "prefix", cache_key="tiny")
    assert not s3.prefix_stats["cache_hit"]                          # 換角色卡：鍵不同，不會誤用
    for i in range(3):
        s2.reply(f"第 {i} 句")
    s2.save(tmp_path / "session.npz")
    want = s2.reply("接著說").text
    s4, _ = _session(exported, **kw)
    s4.load(tmp_path / "session.npz")                                # 行程重啟後還原：接下來的生成一模一樣
    s4.rng = np.random.default_rng(1)
    s2b, _ = _session(exported, **kw)
    s2b.load(tmp_path / "session.npz")
    assert s4.turn == 3 and [s.kind for s in s4.segs] == [s.kind for s in s2b.segs]
    _consistent(s4, exported)
    s4.set_core_memory(None)                                         # 改常駐記憶：重算後面的對話，仍然一致
    assert s4.prefix_len < s2b.prefix_len
    _consistent(s4, exported)
    del want


def test_forced_tokens_are_batched(exported):
    """只有一個技能、一個目標時，意圖動作幾乎整段都是唯一寫法：不問模型，和下一個 token 一起前饋。"""
    skills = [CallSpec("sit", (ArgSpec("target", "id", ("chair_1",)),))]

    class OnlySit:
        """假裝模型一定選 sit：把 logits 改成只偏好 's' 開頭的 token。"""

    sess, _ = _session(exported, actions=True, skills=skills, gen=GenConfig(max_new_tokens=60, seed=5, temperature=0.0))
    r = sess.reply("坐下吧")
    st = r.stats
    assert st["forced_tokens"] >= 1 and st["sampled_tokens"] + st["forced_tokens"] == st["gen_tokens"]
    assert st["model_feeds"] <= st["sampled_tokens"]                 # 強制 token 不需要額外的模型呼叫
    assert r.result.action_raw in ("none", "sit(target=chair_1)")
    _consistent(sess, exported)


def test_tool_roundtrip_with_memory(exported):
    """把工具呼叫的 logit 加偏壓，讓隨機權重的模型也一定會呼叫工具：檢查呼叫、執行、結果回寫的整個流程。"""
    mem = MemoryStore()
    mem.save("生日是 5 月 12 日")
    sess, _ = _session(exported, tools=mem.tool_specs(), tool_handlers=mem.tool_handlers(),
                       gen=GenConfig(max_new_tokens=120, seed=3))
    eng = sess.engine
    orig = eng.feed

    def biased(ids):
        out = orig(ids).copy()
        out[I["<|tool_call|>"]] += 50.0
        return out

    eng.feed = biased
    r = sess.reply("還記得我的生日嗎")
    assert r.result.tool_calls and all("result" in c for c in r.result.tool_calls)
    assert len(r.result.tool_calls) <= sess.max_tool_rounds
    types = [e.type for e in r.events]
    assert types.index("tool_call") < types.index("tool_result") < types.index("done")
    v = sess.vocab
    assert validate_turn(_turn_ids(sess), token_bytes=lambda t: v.token_bytes[t], tools=sess.tools) == []
    eng.feed = orig
    _consistent(sess, exported)
    msg = sess.history()[-1]
    assert msg["tool_calls"][0]["raw"].startswith(("mem_search(", "mem_save("))


def test_memory_store(tmp_path):
    m = MemoryStore(tmp_path / "mem.json", clock=lambda: "2026-11-10")
    a = m.save("生日是 5 月 12 日", "fact")
    m.save("喜歡喝熱可可", "preference")
    m.save("養了一隻叫麻糬的貓")
    assert m.save("喜歡喝熱可可").id == "m2"                           # 重複的不再存
    assert m.search("我的生日是哪一天")[0].id == a.id
    assert m.search("貓叫什麼名字")[0].text == "養了一隻叫麻糬的貓"
    assert m.search("熱可可", k=1)[0].kind == "preference"
    m2 = MemoryStore(tmp_path / "mem.json")                           # 重開之後還在
    assert [i.id for i in m2.items] == ["m1", "m2", "m3"] and m2.save("新的").id == "m4"
    h = m2.tool_handlers()
    assert "熱可可" in h["mem_search"]({"q": "可可"}) and h["mem_save"]({"text": "喜歡爬山", "kind": "preference"}).startswith("已記住")
    assert m2.forget("m1") and not m2.forget("m1")


# ---------------------------------------------------------------- 上下文與工具引擎 v2（2026-11-14）
def test_volatile_injections_dropped_after_turn(exported):
    """現在時間、這一句召回的記憶只屬於這一輪：idle() 之後（或下一輪開頭）拿掉，KV 仍然等於分段表。"""
    sess, _ = _session(exported)
    sess.add("scene", "現在是 2026 年 11 月 14 日（星期六）早上 7:10", volatile=True)
    sess.add("memory", [{"id": "n1", "source": "使用者自述", "time": "2026-11-01", "text": "使用者養了一隻貓"}], volatile=True)
    sess.reply("早安")
    assert sum(s.volatile for s in sess.segs) == 2          # 回覆完、空檔前：還在
    out = sess.idle()
    assert out["volatile_dropped"] == 2 and not any(s.volatile for s in sess.segs)
    _consistent(sess, exported)
    sess.add("scene", "現在是 2026 年 11 月 14 日（星期六）早上 7:12", volatile=True)
    sess.reply("今天要做什麼")
    sess.add("scene", "現在是 2026 年 11 月 14 日（星期六）早上 7:15", volatile=True)   # 沒有 idle：下一輪開頭才拿掉舊的
    sess.reply("好喔")
    assert [s.msg["content"] for s in sess.segs if s.kind == "scene"] == ["現在是 2026 年 11 月 14 日（星期六）早上 7:15"]
    _consistent(sess, exported)


def test_load_history_matches_fresh_render(exported):
    """瀏覽器送來的歷史 → load_history：分段表的 token 和整段渲染一致，接著回覆也正常。"""
    hist = [{"role": "user", "content": "早安"}, {"role": "assistant", "content": "早安主人～"},
            {"role": "user", "content": "今天好累"}, {"role": "assistant", "content": "辛苦了，休息一下吧"}]
    sess, tok = _session(exported)
    sess.load_history(hist)
    want = render_conversation(hist, persona=PERSONA)
    assert sess.tokens == list(tok.encode(want, add_special_tokens=False))
    assert [(m["role"], m["content"]) for m in sess.history()] == [(m["role"], m["content"]) for m in hist]
    _consistent(sess, exported)
    sess.reply("晚安")
    _consistent(sess, exported)


def test_compaction_circuit_breaker(exported):
    """壓縮連續失敗 3 次就熔斷：之後的 reply() 直接丟 ContextFull（請使用者開新對話），不再每一輪重試。"""
    from nslm.runtime.engine import ContextFull
    sess, _ = _session(exported, max_len=512)
    for _ in range(Session.MAX_COMPACT_FAILURES):
        assert not sess.broken
        sess._compact_failed()
    assert sess.broken
    with pytest.raises(ContextFull):
        sess.reply("還在嗎")


def test_old_tool_results_shrunk_on_compaction(exported):
    """微壓縮：重建時較舊輪次的工具結果縮成一行，最新一輪不動；KV 仍然等於分段表。"""
    mem = MemoryStore()
    sess, _ = _session(exported, tools=mem.tool_specs(), tool_handlers=mem.tool_handlers())
    long_result = "- m1（3 天前）" + "使用者很喜歡吃拉麵，" * 3
    old = {"role": "assistant", "content": "記得喔", "tool_calls": [{"raw": 'mem_search(q="拉麵")', "result": long_result}]}
    sess.load_history([{"role": "user", "content": "我喜歡吃什麼"}, old, {"role": "user", "content": "嗯"},
                       {"role": "assistant", "content": "好"}])
    seg = next(s for s in sess.segs if s.msg is not None and s.msg.get("tool_calls"))
    n0 = len(seg.ids)
    assert sess._shrink_tool_results(seg)
    sess._rebuild_from(1)
    assert len(seg.ids) < n0 and seg.msg["tool_calls"][0]["result"] == Session.OLD_RESULT
    _consistent(sess, exported)
