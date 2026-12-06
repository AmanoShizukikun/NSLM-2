import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _helpers import build_tokenizer

from nslm.modeling import NSConfig, NSForCausalLM
from nslm.protocol import TOKEN_TO_ID
from nslm.protocol.calls import ArgSpec, CallSpec
from nslm.protocol.render import render_conversation, skill_dict, tool_dict
from nslm.protocol.validate import validate_turn
from nslm.runtime import GenConfig
from nslm.runtime.memory import MemoryStore
from nslm.runtime.session import Session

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
    if variant == "edge":
        cfg.canon, cfg.engram_layers, cfg.partial_rotary_factor, cfg.nope_every = "", [], 1.0, 0
    return NSForCausalLM(cfg).eval(), tok


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from nslm.modeling.onnx_export import export_onnx
    out = {}
    for variant in ("edge", "full"):
        d = tmp_path_factory.mktemp(variant)
        model, tok = _model(variant)
        export_onnx(model, d / "model.onnx", kv="shared", decode_max_len=512)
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


@pytest.mark.parametrize("variant", ["edge", "full"])
def test_engine_snapshot_restore_truncate(exported, tmp_path, variant):
    eng, _ = _engine(exported, variant)
    rng = np.random.default_rng(0)
    ids = rng.integers(64, 300, size=60).tolist()
    eng.feed(ids[:30])
    snap = eng.snapshot()
    ref = eng.feed(ids[30:45])
    eng.feed(ids[45:])
    eng.restore(snap)
    assert eng.pos == 30 and np.abs(eng.feed(ids[30:45]) - ref).max() < 1e-5
    eng.save_state(tmp_path / "s.npz")
    eng2, _ = _engine(exported, variant)
    eng2.load_state(tmp_path / "s.npz")
    assert eng2.pos == 45 and np.abs(eng2.feed(ids[45:]) - _fresh_logits(exported, variant, ids)).max() < 1e-4
    assert eng.can_truncate == (variant == "edge")
    if variant == "edge":
        eng.truncate(30)
        assert np.abs(eng.feed(ids[30:45]) - ref).max() < 1e-5
        with pytest.raises(ValueError):
            eng.truncate(99)
    else:
        with pytest.raises(NotImplementedError):
            eng.truncate(30)


def _session(exported, variant="edge", max_len=512, **kw):
    eng, tok = _engine(exported, variant, max_len)
    kw.setdefault("gen", GenConfig(max_new_tokens=40, max_think_tokens=12, seed=1))
    kw.setdefault("persona", PERSONA)
    return Session(eng, tok, **kw), tok


def _turn_ids(sess):
    seg = [s for s in sess.segs if s.kind == "assistant"][-1]
    head = len(sess._enc("<|im_start|>assistant\n"))
    return seg.ids[head:len(seg.ids) - len(sess._nl)]


@pytest.mark.parametrize("variant", ["edge", "full"])
def test_modes_switch_every_turn_and_stay_valid(exported, variant):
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
            sess.idle()
        _consistent(sess, exported, variant)
    text = render_conversation(sess.history(), enable_thinking=True, enable_actions=True, persona=PERSONA,
                               skills=[skill_dict(s) for s in SKILLS], tools=[tool_dict(t) for t in sess.tools])
    n_kept = sum(m["role"] == "assistant" for m in sess.history())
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
    r2 = sess.reply("再說一次")
    assert r2.stats["prefill_tokens"] == len(sess._enc("再說一次<|im_end|>\n")) + len(sess._enc("<|im_start|>assistant\n<|think_start|>"))
    _consistent(sess, exported)
    sess.idle()
    sess.add("event", "使用者暱稱改為：小藍")
    assert sess.segs[-1].kind == "event"
    sess.reply("嗯")
    _consistent(sess, exported)


def test_back_to_back_without_idle_keeps_thinking_in_history(exported):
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
    assert turns[-1] == 30 and turns == list(range(turns[0], 31))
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
    s2, _ = _session(exported, **kw)
    assert s2.prefix_stats["cache_hit"] and s2.engine.pos == s2.prefix_len
    _consistent(s2, exported)
    s3, _ = _session(exported, persona={"name": "別人"}, prefix_cache_dir=tmp_path / "prefix", cache_key="tiny")
    assert not s3.prefix_stats["cache_hit"]
    for i in range(3):
        s2.reply(f"第 {i} 句")
    s2.save(tmp_path / "session.npz")
    want = s2.reply("接著說").text
    s4, _ = _session(exported, **kw)
    s4.load(tmp_path / "session.npz")
    s4.rng = np.random.default_rng(1)
    s2b, _ = _session(exported, **kw)
    s2b.load(tmp_path / "session.npz")
    assert s4.turn == 3 and [s.kind for s in s4.segs] == [s.kind for s in s2b.segs]
    _consistent(s4, exported)
    s4.set_core_memory(None)
    assert s4.prefix_len < s2b.prefix_len
    _consistent(s4, exported)
    del want


def test_forced_tokens_are_batched(exported):
    skills = [CallSpec("sit", (ArgSpec("target", "id", ("chair_1",)),))]

    class OnlySit:
        pass

    sess, _ = _session(exported, actions=True, skills=skills, gen=GenConfig(max_new_tokens=60, seed=5, temperature=0.0))
    r = sess.reply("坐下吧")
    st = r.stats
    assert st["forced_tokens"] >= 1 and st["sampled_tokens"] + st["forced_tokens"] == st["gen_tokens"]
    assert st["model_feeds"] <= st["sampled_tokens"]
    assert r.result.action_raw in ("none", "sit(target=chair_1)")
    _consistent(sess, exported)


def test_tool_roundtrip_with_memory(exported):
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
    assert m.save("喜歡喝熱可可").id == "m2"
    assert m.search("我的生日是哪一天")[0].id == a.id
    assert m.search("貓叫什麼名字")[0].text == "養了一隻叫麻糬的貓"
    assert m.search("熱可可", k=1)[0].kind == "preference"
    m2 = MemoryStore(tmp_path / "mem.json")
    assert [i.id for i in m2.items] == ["m1", "m2", "m3"] and m2.save("新的").id == "m4"
    h = m2.tool_handlers()
    assert "熱可可" in h["mem_search"]({"q": "可可"}) and h["mem_save"]({"text": "喜歡爬山", "kind": "preference"}).startswith("已記住")
    assert m2.forget("m1") and not m2.forget("m1")


def test_volatile_injections_dropped_after_turn(exported):
    sess, _ = _session(exported)
    sess.add("scene", "現在是 2026 年 11 月 14 日（星期六）早上 7:10", volatile=True)
    sess.add("memory", [{"id": "n1", "source": "使用者自述", "time": "2026-11-01", "text": "使用者養了一隻貓"}], volatile=True)
    sess.reply("早安")
    assert sum(s.volatile for s in sess.segs) == 2
    out = sess.idle()
    assert out["volatile_dropped"] == 2 and not any(s.volatile for s in sess.segs)
    _consistent(sess, exported)
    sess.add("scene", "現在是 2026 年 11 月 14 日（星期六）早上 7:12", volatile=True)
    sess.reply("今天要做什麼")
    sess.add("scene", "現在是 2026 年 11 月 14 日（星期六）早上 7:15", volatile=True)
    sess.reply("好喔")
    assert [s.msg["content"] for s in sess.segs if s.kind == "scene"] == ["現在是 2026 年 11 月 14 日（星期六）早上 7:15"]
    _consistent(sess, exported)


def test_load_history_matches_fresh_render(exported):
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
    from nslm.runtime.engine import ContextFull
    sess, _ = _session(exported, max_len=512)
    for _ in range(Session.MAX_COMPACT_FAILURES):
        assert not sess.broken
        sess._compact_failed()
    assert sess.broken
    with pytest.raises(ContextFull):
        sess.reply("還在嗎")


def test_old_tool_results_shrunk_on_compaction(exported):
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
