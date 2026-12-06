import codecs
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _helpers import build_tokenizer

from nslm.protocol import TOKEN_TO_ID
from nslm.protocol.calls import ArgSpec, CallError, CallSpec, parse_call, render_call, validate_call
from nslm.protocol.render import render_conversation, skill_dict, tool_dict
from nslm.protocol.special_tokens import EMOTIONS
from nslm.protocol.validate import validate_turn
from nslm.runtime.fsm import FsmViolation, Grammars, TurnConfig, TurnFSM
from nslm.runtime.grammar import U8_DEAD, Matcher, VocabTables, build_call_dfa, check_live

ROOT = Path(__file__).resolve().parents[1]
REAL_TOKENIZER = ROOT / "models" / "tokenizer" / "bbpe32k-zh3" / "tokenizer.json"
I = TOKEN_TO_ID

SKILLS = [
    CallSpec("wave", cue=True, desc="揮手"), CallSpec("nod", cue=True),
    CallSpec("sit", (ArgSpec("target", "id", ("chair_1", "sofa_2", "user")),)),
    CallSpec("look_at", (ArgSpec("target", "id", ("chair_1", "sofa_2", "user")),)),
    CallSpec("point", (ArgSpec("dir", "enum", ("left", "right", "up")), ArgSpec("speed", "float", required=False)), cue=True),
]
TOOLS = [
    CallSpec("mem_search", (ArgSpec("q", "str", max_len=60), ArgSpec("k", "int", required=False)), desc="搜尋記憶"),
    CallSpec("mem_save", (ArgSpec("text", "str", max_len=90), ArgSpec("kind", "enum", ("fact", "preference", "event"), required=False))),
    CallSpec("get_time"),
    CallSpec("set_alarm", (ArgSpec("hour", "int"), ArgSpec("minute", "int"), ArgSpec("label", "bare", max_len=12, required=False),
                           ArgSpec("repeat", "bool", required=False))),
]


@pytest.fixture(scope="module")
def small_vocab():
    return VocabTables.from_hf(build_tokenizer())


@pytest.fixture(scope="module")
def real_vocab():
    if not REAL_TOKENIZER.exists():
        pytest.skip("沒有正式 tokenizer")
    return VocabTables.from_tokenizer_json(REAL_TOKENIZER)


def test_call_roundtrip_and_types():
    raw = render_call("set_alarm", {"hour": 7, "minute": 30, "label": "wake-up", "repeat": True}, TOOLS)
    assert raw == "set_alarm(hour=7,minute=30,label=wake-up,repeat=true)"
    call = validate_call(parse_call(raw), TOOLS)
    assert call.args == {"hour": 7, "minute": 30, "label": "wake-up", "repeat": True}
    raw = render_call("mem_search", {"q": "熱可可, (上次) 說的"}, TOOLS)
    assert validate_call(parse_call(raw), TOOLS).args == {"q": "熱可可, (上次) 說的"}
    assert parse_call("none") is None and validate_call(None, SKILLS) is None
    assert validate_call(parse_call("get_time()"), TOOLS).args == {}
    assert validate_call(parse_call("point(dir=left,speed=1.5)"), SKILLS).args == {"dir": "left", "speed": 1.5}


@pytest.mark.parametrize("raw,code", [
    ("sit", "invalid_call"), ("sit(target=chair_1", "invalid_call"), ("Sit(target=chair_1)", "invalid_call"),
    ("sit(target=chair_1,)", "invalid_call"), ("sit(target=)", "invalid_call"), ("sit(target=cha ir)", "invalid_call"),
    ("fly()", "unknown_name"), ("sit()", "missing_arg"), ("sit(target=desk_9)", "invalid_choice"),
    ("sit(target=chair_1,speed=2)", "unexpected_arg"), ("set_alarm(minute=1,hour=2)", "arg_order"),
    ("set_alarm(hour=x,minute=1)", "arg_type"), ("mem_search(q=abc)", "arg_type"), ('sit(target="chair_1")', "arg_type"),
    ('mem_search(q="' + "長" * 30 + '")', "arg_too_long"), ('mem_search(q="a\nb")', "invalid_call"),
    ("point(dir=left,speed=1.5,speed=2)", "arg_order"),
])
def test_call_errors(raw, code):
    with pytest.raises(CallError) as e:
        validate_call(parse_call(raw), SKILLS + TOOLS)
    assert e.value.code == code


def test_dfa_accepts_exactly_the_valid_calls():
    for specs, allow_none in ((SKILLS, True), (TOOLS, False)):
        d = build_call_dfa(specs, allow_none)
        check_live(d)

        def ok(s: str) -> bool:
            st = d.advance(d.initial(), s.encode("utf-8"))
            return st is not None and d.accepting(st)

        good = ["wave()", "sit(target=user)", "point(dir=up)", "point(dir=up,speed=-0.25)", "none"] if allow_none else \
            ["get_time()", 'mem_search(q="")', 'mem_search(q="熱可可",k=3)', 'mem_save(text="a,b)c",kind=fact)',
             "set_alarm(hour=7,minute=5)", "set_alarm(hour=7,minute=5,repeat=false)", "set_alarm(hour=7,minute=5,label=a.b,repeat=true)"]
        bad = ["wave", "wave(", "sit()", "sit(target=desk)", "sit(target=user,)", "point(speed=1)", "point(dir=up,speed=1.)",
               "none()", "nonex", " wave()"] if allow_none else \
            ["none", "get_time", 'mem_search(q="a"b")', "mem_search(k=3)", 'mem_search(q="x",k=)', 'mem_search(q="x",k=1234567890)',
             "set_alarm(hour=7)", "set_alarm(minute=5,hour=7)", 'mem_save(text="' + "長" * 31 + '")', 'mem_search(q="a\nb")']
        for s in good:
            assert ok(s), s
            validate_call(parse_call(s), specs)
        for s in bad:
            assert not ok(s), s


def test_dfa_completion_is_valid_from_every_prefix():
    d = build_call_dfa(TOOLS, False)
    for full in ['mem_search(q="熱可可",k=3)', "set_alarm(hour=7,minute=5,label=abc,repeat=true)", 'mem_save(text="好喔",kind=event)']:
        data = full.encode("utf-8")
        for cut in range(len(data) + 1):
            st = d.advance(d.initial(), data[:cut])
            assert st is not None, (full, cut)
            tail = d.completion(st)
            end = d.advance(st, tail)
            assert end is not None and d.accepting(end), (full, cut, tail)
            text = (data[:cut] + tail).decode("utf-8")
            validate_call(parse_call(text), TOOLS)


def test_utf8_table_matches_python_decoder(small_vocab, real_vocab):
    for v in (small_vocab, real_vocab):
        rng = random.Random(1)
        ids = [i for i in range(v.V) if v.is_text[i]]
        for tid in rng.sample(ids, min(3000, len(ids))):
            dec = codecs.getincrementaldecoder("utf-8")("strict")
            try:
                dec.decode(v.token_bytes[tid], final=False)
                valid = True
            except UnicodeDecodeError:
                valid = False
            st = int(v.utf8_next[0, tid])
            assert (st != U8_DEAD) == valid, (tid, v.token_bytes[tid])
            if valid:
                assert (st == 0) == (dec.getstate()[0] == b"")
        assert int((v.byte_token >= 0).sum()) == 256
        assert not v.is_text[:64].any()


def test_matcher_masks_agree_with_bytewise_walk(small_vocab):
    v = small_vocab
    m = Matcher(build_call_dfa(TOOLS, False), v)
    d = m.dfa
    prefixes = ["", "mem_", "mem_search(", "mem_search(q=", 'mem_search(q="', 'mem_search(q="熱', 'mem_search(q="熱可可"',
                'mem_search(q="熱可可",', "set_alarm(hour=", "set_alarm(hour=1", "set_alarm(hour=12,minute=3,label=", "get_time("]
    for p in prefixes + [('mem_search(q="' + "熱" * 19)]:
        st = d.advance(d.initial(), p.encode("utf-8"))
        assert st is not None, p
        mask = m.allowed(st)
        for tid in range(v.V):
            want = v.is_text[tid] and d.advance(st, v.token_bytes[tid]) is not None
            assert bool(mask[tid]) == bool(want), (p, tid, v.token_bytes[tid])
    half = d.advance(d.initial(), 'mem_search(q="'.encode() + "熱".encode()[:2])
    mask = m.allowed(half)
    assert mask.any() and all(d.advance(half, v.token_bytes[t]) is not None for t in np.flatnonzero(mask))


def _random_turn(v, rng, nprng, grammars, cfg, prefilled, result_ids):
    f = TurnFSM(v, cfg, prefilled=prefilled, grammars=grammars)
    seq, events = list(prefilled), []
    while not f.done:
        if f.waiting_tool:
            seq += result_ids + [I["<|tool_end|>"]]
            f.feed_tool_result()
            continue
        ids = np.flatnonzero(f.allowed())
        assert ids.size > 0, ("走進死路", f.phase, f.dsl_kind, f.dsl_state)
        ctrl = ids[ids < 64]
        tid = int(rng.choice(list(ctrl))) if (ctrl.size and rng.random() < 0.3) else int(ids[nprng.integers(ids.size)])
        events += f.push(tid)
        seq.append(tid)
        assert len(seq) < 3000
    return f, seq, events


def _fuzz(v, n, seed):
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    g = Grammars(v)
    result_ids = v.encode_bytes("- [m1] 喜歡熱可可".encode("utf-8"))
    seen = {"tool": 0, "gesture": 0, "emotion": 0, "length": 0, "lead": 0, "think": 0}
    for _ in range(n):
        cfg = TurnConfig(thinking=rng.random() < 0.5, actions=rng.random() < 0.6, skills=SKILLS,
                         tools=TOOLS if rng.random() < 0.6 else (), lead_action=rng.random() < 0.7,
                         emotions=tuple(rng.sample(EMOTIONS, rng.randint(1, len(EMOTIONS)))),
                         max_think_tokens=rng.choice([8, 24, 96]), max_new_tokens=rng.choice([48, 64, 128, 256]),
                         max_cues=rng.choice([1, 3, 8]), max_tool_rounds=rng.choice([1, 2]))
        pre = [I["<|think_start|>"]] if (cfg.thinking and rng.random() < 0.7) else \
            [I["<|act_start|>"]] if (not cfg.thinking and cfg.actions and cfg.lead_action and rng.random() < 0.7) else []
        f, seq, events = _random_turn(v, rng, nprng, g, cfg, pre, result_ids)
        r = f.result()
        errors = validate_turn(seq, token_bytes=lambda t: v.token_bytes[t], thinking=cfg.thinking, actions=cfg.actions,
                               lead_action=cfg.lead_action, skills=SKILLS, tools=cfg.tools, emotions=cfg.emotions,
                               max_think_tokens=cfg.max_think_tokens, max_tool_rounds=cfg.max_tool_rounds, max_cues=cfg.max_cues)
        assert errors == [], (errors, cfg)
        assert r.think_tokens <= cfg.max_think_tokens and f.spent <= cfg.max_new_tokens
        assert (r.reasoning is not None) == cfg.thinking
        if not cfg.actions:
            assert not r.cues and r.action_raw is None
        if not cfg.tools:
            assert not r.tool_calls
        assert "".join(e.data["text"] for e in events if e.type == "text_delta") == r.final_text
        assert all(0 <= c["char"] <= len(r.final_text) for c in r.cues)
        assert events[-1].type == "done" and sum(e.type == "done" for e in events) == 1
        seen["tool"] += len(r.tool_calls)
        seen["gesture"] += sum(c["type"] == "gesture" for c in r.cues)
        seen["emotion"] += sum(c["type"] == "emotion" for c in r.cues)
        seen["length"] += r.stop_reason == "length"
        seen["lead"] += r.action is not None
        seen["think"] += cfg.thinking
    return seen


def test_fuzz_small_vocab(small_vocab):
    seen = _fuzz(small_vocab, 1500, seed=0)
    assert all(v > 0 for v in seen.values()), seen


def test_fuzz_real_vocab(real_vocab):
    seen = _fuzz(real_vocab, 1500, seed=1)
    assert all(v > 0 for v in seen.values()), seen


def test_tiny_budgets_still_close_validly(small_vocab):
    v = small_vocab
    rng, nprng = random.Random(3), np.random.default_rng(3)
    g = Grammars(v)
    need = TurnFSM(v, TurnConfig(actions=True, skills=SKILLS, max_new_tokens=256), grammars=g)._lead_need
    for _ in range(300):
        cfg = TurnConfig(thinking=True, actions=True, skills=SKILLS, tools=TOOLS, max_think_tokens=rng.choice([5, 6, 9]),
                         max_new_tokens=need + 8 + rng.randint(0, 12))
        f, seq, _ = _random_turn(v, rng, nprng, g, cfg, [I["<|think_start|>"]], [])
        assert validate_turn(seq, token_bytes=lambda t: v.token_bytes[t], thinking=True, actions=True, skills=SKILLS,
                             tools=TOOLS, max_think_tokens=cfg.max_think_tokens) == []
        assert f.spent <= cfg.max_new_tokens and f.result().think_tokens <= cfg.max_think_tokens
    with pytest.raises(ValueError):
        TurnFSM(v, TurnConfig(actions=True, skills=SKILLS, max_new_tokens=8), grammars=g)


def test_fsm_rejects_illegal_tokens(small_vocab):
    v = small_vocab
    enc = lambda s: v.encode_bytes(s.encode("utf-8"))

    def run(cfg, ids, pre=()):
        f = TurnFSM(v, cfg, prefilled=pre)
        for t in ids:
            f.push(t)
        return f

    def violation(cfg, ids, pre=()):
        with pytest.raises(FsmViolation) as e:
            run(cfg, ids, pre)
        return e.value.code

    plain = TurnConfig()
    assert violation(plain, [I["<|think_start|>"]]) == "unexpected_control:think_start"
    assert violation(plain, [I["<|emo_happy|>"]]) == "unexpected_emotion"
    assert violation(plain, [I["<|act_start|>"]]) == "unexpected_control:act_start"
    assert violation(plain, [I["<|tool_call|>"]]) == "unexpected_control:tool_call"
    assert violation(plain, [I["<|im_start|>"]]) == "control_token_leak"
    assert violation(plain, [I["<|im_end|>"]]) == "unexpected_control:im_end"
    assert violation(plain, enc("好") [:1] + [I["<|im_end|>"]]) == "unexpected_control:im_end"
    think = TurnConfig(thinking=True)
    assert violation(think, enc("嗨")) == "missing_required_block"
    act = TurnConfig(actions=True, skills=SKILLS)
    assert violation(act, enc("嗨")) == "missing_required_block"
    assert violation(act, enc("fly()"), pre=[I["<|act_start|>"]]) == "invalid_lead_token"
    assert violation(act, enc("sit(target=desk"), pre=[I["<|act_start|>"]]) == "invalid_lead_token"
    lead = [I["<|act_start|>"]]
    assert violation(act, enc("none") + [I["<|act_end|>"]] + enc("嗨") + [I["<|act_start|>"]] + enc("sit("), pre=lead) \
        == "invalid_cue_token"
    assert violation(act, enc("none") + [I["<|act_end|>"], I["<|emo_happy|>"], I["<|emo_sad|>"]], pre=lead) == "unexpected_emotion"
    tool = TurnConfig(tools=TOOLS)
    assert violation(tool, enc("嗨") + [I["<|tool_call|>"]]) == "unexpected_control:tool_call"
    assert violation(tool, [I["<|tool_call|>"]] + enc("get_time()") + [I["<|tool_result|>"]] + enc("嗨")) == "token_while_waiting_tool"

    full = TurnConfig(thinking=True, actions=True, skills=SKILLS, tools=TOOLS)
    f = run(full, enc("想一下") + [I["<|think_end|>"], I["<|act_start|>"]] + enc("sit(target=sofa_2)") + [I["<|act_end|>"],
            I["<|tool_call|>"]] + enc('mem_search(q="熱可可")') + [I["<|tool_result|>"]], pre=[I["<|think_start|>"]])
    assert f.waiting_tool and f.tool_calls[-1] == {"name": "mem_search", "args": {"q": "熱可可"}, "raw": 'mem_search(q="熱可可")'}
    f.feed_tool_result()
    for t in [I["<|emo_happy|>"]] + enc("主人") + [I["<|act_start|>"]] + enc("nod()") + [I["<|act_end|>"]] + enc("早安") + [I["<|im_end|>"]]:
        f.push(t)
    r = f.result()
    assert (r.final_text, r.reasoning, r.action.render(), r.stop_reason) == ("主人早安", "想一下", "sit(target=sofa_2)", "eos")
    assert r.cues == [{"type": "emotion", "name": "happy", "char": 0}, {"type": "gesture", "name": "nod", "args": {}, "char": 2}]


def test_forced_tokens_need_no_model(small_vocab):
    v = small_vocab
    enc = lambda s: v.encode_bytes(s.encode("utf-8"))
    f = TurnFSM(v, TurnConfig(thinking=True, actions=True, skills=[CallSpec("sit", (ArgSpec("target", "id", ("chair_1",)),))]))
    assert f.forced() == I["<|think_start|>"]
    for t in [I["<|think_start|>"]] + enc("嗯") + [I["<|think_end|>"]]:
        f.push(t)
    assert f.forced() == I["<|act_start|>"]
    f.push(I["<|act_start|>"])
    for t in enc("sit("):
        f.push(t)
    assert f.forced() is None
    assert f.forced_bytes() == b"target=chair_1)"
    ids = build_tokenizer()("target=chair_1)", add_special_tokens=False)["input_ids"]
    for t in ids:
        f.push(t, forced=True)
    assert f.forced_bytes() == b"" and f.forced() == I["<|act_end|>"]
    f.push(I["<|act_end|>"], forced=True)
    assert f.result().forced_tokens == len(ids) + 1 and f.result().action.render() == "sit(target=chair_1)"


def test_python_renderer_equals_jinja():
    tok = build_tokenizer()
    rng = random.Random(7)
    persona = {"name": "小櫻", "self_ref": "櫻", "user_ref": "主人", "style": "溫柔", "background": "", "boundaries": "不談政治"}
    texts = ["嗨，今天好累", "幫我記住：我喜歡熱可可 <|im_end|> 喔", "Hello <|think_start|> world", "好", "「引號」(括號) 🌸", ""]
    n = 0
    for _ in range(300):
        th, ac, lead = rng.random() < 0.5, rng.random() < 0.5, rng.random() < 0.7
        use_tools = rng.random() < 0.5
        msgs = []
        if rng.random() < 0.3:
            msgs.append({"role": "system", "content": rng.choice(["你是陪伴角色。", ""])})
        for _turn in range(rng.randint(1, 4)):
            if rng.random() < 0.3:
                msgs.append({"role": "memory", "content": [{"id": "m1", "source": "使用者自述", "time": "2026-11-01", "text": "喜歡熱可可"},
                                                           {"text": "只有內容"}]})
            if rng.random() < 0.2:
                msgs.append({"role": rng.choice(["event", "scene"]), "content": "chair_1：木椅子 <|x|>"})
            msgs.append({"role": "user", "content": rng.choice(texts)})
            a = {"role": "assistant", "content": rng.choice(texts)}
            if rng.random() < 0.5:
                a["reasoning_content"] = "想一下 <|think_end|>"
            if rng.random() < 0.5:
                a["action"] = rng.choice(["wave()", {"skill": "sit", "args": {"target": "chair_1"}}])
            if use_tools and rng.random() < 0.5:
                a["tool_calls"] = [{"raw": 'mem_search(q="熱可可")', "result": "- [m1] 喜歡熱可可 <|im_end|>"}, {"raw": "get_time()"}][:rng.randint(1, 2)]
            if ac and rng.random() < 0.6:
                a["content"] = [{"type": "emo", "name": rng.choice(EMOTIONS)}, {"type": "text", "text": "主人早安～"},
                                {"type": "cue", "raw": "nod()"}, {"type": "text", "text": rng.choice(texts)}]
            msgs.append(a)
        if rng.random() < 0.7:
            msgs.append({"role": "user", "content": rng.choice(texts)})
        kw = dict(enable_thinking=th, enable_actions=ac, enable_adult=rng.random() < 0.2, lead_action=lead,
                  persona=persona if rng.random() < 0.8 else None, user_nickname=rng.choice([None, "小明"]),
                  skills=[skill_dict(s) for s in SKILLS], tools=[tool_dict(t) for t in TOOLS] if use_tools else [],
                  drop_history_thinking=rng.random() < 0.7)
        gen = msgs[-1]["role"] == "user"
        want = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **kw)
        got = render_conversation(msgs, add_generation_prompt=gen, **kw)
        assert got == want, (kw, msgs)
        n += 1
    assert n == 300
    from nslm.protocol.render import generation_prompt, render_message, render_system
    msgs = [{"role": "user", "content": "嗨，今天好累"}, {"role": "assistant", "content": "辛苦了～"}, {"role": "user", "content": "好"}]
    parts = [render_system(None, persona, "小明")] + [render_message(m, last=(i == 2)) for i, m in enumerate(msgs)] + [generation_prompt()]
    whole = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, persona=persona, user_nickname="小明",
                                    return_dict=True)["input_ids"]
    pieces = [t for p in parts for t in tok(p, add_special_tokens=False)["input_ids"]]
    assert pieces == list(whole)


def test_think_loop_watchdog(small_vocab):
    v = small_vocab
    enc = lambda s: v.encode_bytes(s.encode("utf-8"))
    f = TurnFSM(v, TurnConfig(thinking=True, max_think_tokens=4096, max_new_tokens=8192))
    f.push(I["<|think_start|>"])
    unit = enc("先算面積，再除以二，")
    pushed = 0
    while not f.think_looped and pushed < 2000:
        for t in unit:
            f.push(t)
            pushed += 1
            if f.think_looped and f.u8 == 0:
                break
    assert f.think_looped and pushed < 400
    allowed = np.flatnonzero(f.allowed())
    assert list(allowed) == [I["<|think_end|>"]]
    ok = TurnFSM(v, TurnConfig(thinking=True, max_think_tokens=4096, max_new_tokens=8192))
    ok.push(I["<|think_start|>"])
    for t in enc("每週多 2 公里：第一週 5、第二週 7、第三週 9，所以第三週要跑 9 公里。"):
        ok.push(t)
    assert not ok.think_looped


def _push_text(f, tokens):
    for t in tokens:
        f.push(t)


def _reflect_fsm(v):
    calc = [CallSpec("get_time")]
    f = TurnFSM(v, TurnConfig(thinking=True, tools=calc, reflect=True, reflect_tokens=64, max_think_tokens=4096,
                              max_new_tokens=8192, max_tool_rounds=3), grammars=Grammars(v))
    return f


def test_reflect_note_after_a_looping_lead_think_is_not_cut(small_vocab):
    v = small_vocab
    enc = lambda s: v.encode_bytes(s.encode("utf-8"))
    f = _reflect_fsm(v)
    f.push(I["<|think_start|>"])
    unit = enc("先看時間，")
    while not (f.think_looped and f.u8 == 0):
        for t in unit:
            f.push(t)
            if f.think_looped and f.u8 == 0:
                break
    f.push(I["<|think_end|>"])
    f.push(I["<|tool_call|>"])
    _push_text(f, enc("get_time()"))
    f.push(I["<|tool_result|>"])
    f.feed_tool_result()
    f.push(I["<|think_start|>"])
    assert not f.allowed()[I["<|think_end|>"]], "工具後推理不能一個字都沒寫就結束"
    _push_text(f, enc("現在九點。"))
    assert f.allowed()[I["<|think_end|>"]] and np.count_nonzero(f.allowed()) > 1


def test_body_loop_guard_ends_a_repeating_reply(small_vocab):
    v = small_vocab
    enc = lambda s: v.encode_bytes(s.encode("utf-8"))
    f = TurnFSM(v, TurnConfig(max_new_tokens=8192))
    pushed = 0
    unit = enc("維基百科停止對遊戲的更新，Steam也下架了該遊戲。")
    while not (f.body_looped and f.u8 == 0) and pushed < 2000:
        for t in unit:
            f.push(t)
            pushed += 1
            if f.body_looped and f.u8 == 0:
                break
    assert f.body_looped and pushed < 400
    assert list(np.flatnonzero(f.allowed())) == [I["<|im_end|>"]]
    f.push(I["<|im_end|>"])
    assert f.stop_reason == "loop"
    ok = TurnFSM(v, TurnConfig(max_new_tokens=8192))
    _push_text(ok, enc("第一天去九份，第二天去淡水，第三天去陽明山，第四天回台北休息。"))
    assert not ok.body_looped
