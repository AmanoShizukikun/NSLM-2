import datetime as dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from _fake_agent import ScriptedEngine

from nslm.runtime import GenConfig
from nslm.runtime import session as session_module
from nslm.runtime.reminders import ReminderStore
from nslm.runtime.session import Session
from nslm.runtime.tools import default_registry

NOW = dt.datetime(2026, 12, 2, 15, 0)
REPLY_TEMPERATURE = 0.9
DECIDE_TEMPERATURE = 0.2


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from nslm.paths import repo_path
    tdir = repo_path("models/tokenizer/bbpe32k-zh3")
    if not (tdir / "tokenizer.json").exists():
        pytest.skip("沒有正式的 tokenizer")
    return AutoTokenizer.from_pretrained(str(tdir))


def temperatures_used(tok, monkeypatch, script, decide=DECIDE_TEMPERATURE):
    used = []
    real = session_module.sample_next

    def recording(logits, rng, gen, **kw):
        used.append(gen.temperature)
        return real(logits, rng, gen, **kw)

    monkeypatch.setattr(session_module, "sample_next", recording)
    reg = default_registry(None, clock=lambda: NOW, reminders=ReminderStore())
    vocab = Session._vocab_of(tok)
    engine = ScriptedEngine(tok, vocab.token_bytes)
    session = Session(engine, tok, thinking=True, tools=reg.exposed(("timer_set", "calc"), 3), tool_handlers=reg.handlers(),
                      vocab=vocab, max_tool_rounds=3, max_result_tokens=96,
                      gen=GenConfig(max_new_tokens=120, max_think_tokens=128, temperature=REPLY_TEMPERATURE, seed=0,
                                    decide_temperature=decide))
    engine.play(script)
    reg.begin_turn("x")
    reply = session.reply("計時 25 分鐘", thinking=True, tools=True)
    return used, reply


def test_reply_after_a_tool_call_keeps_the_decide_temperature(tok, monkeypatch):
    raw = json.dumps({"name": "timer_set", "arguments": {"minutes": 25}}, ensure_ascii=False, separators=(",", ":"))
    used, reply = temperatures_used(tok, monkeypatch, [("think", "要計時｜25 分鐘"), ("call", raw), ("text", "好，25 分鐘後叫你。")])
    assert reply.result.tool_calls and set(used) == {DECIDE_TEMPERATURE}


def test_reply_without_a_tool_call_uses_the_normal_temperature(tok, monkeypatch):
    used, reply = temperatures_used(tok, monkeypatch, [("think", "不需要工具。"), ("text", "今天過得好嗎？")])
    assert not reply.result.tool_calls and set(used) == {DECIDE_TEMPERATURE, REPLY_TEMPERATURE}
    assert used[-1] == REPLY_TEMPERATURE


def test_without_a_decide_temperature_everything_uses_the_normal_one(tok, monkeypatch):
    raw = json.dumps({"name": "timer_set", "arguments": {"minutes": 25}}, ensure_ascii=False, separators=(",", ":"))
    used, _ = temperatures_used(tok, monkeypatch, [("think", "要計時｜25 分鐘"), ("call", raw), ("text", "好。")], decide=None)
    assert set(used) == {REPLY_TEMPERATURE}
