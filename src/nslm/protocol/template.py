"""依 capability manifest 產生「烘焙」過的 chat template（trained_* 旗標寫死在模板內）。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

TEMPLATE_PATH = Path(__file__).with_name("chat_template.jinja")


def _bool(v: bool) -> str:
    return "true" if v else "false"


def build_chat_template(trained_thinking: bool, trained_actions: bool, modalities: Iterable[str] = ("text",),
                        trained_tools: bool = True) -> str:
    src = TEMPLATE_PATH.read_text(encoding="utf-8")
    mods = ", ".join(f"'{m}'" for m in modalities)
    subs = [
        (r"\{%- set trained_thinking = (true|false) -%\}", "{%- set trained_thinking = " + _bool(trained_thinking) + " -%}"),
        (r"\{%- set trained_actions = (true|false) -%\}", "{%- set trained_actions = " + _bool(trained_actions) + " -%}"),
        (r"\{%- set trained_tools = (true|false) -%\}", "{%- set trained_tools = " + _bool(trained_tools) + " -%}"),
        (r"\{%- set trained_modalities = \[[^\]]*\] -%\}", "{%- set trained_modalities = [" + mods + "] -%}"),
    ]
    for pattern, repl in subs:
        src, n = re.subn(pattern, lambda _m, r=repl: r, src)
        if n != 1:
            raise ValueError(f"template 旗標行必須剛好出現一次：{pattern}（實際 {n} 次）")
    return src
