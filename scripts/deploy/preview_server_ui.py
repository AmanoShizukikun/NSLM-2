#!/usr/bin/env python3
"""在本機看 nslm_server 的網頁介面（nslm_server_ui.html），不用開發板、不用載入模型。

    python scripts/deploy/preview_server_ui.py --port 8791        # 然後開 http://127.0.0.1:8791

用假模型（照劇本吐字，和 tests/test_nslm_server.py 的 ScriptEngine 同一種做法）跑真的 nslm_server：HTTP、SSE 串流、思考、
推論端防護、/static 都是真的，只有「模型算出來的字」是假的。三個假模型，其中 NSLM-2-B2-r1 帶 capabilities.json
（think_effort: true），用來看推理強度那條路。改了 nslm_server_ui.html 或 webui/static/style.css 重新整理網頁就看得到。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import nslm_server as ns  # noqa: E402
from nslm.protocol.special_tokens import TOKEN_TO_ID  # noqa: E402
from nslm.runtime.engine import Engine  # noqa: E402

TOKDIR = ROOT / "models" / "tokenizer" / "bbpe32k-zh3"
TOK = ns.BoardTokenizer(TOKDIR)
IM_END, THINK_START, THINK_END = TOKEN_TO_ID["<|im_end|>"], TOKEN_TO_ID["<|think_start|>"], TOKEN_TO_ID["<|think_end|>"]
GEN_PROMPT = TOK.encode("<|im_start|>assistant\n")
THINKS = ["主人在打招呼。親切地回應，問問今天過得如何。", "這題要分步驟想：先確認問的是什麼，再把重點列出來，最後用輕鬆的語氣回答。"]
REPLIES = [
    "（狐耳輕輕抖了抖）主人好呀～長門櫻在這裡。今天想聊什麼呢？",
    "好的，整理成三點：\n- 第一點：先把想做的事寫下來\n- 第二點：挑最重要的一件開始\n- 第三點：做完給自己一點獎勵\n\n這樣就不會覺得亂了。**加油**，主人。",
    "台灣最高的山是玉山，主峰海拔 3,952 公尺。",
]


class ScriptEngine(Engine):
    """假模型：在最後一個 assistant 生成提示之後照劇本吐字；開思考時先吐思考再吐回覆。"""
    max_len, prefill_chunk, can_truncate = 2048, 16, True

    def __init__(self, delay: float):
        self.toks, self.delay = [], delay
        self.vocab = TOK.t.get_vocab_size()

    def _reset(self):
        self.toks = []

    def _step(self, ids):
        self.toks.extend(int(t) for t in ids.reshape(-1))
        out = np.zeros(self.vocab, dtype=np.float32)
        k = max((i for i in range(len(self.toks)) if self.toks[i:i + len(GEN_PROMPT)] == GEN_PROMPT), default=None)
        nxt = IM_END
        if k is not None:
            after = self.toks[k + len(GEN_PROMPT):]
            pick = k % 3                                        # 同一輪固定同一段劇本
            script = TOK.encode(REPLIES[pick]) + [IM_END]
            if after[:1] == [THINK_START]:
                script = TOK.encode(THINKS[pick % 2]) + [THINK_END] + script
                after = after[1:]
            if len(after) < len(script):
                nxt = script[len(after)]
                if len(after):
                    time.sleep(self.delay)                      # 像開發板的速度，看得到串流
        out[nxt] = 30.0
        return out

    def _truncate(self, pos):
        self.toks = self.toks[:pos]

    def _get_state(self):
        return {"toks": np.asarray(self.toks, dtype=np.int64)}

    def _set_state(self, state, pos):
        self.toks = [int(t) for t in state["toks"]]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--delay", type=float, default=0.035, help="每個 token 停多久（秒）；預設約 28 token/秒，和開發板差不多")
    ap.add_argument("--api-key", default=None, help="給了就要求 Authorization: Bearer <key>（看 API key 那條路）")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nslm-ui-preview-"))    # 帶 capabilities.json 的假模型資料夾
    shutil.copy(TOKDIR / "tokenizer.json", tmp / "tokenizer.json")
    (tmp / "capabilities.json").write_text(json.dumps({"think_effort": True}), encoding="utf-8")
    paths = {"NSLM-2-90M-r3": TOKDIR, "NSLM-2-90M-r4": TOKDIR, "NSLM-2-B2-r1": tmp}
    models = ns.Models(paths, cards=ns.load_cards(None), engine_factory=lambda p: ScriptEngine(a.delay))
    srv = ns.make_server(models, "127.0.0.1", a.port, api_key=a.api_key, device="預覽（假模型）")
    ns.log(f"預覽：http://127.0.0.1:{a.port}（假模型；Ctrl＋C 結束）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
