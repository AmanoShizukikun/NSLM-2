#!/usr/bin/env python3
"""長門櫻語言模型 NSLM-2：推論（命令列聊天）。網頁介面見 webui/app.py。

    python inference.py --model models/NSLM-2-90M-r2                      # 互動聊天（PyTorch checkpoint）
    python inference.py --model models/NSLM-2-90M-r2/onnx-int8            # ONNX Runtime（和 RK3399 同一條推論路徑）
    python inference.py --model models/NSLM-2-90M-r2 --prompt "主人回來了～"   # 只回一句就結束
    python inference.py --model models/NSLM-2-90M-r2 --thinking --show-thinking
    python inference.py --model models/NSLM-2-90M-r2 --card webui/cards/我的角色.json --user-name 小晴 \\
        --system "回答盡量簡短" --memory "下週要考物理段考" --scene "現在是深夜"

--model 可以給 checkpoint 資料夾、整個訓練輸出資料夾（自動挑 final 或最新的 checkpoint），或 scripts/deploy/export_onnx.py 的匯出資料夾。
--card 是角色卡 JSON：WebUI 匯出的 .nslm-card.json、webui/cards/*.json，或只有 name／self_ref／user_ref／style／background／boundaries 的物件。
互動模式的指令：/reset 清空對話（角色卡、系統指示、記憶、情境保留）、/think 切換思考模式、/exit 離開。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def find_tokenizer(model_path: Path, explicit: str = None) -> Path:
    """依序找：--tokenizer、模型資料夾本身（匯出時會複製）、訓練輸出的 run_config.json、預設 tokenizer。"""
    from nslm.runtime.service import find_tokenizer as _find
    return Path(explicit) if explicit else _find(model_path)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    if not sys.stdin.isatty():  # 從管線或檔案讀入時以 UTF-8 解讀（主控台輸入不受影響）
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="長門櫻語言模型 NSLM-2 推論", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--model", required=True, help="checkpoint、訓練輸出資料夾或 ONNX 匯出資料夾")
    ap.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto")
    ap.add_argument("--prompt", help="只回這一句就結束（不進互動模式）")
    ap.add_argument("--persona", default="nagato_sakura", choices=["nagato_sakura", "none"], help="沒給 --card 時用的角色卡（預設長門櫻）")
    ap.add_argument("--card", help="角色卡 JSON 檔（WebUI 匯出或 webui/cards/*.json）；給了就不看 --persona")
    ap.add_argument("--user-name", default="主人", help="你的暱稱（chat template 的 [使用者] 暱稱；角色怎麼叫你由角色卡的「稱呼使用者」決定）")
    ap.add_argument("--system", help="系統指示：放在 system 最前面的額外規則")
    ap.add_argument("--memory", action="append", default=[], help="角色記得的關於你的事（可以給好幾次）")
    ap.add_argument("--scene", help="情境，例如「現在是深夜」")
    ap.add_argument("--thinking", action="store_true", help="開啟思考通道（模型有訓練 thinking 時）")
    ap.add_argument("--show-thinking", action="store_true", help="把思考內容也印出來")
    ap.add_argument("--adult", action="store_true", help="成人內容模式（chat template 的「成人內容：開」；限成年使用者）")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=None, help="上下文上限（預設 ONNX 2048、PyTorch 依模型設定）")
    ap.add_argument("--device", default=None, help="PyTorch：cuda／cpu（預設自動）")
    ap.add_argument("--threads", type=int, default=2, help="ONNX Runtime 執行緒數")
    ap.add_argument("--no-spin", action="store_true", help="ONNX Runtime 執行緒在節點之間睡眠（省 CPU；RK3399 上 decode 慢約 11%%）")
    ap.add_argument("--tokenizer", default=None, help="tokenizer 資料夾（預設自動尋找）")
    ap.add_argument("--stats", action="store_true", help="每句之後印出 token 數與速度")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    from nslm.datagen.personas import NAGATO_SAKURA
    from nslm.paths import repo_path
    from nslm.runtime import ChatSession, GenConfig, load_engine
    from nslm.runtime.service import memory_items, normalize_card

    if args.card:
        persona = normalize_card(json.loads(Path(args.card).read_text(encoding="utf-8")))
        if not persona:
            print(f"角色卡 {args.card} 沒有名稱（name）", file=sys.stderr)
            return 2
    else:
        persona = None if args.persona == "none" else NAGATO_SAKURA
    model_path = Path(args.model) if Path(args.model).exists() else repo_path(args.model)
    engine = load_engine(model_path, backend=args.backend, device=args.device, threads=args.threads, max_len=args.max_len,
                         spin=not args.no_spin)
    tok_dir = find_tokenizer(model_path if model_path.is_dir() else model_path.parent, args.tokenizer)
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    gen = GenConfig(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                    repetition_penalty=args.repetition_penalty, seed=args.seed)
    chat = ChatSession(engine, tok, persona=persona, user_nickname=args.user_name, system=args.system,
                       enable_thinking=args.thinking, gen=gen, enable_adult=args.adult)
    mem = memory_items(args.memory)

    def add_context() -> None:          # 記憶、情境放在對話最前面（和 SFT 資料一樣）；/reset 之後再放一次
        if mem:
            chat.add("memory", mem)
        if args.scene:
            chat.add("scene", args.scene)

    add_context()
    kind = type(engine).__name__.replace("Engine", "")
    print(f"[載入] {model_path}（{kind}，上下文上限 {engine.max_len}）；tokenizer：{tok_dir}", file=sys.stderr)

    def say(text: str) -> None:
        in_think = [False]

        def on_event(ev):
            if ev.type == "think_delta" and args.show_thinking:
                if not in_think[0]:
                    print("（思考）", end="", flush=True)
                    in_think[0] = True
                print(ev.data["text"], end="", flush=True)
            elif ev.type == "text_delta":
                if in_think[0]:
                    print("\n", end="")
                    in_think[0] = False
                print(ev.data["text"], end="", flush=True)

        t0, pos0 = time.perf_counter(), engine.pos
        res = chat.reply(text, on_event=on_event)
        print()
        if args.stats or res.errors:
            dt = time.perf_counter() - t0
            n = res.think_tokens + len(tok.encode(res.final_text, add_special_tokens=False))
            print(f"[{res.stop_reason}] 約 {n} token、{dt:.1f} 秒、上下文 {engine.pos}/{engine.max_len}"
                  + (f"、協定錯誤 {res.errors}" if res.errors else ""), file=sys.stderr)

    if args.prompt:
        say(args.prompt)
        return 0
    print("輸入訊息開始聊天；/reset 清空對話、/think 切換思考模式、/exit 離開。", file=sys.stderr)
    while True:
        try:
            text = input(f"{args.user_name}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/reset":
            chat.reset()
            add_context()
            print("[已清空對話]", file=sys.stderr)
            continue
        if text == "/think":
            chat.enable_thinking = not chat.enable_thinking
            print(f"[思考模式：{'開' if chat.enable_thinking else '關'}]", file=sys.stderr)
            continue
        print(f"{(chat.persona or {}).get('name', '模型')}> ", end="", flush=True)
        say(text)


if __name__ == "__main__":
    raise SystemExit(main())
