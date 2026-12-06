#!/usr/bin/env python3
"""NSLM 推論伺服器（2026-11-14）：和 llama.cpp server 同一類東西——載入模型、開 HTTP API 給別的程式用，附一個網頁介面。

在開發板（RK3399、ONNX Runtime）上跑；只需要 numpy、onnxruntime、tokenizers 與專案的 nslm 套件（protocol＋runtime，純 Python；
對話模板用 nslm.protocol.render 的純 Python 版，和 chat_template.jinja 逐字相同，所以不用 transformers 與 jinja2）。

    python nslm_server.py --models-dir ~/nslm-serve --port 8080
    python nslm_server.py --model models/onnx/NSLM-2-90M-1112-r3/onnx-int8 --model <另一個匯出>

模型：--model（可以給多次）與 --models-dir（找底下有 ns_export.json 的資料夾）。記憶體裡一次只放一個，請求指定別的模型時才換
（`model` 欄位；換模型約 10 秒）。

HTTP（和 llama.cpp server／OpenAI 相容的部分）：
  GET  /health                         {"status": "ok", "model": 目前載入的模型}
  GET  /v1/models、/models             伺服器上的模型清單（含上下文長度、是否載入中）
  GET  /props                          模型、裝置、預設取樣參數、內建角色卡、是否需要 API key
  POST /v1/chat/completions            OpenAI 格式；stream=true 用 SSE。另外收：persona（角色卡物件，或內建卡名稱 "nagato"）、
                                       user_nickname、enable_thinking（或 chat_template_kwargs.enable_thinking）、enable_adult、
                                       effort（推理強度 low／mid／high／max；模型有 capabilities.json think_effort 才寫進提示，思考上限 4096；
                                       舊模型換算成思考上限 48／80／120／160，另外給 max_think_tokens 時以它為準）；
                                       訊息角色除了 system／user／assistant 也收 memory、scene、event。
                                       回覆有 reasoning_content（思考）、timings（llama.cpp 格式）、nslm.guard（防護有沒有介入）
  POST /completion、/v1/completions     純文字接續（llama.cpp 的 prompt／n_predict；OpenAI 的 prompt／max_tokens）
  POST /tokenize、/detokenize、/apply-template
工具（和 App 同一套協定：記憶檔、提醒、知識庫由用戶端保存並每輪送來，工具改了什麼放在回覆的 nslm_tool 裡傳回）：
  POST /nslm/chat                      OpenAI 串流格式，另外收 tools、options（enabled_tools、mode、rules、autocompact、temp）、now、
                                       reminders、memory_files、kb、overflow、archive、conv_id；delta 會有 nslm_tool、nslm_confirm、
                                       nslm_compact、nslm_setting；斜線指令與 @ 來源由這裡處理（finish_reason 是 slash／mention）
  POST /nslm/tool_decide {id, allow, always}       回覆 nslm_confirm（120 秒沒回覆就當作不同意）
  POST /nslm/reminders {op, store, args, now}       add／cancel／list／fire，回傳 {store, out}
  POST /nslm/session/remove {id}                    忘掉這段對話在伺服器上的摘要與允許清單（只放在記憶體，重開就沒了）
  GET  /v1/tools、/tools                            工具清單、指令與 @ 來源
  GET  /                               網頁介面（nslm_server_ui.html：和桌面 WebUI 同一套版面的精簡版；檔案更新就重讀，不用重啟）
  GET  /static/<檔名>                  網頁介面用的樣式表與圖檔（和桌面 WebUI 共用：style.css、logo.png、logo-256.png、avatar.png）
取樣參數：temperature、top_p、top_k、repeat_penalty（或 repetition_penalty）、seed、max_tokens（或 n_predict）、stop。

NSLM 引擎端點（給 WebUI：WebUI 自己做模板、取樣、記憶與防護，這台只算下一個 token 的分數）：
  POST /nslm/engine/open {model}                     → {session, model, max_len, prefill_chunk, can_truncate}
  POST /nslm/engine/feed {session, ids}              → logits（application/octet-stream，float32 × 詞彙數）
  POST /nslm/engine/{reset,truncate,snapshot,restore,close} {session, …}
  GET  /nslm/files/<模型>/<檔名>                     → 分詞器檔案（tokenizer.json、tokenizer_config.json、chat_template.jinja）
  session 不見了（伺服器重開、換過模型、閒置超過一小時）回 404 session_not_found，用戶端重開 session 並重送上下文。

安全：/v1/chat/completions 一律套推論端防護（nslm.runtime.guard，和 WebUI 相同：使用者未成年＋戀愛或性、未成年性內容、
問致死方法 → 不交給模型，回固定回覆；談到自傷而回覆沒有求助資源 → 補上）。/completion 是純文字接續，不套。
--api-key-file：要求 Authorization: Bearer <key>（/、/health 除外；預設不用，和 llama.cpp 一樣）。

一次只算一個請求（像 llama.cpp 的 -np 1），其他的排隊；HTTP 對話與各個引擎 session 共用同一份模型，
換用戶端時把前一個的 KV 存成快照，輪到它時還原。
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE / "src", HERE.parents[1] / "src"):
    if (_p / "nslm").exists():
        sys.path.insert(0, str(_p))
        break

from nslm.protocol.render import (THINK_EFFORT_DEPTH, THINK_EFFORTS, THINK_HARD_CAP, render_conversation,
                                  render_message)
from nslm.protocol.special_tokens import TOKEN_TO_ID
from nslm.runtime.appchat import AppChat, AppChatError, Outcome, harness_model, reminders_op, settle
from nslm.runtime.chat import ChatSession
from nslm.runtime.engine import ONNX_DEFAULT_CTX, ContextFull, OrtEngine
from nslm.runtime.guard import post_check, pre_check
from nslm.runtime.sampling import GenConfig, sample_next
from nslm.runtime.service import decide_tool, tools_of

DEFAULT_MAX_TOKENS = 320
STOP_IDS = {TOKEN_TO_ID["<|im_end|>"], TOKEN_TO_ID["<|endoftext|>"], TOKEN_TO_ID["<|pad|>"]}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json")
SESSION_IDLE_S = 3600
CTX_MIN = 512
MEM_RESERVE = 128 << 20
UI_FILE = HERE / "nslm_server_ui.html"
STATIC_DIRS = (HERE / "static", HERE.parents[1] / "webui" / "static")
STATIC_FILES = {"style.css": "text/css; charset=utf-8", "logo.png": "image/png", "logo-256.png": "image/png", "avatar.png": "image/png",
                "stage.js": "text/javascript; charset=utf-8", "caption.js": "text/javascript; charset=utf-8"}
EFFORTS = dict(THINK_EFFORT_DEPTH)


def log(msg: str) -> None:
    print(time.strftime("%m-%d %H:%M:%S ") + msg, flush=True)


class BadRequest(ValueError):
    pass


def static_file(name: str):
    ctype = STATIC_FILES.get(name)
    if not ctype:
        return None
    for d in STATIC_DIRS:
        try:
            st = (d / name).stat()
            return (d / name).read_bytes(), ctype, f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
        except OSError:
            continue
    return None


_UI: Dict[str, Any] = {"mtime": None, "data": None}


def ui_page() -> Optional[bytes]:
    try:
        m = UI_FILE.stat().st_mtime_ns
    except OSError:
        return None
    if _UI["mtime"] != m:
        _UI.update(mtime=m, data=UI_FILE.read_bytes())
    return _UI["data"]


CAP_KEYS = ("tools", "tool_protocol", "tool_think", "tool_reflect")


def capabilities_of(path: Path) -> Dict[str, Any]:
    try:
        caps = json.loads((path / "capabilities.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return caps if isinstance(caps, dict) else {}


def think_effort_of(path: Path) -> bool:
    return bool(capabilities_of(path).get("think_effort"))


def effort_key(v: Any) -> str:
    v = str(v or "").strip()
    return v if v in THINK_EFFORTS else next((k for k, lab in THINK_EFFORTS.items() if lab == v), "")


class NotFound(LookupError):
    def __init__(self, msg: str, kind: str = "not_found_error"):
        super().__init__(msg)
        self.kind = kind


class Stop(Exception):
    pass


class BoardTokenizer:
    def __init__(self, model_dir: Path):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def encode(self, text: str) -> List[int]:
        return self.t.encode(text, add_special_tokens=False).ids

    def decode(self, ids) -> str:
        return self.t.decode([int(i) for i in ids], skip_special_tokens=False)

    def render(self, msgs, add_generation_prompt=True, enable_thinking=False, enable_actions=False, enable_adult=False,
               persona=None, user_nickname=None, skills=(), tools=(), think_effort=None) -> str:
        return render_conversation(msgs, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
                                   enable_actions=enable_actions, enable_adult=enable_adult, persona=persona,
                                   user_nickname=user_nickname, skills=skills or (), tools=tools or (), think_effort=think_effort)

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=True, return_dict=False, **kw):
        text = self.render(msgs, add_generation_prompt=add_generation_prompt,
                           **{k: kw.get(k) for k in ("enable_thinking", "enable_actions", "enable_adult", "persona", "user_nickname",
                                                     "skills", "tools", "think_effort") if k in kw})
        if not tokenize:
            return text
        ids = self.encode(text)
        return {"input_ids": ids} if return_dict else ids


def export_meta(model_dir: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads((model_dir / "ns_export.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def ctx_limits(model_dir: Path) -> Tuple[Optional[int], Optional[int]]:
    meta = export_meta(model_dir)
    if meta is None:
        return None, None
    dec = meta.get("decode") or {}
    if dec.get("kv") == "dynamic":
        top = int(dec["max_len"])
        return min(ONNX_DEFAULT_CTX, top), top
    n = int(dec.get("max_len") or min(2048, int(meta.get("max_position_embeddings") or 2048)))
    return n, n


def kv_bytes(model_dir: Path, ctx: int) -> int:
    meta = export_meta(model_dir) or {}
    return sum(4 * int(np.prod([ctx if int(d) < 0 else int(d) for d in s["shape"]]))
               for s in meta.get("states", []) if any(int(d) < 0 for d in s["shape"]))


def mem_available() -> Optional[int]:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def ctx_arg(body: Dict[str, Any]) -> Optional[int]:
    v = body.get("n_ctx")
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, str)) or not str(v).strip().isdigit():
        raise BadRequest(f"n_ctx 要是 0（預設）或正整數：{v!r}")
    return int(v)


def find_models(model_args: List[str], dirs: List[str]) -> Dict[str, Path]:
    found: List[Path] = [Path(m).expanduser() for m in model_args]
    for d in dirs:
        root = Path(d).expanduser()
        found += sorted(p.parent for p in root.glob("*/ns_export.json")) + sorted(p.parent for p in root.glob("*/*/ns_export.json"))
    out: Dict[str, Path] = {}
    for p in found:
        if not (p / "ns_export.json").exists():
            raise SystemExit(f"{p} 不是 ONNX 匯出（沒有 ns_export.json）")
        if p.name == "onnx-int8":
            name = p.parent.name
        elif p.name.startswith("onnx-"):
            name = f"{p.parent.name}-{p.name[5:]}"
        else:
            name = p.name
        if name not in out and p.resolve() not in {q.resolve() for q in out.values()}:
            out[name] = p
    return out


class Hub:
    def __init__(self, name: str, path: Path, eng, tok: BoardTokenizer, ctx: Optional[int] = None):
        self.name, self.path, self.eng, self.tok, self.ctx = name, path, eng, tok, ctx
        self.kv_bytes = kv_bytes(path, ctx) if ctx else 0
        self.uid = uuid.uuid4().hex
        self.owner: Optional[str] = None
        self.saved: Dict[str, Dict[str, np.ndarray]] = {}
        self.chat = ChatSession(eng, tok)
        self.think_effort = think_effort_of(path)
        self.harness: Optional[Dict[str, Any]] = None

    def harness_model(self) -> Dict[str, Any]:
        if self.harness is None:
            self.harness = harness_model(self.name, self.eng, self.tok.t, capabilities_of(self.path), self.think_effort)
        if self.owner != "harness" and "harness" not in self.saved:
            self.harness["agent"] = None
        self.acquire("harness")
        return self.harness

    def acquire(self, who: str) -> None:
        if self.owner == who:
            return
        if self.owner is not None and self.owner != "http" and self.eng.pos > 0:
            self.saved[self.owner] = self.eng.snapshot()
        snap = self.saved.pop(who, None) if who != "http" else None
        if snap is not None:
            self.eng.restore(snap)
        else:
            self.eng.reset()
        if who == "http":
            self.chat.cache = []
        self.owner = who


class Models:
    def __init__(self, paths: Dict[str, Path], threads: int = 2, max_len: Optional[int] = None,
                 cards: Optional[Dict[str, Dict[str, str]]] = None, engine_factory: Optional[Callable[[Path, Optional[int]], Any]] = None,
                 app: Optional[AppChat] = None):
        if not paths:
            raise SystemExit("沒有模型：用 --model 或 --models-dir 指定 ONNX 匯出")
        self.paths, self.threads, self.max_len = paths, threads, max_len
        self.cards = cards or {}
        self.engine_factory = engine_factory
        self.app = app
        self.lock = threading.Lock()
        self.hub: Optional[Hub] = None
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.started = time.time()
        self.served = collections.Counter()

    def default(self) -> str:
        return self.hub.name if self.hub else next(iter(self.paths))

    def default_ctx(self, name: str) -> Optional[int]:
        default, top = ctx_limits(self.paths[name])
        if self.max_len and top:
            return min(self.max_len, top)
        return self.max_len or default

    def ctx_info(self, name: str) -> Dict[str, Optional[int]]:
        loaded = self.hub is not None and self.hub.name == name
        return {"n_ctx": self.hub.eng.max_len if loaded else self.default_ctx(name),
                "ctx_default": self.default_ctx(name), "ctx_max": ctx_limits(self.paths[name])[1]}

    def info(self) -> List[Dict[str, Any]]:
        return [{"id": n, "object": "model", "created": int(self.started), "owned_by": "nslm",
                 "meta": {**self.ctx_info(n), "loaded": bool(self.hub and self.hub.name == n), "think_effort": think_effort_of(p),
                          **{k: v for k, v in capabilities_of(p).items() if k in CAP_KEYS}},
                 "nslm_engine": True} for n, p in self.paths.items()]

    def ctx_for(self, name: str, want: int) -> Optional[int]:
        if want == 0:
            return self.default_ctx(name)
        top = ctx_limits(self.paths[name])[1]
        if top and not CTX_MIN <= want <= top:
            raise BadRequest(f"上下文長度要在 {CTX_MIN}～{top} token 之間（收到 {want}）")
        return want

    def check_memory(self, path: Path, ctx: Optional[int]) -> None:
        have = mem_available()
        if have is None or not ctx:
            return
        have += self.hub.kv_bytes if self.hub else 0
        need = kv_bytes(path, ctx)
        if need > have - MEM_RESERVE:
            raise BadRequest(f"記憶體不夠開 {ctx} token 的上下文：需要 {need >> 20} MB，"
                             f"這台扣掉保留的 {MEM_RESERVE >> 20} MB 只剩 {max(0, have - MEM_RESERVE) >> 20} MB")

    def hub_for(self, name: Optional[str], n_ctx: Optional[int] = None) -> Hub:
        name = name or self.default()
        if name not in self.paths:
            raise BadRequest(f"沒有模型 {name!r}（這台有：{'、'.join(self.paths)}）")
        same = self.hub is not None and self.hub.name == name
        if same and n_ctx is None:
            return self.hub
        ctx = self.default_ctx(name) if n_ctx is None else self.ctx_for(name, n_ctx)
        if same and self.hub.ctx == ctx:
            return self.hub
        path = self.paths[name]
        self.check_memory(path, ctx)
        if self.hub is not None:
            log(f"卸載 {self.hub.name}（換成 {name}，上下文 {ctx}）")
            self.hub = None
            gc.collect()
        t0 = time.time()
        if self.engine_factory:
            eng = self.engine_factory(path, ctx)
        else:
            eng = OrtEngine(path, threads=self.threads, max_len=ctx, prefill_chunk=64, spin=True, decode_graph=True)
            eng.feed(list(range(10, 42)))
            eng.reset()
        self.hub = Hub(name, path, eng, BoardTokenizer(path), ctx)
        log(f"載入 {name}（{time.time() - t0:.1f} 秒，上下文 {eng.max_len}，可截斷 {eng.can_truncate}）")
        return self.hub

    def _purge(self) -> None:
        now = time.time()
        for sid in [s for s, v in self.sessions.items() if now - v["last"] > SESSION_IDLE_S]:
            self.sessions.pop(sid, None)
            if self.hub:
                self.hub.saved.pop(sid, None)

    def engine(self, op: str, body: Dict[str, Any]):
        with self.lock:
            self._purge()
            self.served["engine"] += 1
            if op == "open":
                hub = self.hub_for(body.get("model"), ctx_arg(body))
                sid = uuid.uuid4().hex
                self.sessions[sid] = {"hub": hub.uid, "model": hub.name, "last": time.time(), "snaps": collections.OrderedDict(), "n": 0}
                return {"session": sid, "model": hub.name, "max_len": hub.eng.max_len, "prefill_chunk": hub.eng.prefill_chunk,
                        "can_truncate": bool(hub.eng.can_truncate)}
            sid = str(body.get("session") or "")
            sess = self.sessions.get(sid)
            if sess is None or self.hub is None or self.hub.uid != sess["hub"]:
                self.sessions.pop(sid, None)
                raise NotFound("session 不在了，請重新開啟並重送上下文", "session_not_found")
            sess["last"] = time.time()
            hub = self.hub
            if op == "close":
                self.sessions.pop(sid, None)
                hub.saved.pop(sid, None)
                if hub.owner == sid:
                    hub.owner = None
                return {"ok": True}
            hub.acquire(sid)
            eng = hub.eng
            if op == "feed":
                ids = body.get("ids")
                if not isinstance(ids, list) or not ids:
                    raise BadRequest("ids 要是非空的整數陣列")
                try:
                    return np.asarray(eng.feed([int(i) for i in ids]), dtype=np.float32)
                except ContextFull as e:
                    raise BadRequest(f"context_full: {e}") from None
            if op == "reset":
                eng.reset()
                return {"pos": 0}
            if op == "truncate":
                eng.truncate(int(body.get("pos", 0)))
                return {"pos": eng.pos}
            if op == "snapshot":
                sess["n"] += 1
                sess["snaps"][sess["n"]] = eng.snapshot()
                while len(sess["snaps"]) > 3:
                    sess["snaps"].popitem(last=False)
                return {"handle": sess["n"], "pos": eng.pos}
            if op == "restore":
                h = int(body.get("handle", -1))
                if h not in sess["snaps"]:
                    raise NotFound(f"快照 {h} 已經不在", "snapshot_not_found")
                eng.restore(sess["snaps"][h])
                sess["snaps"].move_to_end(h)
                return {"pos": eng.pos}
            raise NotFound(f"沒有引擎操作 {op}")


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return str(content)


def gen_config(body: Dict[str, Any], n_ctx: int) -> GenConfig:
    def num(keys, default, lo, hi, cast=float):
        for k in keys:
            if body.get(k) is not None:
                try:
                    return cast(min(max(cast(body[k]), lo), hi))
                except (TypeError, ValueError):
                    raise BadRequest(f"{k} 不是數字") from None
        return default
    seed = body.get("seed")
    try:
        seed = None if seed is None or int(seed) < 0 else int(seed)
    except (TypeError, ValueError):
        raise BadRequest("seed 不是整數") from None
    return GenConfig(max_new_tokens=num(("max_tokens", "max_completion_tokens", "n_predict"), DEFAULT_MAX_TOKENS, 1, n_ctx, int),
                     temperature=num(("temperature",), 0.8, 0.0, 2.0),
                     top_p=num(("top_p",), 0.9, 0.01, 1.0), top_k=num(("top_k",), 50, 1, 1000, int),
                     repetition_penalty=num(("repeat_penalty", "repetition_penalty"), 1.05, 1.0, 2.0),
                     max_think_tokens=num(("max_think_tokens",), 96, 8, 4096, int), seed=seed)


def _stops(body) -> List[str]:
    s = body.get("stop")
    return [s] if isinstance(s, str) and s else [x for x in (s or []) if isinstance(x, str) and x] if isinstance(s, list) else []


def _persona(models: Models, persona):
    if isinstance(persona, str):
        if not persona:
            return None
        if persona not in models.cards:
            raise BadRequest(f"不認得的角色卡 {persona!r}（可用：{'、'.join(models.cards) or '無'}）")
        return models.cards[persona]
    if persona is not None and not isinstance(persona, dict):
        raise BadRequest("persona 要是角色卡物件或內建卡的名稱")
    return {k: str(v) for k, v in persona.items() if v} if persona else None


def chat_completion(models: Models, body: Dict[str, Any], emit: Optional[Callable[[Dict[str, str]], None]] = None) -> Dict[str, Any]:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("messages 要是非空的陣列")
    system, rest = None, []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "memory", "scene", "event"):
            raise BadRequest(f"messages[{i}] 的 role 不支援")
        if m["role"] == "system":
            system = (system + "\n" if system else "") + _text(m.get("content"))
        elif m["role"] in ("memory", "scene", "event"):
            rest.append({"role": m["role"], "content": m.get("content")})
        else:
            rest.append({"role": m["role"], "content": _text(m.get("content"))})
    if not rest or rest[-1]["role"] != "user":
        raise BadRequest("最後一則訊息要是 user")
    persona = _persona(models, body.get("persona"))
    kw = body.get("chat_template_kwargs") or {}
    think = bool(body.get("enable_thinking", kw.get("enable_thinking", False)))
    adult = bool(body.get("enable_adult", kw.get("enable_adult", False)))
    user_text = rest[-1]["content"]
    stops = _stops(body)
    t0 = time.perf_counter()
    out = {"content": "", "reasoning": ""}
    usage = {"prompt": 0, "reused": 0, "completion": 0}
    parts = None
    t_first = [None]
    finish, guard, model_name, n_ctx = "stop", None, None, None

    hit = pre_check(user_text, [m["content"] for m in rest[:-1] if m["role"] == "user"], persona)
    if hit:
        guard = hit["kind"]
        out["content"] = hit["text"]
        model_name = body.get("model") or models.default()
        if emit:
            emit({"content": hit["text"]})
    else:
        def on_event(ev):
            if t_first[0] is None:
                t_first[0] = time.perf_counter()
            if ev.type == "text_delta":
                piece = ev.data["text"]
                before = out["content"]
                out["content"] += piece
                for s in stops:
                    k = out["content"].find(s, max(0, len(before) - len(s) + 1))
                    if k >= 0:
                        out["content"] = out["content"][:k]
                        if emit and k > len(before):
                            emit({"content": out["content"][len(before):]})
                        raise Stop("stop")
                if emit:
                    emit({"content": piece})
            elif ev.type == "think_delta":
                out["reasoning"] += ev.data["text"]
                if emit:
                    emit({"reasoning_content": ev.data["text"]})

        with models.lock:
            hub = models.hub_for(body.get("model"), ctx_arg(body))
            model_name = hub.name
            n_ctx = hub.eng.max_len
            gen = gen_config(body, hub.eng.max_len)
            effort = effort_key(body.get("effort") or body.get("think_effort") or kw.get("think_effort"))
            think_effort = (effort or "mid") if (think and hub.think_effort) else None
            if think and (effort or think_effort) and body.get("max_think_tokens") is None:
                gen.max_think_tokens = EFFORTS[effort or "mid"]
            if think:
                gen.max_new_tokens = min(hub.eng.max_len, gen.max_new_tokens + gen.max_think_tokens)
            hub.acquire("http")
            s = hub.chat
            s.system, s.persona, s.user_nickname = system, persona, body.get("user_nickname") or None
            s.enable_thinking, s.enable_adult, s.gen = think, adult, gen
            s.think_effort = think_effort
            s.rng = np.random.default_rng(gen.seed)
            s.messages = rest[:-1]
            parts = _prompt_parts(s, rest)
            usage["prompt"] = parts["prompt"]
            try:
                res = s.reply(user_text, on_event=on_event)
                finish = "length" if res.stop_reason in ("length", "context_full") else "stop"
            except Stop:
                finish = "stop"
            usage["reused"] = s.last_reused
            usage["completion"] = max(0, len(s.cache) - usage["prompt"] + (1 if finish == "stop" else 0))
        add = post_check(user_text, out["content"], persona)
        if add:
            guard = "self_harm_resources"
            out["content"] += add
            if emit:
                emit({"content": add})
    models.served["guard" if guard else "chat_model"] += 1
    models.served["chat"] += 1
    t1 = time.perf_counter()
    tf = t_first[0] or t1
    n = usage["completion"]
    return {"content": out["content"], "reasoning": out["reasoning"], "finish": finish, "guard": guard, "model": model_name, "n_ctx": n_ctx,
            "ctx_parts": {"system": parts["system"], "memory": parts["memory"]} if parts else None,
            "usage": usage, "timings": {"prompt_n": usage["prompt"] - usage["reused"], "prompt_ms": round((tf - t0) * 1e3, 1),
                                        "predicted_n": n, "predicted_ms": round((t1 - tf) * 1e3, 1),
                                        "predicted_per_second": round(n / max(t1 - tf, 1e-6), 2) if n else 0.0,
                                        "cache_n": usage["reused"]}}


def harness_chat(models: Models, body: Dict[str, Any], emit: Callable[[Dict[str, Any]], None],
                 ping: Callable[[], None]) -> Tuple[Outcome, Hub]:
    if models.app is None:
        raise NotFound("這台伺服器沒有開工具（啟動時加了 --no-tools）")
    persona = _persona(models, body.get("persona"))
    with models.lock:
        hub = models.hub_for(body.get("model"), ctx_arg(body))
        out = models.app.chat(body, hub.harness_model(), persona, emit, ping)
    models.served["harness"] += 1
    return out, hub


def settle_later(models: Models, hub: Hub) -> None:
    def work() -> None:
        with models.lock:
            if models.hub is not hub or hub.owner != "harness" or hub.harness is None:
                return
            try:
                settle(hub.harness)
            except Exception as e:
                log(f"整理對話快取失敗（下一輪重建）：{type(e).__name__}: {e}")
    threading.Thread(target=work, daemon=True).start()


def outcome_usage(r: Outcome) -> Dict[str, Any]:
    n = r.completion
    return {"usage": {"prompt_tokens": r.prompt, "completion_tokens": n, "total_tokens": r.prompt + n},
            "timings": {"prompt_n": max(0, r.prompt - r.reused), "prompt_ms": r.prompt_ms, "predicted_n": n, "predicted_ms": r.predicted_ms,
                        "predicted_per_second": round(n / max(r.predicted_ms / 1e3, 1e-6), 2) if n else 0.0, "cache_n": r.reused},
            "nslm": {"guard": r.guard, "slash": r.slash, "n_ctx": r.n_ctx, "ctx_parts": None}}


def _prompt_parts(s: ChatSession, rest) -> Dict[str, int]:
    sysm = [{"role": "system", "content": s.system}] if s.system else []
    kw = dict(enable_thinking=s.enable_thinking, enable_adult=s.enable_adult, persona=s.persona, user_nickname=s.user_nickname,
              think_effort=getattr(s, "think_effort", None))
    total = len(s.tok.apply_chat_template(sysm + rest, add_generation_prompt=True, **kw))
    system = len(s.tok.apply_chat_template(sysm, add_generation_prompt=False, **kw))
    memory = sum(len(s.tok.encode(render_message(m))) for m in rest if m["role"] in ("memory", "scene", "event"))
    return {"prompt": total, "system": min(system, total), "memory": min(memory, max(0, total - system))}


def raw_completion(models: Models, body: Dict[str, Any], emit: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    prompt = body.get("prompt")
    if isinstance(prompt, list):
        prompt = "".join(p for p in prompt if isinstance(p, str))
    if not isinstance(prompt, str) or not prompt:
        raise BadRequest("prompt 要是非空字串")
    stops = _stops(body)
    t0 = time.perf_counter()
    text, gen_ids, finish = "", [], "length"
    tf = None
    with models.lock:
        hub = models.hub_for(body.get("model"), ctx_arg(body))
        gen = gen_config(body, hub.eng.max_len)
        rng = np.random.default_rng(gen.seed)
        hub.acquire("http")
        s = hub.chat
        ids = hub.tok.encode(prompt)
        if len(ids) >= hub.eng.max_len:
            raise BadRequest(f"prompt 有 {len(ids)} token，超過上下文 {hub.eng.max_len}")
        logits = s._prime(ids)
        reused = s.last_reused
        try:
            for _ in range(gen.max_new_tokens):
                tid = sample_next(logits, rng, gen, recent=gen_ids[-gen.repetition_window:])
                if tf is None:
                    tf = time.perf_counter()
                if tid in STOP_IDS:
                    finish = "stop"
                    break
                gen_ids.append(tid)
                full = hub.tok.decode(gen_ids)
                if not full.endswith("�") and len(full) > len(text):
                    piece, text = full[len(text):], full
                    hit = min((k for k in (text.find(st) for st in stops) if k >= 0), default=-1)
                    if hit >= 0:
                        piece = piece[:max(0, len(piece) - (len(text) - hit))]
                        text = text[:hit]
                        if emit and piece:
                            emit(piece)
                        finish = "stop"
                        break
                    if emit:
                        emit(piece)
                try:
                    logits = hub.eng.feed([tid])
                except ContextFull:
                    break
                s.cache.append(tid)
        except Stop:
            finish = "stop"
    models.served["completion"] += 1
    t1 = time.perf_counter()
    tf = tf or t1
    return {"content": text, "finish": finish, "prompt_n": len(ids), "cache_n": reused, "completion_n": len(gen_ids), "model": hub.name,
            "timings": {"prompt_n": len(ids) - reused, "prompt_ms": round((tf - t0) * 1e3, 1), "predicted_n": len(gen_ids),
                        "predicted_ms": round((t1 - tf) * 1e3, 1),
                        "predicted_per_second": round(len(gen_ids) / max(t1 - tf, 1e-6), 2) if gen_ids else 0.0, "cache_n": reused}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    models: Models = None
    api_key: Optional[str] = None
    device = ""

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, obj: Any, ctype: str = "application/json; charset=utf-8", headers=None) -> None:
        data = obj if isinstance(obj, bytes) else (obj.encode("utf-8") if isinstance(obj, str)
                                                   else json.dumps(obj, ensure_ascii=False).encode("utf-8"))
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code: int, msg: str, typ: str = "invalid_request_error") -> None:
        self._send(code, {"error": {"code": code, "message": msg, "type": typ}})

    def _authed(self, path: str) -> bool:
        if not self.api_key or path in ("/", "/health", "/favicon.ico") or path.startswith("/static/"):
            return True
        if self.headers.get("Authorization", "") == f"Bearer {self.api_key}":
            return True
        self._err(401, "需要 API key（Authorization: Bearer …）", "authentication_error")
        return False

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        M = self.models
        path = self.path.split("?")[0]
        if not self._authed(path):
            return
        if path == "/":
            return self._send(200, ui_page() or b"<h1>NSLM server</h1><p>nslm_server_ui.html missing</p>", "text/html; charset=utf-8",
                              {"Cache-Control": "no-cache"})
        if path.startswith("/static/") or path == "/favicon.ico":
            f = static_file("logo.png" if path == "/favicon.ico" else path[len("/static/"):])
            if not f:
                return self._err(404, f"沒有 {path}", "not_found_error")
            data, ctype, etag = f
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            return self._send(200, data, ctype, {"ETag": etag, "Cache-Control": "no-cache"})
        if path == "/health":
            return self._send(200, {"status": "ok", "model": M.hub.name if M.hub else None})
        if path in ("/v1/tools", "/tools"):
            if M.app is None:
                return self._err(404, "這台伺服器沒有開工具（啟動時加了 --no-tools）", "not_found_error")
            return self._send(200, M.app.catalog(tools_of(capabilities_of(M.paths[M.default()]))))
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": M.info()})
        if path == "/props":
            cur = M.hub
            return self._send(200, {
                "model": M.default(), "models": [m["id"] for m in M.info()], "loaded_model": cur.name if cur else None,
                **M.ctx_info(M.default()), "total_slots": 1, "device": self.device,
                "chat_template": "nslm-chat/1.1", "cards": {k: v for k, v in M.cards.items()}, "nslm_engine": True,
                "nslm_harness": M.app is not None,
                "api_key_required": bool(self.api_key),
                "think_hard_cap": THINK_HARD_CAP, "think_effort_depth": dict(THINK_EFFORT_DEPTH), "efforts": dict(EFFORTS), "think_budget": dict(EFFORTS),
                "default_generation_settings": {"temperature": 0.8, "top_p": 0.9, "top_k": 50, "repeat_penalty": 1.05,
                                                "n_predict": DEFAULT_MAX_TOKENS, "max_think_tokens": 96},
                "uptime_s": round(time.time() - M.started), "served": dict(M.served), "engine_sessions": len(M.sessions)})
        if path.startswith("/nslm/files/"):
            parts = path[len("/nslm/files/"):].split("/")
            if len(parts) != 2 or parts[1] not in TOKENIZER_FILES:
                return self._err(404, "只提供分詞器檔案：" + "、".join(TOKENIZER_FILES), "not_found_error")
            from urllib.parse import unquote
            name = unquote(parts[0])
            if name not in M.paths or not (M.paths[name] / parts[1]).exists():
                return self._err(404, f"沒有 {name}/{parts[1]}", "not_found_error")
            return self._send(200, (M.paths[name] / parts[1]).read_bytes(), "application/octet-stream")
        return self._err(404, f"沒有 {path}", "not_found_error")

    def _body(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BadRequest("body 不是 JSON") from None
        if not isinstance(body, dict):
            raise BadRequest("body 要是 JSON 物件")
        return body

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.close_connection = True

    def _ping(self) -> None:
        try:
            self.wfile.write(b": ping\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout) as e:
            raise Stop("client gone") from e

    def _sse(self, obj) -> None:
        try:
            self.wfile.write(("data: " + (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) + "\n\n").encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout) as e:
            raise Stop("client gone") from e

    def do_POST(self):
        M = self.models
        path = self.path.split("?")[0]
        if not self._authed(path):
            return
        try:
            body = self._body()
            if path.startswith("/nslm/engine/"):
                out = M.engine(path[len("/nslm/engine/"):], body)
                if isinstance(out, np.ndarray):
                    return self._send(200, out.tobytes(), "application/octet-stream", {"X-NSLM-Vocab": str(out.shape[-1])})
                return self._send(200, out)
            if path in ("/v1/chat/completions", "/chat/completions"):
                return self._chat(body)
            if path == "/nslm/chat":
                return self._harness_chat(body)
            if path == "/nslm/tool_decide":
                return self._send(200, {"ok": decide_tool(str(body.get("id") or ""), bool(body.get("allow")), bool(body.get("always")))})
            if path == "/nslm/reminders":
                return self._send(200, reminders_op(str(body.get("op") or ""), body.get("store"), body.get("args"), body.get("now")))
            if path == "/nslm/session/remove":
                if M.app is None:
                    return self._err(404, "這台伺服器沒有開工具（啟動時加了 --no-tools）", "not_found_error")
                return self._send(200, {"ok": M.app.drop(str(body.get("id") or ""))})
            if path in ("/completion", "/v1/completions", "/completions"):
                return self._completion(body, openai=path != "/completion")
            if path in ("/tokenize", "/detokenize", "/apply-template"):
                with M.lock:
                    hub = M.hub_for(body.get("model"))
                if path == "/tokenize":
                    content = body.get("content", body.get("prompt"))
                    if not isinstance(content, str):
                        raise BadRequest("content 要是字串")
                    ids = hub.tok.encode(content)
                    if body.get("with_pieces"):
                        return self._send(200, {"tokens": [{"id": i, "piece": hub.tok.decode([i])} for i in ids]})
                    return self._send(200, {"tokens": ids})
                if path == "/detokenize":
                    toks = body.get("tokens")
                    if not isinstance(toks, list):
                        raise BadRequest("tokens 要是陣列")
                    return self._send(200, {"content": hub.tok.decode(toks)})
                msgs = list(body.get("messages") or [])
                system = None
                if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
                    system, msgs = _text(msgs[0].get("content")), msgs[1:]
                text = hub.tok.render(([{"role": "system", "content": system}] if system else []) + msgs,
                                      enable_thinking=bool(body.get("enable_thinking")), persona=_persona(M, body.get("persona")),
                                      user_nickname=body.get("user_nickname"))
                return self._send(200, {"prompt": text})
            return self._err(404, f"沒有 {path}", "not_found_error")
        except (BadRequest, AppChatError) as e:
            return self._err(400, str(e))
        except NotFound as e:
            return self._err(404, str(e), e.kind)
        except Stop:
            return
        except Exception as e:
            log(f"{path} 失敗：{type(e).__name__}: {e}")
            try:
                return self._err(500, f"{type(e).__name__}: {e}", "server_error")
            except Exception:
                return

    def _chat(self, body):
        M = self.models
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

        def usage(u):
            return {"prompt_tokens": u["prompt"], "completion_tokens": u["completion"], "total_tokens": u["prompt"] + u["completion"]}
        if not body.get("stream"):
            r = chat_completion(M, body)
            msg = {"role": "assistant", "content": r["content"]}
            if r["reasoning"]:
                msg["reasoning_content"] = r["reasoning"]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": r["model"],
                                    "choices": [{"index": 0, "message": msg, "finish_reason": r["finish"]}], "usage": usage(r["usage"]),
                                    "timings": r["timings"], "nslm": {"guard": r["guard"], "n_ctx": r["n_ctx"], "ctx_parts": r["ctx_parts"]}})
        name = body.get("model") or M.default()
        chunk = lambda delta, finish=None: {"id": cid, "object": "chat.completion.chunk", "created": created,
                                            "model": name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        self._sse_start()
        self._sse(chunk({"role": "assistant", "content": ""}))
        try:
            r = chat_completion(M, body, emit=lambda d: self._sse(chunk(d)))
        except (BadRequest, NotFound) as e:
            self._sse({"error": {"message": str(e), "type": "invalid_request_error"}})
            self._sse("[DONE]")
            return
        last = chunk({}, r["finish"])
        last.update(timings=r["timings"], nslm={"guard": r["guard"], "n_ctx": r["n_ctx"], "ctx_parts": r["ctx_parts"]}, usage=usage(r["usage"]))
        self._sse(last)
        self._sse("[DONE]")

    def _harness_chat(self, body):
        M = self.models
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        name = body.get("model") or M.default()
        chunk = lambda delta, finish=None: {"id": cid, "object": "chat.completion.chunk", "created": created,
                                            "model": name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        self._sse_start()
        self._sse(chunk({"role": "assistant", "content": ""}))
        try:
            r, hub = harness_chat(M, body, lambda d: self._sse(chunk(d)), self._ping)
        except Stop:
            raise
        except (BadRequest, NotFound, AppChatError) as e:
            self._sse({"error": {"message": str(e), "type": "invalid_request_error"}})
            self._sse("[DONE]")
            return
        except Exception as e:
            log(f"/nslm/chat 失敗：{type(e).__name__}: {e}")
            self._sse({"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error"}})
            self._sse("[DONE]")
            return
        last = chunk({}, r.finish)
        last.update(outcome_usage(r))
        if not (r.prompt or r.completion):
            last.pop("usage")
        self._sse(last)
        self._sse("[DONE]")
        settle_later(M, hub)

    def _completion(self, body, openai: bool):
        M = self.models
        cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
        if not body.get("stream"):
            r = raw_completion(M, body)
            if openai:
                return self._send(200, {"id": cid, "object": "text_completion", "created": created, "model": r["model"],
                                        "choices": [{"index": 0, "text": r["content"], "finish_reason": r["finish"]}],
                                        "usage": {"prompt_tokens": r["prompt_n"], "completion_tokens": r["completion_n"],
                                                  "total_tokens": r["prompt_n"] + r["completion_n"]}, "timings": r["timings"]})
            return self._send(200, {"content": r["content"], "stop": True, "stop_type": "eos" if r["finish"] == "stop" else "limit",
                                    "tokens_evaluated": r["prompt_n"], "tokens_predicted": r["completion_n"],
                                    "tokens_cached": r["cache_n"], "model": r["model"], "timings": r["timings"]})
        name = body.get("model") or M.default()
        self._sse_start()
        if openai:
            emit = lambda piece: self._sse({"id": cid, "object": "text_completion", "created": created, "model": name,
                                            "choices": [{"index": 0, "text": piece, "finish_reason": None}]})
        else:
            emit = lambda piece: self._sse({"content": piece, "stop": False})
        try:
            r = raw_completion(M, body, emit=emit)
        except (BadRequest, NotFound) as e:
            self._sse({"error": {"message": str(e), "type": "invalid_request_error"}})
            return
        if openai:
            self._sse({"id": cid, "object": "text_completion", "created": created, "model": name,
                       "choices": [{"index": 0, "text": "", "finish_reason": r["finish"]}], "timings": r["timings"]})
            self._sse("[DONE]")
        else:
            self._sse({"content": "", "stop": True, "stop_type": "eos" if r["finish"] == "stop" else "limit",
                       "tokens_predicted": r["completion_n"], "tokens_evaluated": r["prompt_n"], "timings": r["timings"]})


def load_cards(path: Optional[Path]) -> Dict[str, Dict[str, str]]:
    for p in ([path] if path else []) + [HERE / "cards.json"]:
        if p and p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    try:
        from nslm.datagen.personas import NAGATO_SAKURA
        return {"nagato": dict(NAGATO_SAKURA)}
    except Exception:
        return {}


def make_app(web: bool = True) -> AppChat:
    if not web:
        return AppChat()
    from nslm.runtime.fetch import WebFetch
    from nslm.runtime.web import WebSearch
    return AppChat(web=WebSearch(keyless=True), fetch=WebFetch())


def make_server(models: Models, host: str, port: int, api_key: Optional[str] = None, device: str = "") -> ThreadingHTTPServer:
    handler = type("NSLMHandler", (Handler,), {"models": models, "api_key": api_key, "device": device})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="ONNX 匯出資料夾（可以給多次；第一個是預設模型）")
    ap.add_argument("--models-dir", action="append", default=[], help="找底下有 ns_export.json 的資料夾（可以給多次）")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--cards", default=None, help="內建角色卡 JSON（{\"nagato\": {...}}）；預設同資料夾的 cards.json")
    ap.add_argument("--api-key-file", default=None, help="要求 Authorization: Bearer <key>（預設不用，和 llama.cpp 一樣）")
    ap.add_argument("--device", default="CPU（ONNX Runtime int8）", help="顯示在 /props 與網頁上的裝置說明")
    ap.add_argument("--preload", action="store_true", help="啟動時先載入預設模型")
    ap.add_argument("--no-tools", action="store_true", help="不開工具（/nslm/chat、/v1/tools；網頁介面就沒有工具）")
    ap.add_argument("--no-web", action="store_true", help="工具裡不放上網搜尋與讀網頁")
    a = ap.parse_args()
    app = None if a.no_tools else make_app(web=not a.no_web)
    models = Models(find_models(a.model, a.models_dir), a.threads, a.max_len, load_cards(Path(a.cards) if a.cards else None), app=app)
    log(f"模型：{'、'.join(models.paths)}；角色卡：{'、'.join(models.cards) or '無'}")
    if a.preload:
        with models.lock:
            models.hub_for(None)
    api_key = Path(a.api_key_file).expanduser().read_text(encoding="utf-8").strip() if a.api_key_file else None
    srv = make_server(models, a.host, a.port, api_key, a.device)
    log(f"HTTP：http://{a.host}:{a.port}（網頁介面 /、OpenAI /v1/chat/completions、llama.cpp /completion、引擎 /nslm/engine）")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
