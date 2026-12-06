#!/usr/bin/env python3
"""長門櫻 NSLM-2 網頁聊天介面（Flask）。核心邏輯在 nslm.runtime.service，這裡只有路由。

    python webui/app.py                                   # 自動找 models/NSLM-2-*，開 http://127.0.0.1:7860
    python webui/app.py --model models/NSLM-2-90M-1112-r2      # 只載入指定的模型
    python webui/app.py --host 0.0.0.0                    # 讓區網其他裝置也能連（只在信任的區網這樣做）

API（前端 static/app.js 用）：
  GET  /api/info              模型清單、內建角色卡、預設參數
  GET  /api/cards             伺服器上存的角色卡（webui/cards/*.yaml，NSLM 角色卡 v2；舊的 .json 也讀）
  POST /api/cards             {"id", "card"} 儲存角色卡（card 是 v2；v1 六欄也收，會轉成 v2）
  POST /api/cards/preview     {"card"} 不儲存，回傳模型實際看到的六欄與檢查結果
  POST /api/cards/import      {"text"} 匯入 YAML／JSON（v2、v1、SillyTavern 角色卡）並儲存
  GET  /api/cards/<id>/export 下載 YAML
  DELETE /api/cards/<id>      刪除角色卡
  POST /api/unload            手動釋放 GPU（模型閒置太久也會自動釋放，見 --idle-unload）
  GET/POST /api/memory、DELETE /api/memory/<id>、POST /api/memory/clear   記憶庫（檔案卡＋筆記；見 nslm.runtime.memdb）
  DELETE /api/memory/file/<title>                                         刪掉一個記憶檔（見 nslm.runtime.memfiles）
  POST /api/context           和 /api/chat 一樣的內容（message 可以空），回傳上下文用量 {system, memory, chat, total, max}
  POST /api/chat              串流回覆（NDJSON：{"t": "think"|"text", "d"}、{"t": "done", "text", "stats"}、{"t": "error", "msg"}）
                              瀏覽器中斷連線（按停止）就停止生成。
                              {"event": "提醒時間到了：…"}（沒有 message）：應用程式的事件，交給學過提醒工具的模型用自己的話說；
                              模型沒學過或沒開工具模式時回 {"fallback": true}，介面改念固定的一句
  GET  /api/reminders         提醒清單 {"store"}（存在 webui/cache/reminders.json；工具模式下模型呼叫的 remind_* 用同一份）
  POST /api/reminders         {"op": "add"|"cancel"|"list"|"fire", "args": {...}, "now": "YYYY-MM-DD HH:MM"} → {"store", "out"}
                              （fire 的每一項多一個 line：事件訊息用的「11/25（三）09:00 開週會」）
  GET  /api/downloads         可以下載的模型（apps/nslm-app/crates/nslm-core/data/models.json 裡的 safetensors；有 llama.cpp 時加上 GGUF）與下載進度
  POST /api/downloads/<id>    開始下載（續傳、逐檔比對 SHA-256；safetensors 放 models/<id>/，GGUF 放 models/<模型>/gguf/）
  DELETE /api/downloads/<id>  取消下載（已下載的部分留著，下次接著來）
  GET  /stage/<路徑>           通話舞台的模型檔（Live2D、3D、three.js）：apps/nslm-app/stage-assets/（用 apps/nslm-app/scripts/stage-assets.mjs 準備；
                              沒有就 404，通話時舞台改用頭像）
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from nslm import cards as C
from nslm.datagen.personas import NAGATO_SAKURA
from nslm.runtime.lore import nagato_lore
from nslm.runtime.memdb import MemoryDB
from nslm.runtime import reminders as R
from nslm.runtime.agent import get_agent, turn_now, turn_thinking
from nslm.runtime.guard import post_check, pre_check
from nslm.runtime import harness
from nslm.runtime.downloads import Downloads, DownloadError, entry_format
from nslm.runtime.sessions import SessionStore
from nslm.runtime.tools import GREEN, ERR_READONLY, default_registry
from nslm.runtime.service import (EFFORTS, GEN_LOCK, CardStore, ChatRequest, ModelRegistry, context_usage,
                                  NeedConfirm, card_entry, gen_config, memory_items, probe_server,
                                  stream_reply)

app = Flask(__name__, static_folder=None)
REG: ModelRegistry = None
DL: Downloads = None
MANIFEST = ROOT / "apps" / "nslm-app" / "crates" / "nslm-core" / "data" / "models.json"
MEM: MemoryDB = None
CARDS: CardStore = None
MAX_NEW = 320
DEVICE = ""
STAGE_DIR = ROOT / "apps" / "nslm-app" / "stage-assets"
REM_FILE: Path = HERE / "cache" / "reminders.json"
REM_LOCK = threading.Lock()
REMS = R.ReminderStore()
SESS = SessionStore(None)


def load_reminders() -> None:
    global REMS
    try:
        REMS = R.ReminderStore.from_json(json.loads(REM_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        REMS = R.ReminderStore()


def save_reminders() -> None:
    REM_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = REM_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(REMS.to_json(), ensure_ascii=False), encoding="utf-8")
    tmp.replace(REM_FILE)
BUILTIN = [{**card_entry(cid, v2, builtin=True), **({"avatar": "static/avatar.png"} if cid == "nagato_sakura" else {})}
           for cid, v2 in C.builtin_cards()]
BUILTIN_V2 = {e["id"]: e["v2"] for e in BUILTIN}


@app.get("/")
def index():
    return send_from_directory(HERE / "static", "index.html", max_age=0)


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(HERE / "static", name, max_age=3600)


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(HERE / "static", "logo.png", max_age=86400)


@app.get("/api/health")
def health():
    idle = int(time.time() - REG.last_used)
    return jsonify({"ok": True, "models": list(REG.models), "loaded": list(REG.loaded), "idle_seconds": idle,
                    "idle_unload": REG.idle_unload, "events": REG.events[-8:], "device": REG.device_label()})


@app.post("/api/unload")
def unload():
    with GEN_LOCK:
        REG.unload(reason="手動釋放")
    return jsonify({"ok": True, "loaded": list(REG.loaded)})


def device_label() -> str:
    try:
        import torch
        if torch.cuda.is_available() and REG.device != "cpu":
            return "本機 GPU · " + torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
    except Exception:
        pass
    return "CPU"


@app.get("/api/info")
def info():
    from nslm.protocol.render import THINK_EFFORT_DEPTH, THINK_HARD_CAP
    models = REG.info()
    for m in models:
        m["tools"] = list(REG.tools_of(m["name"]))
    return jsonify({"models": models, "builtin_cards": BUILTIN, "max_new_tokens": MAX_NEW, "efforts": EFFORTS,
                    "think_hard_cap": THINK_HARD_CAP, "think_effort_depth": THINK_EFFORT_DEPTH, "think_budget": THINK_EFFORT_DEPTH,
                    "device": REG.device_label() or "還沒載入模型", "devices": REG.devices(), "remotes": REG.remote_servers(),
                    "defaults": {"temperature": 0.8, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.05,
                                 "max_new_tokens": MAX_NEW, "history_turns": 12}})


@app.get("/api/downloads")
def downloads():
    try:
        return jsonify({"models": DL.listing(gguf=REG.llama_dir is not None), "gguf": REG.llama_dir is not None})
    except DownloadError as e:
        return jsonify({"models": [], "error": str(e)})


@app.post("/api/downloads/<mid>")
def download_start(mid):
    try:
        DL.start(mid)
    except DownloadError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True})


@app.delete("/api/downloads/<mid>")
def download_cancel(mid):
    return jsonify({"ok": DL.cancel(mid)})


def downloaded(entry, dest: Path) -> None:
    if entry_format(entry) == "safetensors":
        REG.add_local(entry["id"], dest)


@app.get("/api/devices")
def devices():
    return jsonify({"devices": REG.devices(), "loaded": REG.device_label()})


@app.get("/api/remotes")
def remotes_list():
    return jsonify({"servers": REG.remote_servers(), "models": [m for m in REG.info() if m["kind"] == "remote"]})


@app.post("/api/remotes/test")
def remotes_test():
    d = request.get_json(silent=True) or {}
    return jsonify(probe_server(str(d.get("url") or ""), str(d.get("api_key") or "") or None))


@app.post("/api/remotes")
def remotes_save():
    d = request.get_json(silent=True) or {}
    url, key = str(d.get("url") or "").strip(), str(d.get("api_key") or "").strip()
    sid = str(d.get("id") or "") or None
    if sid and not key and d.get("keep_key", True):
        key = (REG.remotes.get(sid) or {}).get("api_key") or ""
    st = probe_server(url, key or None)
    if not st["ok"]:
        return jsonify({"error": st["error"], "probe": st}), 400
    s = REG.remotes.upsert(str(d.get("name") or "").strip()[:40], url, key or None, sid)
    REG.refresh_remotes(s["id"])
    return jsonify({"server": next(x for x in REG.remote_servers() if x["id"] == s["id"]), "models": REG.info()})


@app.post("/api/remotes/refresh")
def remotes_refresh():
    REG.refresh_remotes()
    return jsonify({"servers": REG.remote_servers(), "models": REG.info()})


@app.delete("/api/remotes/<sid>")
def remotes_delete(sid):
    with GEN_LOCK:
        REG.forget_remote(sid)
    return jsonify({"deleted": REG.remotes.delete(sid), "models": REG.info()})


@app.get("/api/cards")
def list_cards():
    return jsonify(CARDS.list())


@app.post("/api/cards")
def save_card():
    d = request.get_json(silent=True) or {}
    card = d.get("card") if isinstance(d.get("card"), dict) else {}
    if str(d.get("id") or "") in BUILTIN_V2:
        return jsonify({"error": "內建角色卡不能直接修改，請先複製成新角色卡"}), 400
    try:
        cid = CARDS.save(str(d.get("id") or ""), card)
    except C.CardError as e:
        return jsonify({"error": f"角色卡有錯：{e}"}), 400
    return jsonify({"id": cid, **card_entry(cid, CARDS.get(cid))})


@app.post("/api/cards/preview")
def preview_card():
    d = request.get_json(silent=True) or {}
    card = C.normalize(d.get("card") if isinstance(d.get("card"), dict) else {})
    return jsonify(card_entry(str(d.get("id") or ""), card))


@app.post("/api/cards/import")
def import_card():
    d = request.get_json(silent=True) or {}
    try:
        card = C.normalize(C.parse_text(str(d.get("text") or "")))
        cid = CARDS.save("", card)
    except Exception as e:
        return jsonify({"error": f"匯入失敗：{e}"}), 400
    return jsonify({"id": cid, **card_entry(cid, CARDS.get(cid))})


@app.get("/api/cards/<cid>/export")
def export_card(cid):
    v2 = BUILTIN_V2.get(cid) or CARDS.get(cid)
    if not v2:
        return jsonify({"error": "找不到角色卡"}), 404
    return Response(C.to_yaml(v2), mimetype="text/yaml; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(cid)}.nslm-card.yaml"})


@app.delete("/api/cards/<cid>")
def delete_card(cid):
    return jsonify({"deleted": CARDS.delete(cid)})


def memory_files_view() -> list:
    if MEMFILES is None:
        return []
    return [{"title": t, "body": MEMFILES.body(t) or ""} for t in MEMFILES.titles()]


@app.get("/api/memory")
def memory_view():
    return jsonify({**MEM.view(), "files": memory_files_view()})


@app.delete("/api/memory/file/<path:title>")
def memory_file_forget(title):
    if MEMFILES is None:
        return jsonify({"forgot": False})
    return jsonify({"forgot": MEMFILES.delete(title).startswith("已刪除")})


@app.post("/api/memory")
def memory_add():
    d = request.get_json(silent=True) or {}
    text = str(d.get("text") or "").strip()
    if not text:
        return jsonify({"error": "記憶是空的"}), 400
    n = MEM.add_note(text, source="使用者新增")
    if n is None:
        return jsonify({"error": "這則記憶已經有了，或含有敏感資料（密碼、證號、卡號、電話不記）"}), 400
    return jsonify({"ok": True, "id": n.id})


@app.delete("/api/memory/<mid>")
def memory_forget(mid):
    if mid.startswith("mf") and MEMFILES is not None:
        return jsonify({"forgot": MEMFILES.undo(mid)})
    return jsonify({"forgot": MEM.forget(mid)})


@app.post("/api/memory/clear")
def memory_clear():
    MEM.clear()
    return jsonify({"ok": True})


@app.post("/api/context")
def context():
    req = ChatRequest.from_json(request.get_json(silent=True) or {})
    attach_memory(req, touch=False)
    name = REG.resolve(req.model)
    return jsonify(context_usage(REG.tokenizer(name), req, REG.max_len(name)))


def attach_memory(req: ChatRequest, touch: bool = True) -> None:
    lore = []
    if req.lore and req.card and req.card.get("name") == NAGATO_SAKURA["name"]:
        lore = nagato_lore().items(req.message, 2)
    elif req.lore and req.card:
        v2 = BUILTIN_V2.get(req.card_id) or (CARDS.get(req.card_id) if req.card_id else None)
        if v2 and v2.get("name") == req.card.get("name"):
            lore = C.CardLore(v2).items(req.message, 2)
    if req.temp or MEM is None:
        req.recall = memory_items(lore) if lore else []
        return
    facts = [{"source": f.source, "time": f.valid_from[:10], "text": f.text} for f in MEM.current_facts()]
    notes = [] if req.tools else [{"source": n.source, "time": n.time[:10], "text": n.text} for n in MEM.search(req.message, 3, touch=touch)]
    req.memory = memory_items(facts + [{"source": m["source"], "time": m["time"], "text": m["text"]} for m in req.memory])
    req.recall = memory_items(notes + lore)
    if MEMFILES is not None and req.tools:
        req.memory_index = MEMFILES.index_text()


@app.get("/stage/<path:name>")
def stage_file(name: str):
    if not (STAGE_DIR / "manifest.json").is_file():
        return jsonify({"error": "沒有通話舞台的模型檔"}), 404
    return send_from_directory(STAGE_DIR, name)


def _now(text) -> "R._dt.datetime":
    t = R.parse_when(str(text or ""))
    return t or R._dt.datetime.now().replace(second=0, microsecond=0)


@app.get("/api/reminders")
def reminders_get():
    with REM_LOCK:
        return jsonify({"store": REMS.to_json()})


@app.post("/api/reminders")
def reminders_op():
    d = request.get_json(silent=True) or {}
    op, args, now = d.get("op"), d.get("args") or {}, _now(d.get("now"))
    with REM_LOCK:
        if op == "add":
            out = REMS.add(args.get("text"), args.get("when"), args.get("repeat"), now)
        elif op == "cancel":
            out = REMS.cancel(args.get("id"))
        elif op == "list":
            out = REMS.list_text()
        elif op == "fire":
            out = [dict(f, line=R.Reminder(**f).line()) for f in REMS.fire(now)]
        else:
            return jsonify({"error": f"不認得的操作：{op}"}), 400
        if op != "list":
            save_reminders()
        return jsonify({"store": REMS.to_json(), "out": out})


class _EventStop(Exception):
    cancel = True


def event_turn(req: ChatRequest, text: str):
    name = REG.resolve(req.model) if (REG.models or REG.remote_models) else ""
    if not (req.tools and name and "remind_add" in REG.tools_of(name)):
        return jsonify({"fallback": True})
    attach_memory(req, touch=False)
    stop, events = threading.Event(), queue.Queue()

    def work() -> None:
        try:
            hit = pre_check(text, [m["content"] for m in req.history if m["role"] == "user"], req.card)
            if hit:
                events.put({"t": "text", "d": hit["text"]})
                events.put({"t": "done", "text": hit["text"], "stats": {"tokens": 0, "stop": "guard", "guard": hit["kind"], "event": True}})
                return
            with GEN_LOCK:
                try:
                    model = REG.get(req.model, device=req.device or None, allow_low_vram=req.allow_low_vram, ctx=req.ctx)
                except Exception:
                    events.put({"t": "fallback"})
                    return
                req.mode = "readonly"
                registry = build_registry(req)
                registry.mode = "readonly"
                registry.take_log()
                registry.begin_turn("")
                g = gen_config(req.gen, MAX_NEW)
                from nslm.protocol.render import think_budget
                g.max_think_tokens = think_budget(req.think_effort)
                t0, first = time.perf_counter(), [0.0]

                def on_event(ev) -> None:
                    if stop.is_set():
                        raise _EventStop()
                    if not first[0] and ev.type in ("think_delta", "text_delta"):
                        first[0] = time.perf_counter()
                    if ev.type == "think_delta":
                        events.put({"t": "think", "d": ev.data["text"]})
                    elif ev.type == "text_delta":
                        events.put({"t": "text", "d": ev.data["text"]})
                    elif ev.type == "tool_call":
                        events.put({"t": "tool_start", "name": ev.data.get("name"), "args": ev.data.get("args") or {}})
                    elif ev.type == "tool_result":
                        rec = registry.log[-1] if registry.log else None
                        events.put({"t": "tool", "name": ev.data.get("name"), "label": rec.label if rec else "",
                                    "risk": rec.risk if rec else "", "args": rec.args if rec else {},
                                    "result": str(ev.data.get("result", ""))[:200], "undo": rec.undo if rec else None})

                ag, fresh = get_agent(model, req, registry, g, True)
                sess = ag.session
                if not sess.tools:
                    events.put({"t": "fallback"})
                    return
                try:
                    now = turn_now(model, req, True, list(registry.tools))
                    if now:
                        sess.add("scene", now, volatile=True)
                    sess.add("event", text)
                    rep_ = sess.reply(None, thinking=turn_thinking(model, req, True), tools=True, on_event=on_event)
                    res = rep_.result
                except BaseException:
                    model["agent"] = None
                    raise
                add = post_check(text, res.final_text, req.card)
                if add:
                    events.put({"t": "text", "d": add})
                REG.last_used = time.time()
                t1 = time.perf_counter()
                events.put({"t": "done", "text": res.final_text + (add or ""), "stats": {
                    "tokens": res.gen_tokens, "think_tokens": res.think_tokens, "seconds": round(t1 - t0, 2),
                    "ttft": round((first[0] or t1) - t0, 2), "tps": round((rep_.stats or {}).get("tok_s") or 0.0, 1),
                    "stop": res.stop_reason, "model": model["name"],
                    "ctx": [(rep_.stats or {}).get("context_tokens", 0), sess.engine.max_len],
                    "engine": "session", "rebuilt": fresh, "event": True, "guard_post": bool(add),
                    "tools": [{"name": r.name, "label": r.label, "risk": r.risk, "undo": r.undo} for r in registry.take_log()]}})
                try:
                    sess.idle()
                except Exception:
                    model["agent"] = None
        except _EventStop:
            pass
        except Exception as e:
            events.put({"t": "error", "msg": f"生成失敗：{type(e).__name__}：{e}"})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def gen():
        try:
            while True:
                ev = events.get()
                if ev is None:
                    return
                if ev.get("t") == "tool" and str(ev.get("name", "")).startswith("remind_"):
                    with REM_LOCK:
                        save_reminders()
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        except GeneratorExit:
            stop.set()
            raise

    return Response(stream_with_context(gen()), mimetype="application/x-ndjson; charset=utf-8",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


KB_DIR = HERE / "kb"
_KB_CACHE: dict = {}
WEB = None
FETCH = None
MEMFILES = None
PC_DEVICE: list = []


def knowledge_base(req: ChatRequest):
    from nslm.runtime.kb import KnowledgeBase
    card = req.card or {}
    stamp = max((f.stat().st_mtime for f in KB_DIR.glob("*") if f.is_file()), default=0.0) if KB_DIR.is_dir() else 0.0
    key = (req.card_id or card.get("name") or "", stamp)
    if key not in _KB_CACHE:
        kb = KnowledgeBase()
        if card.get("name") == NAGATO_SAKURA["name"]:
            for c in nagato_lore().chunks:
                kb.add_lore([{"keys": [c.section], "text": c.text}], title=c.section)
        else:
            v2 = BUILTIN_V2.get(req.card_id) or (CARDS.get(req.card_id) if (req.card_id and CARDS is not None) else None)
            if v2 and v2.get("name") == card.get("name"):
                kb.add_lore(v2.get("lore") or [])
        kb.add_dir(KB_DIR)
        _KB_CACHE.clear()
        _KB_CACHE[key] = kb
    return _KB_CACHE[key]


def web_search():
    global WEB
    if WEB is None:
        import os
        from nslm.runtime.web import WebSearch
        from nslm.runtime.browser_search import HeadlessBrowser, find_browser
        exe = find_browser() if os.environ.get("NSLM_WEB_BROWSER") != "0" else None
        WEB = WebSearch(searx=os.environ.get("NSLM_SEARX_URL") or None,
                        brave_key=os.environ.get("NSLM_BRAVE_KEY") or os.environ.get("BRAVE_API_KEY") or None,
                        keyless=os.environ.get("NSLM_WEB_KEYLESS") != "0",
                        browser=HeadlessBrowser(exe, HERE / "cache" / "browser-profile") if exe else None)
    return WEB


def web_fetch():
    global FETCH
    if FETCH is None:
        from nslm.runtime.fetch import WebFetch
        FETCH = WebFetch()
    return FETCH


def pc_device():
    return PC_DEVICE[0] if PC_DEVICE else None


def build_registry(req: ChatRequest, conv=None):
    return default_registry(None if req.temp else MEM, reminders=REMS, kb=knowledge_base(req), web=web_search(), fetch=web_fetch(),
                            memfiles=None if req.temp else MEMFILES, device=pc_device())


def turn_model_specs(req: ChatRequest, registry) -> list:
    if not req.tools or not (REG.models or REG.remote_models):
        return []
    try:
        name = REG.resolve(req.model)
    except Exception:
        return []
    ver = REG.tool_protocol_of(name)["tool_protocol"]
    return registry.exposed(REG.tools_of(name), ver, req.enabled_tools, req.mode) if ver >= 2 else []


def turn_max_len(req: ChatRequest) -> int:
    try:
        return int(REG.max_len(REG.resolve(req.model)) or 0)
    except Exception:
        return 0


@app.get("/api/tools")
def tools_catalog():
    from nslm.runtime import slash
    reg = default_registry(MEM, reminders=R.ReminderStore(), kb=knowledge_base(ChatRequest.from_json({})), web=web_search(), fetch=web_fetch(),
                           memfiles=MEMFILES, device=pc_device())
    name = str(request.args.get("model") or "")
    trained = []
    if REG is not None and (REG.models or REG.remote_models):
        try:
            name = REG.resolve(name)
            trained = list(REG.tools_of(name))
        except Exception:
            trained = []
    from nslm.runtime import mention
    cat = reg.catalog()
    return jsonify({"tools": cat, "trained": trained, "model": name,
                    "commands": [{"name": n, "desc": d, "aliases": [a for a, x in slash.HARNESS_ALIASES if x == n]} for n, d in slash.HARNESS],
                    "mentions": mention.catalog(reg, None, reg.kb.titles() if reg.kb is not None else [])})


@app.post("/api/tool_confirm")
def tool_confirm():
    from nslm.runtime.service import decide_tool
    body = request.get_json(silent=True) or {}
    return jsonify({"ok": decide_tool(str(body.get("id") or ""), bool(body.get("allow")), bool(body.get("always")))})


@app.get("/api/sessions")
def sessions_list():
    return jsonify({"sessions": SESS.list()})


@app.get("/api/session/<cid>")
def session_state(cid):
    conv = harness.Conversation(SESS, cid)
    return jsonify({"id": conv.id, "compact": conv.compact, "allow": sorted(conv.allow)})


@app.post("/api/session/<cid>")
def session_op(cid):
    d = request.get_json(silent=True) or {}
    op = d.get("op")
    if op == "fork":
        return jsonify({"ok": SESS.fork(cid, str(d.get("to") or ""))})
    conv = harness.Conversation(SESS, cid)
    if op == "clear_compact":
        conv.compact = {}
    elif op == "clear_allow":
        conv.allow = set()
    else:
        return jsonify({"error": f"不認得的操作：{op}"}), 400
    conv.save()
    return jsonify({"ok": True, "compact": conv.compact, "allow": sorted(conv.allow)})


@app.get("/api/session/<cid>/export")
def session_export(cid):
    return Response(SESS.export(cid), mimetype="application/x-ndjson; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(cid)}.jsonl"})


@app.delete("/api/session/<cid>")
def session_delete(cid):
    return jsonify({"deleted": SESS.delete(cid)})


def _direct_response(text: str, kind: str, events=(), tools=()):
    out = list(events) + [{"t": "text", "d": text},
                          {"t": "done", "text": text, "recalled": 0,
                           "stats": {"tokens": 0, "stop": "slash", "direct": True, "slash": kind, "tools": list(tools)}}]
    return Response("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in out),
                    mimetype="application/x-ndjson; charset=utf-8", headers={"Cache-Control": "no-cache"})


def route_slash(req: ChatRequest, reg, conv, pre=()):
    from nslm.runtime import slash
    if not (req.message or "").lstrip().startswith(("/", "／")):
        return None
    mspecs = turn_model_specs(req, reg)
    rt = slash.route(req.message, reg.specs(req.enabled_tools), list(reg.tools), mspecs, (), req.tools)
    if rt is None:
        return None
    if rt.kind in ("force", "call"):
        harness.apply_route(req, rt, mspecs)
        return None
    if rt.kind == "harness":
        text, events = harness.command(rt.name, rt.rest, req, conv, turn_max_len(req))
        conv.log("command", text=req.message, reply=text)
        return _direct_response(text, "harness", list(pre) + events)
    if rt.kind != "direct":
        return _direct_response(rt.text, rt.kind, pre)
    tool = reg.tools[rt.name]
    if req.mode == "readonly" and tool.risk != GREEN:
        return _direct_response(ERR_READONLY, "error", pre)
    reg.urls.add_text(req.message)
    text = reg.run(rt.name, rt.args, direct=True)
    rec = reg.log[-1] if reg.log else None
    conv.save()
    if rt.name.startswith("remind_"):
        with REM_LOCK:
            save_reminders()
    events = list(pre) + [{"t": "tool", "name": rt.name, "label": rec.label if rec else "", "risk": rec.risk if rec else "", "args": rt.args,
                           "result": text[:200], "undo": rec.undo if rec else None, "direct": True}]
    if MEM is not None and not req.temp:
        MEM.log("slash", name=rt.name, args=rt.args, result=text)
    conv.log("command", text=req.message, reply=text)
    tools = [{"name": r.name, "label": r.label, "risk": r.risk, "undo": r.undo} for r in reg.take_log()]
    return _direct_response(text, "call", events, tools)


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    req = ChatRequest.from_json(body)
    event = str(body.get("event") or "").strip()[:300]
    if event and not req.message:
        return event_turn(req, event)
    if not req.message:
        return jsonify({"error": "訊息是空的"}), 400
    from nslm.runtime import slash
    from nslm.runtime.service import prepare_turn
    conv = harness.Conversation(SESS, req.conv_id, req.temp)
    registry = build_registry(req, conv)
    had_summary = bool(conv.compact)
    harness.attach(req, registry, conv)
    pre = [{"t": "compact", "reset": True}] if (had_summary and not conv.compact) else []
    for m in req.history:
        if m["role"] == "user" and m["content"][:1] in "/／":
            m["content"] = slash.canonical(m["content"], list(registry.tools))
    direct = route_slash(req, registry, conv, pre)
    if direct is not None:
        return direct
    attach_memory(req)
    problem = prepare_turn(req, registry)
    if problem:
        events = [{"t": "text", "d": problem},
                  {"t": "done", "text": problem, "recalled": 0, "stats": {"tokens": 0, "stop": "mention", "direct": True, "tools": []}}]
        return Response("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
                        mimetype="application/x-ndjson; charset=utf-8", headers={"Cache-Control": "no-cache"})
    stop = threading.Event()

    def after(reply: str) -> None:
        if req.temp or MEM is None:
            return
        MEM.log("turn", user=req.message, reply=reply, recalled=[m["text"] for m in req.recall])
        if req.auto_memory:
            added = MEM.learn(req.message)
            if added["facts"] or added["notes"]:
                print(f"[記憶] 記住 {len(added['facts'])} 項事實、{len(added['notes'])} 則筆記", flush=True)

    def gen():
        reply = None
        try:
            for ev in pre:
                yield json.dumps(ev, ensure_ascii=False) + "\n"
            if not req.tools:
                for rec in registry.take_log():
                    if rec.by_user:
                        yield json.dumps({"t": "tool", "name": rec.name, "label": rec.label, "risk": rec.risk, "args": rec.args,
                                          "result": rec.result[:200], "undo": None, "by_user": True}, ensure_ascii=False) + "\n"
            for ev in stream_reply(REG, req, stop, default_max=MAX_NEW, tools=registry if req.tools else None, conv=conv):
                if ev.get("t") == "tool" and str(ev.get("name", "")).startswith("remind_"):
                    with REM_LOCK:
                        save_reminders()
                if ev.get("t") == "done":
                    reply = ev.get("text", "")
                    ev = dict(ev, recalled=len(req.recall))
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        except GeneratorExit:
            stop.set()
            raise
        finally:
            if reply is not None:
                threading.Thread(target=after, args=(reply,), daemon=True).start()

    return Response(stream_with_context(gen()), mimetype="application/x-ndjson; charset=utf-8",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main() -> int:
    global REG, DL, CARDS, MAX_NEW, DEVICE, MEM, MEMFILES
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="*", default=[], help="模型（訓練輸出資料夾或 checkpoint）；不給就自動找 models/NSLM-2-*")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default=None, help="cuda／cpu（預設自動）")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--cards", default=str(HERE / "cards"), help="角色卡資料夾")
    ap.add_argument("--memory", default=str(HERE / "memory"), help="記憶庫資料夾（memory.json、ledger.jsonl）")
    ap.add_argument("--no-preload", action="store_true", help="啟動時不先載入第一個模型")
    ap.add_argument("--idle-unload", type=float, default=15, help="閒置幾分鐘後自動釋放 GPU（0＝不釋放）")
    ap.add_argument("--reminders-file", default=str(HERE / "cache" / "reminders.json"), help="提醒清單（個人資料：放在不進版控的 webui/cache/）")
    ap.add_argument("--sessions", default=str(HERE / "cache" / "sessions"),
                    help="每段對話在執行端的狀態與紀錄（摘要、JSONL；個人資料：放在不進版控的 webui/cache/）")
    ap.add_argument("--remotes-file", default=str(HERE / "remotes.json"),
                    help="遠端伺服器清單（在設定 › 推理裝置與遠端 裡新增，會寫進這個檔；個人設定，不要放進公開的版本）")
    ap.add_argument("--llama-dir", default=os.environ.get("NSLM_LLAMA_DIR") or None,
                    help="llama.cpp（nslm-llama）DLL 的資料夾，有了才能用內顯；預設找環境變數 NSLM_LLAMA_DIR、webui/llama/、"
                         "apps/nslm-app/target/llama/dist/")
    a = ap.parse_args()
    MAX_NEW = a.max_new_tokens
    from nslm.runtime.gguf_engine import shim_dir
    llama_dir = shim_dir([a.llama_dir, HERE / "llama", ROOT / "apps" / "nslm-app" / "target" / "llama" / "dist"])
    REG = ModelRegistry(ROOT, a.model, a.device, idle_unload=a.idle_unload * 60, remotes_file=Path(a.remotes_file),
                        cache_dir=HERE / "cache", llama_dir=llama_dir)
    DL = Downloads(ROOT / "models", MANIFEST, downloaded)
    CARDS = CardStore(Path(a.cards))
    MEM = MemoryDB(Path(a.memory))
    from nslm.runtime.memfiles import MemoryFiles
    MEMFILES = MemoryFiles(Path(a.memory) / "files")
    from nslm.runtime.pcdevice import local_device
    PC_DEVICE[:] = [local_device()]
    global REM_FILE, SESS
    REM_FILE = Path(a.reminders_file)
    SESS = SessionStore(Path(a.sessions))
    load_reminders()
    DEVICE = device_label()
    if not REG.models and not REG.remotes.servers:
        print("本機沒有模型（models/NSLM-2-*），也還沒設定遠端伺服器：開網頁後到 設定 › 推理裝置與遠端 新增伺服器", flush=True)
    print("[模型] 本機：" + ("、".join(REG.models) or "沒有") + (f"；遠端伺服器 {len(REG.remotes.servers)} 台" if REG.remotes.servers else ""),
          flush=True)
    if not a.no_preload and REG.models:
        try:
            with GEN_LOCK:
                m = REG.get(next(iter(REG.models)))
            print(f"[載入] {m['name']}（{type(m['engine']).__name__}，上下文 {m['engine'].max_len}）", flush=True)
        except NeedConfirm as e:
            print(f"[載入] 先不載入：{e.info.get('msg')}", flush=True)
        except Exception as e:
            print(f"[載入] 先不載入：{e}", flush=True)
    print(f"[模型] 一次只放一個模型在 GPU；閒置 {a.idle_unload:g} 分鐘自動釋放" if a.idle_unload else "[模型] 不自動釋放", flush=True)
    print(f"[WebUI] http://{a.host}:{a.port}", flush=True)
    app.run(host=a.host, port=a.port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
