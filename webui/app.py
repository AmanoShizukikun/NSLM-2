#!/usr/bin/env python3
"""長門櫻 NSLM-2 網頁聊天介面（Flask）。核心邏輯在 nslm.runtime.service，這裡只有路由。

    python webui/app.py                                   # 自動找 models/NSLM-2-*，開 http://127.0.0.1:7860
    python webui/app.py --model models/NSLM-2-90M-r2      # 只載入指定的模型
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
  POST /api/context           和 /api/chat 一樣的內容（message 可以空），回傳上下文用量 {system, memory, chat, total, max}
  POST /api/chat              串流回覆（NDJSON：{"t": "think"|"text", "d"}、{"t": "done", "text", "stats"}、{"t": "error", "msg"}）
                              瀏覽器中斷連線（按停止）就停止生成
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from nslm import cards as C  # noqa: E402
from nslm.datagen.personas import NAGATO_SAKURA  # noqa: E402
from nslm.runtime.lore import nagato_lore  # noqa: E402
from nslm.runtime.memdb import MemoryDB  # noqa: E402
from nslm.runtime.tools import default_registry  # noqa: E402
from nslm.runtime.service import (EFFORTS, GEN_LOCK, CardStore, ChatRequest, ModelRegistry, context_usage,  # noqa: E402
                                  NeedConfirm, card_entry, memory_items, probe_server, stream_reply)

app = Flask(__name__, static_folder=None)
REG: ModelRegistry = None   # type: ignore[assignment]
MEM: MemoryDB = None        # type: ignore[assignment]
CARDS: CardStore = None     # type: ignore[assignment]
MAX_NEW = 320
DEVICE = ""
# 內建角色卡：src/nslm/cards/*.yaml（長門櫻的編譯結果和訓練用的 NAGATO_SAKURA 相同，tests/test_cards.py 會檢查）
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
    """手動釋放 GPU（設定 › 關於與狀態）。正在生成時等生成結束。"""
    with GEN_LOCK:
        REG.unload(reason="手動釋放")
    return jsonify({"ok": True, "loaded": list(REG.loaded)})


def device_label() -> str:
    try:
        import torch
        if torch.cuda.is_available() and REG.device != "cpu":
            return "本機 GPU · " + torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
    except Exception:  # noqa: BLE001
        pass
    return "CPU"


@app.get("/api/info")
def info():
    from nslm.protocol.render import THINK_EFFORT_DEPTH, THINK_HARD_CAP
    return jsonify({"models": REG.info(), "builtin_cards": BUILTIN, "max_new_tokens": MAX_NEW, "efforts": EFFORTS,
                    "think_hard_cap": THINK_HARD_CAP, "think_effort_depth": THINK_EFFORT_DEPTH,
                    "device": REG.device_label() or "還沒載入模型", "devices": REG.devices(), "remotes": REG.remote_servers(),
                    "defaults": {"temperature": 0.8, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.05,
                                 "max_new_tokens": MAX_NEW, "history_turns": 12}})


@app.get("/api/devices")
def devices():
    return jsonify({"devices": REG.devices(), "loaded": REG.device_label()})


# ----------------------------------------------------------------------------- 遠端伺服器（使用者在設定裡輸入，存在 webui/remotes.json）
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
    if sid and not key and d.get("keep_key", True):           # 編輯時沒填 key：沿用原本的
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
    except Exception as e:  # noqa: BLE001  YAML／JSON 解析錯誤、驗證錯誤都回給使用者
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


@app.get("/api/memory")
def memory_view():
    return jsonify(MEM.view())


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
    return jsonify({"forgot": MEM.forget(mid)})


@app.post("/api/memory/clear")
def memory_clear():
    MEM.clear()
    return jsonify({"ok": True})


@app.post("/api/context")
def context():
    req = ChatRequest.from_json(request.get_json(silent=True) or {})
    attach_memory(req, touch=False)
    name = REG.resolve(req.model)          # 只用分詞器估算，不需要把模型載入 GPU
    return jsonify(context_usage(REG.tokenizer(name), req, REG.max_len(name)))


def attach_memory(req: ChatRequest, touch: bool = True) -> None:
    """記憶庫 → 這次請求：檔案卡（現在有效的事實）併進最前面的 memory（穩定，不破壞快取）；和這句話相關的筆記放在這一句前面。
    設定集（引擎 v2）：長門櫻卡、問到常夜界、神樹這類設定時，最相關的一兩段接在筆記後面（臨時對話也有：不涉及使用者資料）。
    工具模式下筆記不預先召回：由模型自己決定要不要 mem_search（和訓練資料一樣）。"""
    lore = []
    if req.lore and req.card and req.card.get("name") == NAGATO_SAKURA["name"]:
        lore = nagato_lore().items(req.message, 2)
    elif req.lore and req.card:                       # 其他角色卡：用那張卡自己的 lore（關鍵詞觸發）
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


@app.post("/api/chat")
def chat():
    req = ChatRequest.from_json(request.get_json(silent=True) or {})
    if not req.message:
        return jsonify({"error": "訊息是空的"}), 400
    attach_memory(req)
    stop = threading.Event()

    def after(reply: str) -> None:              # 影子工作：回覆送完才抽取、寫入、記帳，不影響首字延遲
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
            tools = default_registry(None if req.temp else MEM) if req.tools else None
            for ev in stream_reply(REG, req, stop, default_max=MAX_NEW, tools=tools):
                if ev.get("t") == "done":
                    reply = ev.get("text", "")
                    ev = dict(ev, recalled=len(req.recall))
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        except GeneratorExit:          # 瀏覽器按了停止或關掉頁面
            stop.set()
            raise
        finally:
            if reply is not None:
                threading.Thread(target=after, args=(reply,), daemon=True).start()

    return Response(stream_with_context(gen()), mimetype="application/x-ndjson; charset=utf-8",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main() -> int:
    global REG, CARDS, MAX_NEW, DEVICE, MEM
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
    ap.add_argument("--remotes-file", default=str(HERE / "remotes.json"),
                    help="遠端伺服器清單（在設定 › 推理裝置與遠端 裡新增，會寫進這個檔；個人設定，不要放進公開的版本）")
    a = ap.parse_args()
    MAX_NEW = a.max_new_tokens
    REG = ModelRegistry(ROOT, a.model, a.device, idle_unload=a.idle_unload * 60, remotes_file=Path(a.remotes_file),
                        cache_dir=HERE / "cache")
    CARDS = CardStore(Path(a.cards))
    MEM = MemoryDB(Path(a.memory))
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
        except NeedConfirm as e:                    # GPU 記憶體不夠：不先載入，第一次對話時由網頁問使用者
            print(f"[載入] 先不載入：{e.info.get('msg')}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[載入] 先不載入：{e}", flush=True)
    print(f"[模型] 一次只放一個模型在 GPU；閒置 {a.idle_unload:g} 分鐘自動釋放" if a.idle_unload else "[模型] 不自動釋放", flush=True)
    print(f"[WebUI] http://{a.host}:{a.port}", flush=True)
    app.run(host=a.host, port=a.port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
