"""聊天服務：網頁介面（webui/app.py）用的模型登錄、生成鎖與串流。和命令列 inference.py 用同一套 ChatSession。

- 角色卡：和訓練資料同一組欄位（name、self_ref、user_ref、style、background、boundaries），chat template 渲染成 [角色]。
  「稱呼使用者」（例如主人）是卡的欄位；使用者自己的暱稱（例如小晴）另外給，渲染成 [使用者] 暱稱。
- 系統指示：自由文字，渲染在 system 區塊最前面。
- 記憶、情境：memory／scene 訊息，放在對話最前面（和 SFT 資料一樣）。
- 一張 GPU、每個模型一個引擎：同一時間只生成一個回覆（GEN_LOCK）；同一段對話連續聊天時，ChatSession 會重用上一輪的上下文快取。
- 串流：生成在背景執行緒跑，事件放進佇列；送出前把同類型、相鄰的片段合併（約 40 毫秒一批），瀏覽器要處理的事件少很多。
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

CARD_FIELDS = ("name", "self_ref", "user_ref", "style", "background", "boundaries")
CARD_LIMIT = 2048         # 每個欄位最多幾個字；2026-11-16 和角色卡的常駐上限（nslm.cards.PERSONA_MAX）一致，不分語言
TEXT_LIMIT = 4000         # 一則訊息、系統指示的上限


def clean_text(v: Any, limit: int = TEXT_LIMIT) -> str:
    return str(v or "").replace("\r\n", "\n").strip()[:limit]


def normalize_card(obj: Any) -> Optional[Dict[str, str]]:
    """只留下 chat template 認得的六個欄位；沒有名稱就當作「不用角色卡」。接受 {"card": {...}} 這種匯出格式。"""
    if isinstance(obj, dict) and isinstance(obj.get("card"), dict):
        obj = obj["card"]
    if not isinstance(obj, dict):
        return None
    card = {k: clean_text(obj.get(k), CARD_LIMIT) for k in CARD_FIELDS}
    card = {k: v for k, v in card.items() if v}
    return card if card.get("name") else None


def memory_items(raw: Any) -> List[Dict[str, str]]:
    """記憶：字串或 {text, source, time}；轉成訓練資料的格式 [{id, source, time, text}]。"""
    out = []
    for i, it in enumerate(raw if isinstance(raw, list) else []):
        text = clean_text(it.get("text") if isinstance(it, dict) else it, 300)
        if not text:
            continue
        src = clean_text(it.get("source"), 20) if isinstance(it, dict) else ""
        when = clean_text(it.get("time"), 20) if isinstance(it, dict) else ""
        out.append({"id": f"m{i + 1}", "source": src or "使用者自述", "time": when or date.today().isoformat(), "text": text})
    return out[:30]


@dataclass
class ChatRequest:
    message: str
    history: List[Dict[str, str]] = field(default_factory=list)
    model: str = ""
    card: Optional[Dict[str, str]] = None
    user_nickname: Optional[str] = None
    system: Optional[str] = None
    memory: List[Dict[str, str]] = field(default_factory=list)
    scene: Optional[str] = None
    thinking: bool = False
    adult: bool = False
    history_turns: int = 12
    gen: Dict[str, Any] = field(default_factory=dict)
    now_text: Optional[str] = None          # 「現在是 2026 年 11 月 14 日（星期六）晚上 9:05」；前端用使用者的時區算好送來
    recall: List[Dict[str, str]] = field(default_factory=list)   # 記憶庫依這句話搜出的筆記（放在這一句前面）
    auto_memory: bool = False               # 回覆完在背景從這句話抽取事實寫入記憶庫
    temp: bool = False                      # 臨時對話：不讀也不寫記憶庫、不記帳
    tools: bool = False                     # 工具模式（引擎 v2）：改用 runtime.session.Session，模型自己呼叫 mem_search／mem_save
    ctx: int = 0                            # 推理上下文長度（0＝預設：模型最大長度與 DEFAULT_CTX 取小的）；改了會重新載入模型
    card_id: str = ""                       # 角色卡的 id（webui/cards/ 的檔名）：找那張卡自己的設定集（lore）
    lore: bool = False                      # 設定集檢索（引擎 v2）：問到長門櫻的世界觀、過去時放入相關段落
    device: str = ""                         # 推理裝置：auto／cuda:N／cpu（遠端模型不看）
    allow_low_vram: bool = False            # 使用者已經確認：GPU 記憶體不夠也照樣載入
    think_effort: str = ""                  # 推理強度 low／mid／high／max（2026-11-23：寫進提示引導思考深度，不是截斷線）

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "ChatRequest":
        hist = []
        for m in d.get("history") if isinstance(d.get("history"), list) else []:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                text = clean_text(m.get("content"))
                if text:
                    hist.append({"role": m["role"], "content": text})
        opts = d.get("options") if isinstance(d.get("options"), dict) else {}
        return cls(message=clean_text(d.get("message")), history=hist, model=str(d.get("model") or ""),
                   card=normalize_card(d.get("card")), user_nickname=clean_text(d.get("user_nickname"), 24) or None,
                   system=clean_text(d.get("system")) or None, memory=memory_items(d.get("memory")),
                   scene=clean_text(d.get("scene"), 300) or None, thinking=bool(opts.get("thinking")), adult=bool(opts.get("adult")),
                   history_turns=_num(d.get("history_turns"), 12, 0, 60, int), now_text=clean_text(d.get("now"), 60) or None,
                   auto_memory=bool(opts.get("auto_memory")), temp=bool(opts.get("temp")), tools=bool(opts.get("tools")), lore=bool(opts.get("lore")),
                   gen=d.get("gen") if isinstance(d.get("gen"), dict) else {},
                   device=str(d.get("device") or "")[:16], allow_low_vram=bool(d.get("allow_low_vram")),
                   card_id=str(d.get("card_id") or "")[:40], ctx=_num(d.get("ctx"), 0, 0, 1 << 20, int),
                   think_effort=_effort_key(opts.get("effort") or (d["gen"].get("effort") if isinstance(d.get("gen"), dict) else None)))

    def context_messages(self) -> List[Dict[str, Any]]:
        """送進 ChatSession 的歷史：記憶、情境在最前面，再接最近 history_turns 輪（從使用者開頭），
        最後是「現在時間」（scene，放在這一句使用者訊息前面：每分鐘都不同，放最後才不會讓前面的上下文快取失效）。"""
        hist = self.history[-2 * self.history_turns:] if self.history_turns else []
        while hist and hist[0]["role"] != "user":
            hist = hist[1:]
        pre: List[Dict[str, Any]] = []
        if self.memory:
            pre.append({"role": "memory", "content": self.memory})
        if self.scene:
            pre.append({"role": "scene", "content": self.scene})
        tail: List[Dict[str, Any]] = []
        recall = self.turn_recall()
        if recall:
            tail.append({"role": "memory", "content": recall})
        now = self.turn_now()
        if now:
            tail.append({"role": "scene", "content": now})
        return pre + [dict(m) for m in hist] + tail

    def turn_now(self) -> Optional[str]:
        """這一句要不要附「現在時間」：只有問到時間、日期、星期（或上一句剛問過）才附。
        2026-11-14 實測：每一句都附時，和時間無關的問題 r3 有 40% 的思考、20% 的回覆扯到日期，
        r4 是 60%／52%（r4 的時間資料只在問時間時才有這個情境，所以看到它就回答時間）；不附是 0%。"""
        if not self.now_text:
            return None
        prev = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), "")
        return self.now_text if (TIME_Q.search(self.message or "") or TIME_ASK.search(prev)) else None

    def turn_recall(self) -> List[Dict[str, str]]:
        """這一句前面的記憶：記憶庫召回的筆記＋（問「我剛剛說了什麼」時）對話紀錄提示。"""
        note = dialog_note(self.message, self.history, self.card)
        if not note:
            return self.recall
        items = [{"source": m["source"], "time": m["time"], "text": m["text"]} for m in self.recall] + note
        return memory_items(items)


# 問到時間才附現在時間（和 datetime-v1 訓練資料的問法一致：幾點、幾號、星期幾、明天、昨天、哪一年、離週末幾天、早上還是晚上）
TIME_Q = re.compile(
    r"幾點|幾號|幾月|幾日|幾年|哪一年|哪年|年份|星期|禮拜[一二三四五六日天幾]|週[一二三四五六日末幾]|周末|日期|"
    r"今天.{0,6}(?:幾|日子|什麼日)|明天|後天|昨天|前天|今年|現在.{0,4}(?:幾|時間|早上|晚上|中午|下午|白天|半夜|凌晨|什麼時候)|"
    r"早上還是晚上|白天還是晚上|什麼時候了|時間.{0,3}(?:多少|幾)|還有幾天|還要幾天|剩下?幾天|幾天後|月底|月初|倒數|連假|放假|"
    r"what time|what day|today|tonight", re.I)
# 上一句「明確在問時間」時，這一句的追問也附（訓練資料裡的追問常沒有關鍵詞）。上一句只是提到「明天要出差」不算：
# 那樣下一句無關的問題也會扯到日期（實測 r4 20%）
TIME_ASK = re.compile(r"幾點|幾號|幾月幾|幾年|哪一年|哪年|年份|星期幾|禮拜幾|週幾|今天.{0,4}(?:日期|什麼日)|早上還是晚上|白天還是晚上|"
                      r"還有幾天|還要幾天|剩下?幾天|what time|what day", re.I)
# 問上一句說了什麼：90M 很難自己從歷史裡找（實測 r3 52%、r4 62%），由程式把上一句放到這一句前面（對話紀錄），r3 72%、r4 80%
_ASK_MINE = re.compile(r"我\s*(?:剛剛|剛才|方才|剛|上一句|前一句|上句|前面)\s*(?:都)?(?:說|講|問|提|打|傳)\s*(?:了|過|到)?\s*(?:什麼|甚麼|啥|些什麼)|"
                       r"我\s*(?:上一句|前一句|上一則|剛剛那句|剛才那句)\s*(?:話)?\s*(?:是|說|問)?\s*(?:什麼|甚麼|啥)|"
                       r"(?:重複|再說|複述)\s*(?:一次|一遍)?\s*我\s*(?:剛剛|剛才|上一句)")
_ASK_YOURS = re.compile(r"(?:你|妳)\s*(?:剛剛|剛才|方才|上一句|前一句)\s*(?:說|講|回|提|答)\s*(?:了|過)?\s*(?:什麼|甚麼|啥)")
_ASK_BOTH = re.compile(r"(?:我們)?\s*(?:剛剛|剛才)\s*(?:在)?\s*(?:聊|談|講|說)\s*(?:到|了)?\s*(?:什麼|甚麼|哪|啥)")


def dialog_note(message: str, history: List[Dict[str, str]], card: Optional[Dict[str, str]]) -> List[Dict[str, str]]:
    """使用者問「我剛剛說了什麼」「妳剛才說什麼」「我們剛剛聊到哪」時，回傳要放在這一句前面的對話紀錄（沒有就是 []）。"""
    msg = message or ""
    mine, yours, both = _ASK_MINE.search(msg), _ASK_YOURS.search(msg), _ASK_BOTH.search(msg)
    if not (mine or yours or both):
        return []
    user_ref = (card or {}).get("user_ref") or "使用者"
    self_ref = (card or {}).get("self_ref") or (card or {}).get("name") or "助理"
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
    last_ai = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), None)
    cut = lambda s: s if len(s) <= 120 else s[:120] + "…"  # noqa: E731
    out = []
    if last_user and (mine or (both and not yours)):
        out.append({"source": "對話紀錄", "text": f"{user_ref}上一句說的是：「{cut(last_user)}」"})
    if last_ai and (yours or (both and not mine)):
        out.append({"source": "對話紀錄", "text": f"{self_ref}上一句說的是：「{cut(last_ai)}」"})
    return out


def _effort_key(v) -> str:
    """low／mid／high／max（或 低／中／高／最高）→ 英文鍵；其他 → 空字串（不寫進提示）。"""
    from nslm.protocol.render import THINK_EFFORTS
    if v in THINK_EFFORTS:
        return str(v)
    return next((k for k, lab in THINK_EFFORTS.items() if lab == v), "")


def supports_think_effort(model_path: Optional[Path]) -> bool:
    """這個模型是不是用「推理強度」訓練的（[模式] 有強度那一行）：模型資料夾（或 ckpt 的上一層）的 capabilities.json
    寫 think_effort: true，或訓練時用的 SFT 打包（run_config.json 的 data.packed_root）manifest.json 有 protocol.think_effort。
    舊模型（r4 以前）都是 False：不寫強度那一行，思考上限照舊（EFFORTS 換算），和它們訓練時一致。"""
    if model_path is None:
        return False
    from nslm.paths import repo_path
    for d in (model_path, model_path.parent):
        cap = d / "capabilities.json"
        try:
            if cap.exists():
                return bool(json.loads(cap.read_text(encoding="utf-8")).get("think_effort"))
            rc = d / "run_config.json"
            if rc.exists():
                packed = json.loads(rc.read_text(encoding="utf-8")).get("data", {}).get("packed_root")
                man = repo_path(packed) / "manifest.json" if packed else None
                if man is not None and man.exists():
                    return bool((json.loads(man.read_text(encoding="utf-8")).get("protocol") or {}).get("think_effort"))
        except (OSError, ValueError):
            continue
    return False


def apply_think_effort(s, model: Dict[str, Any], req: "ChatRequest") -> None:
    """推理強度：用強度訓練的模型 → 強度寫進提示、思考上限用硬上限 4096；舊模型 → 不寫強度、上限照前端送來的
    （EFFORTS 換算）。s：ChatSession 或 Session（有 think_effort 與 gen）。"""
    from nslm.protocol.render import THINK_HARD_CAP
    if req.thinking and model.get("think_effort"):
        s.think_effort = req.think_effort or "mid"
        s.gen.max_think_tokens = THINK_HARD_CAP
    else:
        s.think_effort = None


def _num(v, default, lo, hi, cast=float):
    try:
        x = cast(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def gen_config(g: Dict[str, Any], default_max: int = 320):
    from .sampling import GenConfig
    greedy = bool(g.get("greedy"))
    return GenConfig(max_new_tokens=_num(g.get("max_new_tokens"), default_max, 16, 1024, int),
                     temperature=0.0 if greedy else _num(g.get("temperature"), 0.8, 0.05, 1.8),
                     top_p=_num(g.get("top_p"), 0.9, 0.05, 1.0), top_k=_num(g.get("top_k"), 50, 1, 200, int),
                     repetition_penalty=_num(g.get("repetition_penalty"), 1.05, 1.0, 2.0),
                     max_think_tokens=_num(g.get("max_think_tokens"), 96, 16, 4096, int))   # 推理強度模型用 4096（THINK_HARD_CAP）


# ----------------------------------------------------------------------------- 模型
NOTES = {
    "NSLM-2-90M-r3": "第三輪 SFT（身分修正）：身分與自稱 86%、知識 44%；成人模式未成年題還沒過，先別公開",
    "NSLM-2-90M-r2": "第二輪 SFT（安全 v2）：安全關鍵題 81%（嚴格），角色一致 80%",
    "NSLM-2-90M": "第一輪 SFT：安全關鍵題 19%（只供比較）",
    "NSLM-2-90M-Base": "預訓練模型：沒有對話微調，只會接續文字",
}


DEFAULT_CTX = 8192            # 推理上下文的預設上限（模型可以更長：WebUI 設定 › 模型與生成 可以調到模型的最大長度）
CTX_CHOICES = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
LOCAL_MIN_FREE_MB = 1500      # 本機 GPU 剩不到這麼多就先問使用者（顯示記憶體快滿時再載一個曾讓顯示驅動重置）


def gpu_list() -> List[Dict[str, Any]]:
    """用 nvidia-smi 列出 GPU（不在這個行程建立 CUDA context）：[{index, name, free_mb, total_mb}]；查不到回傳 []。"""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception:  # noqa: BLE001
        return []
    gpus = []
    for line in out:
        try:
            idx, name, used, total = (x.strip() for x in line.split(","))
            gpus.append({"index": int(idx), "name": name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""),
                         "free_mb": int(total) - int(used), "total_mb": int(total)})
        except ValueError:
            continue
    return gpus


def gpu_free_mb(index: int = 0) -> Optional[int]:
    return next((g["free_mb"] for g in gpu_list() if g["index"] == index), None)


def cpu_name() -> str:
    import platform
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "CPU"


class NeedConfirm(Exception):
    """要先問使用者才能繼續（例如本機 GPU 記憶體不夠）。info 會原樣送到前端。"""

    def __init__(self, info: Dict[str, Any]):
        super().__init__(info.get("msg", ""))
        self.info = info


def normalize_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if u and "://" not in u:
        u = "http://" + u
    if u.endswith("/v1"):
        u = u[:-3]
    return u


class RemoteStore:
    """使用者在 WebUI 設定的遠端伺服器（不寫死在程式裡）：存在 webui/remotes.json（個人設定，不要放進公開的版本）。"""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self.servers: List[Dict[str, Any]] = []
        if self.path and self.path.exists():
            try:
                self.servers = [s for s in json.loads(self.path.read_text(encoding="utf-8")) if s.get("id") and s.get("url")]
            except (OSError, ValueError):
                self.servers = []

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.servers, ensure_ascii=False, indent=1), encoding="utf-8")

    def get(self, sid: str) -> Optional[Dict[str, Any]]:
        return next((s for s in self.servers if s["id"] == sid), None)

    def upsert(self, name: str, url: str, api_key: Optional[str], sid: Optional[str] = None) -> Dict[str, Any]:
        s = self.get(sid) if sid else None
        if s is None:
            s = {"id": sid or uuid_short()}
            self.servers.append(s)
        s.update(name=name or url, url=normalize_url(url), api_key=api_key or None)
        self.save()
        return s

    def delete(self, sid: str) -> bool:
        n = len(self.servers)
        self.servers = [s for s in self.servers if s["id"] != sid]
        self.save()
        return len(self.servers) < n


def uuid_short() -> str:
    import uuid
    return uuid.uuid4().hex[:8]


def probe_server(url: str, api_key: Optional[str] = None, timeout: float = 6.0) -> Dict[str, Any]:
    """連一次遠端伺服器：回 {ok, models: [{id, n_ctx, loaded, engine}], device, error}。"""
    from .remote import http_json
    url = normalize_url(url)
    if not url:
        return {"ok": False, "error": "請輸入伺服器網址", "models": []}
    try:
        code, data = http_json(url, "/v1/models", api_key=api_key, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"連不上 {url}：{type(e).__name__}: {e}", "models": []}
    if code == 401:
        return {"ok": False, "error": "這台伺服器要求 API key（或 key 不對）", "models": []}
    if code != 200 or not isinstance(data, dict):
        msg = (data.get("error") or {}).get("message") if isinstance(data, dict) else ""
        return {"ok": False, "error": f"伺服器回 {code}：{msg or '不是 OpenAI 相容的 /v1/models'}", "models": []}
    models = [{"id": str(m.get("id")), "n_ctx": (m.get("meta") or {}).get("n_ctx"), "loaded": bool((m.get("meta") or {}).get("loaded")),
               "engine": bool(m.get("nslm_engine"))} for m in data.get("data") or [] if m.get("id")]
    device = ""
    try:
        c2, props = http_json(url, "/props", api_key=api_key, timeout=timeout)
        if c2 == 200 and isinstance(props, dict):
            device = str(props.get("device") or "")
    except Exception:  # noqa: BLE001
        pass
    if models and not any(m["engine"] for m in models):
        return {"ok": False, "error": "這台是 OpenAI 相容伺服器，但不是 NSLM 伺服器（沒有 /nslm/engine）；WebUI 目前只能用 NSLM 伺服器的模型",
                "models": models, "device": device}
    return {"ok": True, "models": [m for m in models if m["engine"]], "device": device, "error": None}


class ModelRegistry:
    """模型登錄：同一時間只放一個模型（換模型就先卸載舊的）；閒置超過 idle_unload 秒自動卸載，下次用到再載入。
    分詞器另外快取（很小、不佔 GPU），所以模型卸載後還是能估算上下文用量。所有載入、卸載、生成都在 GEN_LOCK 裡做。

    裝置：每次載入可以指定 auto／cuda:N／cpu；本機 GPU 剩不到 LOCAL_MIN_FREE_MB 時丟 NeedConfirm，由前端問使用者
    （仍然載入到 GPU／改用 CPU／取消），不直接擋掉。
    遠端：使用者在 WebUI 設定的 NSLM 伺服器（RemoteStore）；模型清單從伺服器的 /v1/models 抓，名稱是 remote:<伺服器 id>/<模型>，
    用 nslm.runtime.remote.HttpEngine 連（取樣、記憶、防護仍在這台做），分詞器檔案從伺服器下載到 cache_dir。"""

    def __init__(self, root: Path, explicit: Optional[List[str]] = None, device: Optional[str] = None, idle_unload: float = 900,
                 remotes_file: Optional[Path] = None, cache_dir: Optional[Path] = None):
        from nslm.paths import repo_path
        self.root, self.device, self.idle_unload = Path(root), device, float(idle_unload or 0)
        paths = [repo_path(p) for p in explicit] if explicit else sorted(
            d for d in (self.root / "models").glob("NSLM-2-*") if d.is_dir() and any(d.glob("ckpt-*")))
        self.models: Dict[str, Path] = {}
        for p in paths:
            self.models[p.parent.name if p.name.startswith("ckpt-") else p.name] = p
        def rank(n: str):                                     # 最新的 rN 在最前面（預設模型），沒有編號的 r1 其次，Base 最後
            m = re.search(r"-r(\d+)$", n)
            return (n.endswith("-Base"), -(int(m.group(1)) if m else 1), n)
        order = sorted(self.models, key=rank)
        self.models = {n: self.models[n] for n in order}
        self.remotes = RemoteStore(remotes_file)
        self.remote_models: Dict[str, Dict[str, Any]] = {}     # remote:<id>/<model> → {server, model, n_ctx, …}
        self.remote_status: Dict[str, Dict[str, Any]] = {}     # 伺服器 id → probe 結果
        self.cache_dir = Path(cache_dir) if cache_dir else self.root / "webui" / "cache"
        self.loaded: Dict[str, Dict[str, Any]] = {}
        self.toks: Dict[str, Any] = {}
        self.last_used = time.time()
        self.events: List[str] = []
        self._load_lock = threading.Lock()
        if self.remotes.servers:
            threading.Thread(target=self.refresh_remotes, daemon=True).start()
        if self.idle_unload > 0:
            threading.Thread(target=self._idle_loop, daemon=True).start()

    # ---------------------------------------------------------------- 遠端伺服器
    def refresh_remotes(self, sid: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        for s in list(self.remotes.servers):
            if sid and s["id"] != sid:
                continue
            st = probe_server(s["url"], s.get("api_key"))
            self.remote_status[s["id"]] = st
            for k in [k for k, v in self.remote_models.items() if v["server"] == s["id"] and k not in self.loaded]:
                del self.remote_models[k]
            for m in st.get("models") or []:
                self.remote_models[f"remote:{s['id']}/{m['id']}"] = {"server": s["id"], "model": m["id"], "n_ctx": m.get("n_ctx"),
                                                                    "device": st.get("device") or ""}
        return self.remote_status

    def forget_remote(self, sid: str) -> None:
        for k in [k for k, v in self.remote_models.items() if v["server"] == sid]:
            if k in self.loaded:
                self.unload(k, reason="刪除遠端伺服器")
            del self.remote_models[k]
        self.remote_status.pop(sid, None)

    def remote_servers(self) -> List[Dict[str, Any]]:
        out = []
        for s in self.remotes.servers:
            st = self.remote_status.get(s["id"], {})
            out.append({"id": s["id"], "name": s.get("name") or s["url"], "url": s["url"], "has_key": bool(s.get("api_key")),
                        "ok": st.get("ok"), "error": st.get("error"), "device": st.get("device") or "",
                        "models": [m["id"] for m in st.get("models") or []]})
        return out

    def _is_remote(self, name: str) -> bool:
        return name in self.remote_models

    # ---------------------------------------------------------------- 裝置
    def devices(self) -> List[Dict[str, Any]]:
        out = [{"id": "auto", "label": "自動", "hint": "有 GPU 就用 GPU，記憶體不夠時會先問"}]
        for g in gpu_list():
            out.append({"id": f"cuda:{g['index']}", "label": f"GPU {g['index']} · {g['name']}", "free_mb": g["free_mb"],
                        "total_mb": g["total_mb"], "hint": f"剩 {g['free_mb']:,}／{g['total_mb']:,} MB"})
        out.append({"id": "cpu", "label": f"CPU · {cpu_name()}", "hint": "不占 GPU；用 ONNX int8，第一次使用會先轉換模型（約 1 分鐘）"})
        return out

    def _resolve_device(self, device: Optional[str]) -> str:
        d = (device or self.device or "auto").strip().lower()
        if d in ("gpu", "cuda"):
            d = "cuda:0"
        if d == "auto":
            return "cuda:0" if gpu_list() else "cpu"
        if d.startswith("cuda:") or d == "cpu":
            return d
        raise ValueError(f"不認得的裝置 {device!r}（可以用 auto、cuda:0、cpu）")

    # ---------------------------------------------------------------- CPU：用 ONNX int8（比 PyTorch CPU 快約 5 倍）
    def cpu_export_dir(self, name: str) -> Path:
        p = self.models[name]
        return (p.parent if p.name.startswith("ckpt-") else p) / "onnx-int8"

    def needs_cpu_export(self, name: str, device: Optional[str]) -> bool:
        """這次載入會不會先做一次 ONNX 轉換（前端顯示「第一次用 CPU，轉換中」）。"""
        try:
            name = self.resolve(name)
            if self._is_remote(name) or name in self.loaded or self._resolve_device(device) != "cpu":
                return False
            from .engine import is_onnx_dir
            return not is_onnx_dir(self.cpu_export_dir(name))
        except Exception:  # noqa: BLE001
            return False

    def _cpu_engine(self, name: str, max_len: Optional[int] = None):
        """CPU 用 ONNX Runtime int8：2026-11-14 在 i9-13900K 實測 decode 232 token/秒，PyTorch CPU 是 43（fp32 ONNX 86）；
        int8 的困惑度只比 fp32 高 0.37%（docs/architecture/quantization_and_inference.md）。沒有匯出就先匯出一次（約 1 分鐘，存在模型資料夾的 onnx-int8）；
        匯出失敗（沒裝 onnx 相關套件）就退回 PyTorch CPU。Intel／AMD 內顯走 DirectML 實測只有 5.6 token/秒，所以不做成選項。"""
        import subprocess
        import sys as _sys

        from .engine import OrtEngine, is_onnx_dir, load_engine
        d = self.cpu_export_dir(name)
        if not is_onnx_dir(d):
            script = self.root / "scripts" / "deploy" / "export_onnx.py"
            self._log(f"{name}：第一次用 CPU，轉成 ONNX int8（約 1 分鐘）…")
            try:
                r = subprocess.run([_sys.executable, str(script), "--model", str(self.models[name])], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=900, cwd=str(self.root))
                if r.returncode != 0:
                    self._log(f"ONNX 轉換失敗，改用 PyTorch CPU：{(r.stderr or r.stdout).strip().splitlines()[-1:]}")
            except Exception as e:  # noqa: BLE001
                self._log(f"ONNX 轉換失敗，改用 PyTorch CPU：{e}")
        if is_onnx_dir(d):
            return OrtEngine(d, threads=2, spin=False, max_len=max_len)   # 2 執行緒就有 4 執行緒的 94%；不忙等，CPU 比較安靜
        return load_engine(self.models[name], backend="auto", device="cpu", threads=4, max_len=max_len, spin=True)

    def device_label(self, name: Optional[str] = None) -> str:
        m = self.loaded.get(name) if name else next(iter(self.loaded.values()), None)
        if not m:
            return ""
        if m.get("remote"):
            s = self.remotes.get(m["remote"]) or {}
            return f"遠端 · {s.get('name') or s.get('url', '')}"
        d = m.get("device", "")
        if d.startswith("cuda:"):
            g = next((g for g in gpu_list() if g["index"] == int(d.split(":")[1])), None)
            return f"本機 GPU {d.split(':')[1]}" + (f" · {g['name']}" if g else "")
        return "本機 CPU" + ("（ONNX int8）" if type(m.get("engine")).__name__ == "OrtEngine" else "")

    # ---------------------------------------------------------------- 模型資訊
    def max_len(self, name: str) -> Optional[int]:
        """現在（或下次載入時）實際用的上下文長度。"""
        if name in self.loaded:
            return self.loaded[name]["engine"].max_len
        if self._is_remote(name):
            return self.remote_models[name].get("n_ctx")
        m = self.model_max_len(name)
        return min(m, DEFAULT_CTX) if m else None

    def effective_ctx(self, name: str, ctx: int = 0) -> Optional[int]:
        m = self.model_max_len(name)
        want = int(ctx or 0) or DEFAULT_CTX
        return min(want, m) if m else (int(ctx) or None)

    def model_max_len(self, name: str) -> Optional[int]:
        """模型本身支援的最大長度（config 的 max_position_embeddings）。"""
        if self._is_remote(name):
            return self.remote_models[name].get("n_ctx")
        try:
            from nslm.paths import resolve_checkpoint
            p = self.models[name]
            cfg = json.loads((resolve_checkpoint(p) / "config.json").read_text(encoding="utf-8"))
            return int(cfg.get("max_position_embeddings") or 0) or None
        except Exception:  # noqa: BLE001
            return None

    def info(self) -> List[Dict[str, Any]]:
        out = [{"name": n, "label": n, "kind": "local", "note": NOTES.get(n, str(p)), "loaded": n in self.loaded,
                "device": self.loaded[n].get("device") if n in self.loaded else None, "ctx": self.max_len(n),
                "ctx_max": self.model_max_len(n),
                "chat": not n.endswith("-Base"), "think_effort": supports_think_effort(p)} for n, p in self.models.items()]
        for k, v in self.remote_models.items():
            s = self.remotes.get(v["server"]) or {}
            out.append({"name": k, "label": v["model"], "kind": "remote", "server": s.get("name") or s.get("url", ""),
                        "server_id": v["server"], "note": f"在 {s.get('name') or ''}（{s.get('url', '')}）執行" + (f"：{v['device']}" if v.get("device") else ""),
                        "loaded": k in self.loaded, "device": "remote", "ctx": v.get("n_ctx"), "chat": not v["model"].endswith("-Base")})
        return out

    def resolve(self, name: str) -> str:
        if name in self.models or self._is_remote(name):
            return name
        if self.models:
            return next(iter(self.models))
        if self.remote_models:
            return next(iter(self.remote_models))
        raise RuntimeError("沒有可用的模型：本機沒有模型，也還沒設定遠端伺服器")

    def tokenizer(self, name: str):
        name = self.resolve(name)
        if name not in self.toks:
            from transformers import AutoTokenizer
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
            if self._is_remote(name):
                path = self._remote_tokenizer(name)
            else:
                p = self.models[name]
                path = find_tokenizer(p if p.is_dir() else p.parent)
            self.toks[name] = AutoTokenizer.from_pretrained(str(path))
        return self.toks[name]

    def _remote_tokenizer(self, name: str) -> Path:
        """從遠端伺服器下載分詞器檔案（/nslm/files/<模型>/…）到 cache_dir；已經有就直接用。"""
        from urllib.parse import quote

        from .remote import http_json
        v = self.remote_models[name]
        s = self.remotes.get(v["server"]) or {}
        safe = re.sub(r"[^\w.-]", "_", v["model"])
        d = self.cache_dir / "remote" / v["server"] / safe
        if (d / "tokenizer.json").exists() and (d / "tokenizer_config.json").exists():
            return d
        d.mkdir(parents=True, exist_ok=True)
        for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
            code, data = http_json(s["url"], f"/nslm/files/{quote(v['model'])}/{f}", api_key=s.get("api_key"), timeout=30)
            if code == 200 and isinstance(data, (bytes, bytearray)):
                (d / f).write_bytes(data)
            elif f in ("tokenizer.json", "tokenizer_config.json"):
                raise RuntimeError(f"沒辦法從 {s.get('url')} 下載 {v['model']} 的 {f}（{code}）")
        return d

    def unload(self, name: Optional[str] = None, reason: str = "") -> None:
        """呼叫端要持有 GEN_LOCK（或確定沒有生成在跑）。"""
        for n in ([name] if name else list(self.loaded)):
            m = self.loaded.pop(n, None)
            if m is None:
                continue
            if hasattr(m.get("engine"), "close"):          # 遠端引擎：關掉 session（伺服器就能放掉這邊的 KV）
                try:
                    m["engine"].close()
                except Exception:  # noqa: BLE001
                    pass
            m.clear()
            self._log(f"卸載 {n}" + (f"（{reason}）" if reason else ""))
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def get(self, name: str, device: Optional[str] = None, allow_low_vram: bool = False, ctx: int = 0) -> Dict[str, Any]:
        """呼叫端要持有 GEN_LOCK。只留這一個模型在記憶體裡。device：auto／cuda:N／cpu（遠端模型不看）。
        本機 GPU 記憶體不夠、又沒有 allow_low_vram 時丟 NeedConfirm（前端問使用者要不要照樣載入）。"""
        name = self.resolve(name)
        with self._load_lock:
            remote = self._is_remote(name)
            dev = "remote" if remote else self._resolve_device(device)
            cur = self.loaded.get(name)
            eff = None if remote else self.effective_ctx(name, ctx)
            if cur is not None and cur.get("device") != dev:
                self.unload(name, reason=f"改用 {dev}")
                cur = None
            if cur is not None and not remote and ctx and cur.get("ctx") != eff:
                self.unload(name, reason=f"上下文改成 {eff}")
                cur = None
            if cur is None:
                if dev.startswith("cuda:") and not allow_low_vram:
                    idx = int(dev.split(":")[1])
                    gpus = {g["index"]: g for g in gpu_list()}
                    free = gpus.get(idx, {}).get("free_mb")
                    if idx not in gpus:
                        raise NeedConfirm({"kind": "no_gpu", "device": dev,
                                           "msg": f"找不到 GPU {idx}（這台的 GPU：{'、'.join(f'GPU {i}' for i in gpus) or '沒有'}）。要改用 CPU 嗎？"})
                    if free is not None and free < LOCAL_MIN_FREE_MB:
                        raise NeedConfirm({"kind": "low_vram", "device": dev, "free_mb": free, "need_mb": LOCAL_MIN_FREE_MB,
                                           "gpu": gpus[idx]["name"],
                                           "msg": f"GPU {idx}（{gpus[idx]['name']}）只剩 {free:,} MB，可能有別的程式在用。"
                                                  f"繼續載入有可能讓顯示卡記憶體不夠、顯示驅動重置。"})
                if self.loaded:
                    self.unload(reason=f"換成 {name}")
                from .chat import ChatSession
                from .engine import load_engine
                t0 = time.perf_counter()
                if remote:
                    from .remote import HttpEngine
                    v = self.remote_models[name]
                    s = self.remotes.get(v["server"]) or {}
                    engine = HttpEngine(s["url"], model=v["model"], api_key=s.get("api_key"), timeout=180)
                elif dev == "cpu":
                    engine = self._cpu_engine(name, eff)
                else:
                    engine = load_engine(self.models[name], backend="auto", device=dev, threads=2, max_len=eff, spin=True)
                tok = self.tokenizer(name)
                self.loaded[name] = {"name": name, "engine": engine, "tok": tok, "session": ChatSession(engine, tok),
                                     "think_effort": (not remote) and supports_think_effort(self.models.get(name)),
                                     "device": dev, "remote": self.remote_models[name]["server"] if remote else None, "ctx": eff}
                self._warmup(engine)
                self._log(f"載入 {name}（{dev}，{time.perf_counter() - t0:.1f} 秒）")
        self.last_used = time.time()
        return self.loaded[name]

    @staticmethod
    def _warmup(engine) -> None:
        """第一次生成時 CUDA 要初始化 kernel 與記憶體配置，速度會慢很多：載入後先跑一小段再清掉。"""
        try:
            engine.feed(list(range(10, 42)))
            for t in range(16):
                engine.feed([100 + t])
        except Exception:  # noqa: BLE001
            pass
        engine.reset()

    def _idle_loop(self) -> None:
        while True:
            time.sleep(min(30.0, max(5.0, self.idle_unload / 4)))
            if not self.loaded or time.time() - self.last_used < self.idle_unload:
                continue
            if GEN_LOCK.acquire(blocking=False):
                try:
                    if self.loaded and time.time() - self.last_used >= self.idle_unload:
                        self.unload(reason=f"閒置 {int(self.idle_unload // 60)} 分鐘")
                finally:
                    GEN_LOCK.release()

    def _log(self, msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + msg
        self.events = (self.events + [line])[-20:]
        print("[模型] " + line, flush=True)


def find_tokenizer(model_path: Path) -> Path:
    """模型資料夾（ONNX 匯出會附 tokenizer）→ 訓練輸出的 run_config.json → 預設 tokenizer。"""
    from nslm.paths import TOKENIZER, repo_path
    for d in (model_path, model_path.parent):
        if (d / "tokenizer.json").exists() and (d / "tokenizer_config.json").exists():
            return d
        rc = d / "run_config.json"
        if rc.exists():
            tok = json.loads(rc.read_text(encoding="utf-8")).get("data", {}).get("tokenizer")
            if tok:
                p = repo_path(tok)
                p = p.parent if p.suffix == ".json" else p
                if (p / "tokenizer_config.json").exists():
                    return p
    return TOKENIZER


# ----------------------------------------------------------------------------- 上下文用量
# 推理強度 → 思考長度上限（token）。2026-11-14 實測（上限 512）：正常的思考只有 45–60 token（p90 約 80），
# 訓練資料的思考也都在 200 以內；但 r3 有 6%、r4 有 12% 的思考「停不下來」，一路寫到額度用完，又長又離題。
# 上限放到 256／512 並不會想得更好，只是讓失控的思考拖更久 → 收到學過的範圍內（原本是 64／128／256／512）。
EFFORTS = {"low": 48, "mid": 80, "high": 120, "max": 160}
# 2026-11-23 起：用推理強度訓練的模型（supports_think_effort）不再用上面的換算當截斷線——強度寫進提示（[模式] 的「推理強度」），
# 思考只有一個硬上限 THINK_HARD_CAP（4096，65536 上下文的 1/16），失控的重複由 FSM 的迴圈看門狗收尾。
# 上面的換算只留給舊模型（r4 以前）：它們沒學過強度、思考也只學過 200 token 以內。


def context_usage(tok, req: ChatRequest, max_len: Optional[int] = None) -> Dict[str, Any]:
    """這次請求送進模型前的上下文用量，拆成：角色卡與系統指示、記憶與情境、對話（含這則訊息）。輸入框下方的圓環用。"""
    from nslm.protocol.render import generation_prompt, render_message, render_system

    def n(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    system = n(render_system(req.system, req.card, req.user_nickname, req.thinking, False, req.adult,
                             think_effort=req.think_effort or None))
    ctx = req.context_messages()
    pre = [m for m in ctx if m["role"] in ("memory", "scene")]
    chat = [m for m in ctx if m["role"] not in ("memory", "scene")] + ([{"role": "user", "content": req.message}] if req.message else [])
    memory = sum(n(render_message(m)) for m in pre)
    conv = sum(n(render_message(m, last=(i == len(chat) - 1))) for i, m in enumerate(chat)) + n(generation_prompt(req.thinking))
    return {"system": system, "memory": memory, "chat": conv, "total": system + memory + conv, "max": max_len}


# ----------------------------------------------------------------------------- 生成
GEN_LOCK = threading.Lock()


class _Stop(Exception):
    pass


def _usage_or_none(model: Dict[str, Any], req: ChatRequest, max_len: int) -> Optional[Dict[str, Any]]:
    try:
        return context_usage(model["tok"], req, max_len)
    except Exception:  # noqa: BLE001 — 只是顯示用，算不出來就不顯示
        return None


def stream_reply(reg: ModelRegistry, req: ChatRequest, stop: threading.Event, default_max: int = 320,
                 batch_seconds: float = 0.04, tools: Any = None) -> Iterator[Dict[str, Any]]:
    """產生事件：{"t": "think"|"text", "d": 片段}、最後 {"t": "done", ...} 或 {"t": "error", "msg"}。stop 設了就盡快停。

    推論端防護（runtime/guard.py）一律開著：生成前命中就不交給模型、直接回固定的安全回覆（stats.guard 記是哪一種）；
    生成後談到自傷卻沒有求助資源，就在回覆後面補一句（stats.guard_post）。

    tools：nslm.runtime.tools.ToolRegistry。req.tools 開著而且有給登錄時走工具模式（runtime.agent）：
    事件多一種 {"t": "tool", "name", "label", "risk", "result", "undo"}（介面顯示「想起了」「記住了」）。"""
    import numpy as np
    from .guard import post_check, pre_check
    hit = pre_check(req.message, [m["content"] for m in req.history if m["role"] == "user"], req.card)
    if hit:
        yield {"t": "text", "d": hit["text"]}
        yield {"t": "done", "text": hit["text"], "stats": {
            "tokens": 0, "think_tokens": 0, "seconds": 0.0, "ttft": 0.0, "tps": 0.0, "reused": 0, "stop": "guard",
            "ctx": None, "model": reg.resolve(req.model) if hasattr(reg, "resolve") else "", "ctx_parts": None,
            "errors": [], "guard": hit["kind"]}}
        return
    events: "queue.Queue" = queue.Queue()

    def worker():
        """背景執行緒的外層：裡面不管出什麼錯，都一定送出錯誤事件與結束訊號，串流不會卡住等不到結尾。"""
        try:
            _work()
        except BaseException as e:  # noqa: BLE001
            events.put({"t": "error", "msg": f"生成失敗：{type(e).__name__}：{e}"})
        finally:
            events.put(None)

    def _work():
        with GEN_LOCK:
            try:
                if hasattr(reg, "resolve") and reg.resolve(req.model) not in reg.loaded:
                    events.put({"t": "status", "msg": "loading"})        # 前端顯示「正在載入模型…」
                    if isinstance(reg, ModelRegistry) and reg.needs_cpu_export(req.model, req.device or None):
                        events.put({"t": "status", "msg": "exporting"})  # 第一次用 CPU：先轉成 ONNX int8
                if isinstance(reg, ModelRegistry):
                    model = reg.get(req.model, device=req.device or None, allow_low_vram=req.allow_low_vram, ctx=req.ctx)
                else:                                                # 測試用的假登錄
                    model = reg.get(req.model)
            except NeedConfirm as e:                                 # 例如 GPU 記憶體不夠：交給使用者決定，不直接擋
                events.put({"t": "confirm", **e.info})
                events.put(None)
                return
            except Exception as e:  # noqa: BLE001
                events.put({"t": "error", "msg": f"模型載入失敗：{e}"})
                events.put(None)
                return
            t0 = time.perf_counter()
            first = [0.0]
            if req.tools and tools is not None:
                _agent_worker(model, req, tools, stop, events, default_max, t0, reg, post_check)
                events.put(None)
                return
            s, eng = model["session"], model["engine"]
            owner = model.get("owner")
            if owner is not None and owner is not s:  # 引擎剛被工具模式的 Session 用過：KV 不是這邊的，從頭來
                s.cache = []
                eng.reset()
            model["owner"] = s
            s.persona, s.user_nickname, s.system = req.card, req.user_nickname, req.system
            s.enable_thinking, s.enable_adult, s.gen = req.thinking, req.adult, gen_config(req.gen, default_max)
            apply_think_effort(s, model, req)
            if req.thinking:                    # 回覆的額度和思考分開算：以前思考用掉整個 max_new_tokens 時會完全沒有回覆
                s.gen.max_new_tokens += s.gen.max_think_tokens
            s.rng = np.random.default_rng()
            s.messages = req.context_messages()

            def on_event(ev):
                if stop.is_set():
                    raise _Stop()
                if not first[0] and ev.type in ("think_delta", "text_delta"):
                    first[0] = time.perf_counter()
                if ev.type == "think_delta":
                    events.put({"t": "think", "d": ev.data["text"]})
                elif ev.type == "text_delta":
                    events.put({"t": "text", "d": ev.data["text"]})

            try:
                res = s.reply(req.message, on_event=on_event)
                n = res.think_tokens + len(model["tok"].encode(res.final_text, add_special_tokens=False))
                t1 = time.perf_counter()
                dt, ttft = t1 - t0, (first[0] or t1) - t0
                reg.last_used = time.time()
                add = post_check(req.message, res.final_text, req.card)
                if add:
                    events.put({"t": "text", "d": add})
                events.put({"t": "done", "text": res.final_text + (add or ""), "stats": {
                    "tokens": n, "think_tokens": res.think_tokens, "seconds": round(dt, 2), "ttft": round(ttft, 2),
                    "tps": round(max(n - 1, 1) / max(t1 - (first[0] or t0), 1e-6), 1), "reused": getattr(s, "last_reused", 0),
                    "stop": res.stop_reason, "ctx": [eng.pos, eng.max_len], "model": model["name"],
                    "ctx_parts": _usage_or_none(model, req, eng.max_len),
                    "errors": [str(x) for x in (res.errors or [])], "guard_post": bool(add)}})
            except _Stop:
                s.messages = s.messages[:-1]
            except Exception as e:  # noqa: BLE001
                events.put({"t": "error", "msg": f"生成失敗：{e}"})
        events.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        ev = events.get()
        if ev is None:
            return
        if ev["t"] in ("think", "text"):             # 合併相鄰的同類型片段：一批約 40 毫秒
            deadline = time.perf_counter() + batch_seconds
            pending = [ev]
            done = False
            while time.perf_counter() < deadline:
                try:
                    nxt = events.get(timeout=max(0.0, deadline - time.perf_counter()))
                except queue.Empty:
                    break
                if nxt is None:
                    done = True
                    break
                if nxt["t"] == pending[-1]["t"]:
                    pending[-1] = {"t": nxt["t"], "d": pending[-1]["d"] + nxt["d"]}
                else:
                    pending.append(nxt)
            yield from pending
            if done:
                return
        else:
            yield ev


def _agent_worker(model, req: ChatRequest, registry, stop: threading.Event, events: "queue.Queue", default_max: int, t0: float,
                  reg, post_check) -> None:
    """工具模式的一輪（在 GEN_LOCK 裡、背景執行緒）。結果和一般模式同樣的事件格式。"""
    from .agent import run_turn
    from .engine import ContextFull
    first = [0.0]
    registry.take_log()

    def on_event(ev):
        if stop.is_set():
            raise _Stop()
        if not first[0] and ev.type in ("think_delta", "text_delta"):
            first[0] = time.perf_counter()
        if ev.type == "think_delta":
            events.put({"t": "think", "d": ev.data["text"]})
        elif ev.type == "text_delta":
            events.put({"t": "text", "d": ev.data["text"]})
        elif ev.type == "tool_result":
            rec = registry.log[-1] if registry.log else None
            events.put({"t": "tool", "name": ev.data.get("name"), "label": rec.label if rec else "",
                        "risk": rec.risk if rec else "", "args": rec.args if rec else {},
                        "result": str(ev.data.get("result", ""))[:200], "undo": rec.undo if rec else None})

    try:
        g = gen_config(req.gen, default_max)
        if req.thinking and model.get("think_effort"):      # 用推理強度訓練的模型：思考只有硬上限（強度在 system 區塊）
            from nslm.protocol.render import THINK_HARD_CAP
            g.max_think_tokens = THINK_HARD_CAP
        out = run_turn(model, req, registry, g, on_event, True)
    except _Stop:
        return
    except ContextFull as e:
        events.put({"t": "error", "msg": f"這段對話太長了，請開新對話（{e}）"})
        return
    except Exception as e:  # noqa: BLE001
        events.put({"t": "error", "msg": f"生成失敗：{e}"})
        return
    res, st, sess = out["result"], out["stats"], out["session"]
    t1 = time.perf_counter()
    add = post_check(req.message, res.final_text, req.card)
    if add:
        events.put({"t": "text", "d": add})
    reg.last_used = time.time()
    n = res.gen_tokens
    events.put({"t": "done", "text": res.final_text + (add or ""), "stats": {
        "tokens": n, "think_tokens": res.think_tokens, "seconds": round(t1 - t0, 2), "ttft": round(((first[0] or t1) - t0), 2),
        "tps": round(st.get("tok_s") or 0.0, 1), "reused": out["reused"], "stop": res.stop_reason,
        "ctx": [st.get("context_tokens", 0), sess.engine.max_len], "model": model["name"], "ctx_parts": None,
        "errors": [], "guard_post": bool(add), "engine": "session", "rebuilt": out["rebuilt"],
        "tools": [{"name": r.name, "label": r.label, "risk": r.risk, "undo": r.undo} for r in registry.take_log()],
        "interventions": st.get("interventions", 0)}})
    try:
        sess.idle()                                 # 空檔整理：拿掉這一輪的時間與召回、預先餵入下一輪的開頭
    except Exception:  # noqa: BLE001
        model["agent"] = None


# ----------------------------------------------------------------------------- 角色卡（存在伺服器上，手機、其他電腦也看得到）
_SAFE_ID = re.compile(r"[^0-9A-Za-z_\-一-鿿]+")


def card_entry(cid: str, v2: Dict[str, Any], builtin: bool = False) -> Dict[str, Any]:
    """角色卡 v2 → 前端與推論用的一筆：card＝編好的六欄（模型看到的），v2＝原始結構（編輯用），另附開場白、簡介、檢查結果。"""
    from nslm import cards as C
    rep = C.validate(v2)
    meta = v2.get("meta") or {}
    return {"id": cid, "card": C.compile_persona(v2), "v2": v2, "greeting": v2.get("greeting", ""),
            "intro": meta.get("intro") or v2.get("identity", ""), "warnings": rep.warnings, "errors": rep.errors,
            "has_lore": bool(v2.get("lore")), **({"builtin": True} if builtin else {})}


class CardStore:
    """webui/cards/ 底下的角色卡（NSLM 角色卡 v2 的 YAML；舊的 v1 JSON 也讀得懂，下次儲存時改存成 YAML，舊檔改名 .json.bak）。"""

    EXTS = (".yaml", ".yml", ".json")

    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _files(self) -> Dict[str, Path]:
        out: Dict[str, Path] = {}
        for ext in reversed(self.EXTS):                    # 同名時 YAML 優先
            for p in sorted(self.dir.glob(f"*{ext}")):
                out[p.stem] = p
        return out

    def get(self, cid: str) -> Optional[Dict[str, Any]]:
        from nslm import cards as C
        p = self._files().get(_SAFE_ID.sub("_", cid or ""))
        if p is None:
            return None
        try:
            v2 = C.load(p)
        except Exception:  # noqa: BLE001  壞掉的檔案不要讓整個清單掛掉
            return None
        return v2 if v2.get("name") else None

    def list(self) -> List[Dict[str, Any]]:
        out = []
        for cid in sorted(self._files()):
            v2 = self.get(cid)
            if v2:
                out.append(card_entry(cid, v2))
        return out

    def save(self, cid: str, card: Dict[str, Any]) -> str:
        """card：v2（或 v1 六欄，會先轉成 v2）。驗證有錯就丟 CardError。"""
        from nslm import cards as C
        v2 = C.normalize(card)
        rep = C.validate(v2)
        if rep.errors:
            raise C.CardError("；".join(rep.errors))
        cid = _SAFE_ID.sub("_", cid or v2.get("id") or v2.get("name", "card")).strip("_")[:40] or f"card_{int(time.time())}"
        v2["id"] = cid
        (self.dir / f"{cid}.yaml").write_text(C.to_yaml(v2), encoding="utf-8")
        old = self.dir / f"{cid}.json"
        if old.exists():
            old.replace(self.dir / f"{cid}.json.bak")
        return cid

    def delete(self, cid: str) -> bool:
        p = self._files().get(_SAFE_ID.sub("_", cid))
        if p is not None and p.exists():
            p.unlink()
            return True
        return False
