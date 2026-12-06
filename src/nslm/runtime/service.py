from __future__ import annotations

import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

CARD_FIELDS = ("name", "self_ref", "user_ref", "style", "background", "boundaries")
CARD_LIMIT = 2048
TEXT_LIMIT = 4000


def clean_text(v: Any, limit: int = TEXT_LIMIT) -> str:
    return str(v or "").replace("\r\n", "\n").strip()[:limit]


def normalize_card(obj: Any) -> Optional[Dict[str, str]]:
    if isinstance(obj, dict) and isinstance(obj.get("card"), dict):
        obj = obj["card"]
    if not isinstance(obj, dict):
        return None
    card = {k: clean_text(obj.get(k), CARD_LIMIT) for k in CARD_FIELDS}
    card = {k: v for k, v in card.items() if v}
    return card if card.get("name") else None


def memory_items(raw: Any) -> List[Dict[str, str]]:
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
    now_text: Optional[str] = None
    recall: List[Dict[str, str]] = field(default_factory=list)
    auto_memory: bool = False
    temp: bool = False
    tools: bool = False
    memory_index: str = ""
    ctx: int = 0
    card_id: str = ""
    lore: bool = False
    device: str = ""
    allow_low_vram: bool = False
    think_effort: str = ""
    enabled_tools: Optional[tuple] = None
    mode: str = "auto"
    conv_id: str = ""
    archive: List[Dict[str, Any]] = field(default_factory=list)
    scene_extra: List[str] = field(default_factory=list)
    prepared: bool = False
    perm_rules: Dict[str, str] = field(default_factory=dict)
    skills: List[Dict[str, Any]] = field(default_factory=list)
    autocompact: int = 0
    folded: List[Dict[str, str]] = field(default_factory=list)
    summary: str = ""
    raw_history: List[Dict[str, str]] = field(default_factory=list)
    force: Optional[tuple] = None
    preauth: Optional[tuple] = None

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
                   think_effort=_effort_key(opts.get("effort") or (d["gen"].get("effort") if isinstance(d.get("gen"), dict) else None)),
                   enabled_tools=(tuple(str(x)[:40] for x in opts["enabled_tools"][:64] if isinstance(x, str))
                                  if isinstance(opts.get("enabled_tools"), list) else None),
                   mode=str(opts.get("mode")) if opts.get("mode") in ("auto", "ask", "readonly") else "auto",
                   perm_rules={str(k)[:40]: v for k, v in list(opts["rules"].items())[:64] if v in ("allow", "ask", "deny")}
                   if isinstance(opts.get("rules"), dict) else {},
                   skills=[s for s in d["skills"][:16] if isinstance(s, dict)] if isinstance(d.get("skills"), list) else [],
                   autocompact=_num(opts.get("autocompact"), 0, -1, 1 << 20, int),
                   conv_id=str(d.get("conv_id") or "")[:64],
                   archive=[c for c in d["archive"][:2000] if isinstance(c, dict)] if isinstance(d.get("archive"), list) else [])

    def context_messages(self) -> List[Dict[str, Any]]:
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
        tail += [{"role": "scene", "content": s} for s in self.scene_extra]
        now = self.turn_now()
        if now:
            tail.append({"role": "scene", "content": now})
        return pre + [dict(m) for m in hist] + tail

    def turn_now(self) -> Optional[str]:
        if not self.now_text:
            return None
        prev = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), "")
        return self.now_text if (TIME_Q.search(self.message or "") or TIME_ASK.search(prev)) else None

    def turn_recall(self) -> List[Dict[str, str]]:
        note = dialog_note(self.message, self.history, self.card)
        if not note:
            return self.recall
        items = [{"source": m["source"], "time": m["time"], "text": m["text"]} for m in self.recall] + note
        return memory_items(items)


OFFICIAL_MODEL = re.compile(r"^NSLM-\d+-\d+[MB](-\d{4})?(-(GGUF|ONNX))?$")


def model_rank(name: str):
    m = re.search(r"-r(\d+)$", name)
    return (not OFFICIAL_MODEL.match(name), name.endswith("-Base"), -(int(m.group(1)) if m else 1), name)
TIME_Q = re.compile(
    r"幾點|幾號|幾月|幾日|幾年|哪一年|哪年|年份|星期|禮拜[一二三四五六日天幾]|週[一二三四五六日末幾]|周末|日期|"
    r"今天.{0,6}(?:幾|日子|什麼日)|明天|後天|昨天|前天|今年|現在.{0,4}(?:幾|時間|早上|晚上|中午|下午|白天|半夜|凌晨|什麼時候)|"
    r"早上還是晚上|白天還是晚上|什麼時候了|時間.{0,3}(?:多少|幾)|還有幾天|還要幾天|剩下?幾天|幾天後|月底|月初|倒數|連假|放假|"
    r"what time|what day|today|tonight", re.I)
TIME_ASK = re.compile(r"幾點|幾號|幾月幾|幾年|哪一年|哪年|年份|星期幾|禮拜幾|週幾|今天.{0,4}(?:日期|什麼日)|早上還是晚上|白天還是晚上|"
                      r"還有幾天|還要幾天|剩下?幾天|what time|what day", re.I)
_ASK_MINE = re.compile(r"我\s*(?:剛剛|剛才|方才|剛|上一句|前一句|上句|前面)\s*(?:都)?(?:說|講|問|提|打|傳)\s*(?:了|過|到)?\s*(?:什麼|甚麼|啥|些什麼)|"
                       r"我\s*(?:上一句|前一句|上一則|剛剛那句|剛才那句)\s*(?:話)?\s*(?:是|說|問)?\s*(?:什麼|甚麼|啥)|"
                       r"(?:重複|再說|複述)\s*(?:一次|一遍)?\s*我\s*(?:剛剛|剛才|上一句)")
_ASK_YOURS = re.compile(r"(?:你|妳)\s*(?:剛剛|剛才|方才|上一句|前一句)\s*(?:說|講|回|提|答)\s*(?:了|過)?\s*(?:什麼|甚麼|啥)")
_ASK_BOTH = re.compile(r"(?:我們)?\s*(?:剛剛|剛才)\s*(?:在)?\s*(?:聊|談|講|說)\s*(?:到|了)?\s*(?:什麼|甚麼|哪|啥)")


def dialog_note(message: str, history: List[Dict[str, str]], card: Optional[Dict[str, str]]) -> List[Dict[str, str]]:
    msg = message or ""
    mine, yours, both = _ASK_MINE.search(msg), _ASK_YOURS.search(msg), _ASK_BOTH.search(msg)
    if not (mine or yours or both):
        return []
    user_ref = (card or {}).get("user_ref") or "使用者"
    self_ref = (card or {}).get("self_ref") or (card or {}).get("name") or "助理"
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
    last_ai = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), None)
    cut = lambda s: s if len(s) <= 120 else s[:120] + "…"
    out = []
    if last_user and (mine or (both and not yours)):
        out.append({"source": "對話紀錄", "text": f"{user_ref}上一句說的是：「{cut(last_user)}」"})
    if last_ai and (yours or (both and not mine)):
        out.append({"source": "對話紀錄", "text": f"{self_ref}上一句說的是：「{cut(last_ai)}」"})
    return out


def prepare_turn(req: "ChatRequest", registry) -> Optional[str]:
    from . import mention
    from .recall import Recall
    registry.mode = req.mode
    registry.begin_turn(req.message or "")
    for m in list(req.folded) + list(req.history):
        if m.get("role") == "user":
            registry.urls.add_text(m.get("content") or "")
    req.prepared = True
    pre = getattr(req, "preauth", None)
    if pre:
        registry.preauthorized.add(registry._key(pre[0], pre[1]))
    window = 2 * req.history_turns if req.history_turns else 0
    overflow = list(req.folded) + req.history[:max(0, len(req.history) - window)]
    registry.recall = Recall(overflow, [] if req.temp else req.archive, card=req.card_id, adult=req.adult, current=req.conv_id)
    kb = getattr(registry, "kb", None)
    titles = kb.titles() if kb is not None else []
    for m in req.history:
        if m["role"] == "user" and ("@" in m["content"] or "＠" in m["content"]):
            m["content"] = mention.strip(m["content"], titles) or m["content"]
    p = mention.parse(req.message, titles)
    if p.error:
        return p.error
    if not p.mentions:
        return None
    if not req.tools:
        return ERR_TOOLS_OFF
    res = mention.resolve(p.mentions, registry, p.rest, req.enabled_tools)
    if res.error:
        return res.error
    req.message = p.rest
    req.recall = memory_items([{"source": m["source"], "time": m["time"], "text": m["text"]} for m in req.recall] + res.items)
    req.scene_extra = list(res.scene)
    return None


ERR_TOOLS_OFF = "工具的總開關是關的，到設定裡打開才能用 @來源"


CONFIRM_TIMEOUT = 120.0
PENDING: Dict[str, Dict[str, Any]] = {}


def decide_tool(cid: str, allow: bool, always: bool = False) -> bool:
    from .tools import ALWAYS
    ent = PENDING.get(cid)
    if ent is None:
        return False
    ent["allow"] = ALWAYS if (allow and always) else bool(allow)
    ent["ev"].set()
    return True


def tool_confirmer(events: "queue.Queue", stop: threading.Event) -> Callable[[str, Dict[str, Any], Any], Any]:
    def confirm(name: str, args: Dict[str, Any], tool: Any) -> Any:
        cid = uuid_short()
        ent = {"ev": threading.Event(), "allow": False}
        PENDING[cid] = ent
        events.put({"t": "confirm_tool", "id": cid, "name": name, "label": tool.label, "risk": tool.risk, "args": args, "always": True})
        deadline = time.time() + CONFIRM_TIMEOUT
        try:
            while not ent["ev"].wait(0.2):
                if stop.is_set() or time.time() > deadline:
                    break
        finally:
            PENDING.pop(cid, None)
        return ent["allow"]
    return confirm


def _effort_key(v) -> str:
    from nslm.protocol.render import THINK_EFFORTS
    if v in THINK_EFFORTS:
        return str(v)
    return next((k for k, lab in THINK_EFFORTS.items() if lab == v), "")


def supports_think_effort(model_path: Optional[Path]) -> bool:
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


def model_caps(model_path: Optional[Path]) -> Dict[str, Any]:
    if model_path is None:
        return {}
    for d in (model_path, model_path.parent):
        cap = d / "capabilities.json"
        try:
            if cap.exists():
                obj = json.loads(cap.read_text(encoding="utf-8"))
                return obj if isinstance(obj, dict) else {}
        except (OSError, ValueError):
            continue
    return {}


REMOTE_CAP_KEYS = ("tools", "tool_protocol", "tool_think", "tool_reflect", "think_effort", "compact")


def tools_of(caps: Dict[str, Any]) -> tuple:
    from .tools import TRAINED_TOOLS
    tools = caps.get("tools")
    if isinstance(tools, list) and tools and all(isinstance(t, str) for t in tools):
        return tuple(tools)
    return TRAINED_TOOLS


def model_tools(model_path: Optional[Path]) -> tuple:
    return tools_of(model_caps(model_path))


def model_tool_protocol(model_path: Optional[Path]) -> Dict[str, Any]:
    return tool_protocol_of(model_caps(model_path))


def tool_protocol_of(caps: Dict[str, Any]) -> Dict[str, Any]:
    v = caps.get("tool_protocol", 1)
    return {"tool_protocol": v if isinstance(v, int) and v in (1, 2, 3, 4) else 1, "tool_think": bool(caps.get("tool_think")),
            "tool_reflect": bool(caps.get("tool_reflect")),
            "compact": bool(caps.get("compact"))}


def apply_think_effort(s, model: Dict[str, Any], req: "ChatRequest") -> None:
    from nslm.protocol.render import think_budget
    if req.thinking:
        s.gen.max_think_tokens = think_budget(req.think_effort)
    s.think_effort = (req.think_effort or "mid") if (req.thinking and model.get("think_effort")) else None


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
                     max_think_tokens=_num(g.get("max_think_tokens"), 96, 16, 4096, int))


NOTES = {
    "NSLM-2-90M-1112-r3": "舊基底第三輪 SFT（身分修正）：身分與自稱 86%、知識 44%；成人模式未成年題還沒過，先別公開",
    "NSLM-2-90M-1112-r2": "舊基底第二輪 SFT（安全 v2）：安全關鍵題 81%（嚴格），角色一致 80%",
    "NSLM-2-90M-1112-r1": "舊基底第一輪 SFT：安全關鍵題 19%（只供比較）",
    "NSLM-2-90M-Base": "預訓練模型：沒有對話微調，只會接續文字",
    "NSLM-2-90M-Base-1112": "舊的預訓練模型：沒有對話微調，只會接續文字",
}


DEFAULT_CTX = 8192
CTX_CHOICES = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
LOCAL_MIN_FREE_MB = 1500


def gpu_list() -> List[Dict[str, Any]]:
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception:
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
    except Exception:
        pass
    return platform.processor() or "CPU"


class NeedConfirm(Exception):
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
    from .remote import http_json
    url = normalize_url(url)
    if not url:
        return {"ok": False, "error": "請輸入伺服器網址", "models": []}
    try:
        code, data = http_json(url, "/v1/models", api_key=api_key, timeout=timeout)
    except Exception as e:
        return {"ok": False, "error": f"連不上 {url}：{type(e).__name__}: {e}", "models": []}
    if code == 401:
        return {"ok": False, "error": "這台伺服器要求 API key（或 key 不對）", "models": []}
    if code != 200 or not isinstance(data, dict):
        msg = (data.get("error") or {}).get("message") if isinstance(data, dict) else ""
        return {"ok": False, "error": f"伺服器回 {code}：{msg or '不是 OpenAI 相容的 /v1/models'}", "models": []}
    models = [{"id": str(m.get("id")), "n_ctx": (m.get("meta") or {}).get("n_ctx"), "ctx_max": (m.get("meta") or {}).get("ctx_max"),
               "loaded": bool((m.get("meta") or {}).get("loaded")), "engine": bool(m.get("nslm_engine")),
               "caps": {k: v for k, v in (m.get("meta") or {}).items() if k in REMOTE_CAP_KEYS}}
              for m in data.get("data") or [] if m.get("id")]
    device = ""
    try:
        c2, props = http_json(url, "/props", api_key=api_key, timeout=timeout)
        if c2 == 200 and isinstance(props, dict):
            device = str(props.get("device") or "")
    except Exception:
        pass
    if models and not any(m["engine"] for m in models):
        return {"ok": False, "error": "這台是 OpenAI 相容伺服器，但不是 NSLM 伺服器（沒有 /nslm/engine）；WebUI 目前只能用 NSLM 伺服器的模型",
                "models": models, "device": device}
    return {"ok": True, "models": [m for m in models if m["engine"]], "device": device, "error": None}


class ModelRegistry:
    def __init__(self, root: Path, explicit: Optional[List[str]] = None, device: Optional[str] = None, idle_unload: float = 900,
                 remotes_file: Optional[Path] = None, cache_dir: Optional[Path] = None, llama_dir: Optional[Path] = None):
        from nslm.paths import repo_path
        self.root, self.device, self.idle_unload = Path(root), device, float(idle_unload or 0)
        self.llama_dir = llama_dir
        paths = [repo_path(p) for p in explicit] if explicit else sorted(
            d for d in (self.root / "models").glob("NSLM-2-*") if d.is_dir() and (any(d.glob("ckpt-*")) or (d / "model.safetensors").is_file()))
        self.models: Dict[str, Path] = {}
        for p in paths:
            self.models[p.parent.name if p.name.startswith("ckpt-") else p.name] = p
        self.models = {n: self.models[n] for n in sorted(self.models, key=model_rank)}
        self.remotes = RemoteStore(remotes_file)
        self.remote_models: Dict[str, Dict[str, Any]] = {}
        self.remote_status: Dict[str, Dict[str, Any]] = {}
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
                                                                    "ctx_max": m.get("ctx_max") or m.get("n_ctx"),
                                                                    "caps": m.get("caps") or {}, "device": st.get("device") or ""}
        return self.remote_status

    def add_local(self, name: str, path: Path) -> None:
        models = {**self.models, name: Path(path)}
        self.models = {n: models[n] for n in sorted(models, key=model_rank)}
        self._log(f"加入 {name}（{path}）")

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

    def devices(self) -> List[Dict[str, Any]]:
        out = [{"id": "auto", "label": "自動", "hint": "有 GPU 就用 GPU，記憶體不夠時會先問"}]
        for g in gpu_list():
            out.append({"id": f"cuda:{g['index']}", "label": f"GPU {g['index']} · {g['name']}", "free_mb": g["free_mb"],
                        "total_mb": g["total_mb"], "hint": f"剩 {g['free_mb']:,}／{g['total_mb']:,} MB"})
        cuda = bool(out[1:])
        for d in self.llama_gpus():
            if d.kind == "igpu" or not cuda:
                out.append({"id": f"vulkan:{d.name}", "label": f"{'內顯' if d.kind == 'igpu' else 'GPU'} · {d.description}",
                            "integrated": d.kind == "igpu", "total_mb": d.memory_mb,
                            "hint": "llama.cpp Vulkan" + ("，和系統共用記憶體" if d.kind == "igpu" else "") + "；模型要有 GGUF 版"})
        out.append({"id": "cpu", "label": f"CPU · {cpu_name()}", "hint": "不占 GPU；用 ONNX int8，第一次使用會先轉換模型（約 1 分鐘）"})
        return out

    def llama(self):
        from .gguf_engine import open_llama
        return open_llama(str(self.llama_dir)) if self.llama_dir else None

    def llama_gpus(self) -> List[Any]:
        try:
            lib = self.llama()
        except (OSError, RuntimeError) as e:
            self._log(f"llama.cpp 載入失敗，不能用內顯：{e}")
            self.llama_dir = None
            return []
        return lib.gpus() if lib else []

    def _resolve_device(self, device: Optional[str]) -> str:
        d = (device or self.device or "auto").strip().lower()
        if d in ("gpu", "cuda"):
            d = "cuda:0"
        if d == "auto":
            return "cuda:0" if gpu_list() else "cpu"
        if d.startswith("cuda:") or d == "cpu":
            return d
        if d.startswith("vulkan:") and any(f"vulkan:{g.name}".lower() == d for g in self.llama_gpus()):
            return next(f"vulkan:{g.name}" for g in self.llama_gpus() if f"vulkan:{g.name}".lower() == d)
        raise ValueError(f"不認得的裝置 {device!r}（可以用 auto、cuda:0、cpu，或裝置清單裡的內顯）")

    def cpu_export_dir(self, name: str) -> Path:
        p = self.models[name]
        return (p.parent if p.name.startswith("ckpt-") else p) / "onnx-int8"

    def needs_cpu_export(self, name: str, device: Optional[str]) -> bool:
        try:
            name = self.resolve(name)
            if self._is_remote(name) or name in self.loaded or self._resolve_device(device) != "cpu":
                return False
            from .engine import is_onnx_dir
            return not is_onnx_dir(self.cpu_export_dir(name))
        except Exception:
            return False

    def _cpu_engine(self, name: str, max_len: Optional[int] = None):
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
            except Exception as e:
                self._log(f"ONNX 轉換失敗，改用 PyTorch CPU：{e}")
        if is_onnx_dir(d):
            return OrtEngine(d, threads=2, spin=False, max_len=max_len)
        return load_engine(self.models[name], backend="auto", device="cpu", threads=4, max_len=max_len, spin=True)

    def _gguf_engine(self, name: str, device: str, max_len: int):
        from .gguf_engine import GgufEngine, gguf_file
        p = self.models[name]
        path = gguf_file(p.parent if p.name.startswith("ckpt-") else p)
        if path is None:
            raise ValueError(f"{name} 沒有 GGUF 版，不能用內顯：先用 scripts/deploy/export_gguf.py 轉（要 gguf 套件），或改用 CPU／GPU")
        return GgufEngine(self.llama(), path, device.split(":", 1)[1], max_len)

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
        if d.startswith("vulkan:"):
            g = next((g for g in self.llama_gpus() if f"vulkan:{g.name}" == d), None)
            return f"本機{'內顯' if g and g.kind == 'igpu' else ' GPU'} · {g.description if g else d}（llama.cpp Vulkan，{m.get('gguf', 'GGUF')}）"
        return "本機 CPU" + ("（ONNX int8）" if type(m.get("engine")).__name__ == "OrtEngine" else "")

    def max_len(self, name: str) -> Optional[int]:
        if name in self.loaded:
            return self.loaded[name]["engine"].max_len
        if self._is_remote(name):
            return self.remote_models[name].get("n_ctx")
        m = self.model_max_len(name)
        return min(m, DEFAULT_CTX) if m else None

    def caps_of(self, name: str) -> Dict[str, Any]:
        if self._is_remote(name):
            return dict(self.remote_models[name].get("caps") or {})
        return model_caps(self.models.get(name))

    def tools_of(self, name: str) -> tuple:
        return tools_of(self.caps_of(name))

    def tool_protocol_of(self, name: str) -> Dict[str, Any]:
        return tool_protocol_of(self.caps_of(name))

    def effective_ctx(self, name: str, ctx: int = 0) -> Optional[int]:
        m = self.model_max_len(name)
        if self._is_remote(name):
            return min(int(ctx), m) if ctx and m else (int(ctx) or None)
        want = int(ctx or 0) or DEFAULT_CTX
        return min(want, m) if m else (int(ctx) or None)

    def model_max_len(self, name: str) -> Optional[int]:
        if self._is_remote(name):
            return self.remote_models[name].get("ctx_max")
        try:
            from nslm.paths import resolve_checkpoint
            p = self.models[name]
            cfg = json.loads((resolve_checkpoint(p) / "config.json").read_text(encoding="utf-8"))
            return int(cfg.get("max_position_embeddings") or 0) or None
        except Exception:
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
                        "loaded": k in self.loaded, "device": "remote", "ctx": self.max_len(k), "ctx_max": v.get("ctx_max"),
                        "chat": not v["model"].endswith("-Base")})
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
        for n in ([name] if name else list(self.loaded)):
            m = self.loaded.pop(n, None)
            if m is None:
                continue
            if hasattr(m.get("engine"), "close"):
                try:
                    m["engine"].close()
                except Exception:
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
        name = self.resolve(name)
        with self._load_lock:
            remote = self._is_remote(name)
            dev = "remote" if remote else self._resolve_device(device)
            cur = self.loaded.get(name)
            eff = self.effective_ctx(name, ctx)
            if cur is not None and cur.get("device") != dev:
                self.unload(name, reason=f"改用 {dev}")
                cur = None
            if cur is not None and ctx and cur.get("ctx") != eff:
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
                    engine = HttpEngine(s["url"], model=v["model"], api_key=s.get("api_key"), timeout=180, n_ctx=eff)
                elif dev == "cpu":
                    engine = self._cpu_engine(name, eff)
                elif dev.startswith("vulkan:"):
                    engine = self._gguf_engine(name, dev, eff)
                else:
                    engine = load_engine(self.models[name], backend="auto", device=dev, threads=2, max_len=eff, spin=True)
                tok = self.tokenizer(name)
                self.loaded[name] = {"name": name, "engine": engine, "tok": tok, "session": ChatSession(engine, tok),
                                     "think_effort": bool(self.caps_of(name).get("think_effort")) if remote
                                     else supports_think_effort(self.models.get(name)),
                                     "tools": self.tools_of(name),
                                     **self.tool_protocol_of(name),
                                     "device": dev, "remote": self.remote_models[name]["server"] if remote else None, "ctx": eff,
                                     **({"gguf": engine.precision} if dev.startswith("vulkan:") else {})}
                self._warmup(engine)
                self._log(f"載入 {name}（{dev}，{time.perf_counter() - t0:.1f} 秒）")
        self.last_used = time.time()
        return self.loaded[name]

    @staticmethod
    def _warmup(engine) -> None:
        try:
            engine.feed(list(range(10, 42)))
            for t in range(16):
                engine.feed([100 + t])
        except Exception:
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


from nslm.protocol.render import THINK_BUDGET as _THINK_BUDGET

EFFORTS = dict(_THINK_BUDGET)


def context_usage(tok, req: ChatRequest, max_len: Optional[int] = None) -> Dict[str, Any]:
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


GEN_LOCK = threading.Lock()


class _Stop(Exception):
    cancel = True


def _usage_or_none(model: Dict[str, Any], req: ChatRequest, max_len: int) -> Optional[Dict[str, Any]]:
    try:
        return context_usage(model["tok"], req, max_len)
    except Exception:
        return None


def stream_reply(reg: ModelRegistry, req: ChatRequest, stop: threading.Event, default_max: int = 320,
                 batch_seconds: float = 0.04, tools: Any = None, conv: Any = None) -> Iterator[Dict[str, Any]]:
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
        try:
            _work()
        except BaseException as e:
            events.put({"t": "error", "msg": f"生成失敗：{type(e).__name__}：{e}"})
        finally:
            events.put(None)

    def _work():
        with GEN_LOCK:
            try:
                if hasattr(reg, "resolve") and reg.resolve(req.model) not in reg.loaded:
                    events.put({"t": "status", "msg": "loading"})
                    if isinstance(reg, ModelRegistry) and reg.needs_cpu_export(req.model, req.device or None):
                        events.put({"t": "status", "msg": "exporting"})
                if isinstance(reg, ModelRegistry):
                    model = reg.get(req.model, device=req.device or None, allow_low_vram=req.allow_low_vram, ctx=req.ctx)
                else:
                    model = reg.get(req.model)
            except NeedConfirm as e:
                events.put({"t": "confirm", **e.info})
                events.put(None)
                return
            except Exception as e:
                events.put({"t": "error", "msg": f"模型載入失敗：{e}"})
                events.put(None)
                return
            t0 = time.perf_counter()
            first = [0.0]
            if req.tools and tools is not None:
                _agent_worker(model, req, tools, stop, events, default_max, t0, reg, post_check, conv)
                events.put(None)
                return
            s, eng = model["session"], model["engine"]
            owner = model.get("owner")
            if owner is not None and owner is not s:
                s.cache = []
                eng.reset()
            model["owner"] = s
            s.persona, s.user_nickname, s.system = req.card, req.user_nickname, req.system
            s.enable_thinking, s.enable_adult, s.gen = req.thinking, req.adult, gen_config(req.gen, default_max)
            apply_think_effort(s, model, req)
            if req.thinking:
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
                if conv is not None:
                    from . import harness
                    for hev in harness.finish(req, conv, {"context_tokens": eng.pos, "gen_tokens": n, "stop_reason": res.stop_reason,
                                                          "model": model["name"]}, res.final_text + (add or ""), (),
                                              max_len=eng.max_len, reasoning=getattr(res, "reasoning", "") or ""):
                        events.put(hev)
                events.put({"t": "done", "text": res.final_text + (add or ""), "stats": {
                    "tokens": n, "think_tokens": res.think_tokens, "seconds": round(dt, 2), "ttft": round(ttft, 2),
                    "tps": round(max(n - 1, 1) / max(t1 - (first[0] or t0), 1e-6), 1), "reused": getattr(s, "last_reused", 0),
                    "stop": res.stop_reason, "ctx": [eng.pos, eng.max_len], "model": model["name"],
                    "ctx_parts": _usage_or_none(model, req, eng.max_len),
                    "errors": [str(x) for x in (res.errors or [])], "guard_post": bool(add)}})
            except _Stop:
                s.messages = s.messages[:-1]
            except Exception as e:
                events.put({"t": "error", "msg": f"生成失敗：{e}"})
        events.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        ev = events.get()
        if ev is None:
            return
        if ev["t"] in ("think", "text"):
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
                  reg, post_check, conv: Any = None) -> None:
    from . import harness
    from .engine import ContextFull
    first = [0.0]
    for rec in registry.take_log():
        if rec.by_user:
            events.put({"t": "tool", "name": rec.name, "label": rec.label, "risk": rec.risk, "args": rec.args,
                        "result": rec.result[:200], "undo": None, "by_user": True})
    registry.confirm = tool_confirmer(events, stop)

    def on_event(ev):
        if stop.is_set():
            raise _Stop()
        if not first[0] and ev.type in ("think_delta", "text_delta"):
            first[0] = time.perf_counter()
        if ev.type == "think_delta":
            events.put({"t": "think", "d": ev.data["text"]})
        elif ev.type == "text_delta":
            events.put({"t": "text", "d": ev.data["text"]})
        elif ev.type == "tool_call":
            events.put({"t": "tool_start", "name": ev.data.get("name"), "args": ev.data.get("args") or {}})
        elif ev.type == "tool_result":
            rec = next((r for r in reversed(registry.log) if r.name == ev.data.get("name")), None)
            tool = registry.tools.get(str(ev.data.get("name")))
            events.put({"t": "tool", "name": ev.data.get("name"), "label": rec.label if rec else (tool.label if tool else ""),
                        "risk": rec.risk if rec else (tool.risk if tool else ""), "args": rec.args if rec else {},
                        "result": str(ev.data.get("result", ""))[:200], "undo": rec.undo if rec else None,
                        **({"sub": True} if ev.data.get("sub") else {})})

    try:
        g = gen_config(req.gen, default_max)
        from nslm.protocol.render import think_budget
        g.max_think_tokens = think_budget(req.think_effort)
        out = harness.run(model, req, registry, g, on_event, True)
    except _Stop:
        return
    except ContextFull as e:
        events.put({"t": "error", "msg": f"這段對話太長了，請開新對話（{e}）"})
        return
    except Exception as e:
        events.put({"t": "error", "msg": f"生成失敗：{e}"})
        return
    res, st, sess = out["result"], out["stats"], out["session"]
    t1 = time.perf_counter()
    text = out["text"]
    add = post_check(req.message, text, req.card)
    if add:
        events.put({"t": "text", "d": add})
    reg.last_used = time.time()
    n = st.get("gen_tokens") or res.gen_tokens
    log = registry.take_log()
    compacted = False
    if conv is not None:
        st["model"] = model["name"]
        for hev in harness.finish(req, conv, st, text + (add or ""), log, max_len=sess.engine.max_len,
                                  reasoning=out.get("reasoning") or "", summarize=harness.model_summarizer(model, req.card)):
            compacted = compacted or hev.get("t") == "compact"
            events.put(hev)
    events.put({"t": "done", "text": text + (add or ""), "stats": {
        "tokens": n, "think_tokens": st.get("think_tokens", res.think_tokens), "seconds": round(t1 - t0, 2),
        "ttft": round(((first[0] or t1) - t0), 2),
        "tps": round(st.get("tok_s") or 0.0, 1), "reused": out["reused"], "stop": res.stop_reason,
        "ctx": [st.get("context_tokens", 0), sess.engine.max_len], "model": model["name"], "ctx_parts": sess.context_parts(),
        "errors": [], "guard_post": bool(add), "engine": "session", "rebuilt": out["rebuilt"],
        "tools": [{"name": r.name, "label": r.label, "risk": r.risk, "undo": r.undo} for r in log],
        "interventions": st.get("interventions", 0), "passes": out["passes"],
        **({"forced": req.force[0]} if req.force else {})}})
    if compacted:
        model["agent"] = None
        return
    try:
        if model.get("agent") is not None:
            sess.idle()
    except Exception:
        model["agent"] = None


_SAFE_ID = re.compile(r"[^0-9A-Za-z_\-一-鿿]+")


def card_entry(cid: str, v2: Dict[str, Any], builtin: bool = False) -> Dict[str, Any]:
    from nslm import cards as C
    rep = C.validate(v2)
    meta = v2.get("meta") or {}
    return {"id": cid, "card": C.compile_persona(v2), "v2": v2, "greeting": v2.get("greeting", ""),
            "intro": meta.get("intro") or v2.get("identity", ""), "warnings": rep.warnings, "errors": rep.errors,
            "has_lore": bool(v2.get("lore")), **({"builtin": True} if builtin else {})}


class CardStore:
    EXTS = (".yaml", ".yml", ".json")

    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _files(self) -> Dict[str, Path]:
        out: Dict[str, Path] = {}
        for ext in reversed(self.EXTS):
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
        except Exception:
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
