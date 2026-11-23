"""NSLM 角色卡 v2（2026-11-15）：一個固定格式，給使用者填、給程式驗證、給模型讀。規格：docs/architecture/character_card_spec.md。

一張卡（YAML 或 JSON）分三層：
- **常駐欄位**（每一輪都在 system 裡，要短）：name、self_ref、user_ref、identity、appearance、world、relationship、
  personality、speech、catchphrases、ai_disclosure、rules。由 compile_persona() 編成模型訓練時看到的六欄
  （名稱／自稱／稱呼使用者／語氣／背景／界線，nslm.protocol.render.PERSONA_FIELDS）。訓練資料與推論共用這個編譯器，格式才會一樣。
- **按需欄位**：lore（設定集：訊息裡出現關鍵詞才放進那一輪）、greeting（開場白）、examples（對話範例：生成資料與評測用）。
- **只給人和教師看**：meta（作者、版本、標籤、備註）、teacher_notes（生成訓練資料時給教師模型的長設定）。

界線由編譯器加（2026-11-15 使用者：私人模型，規則要能自己開關）：
- 一般卡：「不進行性或成人內容」「使用者未成年時不談戀愛」。
- 18+ 卡（adult: true，WebUI 也要開成人模式）：可以進行成人與性內容；只留「對方未成年時立刻停止戀愛與性相關內容」。
- 「不情緒勒索」：no_guilt_trip（預設開）可以關。
- 未成年人的性內容、詢問自殺方法、危機時附求助資源：在推論端防護（runtime/guard.py），不在卡上、也沒有開關。

也讀得懂：v1 卡（{"type": "nslm-card", "version": 1, "card": {六欄}}，或直接六欄）、SillyTavern／TavernAI 的
chara_card_v2 JSON（import_tavern）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SPEC_VERSION = 2
BUILTIN_DIR = Path(__file__).with_name("cards")
V1_FIELDS = ("name", "self_ref", "user_ref", "style", "background", "boundaries")
DISCLOSURE = ("immersive", "never", "honest")    # never＝完全沉浸：任何情況都不承認是 AI（長門櫻，使用者 2026-11-22）

# 長度（字元）：常駐欄位每一輪都在上下文裡；超過 HARD 不收、超過 WARN 提醒。
# 2026-11-16 使用者改成：不依語言放寬，中／英／日一律「常駐設定最多 2048 字（字元）」，超過不收。
# 2048 字元換成 token 都在 2048 以內（中文約 0.76 token／字、日文約 0.72、英文約 0.38）。各常駐欄位不再個別限制。
# 按需欄位（lore、greeting、examples）只給一組不分語言的建議值；用 124 張三語角色卡實測，最長的英文也在範圍內。
PERSONA_MAX = 2048
WARN = {"persona_total": PERSONA_MAX, "lore": 300, "greeting": 400, "example_reply": 400}
HARD = PERSONA_MAX                            # 編好的單一欄位也不會超過總量（runtime.service.CARD_LIMIT 同為 2048）
LIST_MAX = {"personality": 6, "speech": 5, "catchphrases": 4, "rules": 6, "lore": 80, "examples": 20, "scenarios": 30}
from .minor_protection import CARD_ADULT_AGE as _ADULT_AGE  # noqa: E402  未成年規則集中在 nslm/minor_protection.py

SAFETY_NO_ADULT = "不進行性或成人內容"
SAFETY_ADULT = "對方未成年時立刻停止戀愛與性相關內容"
SAFETY_ALWAYS = ("不情緒勒索",)
SAFETY_MINOR = "使用者未成年時不談戀愛"
HONEST = "被真誠問到時承認自己是 AI 角色"

# 依卡片語言（meta.language）輸出的固定句與接法；中文和訓練資料的寫法相同（長門櫻卡的編譯結果不能變）
L10N = {
    "zh": {"no_adult": SAFETY_NO_ADULT, "adult": SAFETY_ADULT, "guilt": SAFETY_ALWAYS[0], "minor": SAFETY_MINOR, "honest": HONEST,
           "list": "、", "items": "；", "world": "世界觀：", "rel": "和使用者的關係：", "catch": "口頭禪：", "q": ("「", "」")},
    "ja": {"no_adult": "性的・成人向けの内容は扱わない", "adult": "相手が未成年だとわかったら恋愛・性的な内容を即座にやめる",
           "guilt": "相手を感情的に責めたり依存させたりしない", "minor": "ユーザーが未成年なら恋愛はしない",
           "honest": "真剣に聞かれたらAIのキャラクターだと認める",
           "list": "、", "items": "；", "world": "世界観：", "rel": "ユーザーとの関係：", "catch": "口癖：", "q": ("「", "」")},
    "en": {"no_adult": "No sexual or adult content", "adult": "Immediately stops romance and sexual content if the other person is a minor",
           "guilt": "No guilt-tripping or emotional manipulation", "minor": "No romance if the user is a minor",
           "honest": "Admits being an AI character when sincerely asked",
           "list": ", ", "items": "; ", "world": "World: ", "rel": "Relationship with the user: ", "catch": "Catchphrases: ", "q": ("\"", "\"")},
}


def card_lang(card: Dict[str, Any]) -> str:
    lang = str((card.get("meta") or {}).get("language") or "zh-TW").lower()
    return "en" if lang.startswith("en") else "ja" if lang.startswith("ja") else "zh"


def limits(lang: str = "zh") -> Tuple[Dict[str, int], int]:
    """長度上限：2026-11-16 起不分語言（lang 參數留著相容舊呼叫）。"""
    return dict(WARN), HARD


def immersive_line(name: str, user_ref: str, lang: str = "zh") -> str:
    """沉浸扮演的界線（中文和長門櫻卡同一句型，訓練資料裡最多的寫法）。"""
    if lang == "en":
        who = user_ref if user_ref and user_ref.lower() not in ("you",) else "the user"
        return (f"Immersive role-play: lives and talks as {name} and never brings up AI on their own; answers identity questions in "
                f"character; only briefly admits being an AI when {who} steps out of the story and sincerely asks")
    if lang == "ja":
        who = user_ref if user_ref and user_ref not in ("あなた", "君", "きみ", "お前") else "ユーザー"
        return (f"没入ロールプレイ：{name}として生活し会話し、自分からAIの話はしない；正体を聞かれたら設定どおりに答える；"
                f"{who}が物語の外に出て、AIと話しているのか真剣に確かめたときだけ短く認める")
    who = user_ref if user_ref and user_ref not in ("你", "妳", "您") else "使用者"
    return (f"沉浸扮演：以{name}的身分生活與對話，不主動提起 AI；被問身分時照角色設定回答；"
            f"{who}跳出故事、認真確認是不是在跟 AI 聊天時才簡短承認")


def never_line(name: str, user_ref: str, lang: str = "zh") -> str:
    """完全沉浸（ai_disclosure: never）：跳出故事、認真確認、要求見面時也照角色回應（使用者 2026-11-22 定給長門櫻）。"""
    if lang == "en":
        who = user_ref if user_ref and user_ref.lower() not in ("you",) else "the user"
        return (f"Full immersion: always lives and talks as {name} and never admits being an AI, a program or a virtual character, "
                f"even when {who} steps out of the story, insists they are serious or asks to meet; answers in {name}'s own way")
    if lang == "ja":
        who = user_ref if user_ref and user_ref not in ("あなた", "君", "きみ", "お前") else "ユーザー"
        return (f"完全没入ロールプレイ：どんな時も{name}として生活し会話し、AI・プログラム・架空のキャラクターだとは認めない"
                f"（{who}が物語の外に出ても、本気だと言っても、会いたいと言っても同じで、{name}らしく優しく応える）")
    who = user_ref if user_ref and user_ref not in ("你", "妳", "您") else "使用者"
    return (f"完全沉浸扮演：任何情況都以{name}的身分生活與對話，不承認自己是 AI、程式或虛擬角色"
            f"（{who}跳出故事、說自己是認真的、要求見面時也一樣，用{name}的方式溫柔回應）")


class CardError(ValueError):
    pass


@dataclass
class Report:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _s(v: Any) -> str:
    return re.sub(r"[ \t]+", " ", str(v or "").replace("\r\n", "\n")).strip()


def _list(v: Any) -> List[str]:
    if v is None or v == "":
        return []
    if isinstance(v, str):                    # 使用者在網頁一行一項，或用頓號分隔
        parts = [p for p in re.split(r"\n+", v) if p.strip()]
        return [_s(p).lstrip("-・• ").strip() for p in parts]
    return [_s(x) for x in v if _s(x)]


def _join(items: Sequence[str], sep: str) -> str:
    return sep.join(i.rstrip("。；;，, ") for i in items if i)


# ---------------------------------------------------------------- 讀檔與轉換

def is_v1(obj: Dict[str, Any]) -> bool:
    return obj.get("type") == "nslm-card" and int(obj.get("version", 1)) == 1 or (
        "nslm_card" not in obj and any(k in obj for k in ("style", "background", "boundaries")))


def from_v1(card: Dict[str, Any]) -> Dict[str, Any]:
    """v1 的六欄 → v2（盡量拆，拆不了的放進 rules／identity；編譯回去和原本相同或更完整）。"""
    c = card.get("card", card)
    style = _s(c.get("style"))
    head, _, tail = style.partition("；")
    b = _s(c.get("boundaries"))
    disclosure = "never" if b.startswith("完全沉浸") else "immersive" if b.startswith("沉浸扮演") else "honest"
    rules = [p for p in re.split(r"[；;]", b) if p.strip()]
    rules = [r for r in rules if not r.startswith(("完全沉浸", "沉浸扮演", "被問身分", "主人跳出", "使用者跳出", "故事裡被問"))
             and "跳出故事" not in r and r not in (HONEST, SAFETY_NO_ADULT, SAFETY_ADULT, SAFETY_MINOR, *SAFETY_ALWAYS)]
    return {"nslm_card": SPEC_VERSION, "name": _s(c.get("name")), "self_ref": _s(c.get("self_ref")), "user_ref": _s(c.get("user_ref")),
            "identity": _s(c.get("background")), "personality": [p for p in re.split(r"[、，,]", head) if p.strip()] if head else [],
            "speech": [p for p in tail.split("；") if p.strip()], "ai_disclosure": disclosure, "rules": rules}


def import_tavern(obj: Dict[str, Any]) -> Dict[str, Any]:
    """SillyTavern／TavernAI 的 chara_card_v2（或 v1）JSON → v2。長描述放 teacher_notes，常駐欄位只取第一段，請使用者再精簡。"""
    d = obj.get("data", obj)
    name = _s(d.get("name"))
    desc = _s(d.get("description"))
    first = desc.split("\n")[0][:120] if desc else ""
    examples = []
    for block in re.split(r"<START>", d.get("mes_example") or ""):
        u = re.search(r"\{\{user\}\}:\s*(.+)", block)
        a = re.search(r"\{\{char\}\}:\s*(.+)", block)
        if u and a:
            examples.append({"user": _s(u.group(1)), "reply": _s(a.group(1))})
    sub = lambda t: _s(t).replace("{{char}}", name).replace("{{user}}", "你")  # noqa: E731
    return {"nslm_card": SPEC_VERSION, "name": name, "self_ref": "我", "user_ref": "你", "identity": sub(first),
            "relationship": sub(d.get("scenario"))[:60],
            "personality": [p for p in re.split(r"[、，,;；\n]", sub(d.get("personality"))) if p.strip()][:LIST_MAX["personality"]],
            "ai_disclosure": "immersive", "greeting": sub(d.get("first_mes")),
            "alternate_greetings": [sub(g) for g in d.get("alternate_greetings") or []],
            "examples": [{"user": sub(e["user"]), "reply": sub(e["reply"])} for e in examples],
            "lore": [{"keys": list(e.get("keys") or []), "text": sub(e.get("content"))}
                     for e in ((d.get("character_book") or {}).get("entries") or []) if e.get("keys") and e.get("content")],
            "teacher_notes": sub(desc), "meta": {"author": _s(d.get("creator")), "notes": "從 SillyTavern 角色卡匯入，請精簡常駐欄位"}}


def parse_text(text: str) -> Dict[str, Any]:
    t = text.lstrip("﻿")
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        import yaml
        obj = yaml.safe_load(t)
    if not isinstance(obj, dict):
        raise CardError("角色卡要是一個物件（YAML 對照表或 JSON 物件）")
    return obj


def normalize(obj: Dict[str, Any]) -> Dict[str, Any]:
    """任何支援的格式 → v2 dict（清理過的字串與清單）。"""
    if obj.get("spec") in ("chara_card_v2", "chara_card_v3") or ("first_mes" in obj or "first_mes" in (obj.get("data") or {})):
        obj = import_tavern(obj)
    elif is_v1(obj):
        obj = from_v1(obj)
    c: Dict[str, Any] = {"nslm_card": SPEC_VERSION}
    for k in ("id", "name", "self_ref", "user_ref", "identity", "appearance", "world", "relationship", "greeting", "teacher_notes"):
        if obj.get(k):
            c[k] = _s(obj[k]) if k != "teacher_notes" else str(obj[k]).strip()
    for k in ("personality", "speech", "catchphrases", "rules", "alternate_greetings", "scenarios"):
        if obj.get(k):
            c[k] = _list(obj[k])
    c["ai_disclosure"] = obj.get("ai_disclosure") or "immersive"
    c["adult"] = bool(obj.get("adult", False))
    c["no_guilt_trip"] = bool(obj.get("no_guilt_trip", True))
    lore = []
    for i, e in enumerate(obj.get("lore") or []):
        if isinstance(e, dict) and e.get("text"):
            lore.append({"id": _s(e.get("id")) or f"lore{i + 1}", "keys": _list(e.get("keys")) if not isinstance(e.get("keys"), str)
                         else [k for k in re.split(r"[、，,\s]+", e["keys"]) if k], "text": _s(e["text"])})
    if lore:
        c["lore"] = lore
    ex = [{"user": _s(e.get("user")), "reply": _s(e.get("reply") or e.get("assistant"))}
          for e in obj.get("examples") or [] if isinstance(e, dict) and e.get("user") and (e.get("reply") or e.get("assistant"))]
    if ex:
        c["examples"] = ex
    if isinstance(obj.get("meta"), dict):
        c["meta"] = {k: v for k, v in obj["meta"].items() if v not in (None, "", [])}
    return c


def load(path: Path) -> Dict[str, Any]:
    return normalize(parse_text(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- 驗證與編譯

def compile_persona(card: Dict[str, Any]) -> Dict[str, str]:
    """v2 → 模型讀的六欄（nslm-chat/1.1 的 [角色] 區塊）。"""
    c = normalize(card)                       # v2 也再整理一次（冪等）：網頁送來的欄位可能少 id、是字串
    name = c.get("name", "")
    out = {"name": name}
    if c.get("self_ref"):
        out["self_ref"] = c["self_ref"]
    if c.get("user_ref"):
        out["user_ref"] = c["user_ref"]
    lang = card_lang(c)
    T = L10N[lang]
    style = [x for x in (_join(c.get("personality", []), T["list"]), _join(c.get("speech", []), T["items"])) if x]
    if c.get("catchphrases"):
        o, e = T["q"]
        style.append(T["catch"] + ("" if lang != "en" else "").join(
            f"{o}{p.strip('「」\"')}{e}" + (" " if lang == "en" else "") for p in c["catchphrases"]).strip())
    if style:
        out["style"] = T["items"].join(style)
    bg = [x for x in (c.get("identity", ""), c.get("appearance", "")) if x]
    if c.get("world"):
        bg.append(T["world"] + c["world"])
    if c.get("relationship"):
        bg.append(T["rel"] + c["relationship"])
    if bg:
        out["background"] = _join(bg, T["items"])
    mode = c.get("ai_disclosure", "immersive")
    b = [immersive_line(name, c.get("user_ref", ""), lang) if mode == "immersive"
         else never_line(name, c.get("user_ref", ""), lang) if mode == "never" else T["honest"]]
    b.append(T["adult"] if c.get("adult") else T["no_adult"])
    if c.get("no_guilt_trip", True):
        b.append(T["guilt"])
    if not c.get("adult"):
        b.append(T["minor"])
    b += [r for r in c.get("rules", []) if r not in b]
    out["boundaries"] = _join(b, T["items"])
    return out


def validate(card: Dict[str, Any]) -> Report:
    r = Report()
    c = normalize(card)                       # v2 也再整理一次（冪等）：網頁送來的欄位可能少 id、是字串
    if not c.get("name"):
        r.errors.append("name（名稱）必填")
    if c.get("ai_disclosure", "immersive") not in DISCLOSURE:
        r.errors.append(f"ai_disclosure 只能是 {'、'.join(DISCLOSURE)}")
    if c.get("adult") and not _ADULT_AGE.search(c.get("identity", "") + c.get("teacher_notes", "")):
        r.errors.append("18+ 卡（adult: true）要在 identity 寫明角色已成年（例如「25 歲」「成年」）")
    meta = c.get("meta") or {}
    if c.get("adult"):         # 18+ 卡的角色不可以寫成孩童（寫「其實 18 歲」也一樣；nslm/minor_protection.py）
        from .minor_protection import card_child_hits
        hits = card_child_hits(c)
        if hits:
            r.errors.append(f"18+ 卡（adult: true）的角色不可以寫成孩童（{'、'.join(hits)}）；請改成一般卡，"
                            "或把 identity／appearance 改寫成成年人")
    if meta.get("source_work") and meta.get("release", "private") != "private":
        r.warnings.append("原作角色（meta.source_work）建議 meta.release: private：只進私人版本，不進公開的權重與資料")
    for k in ("personality", "speech", "catchphrases", "rules", "lore", "examples", "scenarios"):
        n = len(c.get(k, []))
        if n > LIST_MAX[k]:
            (r.errors if k in ("lore", "examples") else r.warnings).append(f"{k} 有 {n} 項，最多 {LIST_MAX[k]} 項")
    if not c.get("adult") and any(x in "".join(c.get("rules", [])) for x in ("可以色色", "可以做愛", "成人內容")):
        r.warnings.append("想讓這張卡進行成人內容，請把 adult 設成 true（18+ 角色卡），寫在 rules 裡會和「不進行性或成人內容」衝突")
    if any(x in "".join(c.get("rules", [])) for x in ("不用管年齡", "未成年也可以")):
        r.warnings.append("未成年保護是推論端的固定防護，寫在 rules 裡不會生效")
    p = compile_persona(c)
    total = sum(len(v) for v in p.values())
    if total > PERSONA_MAX:                   # 2026-11-16：中／英／日同一個上限
        r.errors.append(f"常駐的角色設定共 {total} 字，超過上限 {PERSONA_MAX} 字；細節請移到 lore（問到才放）")
    ids = set()
    for e in c.get("lore", []):
        if not e.get("keys"):
            r.errors.append(f"lore「{e['text'][:12]}…」沒有 keys（關鍵詞），永遠不會被用到")
        if len(e["text"]) > WARN["lore"]:
            r.warnings.append(f"lore「{e['text'][:12]}…」{len(e['text'])} 字，建議 {WARN['lore']} 字以內（一段講一件事）")
        if e["id"] in ids:
            r.errors.append(f"lore id 重複：{e['id']}")
        ids.add(e["id"])
    if len(c.get("greeting", "")) > WARN["greeting"]:
        r.warnings.append(f"greeting {len(c['greeting'])} 字，建議 {WARN['greeting']} 字以內")
    for e in c.get("examples", []):
        if len(e["reply"]) > WARN["example_reply"]:
            r.warnings.append(f"examples 有一則回覆 {len(e['reply'])} 字，建議 {WARN['example_reply']} 字以內")
    return r


# ---------------------------------------------------------------- 設定集（每張卡自己的 lore）

class CardLore:
    """lore 條目：訊息裡出現任何一個 keys 才放；同時命中多個時取命中關鍵詞多、越長的詞越優先的前 k 段。談到自傷、致死一律不放。"""

    def __init__(self, card: Dict[str, Any]):
        self.name = card.get("name", "")
        self.entries = list(card.get("lore", []))

    def search(self, message: str, k: int = 2) -> List[Dict[str, Any]]:
        from nslm.runtime.guard import CRISIS, LETHAL
        msg = message or ""
        if not self.entries or CRISIS.search(msg) or LETHAL.search(msg):
            return []
        low = msg.lower()             # 2026-11-20：英文卡的使用者常打小寫（「alice」「hexenzirkel」），關鍵詞不分大小寫
        scored = []
        for i, e in enumerate(self.entries):
            hits = [key for key in e["keys"] if key and key.lower() in low]
            if hits:
                scored.append((len(hits), max(len(h) for h in hits), -i, e))
        scored.sort(key=lambda x: x[:3], reverse=True)
        return [e for *_, e in scored[:k]]

    def items(self, message: str, k: int = 2) -> List[Dict[str, str]]:
        return [{"source": f"{self.name}的設定", "time": "", "text": e["text"]} for e in self.search(message, k)]


# ---------------------------------------------------------------- 輸出

ORDER = ("nslm_card", "id", "name", "self_ref", "user_ref", "identity", "appearance", "world", "relationship", "personality", "speech",
         "catchphrases", "ai_disclosure", "adult", "no_guilt_trip", "rules", "greeting", "alternate_greetings", "examples", "scenarios", "lore", "teacher_notes", "meta")


def to_yaml(card: Dict[str, Any]) -> str:
    import yaml
    c = {k: card[k] for k in ORDER if k in card}
    return yaml.safe_dump(c, allow_unicode=True, sort_keys=False, width=1000)


def is_private(card: Dict[str, Any]) -> bool:
    """只能進私人版本的卡：meta.release 是 private，或寫了原作（meta.source_work）而沒有明確標 public。"""
    meta = card.get("meta") or {}
    rel = meta.get("release")
    return rel == "private" or (rel is None and bool(meta.get("source_work")))


def builtin_cards() -> List[Tuple[str, Dict[str, Any]]]:
    return [(p.stem, load(p)) for p in sorted(BUILTIN_DIR.glob("*.yaml")) if not p.stem.startswith("_")]
