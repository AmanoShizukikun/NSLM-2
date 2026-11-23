"""使用者記憶庫 v2（WebUI 用；設計見 docs/architecture/memory_system.md）。

- 檔案卡（facts）：一個鍵一個現在有效的值（名字、生日、住處、工作…），每次都放進上下文；可以多值的鍵（過敏、喜歡、討厭）
  用「鍵:值」當唯一鍵。雙時間戳：recorded_at（寫入時間）＋ valid_from／valid_to（在現實中成立的期間）；同一個鍵有新值時，
  舊的那筆 valid_to＝現在，歷史保留。
- 筆記（notes）：事件、心情、約定；用目前這句話以字元 bigram 搜出相關的前幾筆放進上下文。
- 帳本（ledger.jsonl）：每輪對話與每次記憶增刪都追加，只增不改；「忘掉」只是讓那筆不再出現在視圖。
- 策略：密碼、身分證、卡號、電話這類敏感資料不記。
- 規則抽取 extract()：只抓明講的事實（「我住在台中」「我對花生過敏」「幫我記住…」），在回覆送完之後的背景執行。
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SENSITIVE = re.compile(r"密碼|password|驗證碼|身分證|身份證|[A-Z][12]\d{8}|09\d{2}-?\d{3}-?\d{3}|\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}|信用卡|卡號|帳號|提款")
MULTI_KEYS = ("過敏", "喜歡", "討厭", "寵物", "重要的人")
_WS = re.compile(r"\s+")
_CJK = r"一-鿿"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _grams(text: str) -> set:
    t = _WS.sub("", (text or "").lower())
    return {t[i:i + 2] for i in range(len(t) - 1)} | set(t)


@dataclass
class Fact:
    key: str                     # 例如「住處」或「過敏:花生」
    value: str
    text: str                    # 給模型看的句子（第三人稱）：「使用者住在台中」
    recorded_at: str = field(default_factory=now_iso)
    valid_from: str = field(default_factory=now_iso)
    valid_to: Optional[str] = None
    source: str = "使用者自述"
    id: str = field(default_factory=lambda: "f" + uuid.uuid4().hex[:8])

    @property
    def current(self) -> bool:
        return self.valid_to is None


@dataclass
class Note:
    text: str
    tags: str = ""
    time: str = field(default_factory=now_iso)
    source: str = "使用者自述"
    last_used: Optional[str] = None
    uses: int = 0
    id: str = field(default_factory=lambda: "n" + uuid.uuid4().hex[:8])


# ----------------------------------------------------------------------------- 規則抽取
_TERM = r"[^，。！？!?、,.\s~～]{1,12}"
RULES: List[Tuple[re.Pattern, str, str]] = [
    (re.compile(rf"我(?:的)?生日(?:是|在)?\s*(\d{{1,2}}\s*月\s*\d{{1,2}}\s*[日號号]?)"), "生日", "使用者的生日是{v}"),
    (re.compile(rf"我(?:現在|目前)?(?:住在|搬到了?|搬去了?|搬來)\s*([{_CJK}]{{2,8}}?)(?:了|啦|喔|囉|，|。|！|$|\s)"), "住處", "使用者住在{v}"),
    (re.compile(rf"我(?:現在|目前)?在\s*([{_CJK}A-Za-z0-9]{{2,12}}?)(?:上班|工作|實習)"), "工作", "使用者在{v}工作"),
    (re.compile(rf"我(?:的工作|的職業)?是\s*(?:一[個名位])?\s*((?:工程師|老師|教師|護理師|醫師|醫生|設計師|業務|會計|律師|廚師|司機|店員|公務員|研究生|大學生|上班族|自由業|作家|主管|老闆|軟體工程師|前端工程師|後端工程師))"), "工作", "使用者的工作是{v}"),
    (re.compile(rf"我對\s*({_TERM}?)\s*過敏"), "過敏", "使用者對{v}過敏"),
    (re.compile(rf"我(?:最|超|很|非常)?(?:喜歡|愛)(?:吃|喝|看|玩|聽)?\s*({_TERM})"), "喜歡", "使用者喜歡{v}"),
    (re.compile(rf"我(?:最|超|很|非常)?(?:討厭|不喜歡|受不了)(?:吃|喝)?\s*({_TERM})"), "討厭", "使用者討厭{v}"),
    (re.compile(rf"我(?:家)?(?:養了|有養)\s*(?:一|兩|二|三)?\s*(?:隻|只|條)?\s*({_TERM}?)(?:，|。|！|叫|$|\s)"), "寵物", "使用者養了{v}"),
]
REMEMBER = re.compile(r"(?:幫我|請|要)?記(?:住|得|下來)[：:，,\s]*(.{2,60})")
PLAN = re.compile(rf"((?:明天|後天|下週[一二三四五六日天]?|下禮拜[一二三四五六日天]?|下個月|這週[一二三四五六日天]|週[一二三四五六日]|\d{{1,2}}\s*[月/]\s*\d{{1,2}}\s*[日號]?)"
                  rf"[^。！？!?\n]{{0,6}}?(?:要|會|得|打算|準備)[^。！？!?\n]{{2,24}})")
_BAD_VALUE = re.compile(r"^(?:你|妳|您|他|她|它|這|那|什麼|甚麼|啦|嗎|吧|的|了|一下|一點|聊天|跟你|和你|主人|長門櫻)$|嗎$|[？?]")


def extract(user_text: str) -> Dict[str, list]:
    """從一句使用者訊息抽出明講的事實與筆記。回傳 {"facts": [(key, value, text)], "notes": [text]}。"""
    out: Dict[str, list] = {"facts": [], "notes": []}
    t = (user_text or "").strip()
    if not t or SENSITIVE.search(t) or len(t) > 400:
        return out
    if re.search(r"[？?]\s*$", t) and not REMEMBER.search(t):    # 問句不是在陳述自己的事
        return out
    for rx, key, tmpl in RULES:
        for m in rx.finditer(t):
            v = re.sub(r"\s+", "", m.group(1)).strip("的了喔啦呢")
            if not v or _BAD_VALUE.search(v) or len(v) > 12:
                continue
            k = f"{key}:{v}" if key in MULTI_KEYS else key
            out["facts"].append((k, v, tmpl.format(v=v)))
    m = REMEMBER.search(t)
    if m and not SENSITIVE.search(m.group(1)):
        out["notes"].append("使用者要記住：" + m.group(1).strip("。！!"))
    if not out["notes"]:                                         # 已經整句「記住」了，約定就不再另記一則
        for m in PLAN.finditer(t):
            out["notes"].append(f"使用者說{m.group(1)}（{datetime.now():%Y-%m-%d} 說的）")
    return out


# ----------------------------------------------------------------------------- 記憶庫
class MemoryDB:
    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path, self.ledger_path = self.dir / "memory.json", self.dir / "ledger.jsonl"
        self.lock = threading.Lock()
        self.facts: List[Fact] = []
        self.notes: List[Note] = []
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.facts = [Fact(**f) for f in d.get("facts", [])]
            self.notes = [Note(**n) for n in d.get("notes", [])]

    # ---- 持久化
    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"facts": [asdict(f) for f in self.facts], "notes": [asdict(n) for n in self.notes]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def log(self, event: str, **data: Any) -> None:
        with open(self.ledger_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"t": now_iso(), "event": event, **data}, ensure_ascii=False) + "\n")

    # ---- 寫入
    def set_fact(self, key: str, value: str, text: str, source: str = "使用者自述") -> Optional[Fact]:
        if SENSITIVE.search(text):
            return None
        with self.lock:
            cur = [f for f in self.facts if f.key == key and f.current]
            if any(f.value == value for f in cur):
                return None                                    # 一樣的事已經記得
            ts = now_iso()
            for f in cur:
                f.valid_to = ts                                # 舊值在現在這一刻結束（雙時間戳：歷史保留）
            if key.startswith("討厭:") or key.startswith("喜歡:"):      # 喜歡和討厭同一樣東西互斥
                other = ("喜歡:" if key.startswith("討厭:") else "討厭:") + value
                for f in self.facts:
                    if f.key == other and f.current:
                        f.valid_to = ts
            fact = Fact(key, value, text, recorded_at=ts, valid_from=ts, source=source)
            self.facts.append(fact)
            self._save()
        self.log("fact", key=key, value=value, id=fact.id, closed=[f.id for f in cur], source=source)
        return fact

    def add_note(self, text: str, tags: str = "", source: str = "使用者自述") -> Optional[Note]:
        text = (text or "").strip()[:200]
        if not text or SENSITIVE.search(text):
            return None
        with self.lock:
            g = _grams(text)
            for n in self.notes:                               # 幾乎一樣的筆記不重複記
                h = _grams(n.text)
                if g and h and len(g & h) / len(g | h) > 0.8:
                    return None
            note = Note(text, tags, source=source)
            self.notes.append(note)
            self._save()
        self.log("note", text=text, id=note.id, source=source)
        return note

    def forget(self, item_id: str) -> bool:
        with self.lock:
            n0 = len(self.facts) + len(self.notes)
            ts = now_iso()
            hit = False
            for f in self.facts:
                if f.id == item_id and f.current:
                    f.valid_to, hit = ts, True
            self.notes = [n for n in self.notes if n.id != item_id]
            hit = hit or len(self.facts) + len(self.notes) < n0
            if hit:
                self._save()
        if hit:
            self.log("forget", id=item_id)
        return hit

    def clear(self) -> None:
        with self.lock:
            self.facts, self.notes = [], []
            self._save()
        self.log("clear")

    def learn(self, user_text: str) -> Dict[str, list]:
        """影子工作：從使用者的一句話抽取並寫入。回傳實際寫入的項目。"""
        got = extract(user_text)
        added = {"facts": [], "notes": []}
        for k, v, text in got["facts"]:
            f = self.set_fact(k, v, text, source="自動記住")
            if f:
                added["facts"].append(asdict(f))
        for text in got["notes"]:
            n = self.add_note(text, source="自動記住")
            if n:
                added["notes"].append(asdict(n))
        return added

    # ---- 讀取（視圖）
    def current_facts(self) -> List[Fact]:
        return [f for f in self.facts if f.current]

    def search(self, query: str, k: int = 3, min_score: float = 0.12, touch: bool = True) -> List[Note]:
        q = _grams(query)
        if not q or not self.notes:
            return []
        scored = []
        for n in self.notes:
            g = _grams(n.text + " " + n.tags)
            s = len(q & g) / max(1, len(q))
            if s >= min_score:
                scored.append((s, n.last_used or n.time, n))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        out = [n for _, _, n in scored[:k]]
        if out and touch:
            ts = now_iso()
            with self.lock:
                for n in out:
                    n.last_used, n.uses = ts, n.uses + 1
                self._save()
        return out

    def context_items(self, query: str, k: int = 3) -> List[Dict[str, str]]:
        """給模型的記憶（memory 訊息的格式 {id, source, time, text}）：現在有效的檔案卡＋和這句話相關的筆記。"""
        items = [{"id": f.id, "source": f.source, "time": f.valid_from[:10], "text": f.text} for f in self.current_facts()]
        items += [{"id": n.id, "source": n.source, "time": n.time[:10], "text": n.text} for n in self.search(query, k)]
        return items

    def view(self) -> Dict[str, Any]:
        return {"facts": [asdict(f) for f in self.facts], "notes": [asdict(n) for n in self.notes]}
