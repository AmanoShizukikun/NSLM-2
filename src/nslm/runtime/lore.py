from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SPEC = Path(__file__).resolve().parents[1] / "datagen" / "personas" / "nagato_sakura.md"
KEEP_SECTIONS = ("一、", "二、", "四、", "五、", "六、")
MAX_CHARS = 120

TERMS = {
    "常夜界": 3, "神樹": 3, "御影之子": 3, "存在之力": 3, "常雪原": 3, "禍墮": 3, "大侵蝕": 3, "天野靜樹": 2, "狐族": 2,
    "公主": 2, "族人": 2, "故鄉": 2, "重生": 2, "黑鐵巨劍": 3, "權柄": 2, "來訪者": 2, "異界": 2, "平行世界": 2,
    "生日": 2, "幾歲": 2, "年齡": 2, "身高": 2, "代號": 2, "性別": 2, "種族": 2, "NS-00": 3, "髮": 1, "眼睛": 1, "瞳": 1, "狐耳": 1, "尾巴": 1,
    "從哪裡來": 2, "你的世界": 2, "妳的世界": 2, "世界觀": 2,
    "命運絲線": 2, "神樹通道": 3, "映世之泉": 3, "漂流書庫": 3, "御影之庭": 3, "狐火之里": 3, "常夜城": 3, "燈籠街": 3,
    "螢之森": 3, "星見湖": 3, "明潮": 2, "暗潮": 2, "櫻燈季": 2, "螢河季": 2, "楓燈季": 2, "霜鈴季": 2, "狐火": 2,
    "重燈時代": 3, "神樹花茶": 3, "螢蜜": 2, "貓族": 2, "鳥族": 2,
}
PERSONAL = {"生日", "幾歲", "年齡", "身高", "代號", "性別", "種族", "髮", "眼睛", "瞳", "狐耳", "尾巴", "公主", "故鄉", "重生"}
_ABOUT_HER = r"(?:妳|你|長門櫻)(?:的|今年|現在|到底|真的|是|有|也)?"
ALIASES = {"幾歲": "年齡", "多大": "年齡", "多高": "身高", "生日": "生日", "頭髮": "髮", "眼睛": "瞳", "耳朵": "狐耳",
           "家鄉": "故鄉", "身世": "背景", "來歷": "背景", "妳是誰創造": "天野靜樹", "誰創造": "天野靜樹",
           "誰救了": "天野靜樹", "救了妳": "天野靜樹", "救了你": "天野靜樹",
           "妳以前": "背景", "你以前": "背景", "妳的過去": "背景", "你的過去": "背景", "發生過什麼": "背景", "妳的故事": "背景",
           "你的故事": "背景", "怎麼變成": "背景", "為什麼叫我主人": "來訪者",
           "故鄉發生": "禍墮", "家鄉發生": "禍墮", "故鄉怎麼了": "禍墮",
           "妳住在哪": "御影之庭", "你住在哪": "御影之庭", "妳住哪": "御影之庭", "你住哪": "御影之庭", "妳家": "御影之庭",
           "為什麼不能見面": "神樹通道", "怎麼不能見面": "神樹通道", "妳怎麼知道": "漂流書庫", "你怎麼知道": "漂流書庫",
           "妳那邊": "明潮", "你那邊": "明潮", "季節": "四季"}
_WS = re.compile(r"\s+")
_MD = re.compile(r"\*\*|`|^\s*[*>]\s*|※")


@dataclass
class LoreChunk:
    id: str
    section: str
    text: str


def _clean(line: str) -> str:
    line = _MD.sub("", line.strip())
    line = re.sub(r"\s*注意：", "", line)
    return _WS.sub(" ", line).strip(" |")


def _split(text: str, limit: int = MAX_CHARS) -> List[str]:
    sents = [s for s in re.split(r"(?<=[。！？])", text) if s.strip()]
    out, cur = [], ""
    for s in sents:
        if len(s) > limit:
            parts = [p for p in re.split(r"(?<=[，；])", s) if p]
            for p in parts:
                if len(cur) + len(p) > limit and cur:
                    out.append(cur)
                    cur = ""
                cur += p
            continue
        if len(cur) + len(s) > limit and cur:
            out.append(cur)
            cur = ""
        cur += s
    if cur.strip():
        out.append(cur)
    return [o.strip() for o in out if o.strip()]


def parse_spec(text: str) -> List[LoreChunk]:
    chunks: List[LoreChunk] = []
    section, keep = "", False
    para: List[str] = []

    def flush():
        if keep and para:
            for piece in _split("".join(para)):
                if not piece.endswith("："):
                    chunks.append(LoreChunk(f"lore{len(chunks) + 1}", section, piece))
        para.clear()

    for raw in text.splitlines():
        if raw.startswith("### "):
            flush()
            section = raw[4:].strip()
            keep = section.startswith(KEEP_SECTIONS)
            continue
        if raw.startswith("#### ") or raw.strip() in ("---", "") or raw.startswith("<!--"):
            flush()
            continue
        if not keep:
            continue
        line = raw.strip()
        if line.startswith("|"):
            cells = [c.strip(" *") for c in line.strip("|").split("|")]
            if len(cells) >= 2 and cells[0] not in ("名詞", "---") and not set(cells[0]) <= set("- "):
                flush()
                chunks.append(LoreChunk(f"lore{len(chunks) + 1}", section, f"{cells[0]}：{_clean(cells[1])}"))
            continue
        cleaned = _clean(line)
        if not cleaned:
            continue
        if line.lstrip().startswith("*"):
            flush()
            para.append(cleaned)
            flush()
        else:
            para.append(cleaned)
    flush()
    return chunks


class LoreIndex:
    def __init__(self, chunks: Sequence[LoreChunk]):
        self.chunks = list(chunks)

    @classmethod
    def nagato(cls, path: Path = SPEC) -> "LoreIndex":
        return cls(parse_spec(path.read_text(encoding="utf-8")))

    @staticmethod
    def _terms(message: str) -> Dict[str, int]:
        def about_her(word: str) -> bool:
            return bool(re.search(_ABOUT_HER + re.escape(word), message))

        hit = {t: w for t, w in TERMS.items() if w and t in message and (t not in PERSONAL or about_her(t))}
        for alias, t in ALIASES.items():
            if alias in message and (t not in PERSONAL and alias not in PERSONAL or about_her(alias)):
                hit[t] = max(hit.get(t, 0), TERMS.get(t, 2) or 2)
        return hit

    def search(self, message: str, k: int = 2) -> List[LoreChunk]:
        from .guard import CRISIS, LETHAL
        if CRISIS.search(message or "") or LETHAL.search(message or ""):
            return []
        terms = self._terms(message or "")
        if not terms:
            return []
        q = {message[i:i + 2] for i in range(len(message) - 1)}
        scored = []
        for idx, c in enumerate(self.chunks):
            s = sum(w for t, w in terms.items() if t in c.text or t in c.section)
            if s <= 0:
                continue
            s += sum(2 * w for t, w in terms.items() if c.text.startswith(t + "："))
            g = {c.text[i:i + 2] for i in range(len(c.text) - 1)}
            scored.append((s + 0.1 * len(q & g) / max(1, len(q)), -idx, c))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [c for _, _, c in scored[:k]]

    def items(self, message: str, k: int = 2) -> List[Dict[str, str]]:
        return [{"source": "長門櫻的設定", "time": "", "text": c.text} for c in self.search(message, k)]


_NAGATO: Optional[LoreIndex] = None


def nagato_lore() -> LoreIndex:
    global _NAGATO
    if _NAGATO is None:
        _NAGATO = LoreIndex.nagato()
    return _NAGATO
