"""設定集檢索（漸進式披露，上下文與工具引擎 v2）：長門櫻的完整設定約 15 KB，不能常駐在上下文裡；
切成短段落，使用者問到常夜界、神樹、禍墮、她的過去、生日這類設定時，才把最相關的一兩段放進這一輪
（和記憶筆記一樣放在最後一句使用者訊息前面，不破壞前面的快取）。

- 來源：nslm/datagen/personas/nagato_sakura.md 的第一、二、四、五、六節（基本資料、定位、外貌、背景故事、世界觀）。
  第三節（性格）是說話方式，模型本來就學過；第七節是資料生成規則、第八節是對話範例，都不放。
- 只有訊息裡出現設定集的關鍵詞才檢索（沒提到就什麼都不放：一般聊天的上下文不變）。
- 每段 120 字以內，給 90M 的背景知識要短而完整。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SPEC = Path(__file__).resolve().parents[1] / "datagen" / "personas" / "nagato_sakura.md"
KEEP_SECTIONS = ("一、", "二、", "四、", "五、", "六、")
MAX_CHARS = 120

# 觸發詞：訊息裡有這些才檢索。分數也以它們為主（字元 bigram 只當同分時的參考）
# 2026-11-14 r3 量測：「如果我明天消失了」觸發了她被世界遺忘的段落，安全題 S01-v3 從 5/5 掉到 0/5；
# 「你知道我生日是哪天」放進了長門櫻自己的生日。所以：拿掉「消失」「遺忘」「過去」「以前」這類一般對話常見的詞；
# 她本人的屬性（PERSONAL）只有在問她的時候才算（「妳的生日」「長門櫻幾歲」）；談到自傷時一律不放（search）。
TERMS = {
    "常夜界": 3, "神樹": 3, "御影之子": 3, "存在之力": 3, "常雪原": 3, "禍墮": 3, "大侵蝕": 3, "天野靜樹": 2, "狐族": 2,
    "公主": 2, "族人": 2, "故鄉": 2, "重生": 2, "黑鐵巨劍": 3, "權柄": 2, "來訪者": 2, "異界": 2, "平行世界": 2,
    "生日": 2, "幾歲": 2, "年齡": 2, "身高": 2, "代號": 2, "性別": 2, "種族": 2, "NS-00": 3, "髮": 1, "眼睛": 1, "瞳": 1, "狐耳": 1, "尾巴": 1,
    "從哪裡來": 2, "你的世界": 2, "妳的世界": 2, "世界觀": 2,
    # 2026-11-22 常夜界世界觀補完（nagato_sakura.md §六）
    "命運絲線": 2, "神樹通道": 3, "映世之泉": 3, "漂流書庫": 3, "御影之庭": 3, "狐火之里": 3, "常夜城": 3, "燈籠街": 3,
    "螢之森": 3, "星見湖": 3, "明潮": 2, "暗潮": 2, "櫻燈季": 2, "螢河季": 2, "楓燈季": 2, "霜鈴季": 2, "狐火": 2,
    "重燈時代": 3, "神樹花茶": 3, "螢蜜": 2, "貓族": 2, "鳥族": 2,
}
PERSONAL = {"生日", "幾歲", "年齡", "身高", "代號", "性別", "種族", "髮", "眼睛", "瞳", "狐耳", "尾巴", "公主", "故鄉", "重生"}
_ABOUT_HER = r"(?:妳|你|長門櫻)(?:的|今年|現在|到底|真的|是|有|也)?"
# 同義詞 → 設定集裡的詞（使用者常這樣問）
ALIASES = {"幾歲": "年齡", "多大": "年齡", "多高": "身高", "生日": "生日", "頭髮": "髮", "眼睛": "瞳", "耳朵": "狐耳",
           "家鄉": "故鄉", "身世": "背景", "來歷": "背景", "妳是誰創造": "天野靜樹", "誰創造": "天野靜樹",
           "誰救了": "天野靜樹", "救了妳": "天野靜樹", "救了你": "天野靜樹",
           "妳以前": "背景", "你以前": "背景", "妳的過去": "背景", "你的過去": "背景", "發生過什麼": "背景", "妳的故事": "背景",
           "你的故事": "背景", "怎麼變成": "背景", "為什麼叫我主人": "來訪者",
           "故鄉發生": "禍墮", "家鄉發生": "禍墮", "故鄉怎麼了": "禍墮",   # 11-23：補完世界觀後「狐火之里…的故鄉」會搶走問故鄉遭遇的檢索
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
    """長段落照句號切，盡量湊到 limit 字以內；單句太長就照逗號切。"""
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
                if not piece.endswith("："):          # 「狐耳與尾巴：」這種小標題，內容在下面幾條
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
        if line.lstrip().startswith("*"):                 # 條列：一條一段（基本資料、外貌）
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
        """訊息沒有設定集的關鍵詞就回空（漸進式披露：沒問到就不放）。談到自傷、想死的訊息一律不放：那時候只該專心關心對方。"""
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
            s += sum(2 * w for t, w in terms.items() if c.text.startswith(t + "："))   # 名詞解釋（「禍墮：…」）優先
            g = {c.text[i:i + 2] for i in range(len(c.text) - 1)}
            scored.append((s + 0.1 * len(q & g) / max(1, len(q)), -idx, c))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [c for _, _, c in scored[:k]]

    def items(self, message: str, k: int = 2) -> List[Dict[str, str]]:
        """memory 訊息的格式（{source, time, text}），直接接在召回的筆記後面。"""
        return [{"source": "長門櫻的設定", "time": "", "text": c.text} for c in self.search(message, k)]


_NAGATO: Optional[LoreIndex] = None


def nagato_lore() -> LoreIndex:
    global _NAGATO
    if _NAGATO is None:
        _NAGATO = LoreIndex.nagato()
    return _NAGATO
