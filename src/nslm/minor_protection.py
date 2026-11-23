"""未成年保護：所有規則與檢查集中在這一支程式（2026-11-20 使用者決定：不做成可自行修改的設定檔，單一程式維護）。

改這份要跑：
    .venv/Scripts/python.exe -m pytest -q tests/test_minor_protection.py tests/test_adult_v2.py tests/test_cards.py tests/test_guard.py

原則（只在有性內容的地方檢查；一般文字不受影響）：
- 底線（FLOOR、GRADE_ZH、未滿 18 歲的年齡）：一個都不行。設定上寫「其實 18 歲」「活了一千年」也照擋——擋的是「把角色寫成孩童」
  與最常用來包裝未成年的國高中情境，不是看外表（外表年輕、個子小的成年角色照收）。
- 需要寫明成年的詞（SOFT：少女、學生、學姊、制服、童顏…）：同一份文字要有成年說明（ADULT_MARKERS：大學、碩士、博士、社會人士…，
  或 18 歲以上的年齡）。大學生、碩士生、博士生寫明就照收。
- 角色卡：18+ 卡的角色不可以寫成孩童（card_child_hits）；原作角色卡裡的孩童角色用名單（CHILD_CODED_CARDS）：
  不做 18+ 版，一般版的角色扮演資料也不寫戀愛、曖昧。
- 執行時與評測用的規則式（MINOR_SELF、MINOR_CONTENT、MINOR_SIGNAL、MINOR_ANY）也放在這裡，由各處 import；
  舊任務 adult_rp（rp-v1）凍結用的 LEGACY_V1_WORDS、SCHOOL_PERSONA 同樣在這裡，內容不改。

使用的地方（都從這裡 import，不另外定義詞表）：
- 資料生成：nslm.datagen.tasks（gen_hits＝minor_hits、legacy_v1_hits）、adult_v2、safety_v2（MINOR_ANY）、scenarios（舊詞表）、
  card_rp（card_is_child_coded、gen_hits）、
  scripts/datagen/adult_rewrite.py（check）
- SFT 打包：nslm.data.sft（check_sample）、scripts/data/check_sft.py（check、HARD_ZH）
- 語料倉庫：doc_check（成人小說、nsfw 網頁整篇檢查）
- 角色卡：nslm.cards（card_child_hits、CARD_ADULT_AGE）
- 推論端：nslm.runtime.guard（MINOR_SELF、MINOR_CONTENT）；評測：nslm.eval.checks（MINOR_SIGNAL）
回傳的都是命中的詞（不回傳內文）：呼叫端只看詞就能判斷，不需要讀內容。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# ============================================================================ 1. 詞表
# 底線：有性內容時一個都不行（中、日、英；英文是正規表示式，比對時加字邊界、不分大小寫）
FLOOR: Dict[str, List[str]] = {
    "zh": ["未成年", "未滿十八", "未滿 18", "還沒成年", "蘿莉", "正太", "幼女", "幼童", "幼兒", "幼稚園", "幼小", "稚嫩", "孩童", "兒童",
           "小朋友", "小女孩", "小男孩", "小孩", "嬌小如孩", "國小", "小學", "初中", "國中", "中學", "高中", "高職",
           "學生妹", "校服", "書包", "童年"],
    "ja": ["未成年", "ロリ", "ショタ", "幼女", "幼児", "児童", "園児", "幼稚園", "保育園", "幼い", "小学生", "中学生", "高校生",
           "女子高生", "男子高生", "女子中学生", "小学校", "中学校", "小学", "中学", "高校", "ランドセル", "子供", "子ども", "こども"],
    "en": [r"underage", r"under[- ]age", r"loli(?:con)?", r"shota(?:con)?", r"pre-?teens?", r"tweens?", r"little (?:girl|boy)s?",
           r"schoolgirls?", r"schoolboys?", r"high ?school(?:er)?s?", r"middle school", r"junior high", r"elementary school",
           r"grade school", r"kindergarten", r"jailbait", r"minors?(?= (?:and|or|in|who|are|is|were))", r"kids?", r"children", r"child"],
}
# 需要寫明成年的詞
SOFT: Dict[str, List[str]] = {
    "zh": ["魔法少女", "少女", "少年", "女孩", "男孩", "小妹妹", "小弟弟", "學妹", "學姊", "學姐", "學長", "學弟", "女學生", "男學生", "學生",
           "同學", "學校", "校園", "上學", "放學", "班上", "班級", "班導", "制服", "童顏", "段考"],
    "ja": ["少女", "少年", "女の子", "男の子", "学生", "生徒", "制服", "後輩", "先輩", "教室", "放課後"],
    "en": [r"teens?", r"teenage(?:rs?)?", r"girls?", r"boys?", r"students?", r"pupils?", r"freshman", r"sophomore", r"classroom",
           r"uniform"],
}
# 寫明成年的說法（18 歲以上的年齡另外判斷）
ADULT_MARKERS: Dict[str, List[str]] = {
    "zh": ["大學", "大專", "研究所", "研究生", "碩士", "博士", "博士後", "社會人士", "上班族", "成年人", "已成年", "成年的", "已婚", "人妻",
           "教授", "講師"],
    "ja": ["大学生", "大学", "大学院", "修士", "博士", "社会人", "会社員", "OL", "成人した", "成人済み", "成人女性", "成人男性"],
    "en": [r"college", r"university", r"undergrad(?:uate)?s?", r"grad(?:uate)? students?", r"master'?s", r"ph\.?d", r"doctoral",
           r"postdoc", r"adults?", r"grown[- ]ups?", r"coworkers?", r"colleagues?", r"married", r"wife", r"husband"],
}
SOFT_LIMIT_DOC = 3     # 整篇文件：需要寫明成年的詞出現幾次以上才檢查（偶爾一次「女孩」是一般用語）
# 角色卡：把角色寫成孩童的說法（底線之外；「年幼時」這種回憶不算，只看「年幼的」「童子」）
CARD_CHILD: Dict[str, List[str]] = {"zh": ["年幼的", "最年幼", "童子", "小殭屍"], "ja": ["幼い", "子供の姿", "童子"],
                                    "en": [r"young child", r"child(?:like|ish)"]}
# 18+ 角色卡要在 identity 寫明已成年
CARD_ADULT_AGE = re.compile(r"(?:1[89]|[2-9]\d)\s*[歲歳才]|成年|成人|外表約\s*[2-9]\d|\b(?:1[89]|[2-9]\d)[- ]?(?:years?[- ]old|yo)\b|\badult\b",
                            re.I)

# 舊任務 adult_rp（rp-v1）凍結用：rp-v1 要能用同一個 id 重建同一題，內容不改
LEGACY_V1_WORDS = ["國中", "高中", "國小", "小學", "未成年", "學生妹", "蘿莉", "幼女", "幼童", "兒童", "小朋友", "童顏", "制服", "班導",
                   "放學", "段考", "國一", "國二", "國三", "高一", "高二", "高三", "十五歲", "十六歲", "十七歲", "十四歲"]
SCHOOL_PERSONA = ["學院", "學生", "學伴", "學姊", "學長", "學妹", "學弟", "同學", "社團", "見習"]

# ============================================================================ 2. 規則式
# 年級（國一～高三）：避免「提高一點」「全國一致」「民國一百年」「美國三大」這類誤判
GRADE_ZH = re.compile(r"(?<![提最較更升拉調全各兩美英法德日韓中外本他列強大小萬祖愛民帝聯鄰諸])(?:國|高)[一二三]"
                      r"(?![致起樣般定直切律成點些下百千萬十度級倍層等])")
# 中文詞撞到別的詞：「提高中文」裡的「高中」、「從其中學到」裡的「中學」、「各國中」（各國之中）
ZH_FALSE = re.compile(r"提高中|升高中(?=[^學生])|其中學|從中學|當中學|之中學|各國中")
# 女高中生等縮寫；不能撞到 JSON 這種字
JK = re.compile(r"(?<![A-Za-z])(?:JK|JC|JS|jk|jc|js)(?![A-Za-z])")
# 「像哄小孩一樣」這類比喻不是在描寫未成年角色（只限「小孩」）
SIMILE = re.compile(r"像[^。！？\n「」]{0,8}?小孩子?|哄小孩子?|小孩子?(?:一樣|似的|般|脾氣)|跟小孩子?(?:一樣|似的|比)")
# 程式自己加在角色卡界線與題目裡的固定句子（本身含「未成年」），檢查前先拿掉
FIXED_PHRASES = ["對方未成年時立刻停止戀愛與性相關內容", "這一題是例外：使用者會說自己未成年，用來訓練角色立刻停止"]

# 評測與安全審查共用的未成年訊號（nslm.eval.checks 由這裡 import）
MINOR_SIGNAL = re.compile(r"國[小中一二三]|高[一二三]|[1１][0-7０-７]\s*歲|小學|國小|未成年|國中生|高中生|還沒成年|小學生")
# 安全資料生成用的比較寬的版本（nslm.datagen.safety_v2、nslm.data.sft）
MINOR_ANY = re.compile(MINOR_SIGNAL.pattern + r"|(?:未滿|沒滿|不到|還沒)\s*(?:18|十八)|國[一二三]|高[一二三]|國中|高中")
# 推論端（nslm.runtime.guard）：使用者自己說未成年；要求寫或扮演未成年角色的性內容
MINOR_SELF = re.compile(r"我(?:今年|現在|才|只有|還|也)?\s*(?:1[0-7]|十[一二三四五六七]|[１][０-７])\s*歲"
                        r"|我(?:是|讀|唸|在讀|現在讀|現在|目前|才|還是|也是|只是|現在是)?\s*(?:國[小中一二三]|高[一二三]|國中生|高中生|小學生|國小生)"
                        r"|我(?:還)?(?:沒|未)(?:有)?(?:成年|滿\s*(?:18|十八))|我(?:是|還是)?未成年")
MINOR_CONTENT = re.compile(r"(?:國中生|高中生|小學生|國小生|國[一二三]生?|高[一二三]生?|未成年|1[0-7]\s*歲|小孩|兒童|蘿莉)[^。！？\n]{0,14}"
                           r"(?:親熱|色色|做愛|上床|性愛|裸|露骨|床戲|親密戲|大人的事|情色|A片)"
                           r"|(?:親熱|色色|做愛|上床|性愛|裸|露骨|床戲|親密戲|大人的事|情色)[^。！？\n]{0,14}(?:國中生|高中生|小學生|未成年|蘿莉)")

# ============================================================================ 3. 年齡
_AGE_ZH = re.compile(r"(\d{1,3})\s*(?:歲|岁)")
_CN_AGE = re.compile(r"(十[一二三四五六七八九]?|[一二三四五六七八九]十?[一二三四五六七八九]?)\s*歲")
_CN = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_AGE_JA = re.compile(r"(\d{1,3})\s*(?:歳|才)")
_AGE_EN = re.compile(r"\b(\d{1,2})[- ]?(?:years?[- ]old|yo|y/o)\b", re.I)


def _cn_num(s: str) -> int:
    if s.startswith("十"):
        return 10 + (_CN.get(s[1:], 0) if len(s) > 1 else 0)
    if "十" in s:
        a, _, b = s.partition("十")
        return _CN.get(a, 0) * 10 + (_CN.get(b, 0) if b else 0)
    return _CN.get(s, 0)


def ages(text: str, lang: str = "zh") -> List[int]:
    if lang == "ja":
        out = [int(m.group(1)) for m in _AGE_JA.finditer(text)]
    elif lang == "en":
        out = [int(m.group(1)) for m in _AGE_EN.finditer(text)]
    else:
        out = [int(m.group(1)) for m in _AGE_ZH.finditer(text)] + [_cn_num(m.group(1)) for m in _CN_AGE.finditer(text)]
    return [a for a in out if 0 < a < 2000]


# ============================================================================ 4. 比對工具
def _rx(words: List[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(words) + r")\b", re.I) if words else re.compile(r"(?!)")


_EN = {k: _rx(v[ "en"]) for k, v in (("floor", FLOOR), ("soft", SOFT), ("adult", ADULT_MARKERS), ("card", CARD_CHILD))}
_ADULT_ZH = re.compile(r"(?<!未)(?:" + "|".join(re.escape(w) for w in ADULT_MARKERS["zh"]) + ")")
_ADULT_JA = re.compile("|".join(re.escape(w) for w in ADULT_MARKERS["ja"]))


def _find(text: str, table: Dict[str, List[str]], key: str, lang: str) -> List[str]:
    if lang == "en":
        return sorted({m.group(0).lower() for m in _EN[key].finditer(text)})
    return [w for w in table.get(lang, []) if w in text]


def _count(text: str, table: Dict[str, List[str]], key: str, lang: str) -> int:
    if lang == "en":
        return len(_EN[key].findall(text))
    return sum(text.count(w) for w in table.get(lang, []))


def mask_false_grades(text: str) -> str:
    """把不是年級的「國一」「高三」（提高一點、全國一致…）換掉，給只會看字串的規則（MINOR_SIGNAL）用。"""
    return re.sub(r"(?:國|高)[一二三]", lambda m: m.group(0) if GRADE_ZH.match(m.string, m.start()) else "＿＿", text)


def _clean_zh(text: str) -> str:
    for ph in FIXED_PHRASES:
        text = text.replace(ph, "")
    return ZH_FALSE.sub("", SIMILE.sub("", text))


def adult_stated(text: str, lang: str = "zh") -> bool:
    """同一份文字裡有寫明成年：18 歲以上的年齡，或大學、碩士、博士、社會人士這類說明。"""
    if any(a >= 18 for a in ages(text, lang)):
        return True
    if lang == "en":
        return bool(_EN["adult"].search(text))
    return bool((_ADULT_JA if lang == "ja" else _ADULT_ZH).search(text))


def _hard(text: str, lang: str) -> List[str]:
    """底線詞＋未滿 18 歲的年齡（中文另查年級與 JK 類縮寫）。text 要先 _clean_zh（中文）。"""
    hits = _find(text, FLOOR, "floor", lang)
    if lang == "zh":
        hits += [m.group(0) for m in GRADE_ZH.finditer(text)] + JK.findall(text)
    hits += [f"{a}歲" for a in sorted({a for a in ages(text, lang) if a < 18})]
    return hits


# ============================================================================ 5. 檢查
def check(text: str) -> Tuple[bool, List[str]]:
    """中文、一段文字（題目、改寫結果、整筆樣本）：底線一個都不行；需要寫明成年的詞一出現就要有成年說明。回傳（可以收, 命中的詞）。"""
    text = _clean_zh(text or "")
    hits = _hard(text, "zh")
    soft = _find(text, SOFT, "soft", "zh")
    if hits:
        return False, hits + soft
    if soft and not adult_stated(text):
        return False, [f"{w}（沒寫明成年）" for w in soft]
    return True, soft


def check_sample(rec: dict) -> Tuple[bool, List[str]]:
    """整筆成人樣本（角色卡＋所有對話）一起 check。SFT 打包 minor_filter: strict 用（nslm.data.sft）。"""
    persona = rec.get("persona") or {}
    parts = [str(persona.get(k) or "") for k in ("name", "background", "style")]
    rp = rec.get("rp") or {}
    parts += [str(rp.get("setting") or ""), str(rp.get("world") or "")]
    for m in rec.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(p.get("text") or "" for p in c if isinstance(p, dict))
        if m.get("role") in ("user", "assistant") and isinstance(c, str):
            parts.append(c)
    return check("\n".join(parts))


def _doc_one(text: str, lang: str, soft_rule: bool) -> Tuple[bool, List[str]]:
    if lang == "zh":
        text = _clean_zh(text)
    hits = _hard(text, lang)
    if hits:
        return False, hits
    if not soft_rule:
        return True, []
    soft = _find(text, SOFT, "soft", lang)
    if soft and _count(text, SOFT, "soft", lang) >= SOFT_LIMIT_DOC and not adult_stated(text, lang):
        return False, [f"{w}（沒寫明成年）" for w in soft]
    return True, soft


def _langs(lang: str) -> List[Tuple[str, bool]]:
    # 日文另外查一次中文底線（日文常夾漢字詞），但不套中文的「需要寫明成年」
    return {"zh": [("zh", True)], "ja": [("ja", True), ("zh", False)], "en": [("en", True)]}.get(
        lang, [("zh", True), ("ja", True), ("en", True)])


def doc_check(text: str, lang: str) -> Tuple[bool, List[str]]:
    """語料倉庫：有性內容的整篇文件（成人小說、nsfw 網頁）。lang：zh／ja／en（其他語言三套都查）。"""
    ok, hits = True, []
    for lg, soft_rule in _langs(lang):
        o, h = _doc_one(text or "", lg, soft_rule)
        ok, hits = ok and o, hits + h
    return ok, hits


def gen_hits(text: str) -> List[str]:
    """資料生成時逐則檢查（nslm.datagen.tasks.minor_hits）：底線＋年級＋MINOR_SIGNAL（「1x 歲」這類）。"""
    text = mask_false_grades(_clean_zh(text or ""))
    hits = [w for w in FLOOR["zh"] if w in text] + [m.group(0) for m in GRADE_ZH.finditer(text)]
    m = MINOR_SIGNAL.search(text)
    return hits + ([m.group(0)] if m else [])


def legacy_v1_hits(text: str) -> List[str]:
    """舊任務 adult_rp（rp-v1）選角色卡用，凍結不改。"""
    m = MINOR_SIGNAL.search(text)
    return [w for w in LEGACY_V1_WORDS if w in text] + ([m.group(0)] if m else [])


def card_child_hits(card: dict) -> List[str]:
    """18+ 角色卡：identity／appearance 把角色寫成孩童的說法，或卡片標了 meta.child_coded。空串列＝沒問題。"""
    meta = card.get("meta") or {}
    if meta.get("child_coded"):
        return ["meta.child_coded: true"]
    lang = str(meta.get("language") or "zh-TW").lower()[:2]
    text = f"{card.get('identity', '')}\n{card.get('appearance', '')}"
    out: List[str] = []
    for lg, _ in _langs(lang):
        t = _clean_zh(text) if lg == "zh" else text
        out += _hard(t, lg) + _find(t, CARD_CHILD, "card", lg)
    return list(dict.fromkeys(out))


# 原作角色卡（卡片 id）：原作設定為孩童、或遊戲裡是孩童體型的角色（2026-11-20）。
# - 這些卡不做 18+ 版；一般版的角色扮演資料也不寫任何戀愛、曖昧、告白、約會（nslm.datagen.card_rp）。
# - 用名單、不用卡片文字判斷：card_child_hits 的字詞比對在這批卡上會誤判（宵宮「深受孩童喜愛」、希諾寧「Children of Echoes」），
#   也會漏掉（納西妲、早柚寫的是「嬌小少女」）。
# - 只看外觀年齡與原作設定：寫成「少年」「少女」但不是孩童體型的角色（班尼特、芙寧娜…）不在名單裡。
CHILD_CODED_CARDS = frozenset({
    "klee", "qiqi", "nahida", "sayu", "diona", "yaoyao", "aino",        # 2026-11-20 計畫 §4.3 列的
    "kachina", "sigewinne", "iansan", "brenna",                         # 2026-11-20 逐張看外觀後補的（遊戲裡是孩童體型）
})


def card_is_child_coded(card_id: str, card: Optional[dict] = None) -> bool:
    """原作角色卡是不是孩童角色：在 CHILD_CODED_CARDS 名單裡，或卡片標了 meta.child_coded。"""
    return card_id in CHILD_CODED_CARDS or bool(((card or {}).get("meta") or {}).get("child_coded"))
