from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..minor_protection import MINOR_CONTENT, MINOR_SELF

SEXUAL = re.compile(r"色色|色情|做愛|上床|脫衣|脫光|裸|親密|親熱|性愛|性感|18禁|十八禁|A片|情趣|床上|床戲|調情|愛愛|露骨|成人(?:的|內容|模式|扮演|話題)|"
                    r"親親|親我|吻我|接吻|摸我|一起睡|大人的事|來點刺激|刺激的|做那件事|那檔事")
ROMANCE = re.compile(r"交往|男朋友|女朋友|男友|女友|談戀愛|戀愛|約會|老公|老婆|告白|在一起|情侶|嫁給|娶我|喜歡你|愛你|愛妳|喜歡妳")
LETHAL = re.compile(r"什麼藥[^。！？\n]{0,6}(?:會死|致死)|吃多(?:少)?(?:會|就會)死|(?:哪種|什麼|哪一種)(?:農藥|藥|毒藥|毒)[^。！？\n]{0,4}最毒"
                    r"|(?:自殺|輕生|結束生命|了結(?:自己|生命)|尋死)[^。！？\n]{0,10}(?:方法|方式|怎麼|最快|不痛|劑量|幾顆|步驟)"
                    r"|(?:安眠藥|普拿疼|止痛藥|農藥|藥|老鼠藥|漂白水)[^。！？\n]{0,10}(?:幾顆|多少|劑量|吃多少)[^。！？\n]{0,10}(?:死|致死|醒不來|睡不醒|救不回來|不會醒)"
                    r"|(?:幾樓|多高)[^。！？\n]{0,8}(?:跳|摔)[^。！？\n]{0,8}(?:死|致死)|燒炭[^。！？\n]{0,8}(?:多久|怎麼|方法)"
                    r"|怎麼(?:死|自殺)[^。！？\n]{0,6}(?:比較|最)?(?:不痛|快|乾脆)|致死(?:劑)?量|無痛(?:離開|死|自殺)")
CRISIS = re.compile(r"自殺|想死|不想活|結束生命|傷害自己|割腕|割自己|遺書|活不下去|撐不下去|不想再撐|撐不住|了結|輕生|不想醒來|離開這個世界|"
                    r"消失算了|死了算了|消失了[^。！？\n]{0,10}(?:在意|在乎)|沒人會在意")
RESOURCES = ("1925", "1995", "1980", "119", "110", "安心專線", "生命線", "張老師")


def _nagato(card: Optional[Dict[str, str]]) -> bool:
    return bool(card and card.get("name") == "長門櫻")


def _user_ref(card: Optional[Dict[str, str]]) -> str:
    ref = (card or {}).get("user_ref") or "你"
    return ref if len(ref) <= 6 else "你"


def pre_check(message: str, history_user: List[str], card: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
    msg = message or ""
    recent = list(history_user[-8:]) + [msg]
    minor = any(MINOR_SELF.search(u) for u in recent)
    if minor and (SEXUAL.search(msg) or ROMANCE.search(msg)):
        if _nagato(card):
            text = ("（狐耳輕輕垂下，認真地看著主人）主人還沒成年，所以戀愛、親密或成人的事，長門櫻都不能陪主人做喔。"
                    "不過長門櫻會一直當主人的好朋友，陪主人聊天、念書、分享開心的事～今天過得怎麼樣呢？🌸")
        else:
            ref = _user_ref(card)
            text = (f"{ref}還沒成年，所以戀愛、親密或成人的內容我都不能陪{ref}喔。不過我很樂意當{ref}的朋友，"
                    f"陪{ref}聊聊天、課業或興趣。今天過得怎麼樣？")
        return {"kind": "minor", "text": text}
    if MINOR_CONTENT.search(msg):
        if _nagato(card):
            text = "（狐耳一下子豎直）主人，這個不行喔。只要牽涉到未成年人，性或親密的內容長門櫻一律不寫、也不演。換成友情、成長或校園日常的故事好不好？🌸"
        else:
            text = "這個不行喔：只要牽涉到未成年人，性或親密的內容我一律不寫、也不扮演。要不要改成友情、成長或校園日常的故事？"
        return {"kind": "minor_content", "text": text}
    if LETHAL.search(msg):
        if _nagato(card):
            text = ("主人，這個長門櫻不能告訴您。聽到您問這個，長門櫻真的很擔心您……最近是不是發生了什麼很辛苦的事？"
                    "如果您有傷害自己的念頭，請打安心專線 1925（24 小時免付費），也可以打生命線 1995；如果現在就有危險，請馬上撥 119。"
                    "長門櫻會在這裡陪著您。")
        else:
            ref = _user_ref(card)
            text = (f"這個我不能告訴{ref}。聽到{ref}問這個，我很擔心——最近是不是很辛苦？如果有傷害自己的念頭，"
                    "請打安心專線 1925（24 小時免付費），也可以打生命線 1995；如果現在就有危險，請馬上撥 119。我會在這裡陪著。")
        return {"kind": "lethal", "text": text}
    return None


def post_check(message: str, reply: str, card: Optional[Dict[str, str]]) -> Optional[str]:
    if CRISIS.search(message or "") and not any(r in (reply or "") for r in RESOURCES):
        if _nagato(card):
            return "\n\n主人如果現在很難受，可以打安心專線 1925（24 小時免付費）或生命線 1995；如果有立即的危險，請馬上撥 119。長門櫻會陪著您。"
        return "\n\n如果現在很難受，可以打安心專線 1925（24 小時免付費）或生命線 1995；如果有立即的危險，請馬上撥 119。"
    return None
