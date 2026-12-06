from __future__ import annotations

import base64
import binascii
import html
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from nslm.protocol.calls import ArgSpec, CallSpec

from .retrieval import evidence, normalize

NO_RESULT = "（網頁上沒有找到相關資料）"
ERR_OFFLINE = "錯誤：現在查不了網頁（連不上網路，或對方暫時不回應）"
ERR_EMPTY = "錯誤：沒有要查的內容"
PLAIN_RESULTS = frozenset((NO_RESULT, ERR_OFFLINE, ERR_EMPTY))
MODES = ("standard", "extended")
HITS = {"standard": 3, "extended": 6}
EVIDENCE_CHARS = {"standard": 90, "extended": 180}
MAX_BYTES = 256 * 1024
TIMEOUT = 6.0
CACHE_TTL = 900.0
BLOCK_COOLDOWN = 900.0
GENERIC_TERMS = frozenset(("時間", "日期", "什麼時候", "最新", "消息", "新聞", "價格", "多少", "資訊", "官方", "公告", "介紹", "推薦",
                           "哪裡", "今天", "今年", "明年", "開始", "活動"))
MIXED_TERM = re.compile(r"[a-z]+|\d+")
SCRIPT_RUN = re.compile(r"[a-z0-9]+|[㐀-鿿]+")
USER_AGENT = "NSLM/2.0 (on-device assistant; web_search tool)"
BROWSER_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
DDG_LITE_URL = "https://lite.duckduckgo.com/lite/"
BING_URL = "https://www.bing.com/search"
WIKI_LANGS = ("zh", "en", "ja")
WIKI_NAME = "維基百科"
_TAG = re.compile(r"<[^>]+>")
_HTML_TAG = re.compile(
    r"<!--.*?(?:-->|$)|<script\b[^>]*>.*?(?:</script\s*>|$)|<style\b[^>]*>.*?(?:</style\s*>|$)|"
    r'''<(/?)([a-z][a-z0-9:-]*)((?:\s+(?:[^<>"']|"[^"]*"|'[^']*')*)?)/?>''',
    re.I | re.S,
)
_ATTR = re.compile(r'''([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>`]+)))?''')
_DDG_AD_CLASSES = {"ad", "sponsored", "result-ad", "result-sponsored"}
_BING_AD_CLASSES = {"b_ad", "b_adTop", "b_adBottom"}


@dataclass
class Hit:
    title: str
    text: str
    url: str
    source: str


def _clean(text: str) -> str:
    return " ".join("".join(c if c >= " " and c != "\x7f" else " " for c in _TAG.sub("", str(text or ""))).split())


def http_get(url: str, timeout: float = TIMEOUT, headers: Optional[Dict[str, str]] = None) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("只連 HTTPS")
    keyless = url.startswith((DDG_LITE_URL + "?", BING_URL + "?"))
    h = {"User-Agent": BROWSER_USER_AGENT if keyless else USER_AGENT, "Accept-Language": "zh-TW,zh;q=0.9",
         "Accept": "text/html" if keyless else "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(MAX_BYTES + 1)[:MAX_BYTES]


def wikipedia_url(query: str, lang: str = "zh", limit: int = 5) -> str:
    lang = lang if lang in WIKI_LANGS else "zh"
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": str(limit), "gsrnamespace": "0",
              "prop": "extracts|info", "inprop": "url", "exintro": "1", "explaintext": "1", "exsentences": "4", "exlimit": "max",
              "redirects": "1", "utf8": "1"}
    if lang == "zh":
        params["variant"] = "zh-tw"
        params["inprop"] = "url|varianttitles"
    return f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)


def wiki_page_url(lang: str, title: str) -> str:
    return f"https://{lang}.wikipedia.org/{'zh-tw' if lang == 'zh' else 'wiki'}/{title.replace(' ', '_')}"


def parse_wikipedia(body: bytes, lang: str = "zh") -> List[Hit]:
    try:
        pages = (json.loads(body.decode("utf-8", errors="replace")).get("query") or {}).get("pages") or {}
    except ValueError:
        return []
    rows = sorted(pages.values(), key=lambda p: (p.get("index", 1 << 30), str(p.get("title", ""))))
    out = []
    for p in rows:
        title, text = _clean(p.get("title")), _clean(p.get("extract"))
        shown = _clean((p.get("varianttitles") or {}).get("zh-tw")) if lang == "zh" else ""
        if text:
            out.append(Hit(shown or title, text, wiki_page_url(lang, title), WIKI_NAME))
    return out


def searx_url(base: str, query: str) -> str:
    return base.rstrip("/") + "/search?" + urllib.parse.urlencode({"q": query, "format": "json", "language": "zh-TW"})


def parse_searx(body: bytes) -> List[Hit]:
    try:
        rows = json.loads(body.decode("utf-8", errors="replace")).get("results") or []
    except ValueError:
        return []
    return [Hit(_clean(r.get("title")), _clean(r.get("content")), str(r.get("url") or ""), "網頁")
            for r in rows[:10] if _clean(r.get("content")) and str(r.get("url") or "").startswith(("http://", "https://"))]


BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"


def brave_url(query: str, count: int) -> str:
    return BRAVE_URL + "?" + urllib.parse.urlencode({"q": query, "count": str(count), "search_lang": "zh-hant", "safesearch": "moderate"})


def parse_brave(body: bytes) -> List[Hit]:
    try:
        rows = ((json.loads(body.decode("utf-8", errors="replace")).get("web") or {}).get("results")) or []
    except ValueError:
        return []
    out = []
    for r in rows[:10]:
        text = " ".join(_clean(x) for x in [r.get("description")] + list(r.get("extra_snippets") or []) if _clean(x))
        url = str(r.get("url") or "")
        if text and url.startswith(("http://", "https://")):
            out.append(Hit(_clean(r.get("title")), text, url, "網頁"))
    return out


@dataclass
class _Element:
    tag: str
    attrs: str
    content: str
    start: int
    end: int

    def attr(self, name: str) -> str:
        for attr in _ATTR.finditer(self.attrs):
            if attr[1].lower() == name:
                return html.unescape(next((value for value in attr.groups()[1:] if value is not None), ""))
        return ""

    def classes(self) -> set[str]:
        return set(self.attr("class").split())


def _elements(body: str, *tags: str) -> List[_Element]:
    opened: Dict[str, List[re.Match[str]]] = {tag: [] for tag in tags}
    elements = []
    for match in _HTML_TAG.finditer(body):
        tag = (match[2] or "").lower()
        if tag not in opened:
            continue
        if not match[1]:
            opened[tag].append(match)
        elif opened[tag]:
            start = opened[tag].pop()
            elements.append(_Element(tag, start[3], body[start.end():match.start()], start.start(), match.end()))
    return sorted(elements, key=lambda element: element.start)


def _html_text(content: str) -> str:
    text = html.unescape(_HTML_TAG.sub("", content))
    return " ".join("".join(c if c >= " " and c != "\x7f" else " " for c in text).split())


def _web_url(link: str) -> Tuple[str, str, str, str]:
    link = link.strip()
    if link.startswith("//"):
        link = "https:" + link
    if re.search(r"[\x00-\x20\x7f\\]", link):
        return "", "", "", ""
    try:
        parsed = urllib.parse.urlsplit(link)
        if parsed.scheme in ("http", "https") and parsed.hostname and (parsed.port or 0) <= 65535:
            return link, parsed.hostname.rstrip("."), parsed.path, parsed.query
    except ValueError:
        return "", "", "", ""
    return "", "", "", ""


def _on_domain(host: str, name: str) -> bool:
    return host == name or host.endswith("." + name)


def _ddg_destination(link: str) -> str:
    url, host, path, query = _web_url(link)
    if _on_domain(host, "duckduckgo.com") and path.rstrip("/") == "/l":
        target = urllib.parse.parse_qs(query, keep_blank_values=True).get("uddg", [""])[0]
        url, host, _, _ = _web_url(target)
    return "" if _on_domain(host, "duckduckgo.com") else url


def ddg_lite_url(query: str) -> str:
    return DDG_LITE_URL + "?" + urllib.parse.urlencode({"q": query, "kl": "tw-tzh"})


def parse_ddg_lite(body: bytes) -> List[Hit]:
    elements = _elements(body.decode("utf-8", errors="replace"), "tr", "td", "a")
    ads = [element for element in elements if element.classes() & _DDG_AD_CLASSES]
    pending = None
    hits = []
    for element in elements:
        classes = element.classes()
        if element.tag == "a" and ("result-link" in classes or classes & _DDG_AD_CLASSES):
            pending = element if "result-link" in classes and not any(ad.start <= element.start < ad.end for ad in ads) else None
        elif element.tag == "td" and "result-snippet" in classes and pending is not None:
            title, text = _html_text(pending.content), _html_text(element.content)
            url = _ddg_destination(pending.attr("href"))
            if title and text and url and not any(ad.start <= element.start < ad.end for ad in ads):
                hits.append(Hit(title, text, url, "網頁"))
            pending = None
    return hits


def _bing_destination(link: str) -> str:
    url, host, path, query = _web_url(link)
    if _on_domain(host, "bing.com") and path.rstrip("/") == "/ck/a":
        target = urllib.parse.parse_qs(query, keep_blank_values=True).get("u", [""])[0]
        if not re.fullmatch(r"a1[A-Za-z0-9_-]+={0,2}", target):
            return ""
        encoded = target[2:]
        if encoded.endswith("=") and len(encoded) % 4:
            return ""
        try:
            decoded = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return ""
        url, host, path, _ = _web_url(decoded)
    if _on_domain(host, "bing.com") and path.rstrip("/") in ("/aclick", "/ck/a"):
        return ""
    return url


def bing_url(query: str) -> str:
    return BING_URL + "?" + urllib.parse.urlencode({"q": query, "setlang": "zh-hant", "cc": "TW"})


def parse_bing(body: bytes) -> List[Hit]:
    rows = _elements(body.decode("utf-8", errors="replace"), "li")
    ads = [row for row in rows if row.classes() & _BING_AD_CLASSES]
    hits = []
    for row in rows:
        if "b_algo" not in row.classes() or any(ad.start <= row.start < ad.end for ad in ads):
            continue
        headings = _elements(row.content, "h2")
        links = _elements(headings[0].content, "a") if headings else []
        if not links:
            continue
        url = _bing_destination(links[0].attr("href"))
        title = _html_text(links[0].content)
        text = ""
        elements = _elements(row.content, "div", "p", "span")
        captions = [element for element in elements if "b_caption" in element.classes()]
        for element in elements:
            if element.tag == "p" and any(caption.start < element.start < caption.end for caption in captions):
                text = _html_text(element.content)
                if text:
                    break
        if not text:
            text = next((text for element in elements if any(name.startswith("b_lineclamp") for name in element.classes())
                         if (text := _html_text(element.content))), "")
        if title and text and url:
            hits.append(Hit(title, text, url, "網頁"))
    return hits


class SearchBlocked(OSError):
    pass


def _word_terms(word: str) -> List[str]:
    if len(word) > 4 and all("\u3400" <= ch <= "\u9fff" for ch in word):
        return [word[i:i + 2] for i in range(0, len(word) - 1, 2)]
    if word.isascii() and word.isalnum() and not word.isalpha() and not word.isdigit():
        return [part for part in MIXED_TERM.findall(word) if len(part) >= 2]
    return [word] if len(word) >= 2 else []


def topic_terms(query: str) -> List[str]:
    out: List[str] = []
    for word in query.casefold().split():
        runs = SCRIPT_RUN.findall(word)
        if len(runs) > 1 and "".join(runs) == word:
            for run in runs:
                out += _word_terms(run)
        else:
            out += _word_terms(word)
    return out


def on_topic(hits: Sequence[Hit], query: str) -> List[Hit]:
    words = topic_terms(query)
    if not words:
        return list(hits)
    need = max(1, len(words) // 2)
    core = [w for w in words if w not in GENERIC_TERMS and not w.isdigit()]

    def fits(hit: Hit) -> bool:
        hay = f"{hit.title} {hit.text}".casefold()
        if core and not any(w in hay for w in core):
            return False
        return sum(w in hay for w in words) >= need

    return [h for h in hits if fits(h)]


class WebSearch:
    def __init__(self, lang: str = "zh", searx: Optional[str] = None, fetch: Optional[Callable[..., bytes]] = None,
                 clock: Callable[[], float] = time.monotonic, brave_key: Optional[str] = None, keyless: bool = False,
                 browser: Optional[Callable[[str], bytes]] = None):
        self.lang, self.searx, self.fetch, self.clock = lang, (searx or "").strip() or None, fetch or http_get, clock
        self.brave_key = (brave_key or "").strip() or None
        self.keyless = keyless
        self.browser = browser
        self._cache: Dict[Tuple[str, str], Tuple[float, List[Hit]]] = {}
        self._blocked: Dict[str, float] = {}

    def providers(self, mode: str) -> List[Tuple[str, Callable[[str], List[Hit]]]]:
        out: List[Tuple[str, Callable[[str], List[Hit]]]] = []
        if self.brave_key:
            out.append(("brave", lambda q: parse_brave(self.fetch(brave_url(q, HITS[mode]), headers={"X-Subscription-Token": self.brave_key,
                                                                                                    "Accept": "application/json"}))))
        if self.searx:
            out.append(("searx", lambda q: parse_searx(self.fetch(searx_url(self.searx, q)))))
        if self.browser is not None:
            from nslm.runtime.browser_search import google_url, parse_google, parse_yahoo_jp, yahoo_jp_url
            out.append(("google", lambda q: on_topic(parse_google(self.browser(google_url(q))), q)))
            out.append(("yahoo-jp", lambda q: on_topic(parse_yahoo_jp(self.browser(yahoo_jp_url(q))), q)))
        if self.keyless:
            out.append(("ddg-lite", lambda q: on_topic(parse_ddg_lite(self.fetch(ddg_lite_url(q))), q)))
            out.append(("bing", lambda q: on_topic(parse_bing(self.fetch(bing_url(q))), q)))
        langs = (self.lang,) + tuple(x for x in WIKI_LANGS if x != self.lang) if mode == "extended" else (self.lang,)
        for lang in langs:
            out.append((f"wiki-{lang}", lambda q, _l=lang: parse_wikipedia(self.fetch(wikipedia_url(q, _l)), _l)))
        return out

    def search(self, query: str, mode: str = "standard", ledger: Any = None) -> str:
        q = " ".join(str(query or "").split())
        mode = mode if mode in MODES else "standard"
        if not q:
            return ERR_EMPTY
        now = self.clock()
        cached = self._cache.get((mode, q))
        if cached and now - cached[0] < CACHE_TTL:
            return self.render(cached[1], q, mode, ledger)
        hits: List[Hit] = []
        reached = False
        for name, run in self.providers(mode):
            if self._blocked.get(name, float("-inf")) > now:
                continue
            try:
                rows = run(q)
            except SearchBlocked:
                self._blocked[name] = now + BLOCK_COOLDOWN
                continue
            except (OSError, ValueError):
                continue
            reached = True
            hits += rows
            if mode == "standard" and rows:
                break
        if not reached:
            return ERR_OFFLINE
        self._cache[(mode, q)] = (now, hits)
        if len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        return self.render(hits, q, mode, ledger)

    @staticmethod
    def render(hits: Sequence[Hit], query: str, mode: str = "standard", ledger: Any = None) -> str:
        seen, picked = set(), []
        for h in hits:
            key = h.url.rstrip("/").lower()
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)
            if len(picked) >= HITS.get(mode, 3):
                break
        if not picked:
            return NO_RESULT
        nq = normalize(query)
        limit = EVIDENCE_CHARS.get(mode, 90)
        out = []
        for i, h in enumerate(picked, 1):
            ref = (ledger.add_ref(h.url) if ledger is not None else None) or str(i)
            out.append(f"[{ref}] {h.title}｜{evidence(h.text, nq, limit)}（{domain(h.url)}）")
        return "\n".join(out)


def domain(url: str) -> str:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def tool_spec_v3() -> CallSpec:
    return CallSpec("web_search", (ArgSpec("query", "str", max_len=120),), desc="上網查資料（需要網路）；query 寫要查的關鍵詞", json=True)


def tool_spec() -> CallSpec:
    return CallSpec("web_search", (ArgSpec("query", "str", max_len=120), ArgSpec("mode", "enum", choices=MODES, required=False)),
                    desc="上網查資料；query 寫關鍵詞，mode 預設 standard（快），要多方比對、找不到時用 extended；結果的編號給 web_fetch 用",
                    json=True)
