from __future__ import annotations

import html
import http.client
import ipaddress
import re
import socket
import ssl
import urllib.parse
from dataclasses import dataclass
from html.parser import HTMLParser
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from nslm.protocol.calls import ArgSpec, CallSpec

ERR_NOT_SEEN = "錯誤：這個網址沒有在對話裡出現過；只能用搜尋結果的編號（w1），或使用者給的網址"
ERR_SCHEME = "錯誤：只能開 http 或 https 的網址"
ERR_PRIVATE = "錯誤：不能開內部網路或本機的網址"
ERR_TYPE = "錯誤：這個網址不是網頁（只能讀 HTML 或純文字）"
ERR_OFFLINE = "錯誤：現在開不了這個網頁（連不上，或對方暫時不回應）"
ERR_STATUS = "錯誤：網頁沒有正常回應"
ERR_REDIRECTS = "錯誤：重新導向太多次"
ERR_ENCODING = "錯誤：這個網頁的編碼讀不了"
NO_TEXT = "（這個網頁沒有可以讀的文字）"
PLAIN_RESULTS = frozenset((ERR_NOT_SEEN, ERR_SCHEME, ERR_PRIVATE, ERR_TYPE, ERR_OFFLINE, ERR_STATUS, ERR_REDIRECTS, ERR_ENCODING,
                           NO_TEXT))
DEADLINE = 15.0
MAX_REFS = 200
MAX_BYTES = 1024 * 1024
MAX_REDIRECTS = 3
TIMEOUT = 8.0
MAX_CHARS = 1200
FOCUS_CHARS = 600
FOCUS_MIN_UNIT = 4
FOCUS_MAX_UNITS = 8
FOCUS_NOTE = "（全文 {total} 字，這裡放和搜尋關鍵詞最有關的 {n} 句）"
_SENTENCE = re.compile(r"[^\n。！？!?]*[。！？!?]+|[^\n。！？!?]+")
USER_AGENT = "NSLM/2.0 (on-device assistant; web_fetch tool)"
TEXT_TYPES = ("text/html", "text/plain", "application/xhtml+xml")
_URL = re.compile(r"https?://[^\s<>\"'「」『』（）()，。！？、；]+", re.I)
_TRAIL = ".,;:!?)]}>'\""
_SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "template", "iframe", "button", "select",
         "head", "object", "canvas", "dialog"}
_INVISIBLE = dict.fromkeys(list(range(0x200B, 0x2010)) + list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A)) + [0xFEFF])
_REF = re.compile(r"^w[0-9]{1,4}$")
_BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6",
          "blockquote", "pre", "dd", "dt", "figcaption"}
_VOID = {"br", "img", "hr", "meta", "link", "input", "source", "wbr", "area", "base", "col", "embed", "param", "track"}
_SKIP_CLASSES = {"reference", "references", "reflist", "mw-references-wrap", "mw-cite-backlink", "mw-editsection", "navbox", "ambox",
                 "metadata", "noprint", "mw-jump-link", "catlinks", "printfooter", "toc", "sistersitebox"}


def find_urls(text: str) -> List[str]:
    return [u.rstrip(_TRAIL) for u in _URL.findall(text or "")]


def canonical(url: str) -> Optional[str]:
    try:
        p = urllib.parse.urlsplit(str(url or "").strip())
    except ValueError:
        return None
    scheme = p.scheme.lower()
    if scheme not in ("http", "https") or not p.hostname or p.username or p.password or "%" in p.hostname:
        return None
    host = p.hostname.lower().rstrip(".")
    try:
        port = p.port
    except ValueError:
        return None
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and (scheme, port) not in (("http", 80), ("https", 443)):
        netloc += f":{port}"
    path = urllib.parse.unquote(p.path or "/")
    query = urllib.parse.unquote(p.query)
    return urllib.parse.urlunsplit((scheme, netloc, path, query, ""))


def ascii_target(p: urllib.parse.SplitResult) -> str:
    path = urllib.parse.quote(p.path or "/", safe="/:@!$&'()*+,;=-._~%")
    query = urllib.parse.quote(p.query, safe="=&:@!$'()*+,;/?-._~%")
    return path + (f"?{query}" if query else "")


class UrlLedger:
    def __init__(self, texts: Iterable[str] = ()):
        self.seen: Set[str] = set()
        self.refs: Dict[str, str] = {}
        for t in texts:
            self.add_text(t)

    def add_text(self, text: str) -> None:
        for u in find_urls(text):
            c = canonical(u)
            if c:
                self.seen.add(c)

    def add_ref(self, url: str) -> Optional[str]:
        c = canonical(url)
        if c is None:
            return None
        for ref, u in self.refs.items():
            if canonical(u) == c:
                return ref
        ref = f"w{max((int(r[1:]) for r in self.refs if _REF.match(r)), default=0) + 1}"
        self.refs[ref] = url
        self.seen.add(c)
        while len(self.refs) > MAX_REFS:
            self.refs.pop(next(iter(self.refs)))
        return ref

    def resolve(self, url_or_ref: str) -> Optional[str]:
        x = str(url_or_ref or "").strip()
        if _REF.match(x.lower()):
            return self.refs.get(x.lower())
        c = canonical(x)
        return x if c is not None and c in self.seen else None

    def allows(self, url: str) -> bool:
        return self.resolve(url) is not None

    def to_json(self) -> Dict[str, Any]:
        return {"seen": sorted(self.seen)[-MAX_REFS:], "refs": dict(self.refs)}

    @classmethod
    def from_json(cls, d: Any) -> "UrlLedger":
        led = cls()
        if isinstance(d, dict):
            led.seen = {u for u in d.get("seen") or [] if isinstance(u, str)}
            led.refs = {k: v for k, v in (d.get("refs") or {}).items() if isinstance(k, str) and isinstance(v, str)}
        return led


def public_ip(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        mapped = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if mapped is not None:
            ip = mapped
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local or ip.is_private)


def resolve_public(host: str, port: int) -> Optional[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addrs = [info[4][0] for info in infos]
    if not addrs or not all(public_ip(a) for a in addrs):
        return None
    return addrs[0]


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, addr: str, port: int, timeout: float):
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._addr = addr

    def connect(self) -> None:
        sock = socket.create_connection((self._addr, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host: str, addr: str, port: int, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._addr = addr

    def connect(self) -> None:
        self.sock = socket.create_connection((self._addr, self.port), self.timeout)


@dataclass
class Page:
    status: int
    content_type: str
    body: bytes
    location: str = ""


class Blocked(Exception):
    pass


def http_fetch(url: str, timeout: float = TIMEOUT) -> Page:
    p = urllib.parse.urlsplit(url)
    scheme, host = p.scheme.lower(), p.hostname
    if scheme not in ("http", "https") or not host:
        raise Blocked(ERR_SCHEME)
    port = p.port or (443 if scheme == "https" else 80)
    addr = resolve_public(host, port)
    if addr is None:
        raise Blocked(ERR_PRIVATE)
    conn_cls = _PinnedHTTPS if scheme == "https" else _PinnedHTTP
    conn = conn_cls(host.encode("idna").decode("ascii"), addr, port, timeout)
    try:
        conn.request("GET", ascii_target(p), headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9",
                                           "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.7,ja;q=0.6", "Accept-Encoding": "identity"})
        r = conn.getresponse()
        encoding = (r.getheader("Content-Encoding") or "identity").strip().lower()
        if encoding not in ("identity", ""):
            return Page(r.status, "x-encoded/" + encoding, b"", r.getheader("Location") or "")
        body = r.read(MAX_BYTES + 1)[:MAX_BYTES] if 200 <= r.status < 300 else b""
        return Page(r.status, (r.getheader("Content-Type") or "").lower(), body, r.getheader("Location") or "")
    finally:
        conn.close()


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title, self.parts, self.skip, self.in_title = "", [], 0, False
        self.hidden: List[List[Any]] = []

    def handle_starttag(self, tag, attrs):
        if tag not in _VOID and self._hidden(attrs):
            self.skip += 1
            self.hidden.append([tag, 0])
            return
        if self.hidden and tag == self.hidden[-1][0] and tag not in _VOID:
            self.hidden[-1][1] += 1
        if tag in _VOID:
            if tag == "br":
                self.parts.append("\n")
            return
        if tag in _SKIP:
            self.skip += 1
        elif tag == "title":
            self.in_title = True
        elif tag in _BLOCK:
            self.parts.append("\n")

    @staticmethod
    def _hidden(attrs) -> bool:
        for k, v in attrs:
            if k == "hidden" or (k == "aria-hidden" and v == "true"):
                return True
            if k == "style" and v and re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", v, re.I):
                return True
            if k == "class" and v and any(c in _SKIP_CLASSES for c in v.split()):
                return True
        return False

    def handle_endtag(self, tag):
        if self.hidden and tag == self.hidden[-1][0]:
            if not self.hidden[-1][1]:
                self.hidden.pop()
                self.skip = max(0, self.skip - 1)
                return
            self.hidden[-1][1] -= 1
        if tag in _SKIP and self.skip:
            self.skip -= 1
        elif tag == "title":
            self.in_title = False
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_title and not self.hidden:
            self.title += data
        elif not self.skip:
            self.parts.append(data)


def _clean_line(line: str) -> str:
    return " ".join("".join(c if c >= " " and c != "\x7f" else " " for c in line.translate(_INVISIBLE)).split())


def html_to_text(raw: str) -> Tuple[str, str]:
    p = _Text()
    try:
        p.feed(raw)
        p.close()
    except (AssertionError, ValueError):
        pass
    lines = [_clean_line(x) for x in "".join(p.parts).split("\n")]
    return _clean_line(html.unescape(p.title)), "\n".join(x for x in lines if x)


def _charset(content_type: str, body: bytes) -> str:
    m = re.search(r"charset=([\w-]+)", content_type) or re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", body[:4096], re.I)
    name = m.group(1) if m else "utf-8"
    name = name.decode("ascii", "replace") if isinstance(name, bytes) else name
    try:
        "".encode(name)
    except LookupError:
        return "utf-8"
    return name


def page_text(page: Page) -> Tuple[str, str]:
    raw = page.body.decode(_charset(page.content_type, page.body), errors="replace")
    if "html" in page.content_type:
        return html_to_text(raw)
    return "", "\n".join(x for x in (_clean_line(l) for l in raw.split("\n")) if x)


def render_page(title: str, text: str, max_chars: int = MAX_CHARS) -> str:
    if not text:
        return NO_TEXT
    body = text if len(text) <= max_chars else text[:max_chars]
    out = (f"{title}\n" if title else "") + body
    if len(text) > max_chars:
        out += f"\n（全文 {len(text)} 字，只放前 {max_chars} 字）"
    return out


def sentence_units(text: str) -> List[str]:
    return [u.strip() for u in _SENTENCE.findall(text) if u.strip()]


def focus_page(title: str, text: str, query: str, max_chars: int = MAX_CHARS, focus_chars: int = FOCUS_CHARS) -> str:
    from .web import GENERIC_TERMS, topic_terms
    terms = topic_terms(query)
    if not text or len(text) <= max_chars or not terms:
        return render_page(title, text, max_chars)
    core = [t for t in terms if t not in GENERIC_TERMS and not t.isdigit()]
    units = sentence_units(text)
    lows = [u.casefold() for u in units]
    df = {t: sum(t in low for low in lows) for t in terms}
    weight = {t: (2.0 if t in core else 1.0) * (0.5 if t in title.casefold() else 1.0) for t in terms}

    def score(i: int) -> float:
        low = lows[i]
        if core and not any(t in low for t in core):
            return 0.0
        return sum(weight[t] / df[t] for t in terms if t in low)

    scores = [score(i) if len(units[i]) >= FOCUS_MIN_UNIT else 0.0 for i in range(len(units))]
    top = max(scores, default=0.0)
    ranked = sorted((i for i in range(len(units)) if scores[i] > 0 and scores[i] * 3 >= top), key=lambda i: (-scores[i], i))
    if not ranked:
        return render_page(title, text, max_chars)
    picked: List[int] = []
    used = 0
    for i in ranked[:FOCUS_MAX_UNITS]:
        if used + len(units[i]) <= focus_chars:
            picked.append(i)
            used += len(units[i])
    lines = [units[i] for i in picked] or [units[ranked[0]][:focus_chars]]
    return (f"{title}\n" if title else "") + "\n".join(lines) + "\n" + FOCUS_NOTE.format(total=len(text), n=len(lines))


class WebFetch:
    def __init__(self, fetch: Optional[Callable[[str], Page]] = None, max_chars: int = MAX_CHARS):
        self.fetch, self.max_chars = fetch or http_fetch, max_chars

    def open(self, url: str, resolve: Callable[[str], Optional[str]], clock: Callable[[], float] = time.monotonic,
             focus: str = "") -> str:
        url = str(url or "").strip()
        target = resolve(url)
        if target is None:
            return ERR_NOT_SEEN if (_REF.match(url.lower()) or canonical(url) is not None) else ERR_SCHEME
        current = target
        start = clock()
        for _ in range(MAX_REDIRECTS + 1):
            if clock() - start > DEADLINE:
                return ERR_OFFLINE
            try:
                page = self.fetch(current)
            except Blocked as e:
                return str(e)
            except (OSError, http.client.HTTPException, ValueError):
                return ERR_OFFLINE
            if page.content_type.startswith("x-encoded/"):
                return ERR_ENCODING
            if page.status in (301, 302, 303, 307, 308) and page.location:
                nxt = urllib.parse.urljoin(current, page.location)
                if canonical(nxt) is None or (current.lower().startswith("https:") and not nxt.lower().startswith("https:")):
                    return ERR_SCHEME
                current = nxt
                continue
            if not 200 <= page.status < 300:
                return ERR_STATUS
            if page.content_type.split(";", 1)[0].strip() not in TEXT_TYPES:
                return ERR_TYPE
            title, text = page_text(page)
            return focus_page(title, text, focus, self.max_chars)
        return ERR_REDIRECTS


def tool_spec() -> CallSpec:
    return CallSpec("web_fetch", (ArgSpec("url", "str", max_len=400),),
                    desc="打開網頁讀全文；url 填搜尋結果的編號（w1），或使用者給的網址", json=True)
