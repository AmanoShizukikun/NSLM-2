from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

from nslm.runtime.web import Hit, SearchBlocked

BROWSER_ENV = "NSLM_BROWSER"
BROWSER_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome",
)
GOOGLE_URL = "https://www.google.com/search"
YAHOO_JP_URL = "https://search.yahoo.co.jp/search"
MAX_HITS = 6
SNIPPET_CHARS = 240
DUMP_TIMEOUT = 40.0
MAX_DUMP_BYTES = 4 * 1024 * 1024
BLOCK_MARKS = ("unusual traffic", "異常流量", "/sorry/", "captcha-form")
TAG = re.compile(r"<[^>]+>")
RESULT = re.compile(r'<a[^>]*href="((?:/goto\?url=|/url\?|https?://)[^"]+)"[^>]*>(?:(?!</a>).){0,1500}?<h3[^>]*>(.*?)</h3>', re.S)
NOISE = re.compile(r"<(script|style|svg|cite)[^>]*>.*?</\1>", re.S)
SITE_NAME = re.compile(r'<span class="VuuXrf">.*?</span>', re.S)
TEXT_NODE = re.compile(r">([^<]+)<")
YAHOO_CARD = re.compile(r'<div class="sw-Card Algo[^"]*">(.*?)</section>', re.S)
YAHOO_LINK = re.compile(r'<a\b[^>]*\bclass="sw-Card__titleInner"[^>]*>')
HREF = re.compile(r'\bhref="(https?://[^"]+)"')
YAHOO_TITLE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.S)
YAHOO_SUMMARY = re.compile(r'<p class="sw-Card__summary">(.*?)</p>', re.S)
YAHOO_BLOCK_MARKS = ("自動送信", "unusual traffic")
BOLD = re.compile(r"</?b>")
ENGINE_HOSTS = ("google.com", "yahoo.co.jp")
REDIRECT_CODES = (301, 302, 303, 307, 308)
MAX_RESOLVES = 10
PATH_NAMES = ("msedge", "chrome", "chromium", "google-chrome")


def find_browser() -> Optional[str]:
    configured = os.environ.get(BROWSER_ENV, "").strip()
    if configured:
        return configured if Path(configured).is_file() else None
    for path in BROWSER_CANDIDATES:
        if Path(path).is_file():
            return path
    return next((found for name in PATH_NAMES if (found := shutil.which(name))), None)


def engine_page(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or "").rstrip(".").lower()
        parts.port
    except ValueError:
        return True
    if parts.scheme not in ("http", "https") or not host:
        return True
    return any(host == h or host.endswith("." + h) for h in ENGINE_HOSTS)


def google_url(query: str) -> str:
    return GOOGLE_URL + "?" + urllib.parse.urlencode({"q": query, "hl": "zh-TW", "gl": "tw"})


def _text(fragment: str) -> str:
    return " ".join(html.unescape(TAG.sub(" ", fragment)).split())


def google_snippet(segment: str, title: str) -> str:
    segment = SITE_NAME.sub(" ", NOISE.sub(" ", segment))
    start = segment.find("VwiC3b")
    if start >= 0:
        segment = segment[segment.find(">", start) + 1:]
    nodes = [html.unescape(t) for t in TEXT_NODE.findall(segment)]
    kept = [n for n in nodes if n.strip() and not n.strip().startswith("http") and not (len(n.strip()) > 12 and n.strip() in title)]
    return " ".join("".join(kept).split()).split("相關問題")[0].strip()[:SNIPPET_CHARS]


class _KeepRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def google_destination(href: str, opener: Optional[urllib.request.OpenerDirector] = None) -> str:
    if href.startswith(("http://", "https://")):
        return href
    if href.startswith("/url?"):
        return urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("q", [""])[0]
    opener = opener or urllib.request.build_opener(_KeepRedirect)
    try:
        opener.open(urllib.request.Request("https://www.google.com" + href, headers={"User-Agent": "Mozilla/5.0"}), timeout=15)
    except urllib.error.HTTPError as exc:
        return (exc.headers.get("Location") or "") if exc.code in REDIRECT_CODES else ""
    except OSError:
        return ""
    return ""


def parse_google(body: bytes, resolve: Optional[Callable[[str], str]] = None) -> List[Hit]:
    resolve = resolve or google_destination
    page = body.decode("utf-8", errors="replace")
    anchors = list(RESULT.finditer(page))
    hits: List[Hit] = []
    seen = set()
    resolves = 0
    for k, m in enumerate(anchors):
        href, title = html.unescape(m.group(1)), _text(m.group(2))
        if not title or href in seen:
            continue
        seen.add(href)
        end = anchors[k + 1].start() if k + 1 < len(anchors) else len(page)
        snippet = google_snippet(page[m.end():min(end, m.end() + 8000)], title)
        if len(snippet) < 20:
            continue
        if resolves >= MAX_RESOLVES:
            break
        resolves += 1
        url = resolve(href)
        if not engine_page(url):
            hits.append(Hit(title, snippet, url, "網頁"))
        if len(hits) >= MAX_HITS:
            break
    if not hits and any(mark in page for mark in BLOCK_MARKS):
        raise SearchBlocked("google")
    return hits


def yahoo_jp_url(query: str) -> str:
    return YAHOO_JP_URL + "?" + urllib.parse.urlencode({"p": query, "ei": "UTF-8"})


def parse_yahoo_jp(body: bytes) -> List[Hit]:
    page = body.decode("utf-8", errors="replace")
    cards = YAHOO_CARD.findall(page)
    if not cards and any(mark in page for mark in YAHOO_BLOCK_MARKS):
        raise SearchBlocked("yahoo-jp")
    hits: List[Hit] = []
    for card in cards:
        link, title, summary = YAHOO_LINK.search(card), YAHOO_TITLE.search(card), YAHOO_SUMMARY.search(card)
        href = HREF.search(link.group(0)) if link else None
        if not (href and title and summary):
            continue
        url = html.unescape(href.group(1))
        name = _text(BOLD.sub("", title.group(1)))
        if not name or engine_page(url):
            continue
        text = _text(BOLD.sub("", summary.group(1)))[:SNIPPET_CHARS]
        if len(text) >= 20:
            hits.append(Hit(name, text, url, "網頁"))
        if len(hits) >= MAX_HITS:
            break
    return hits


class HeadlessBrowser:
    def __init__(self, executable: str, profile: Path, timeout: float = DUMP_TIMEOUT) -> None:
        self.executable, self.profile, self.timeout = executable, Path(profile), timeout

    def __call__(self, url: str) -> bytes:
        self.profile.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile() as out:
            proc = subprocess.Popen([self.executable, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={self.profile}",
                                     "--virtual-time-budget=3000", "--dump-dom", url],
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.wait()
                raise OSError("headless browser timed out") from exc
            out.seek(0)
            data = out.read(MAX_DUMP_BYTES)
        if not data:
            raise OSError("headless browser returned nothing")
        return data
