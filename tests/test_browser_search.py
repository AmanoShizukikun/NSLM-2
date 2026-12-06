import pytest

from nslm.runtime import browser_search as B
from nslm.runtime import web

PAGE = """<html><body><div><h3 class="MheKwc">AI 模式的回覆</h3></div>
<div class="yuRUbf"><a href="/goto?url=CAESabc&amp;gsessionid=x"><h3 class="LC20lb">冬季特賣日期公布</h3>
<div><span class="VuuXrf">遊戲新聞</span><cite>https://news.example › steam</cite></div></a></div>
<div class="VwiC3b"><span>2026年12月1日 — </span><span>Steam <em>冬季特賣</em>將在 12 月 17 日開始，</span><span>持續兩週。</span></div>
<div class="yuRUbf"><a href="https://shop.example/sale"><h3>商店公告</h3></a></div>
<div class="VwiC3b"><span>官方商店公告冬季特賣的時程與折扣規則，請以商店頁面為準。</span></div>
<div class="yuRUbf"><a href="/url?q=https://www.google.com/maps&amp;sa=U"><h3>地圖</h3></a></div>
<div class="VwiC3b"><span>這是一筆指回搜尋引擎自己的結果，應該被排除掉。</span></div>
<div class="yuRUbf"><a href="https://short.example/"><h3>太短</h3></a></div><div class="VwiC3b"><span>短</span></div>
</body></html>"""


def resolve(href):
    if href == "/goto?url=CAESabc&gsessionid=x":
        return "https://news.example/steam-winter"
    assert not href.startswith("/goto"), href
    return B.google_destination(href)


def test_parse_google_reads_titles_nested_snippets_and_real_urls():
    hits = B.parse_google(PAGE.encode(), resolve)
    assert [h.url for h in hits] == ["https://news.example/steam-winter", "https://shop.example/sale"]
    assert hits[0].title == "冬季特賣日期公布"
    assert hits[0].text == "2026年12月1日 — Steam 冬季特賣將在 12 月 17 日開始，持續兩週。"


def test_parse_google_reports_a_block_page():
    with pytest.raises(B.SearchBlocked):
        B.parse_google(b"<html>Our systems have detected unusual traffic</html>")


def test_url_redirect_form_is_decoded_without_network():
    assert B.google_destination("/url?q=https://a.example/x&sa=U") == "https://a.example/x"
    assert B.google_destination("https://b.example/") == "https://b.example/"


def test_browser_provider_runs_before_keyless_sources_and_filters_off_topic(monkeypatch):
    monkeypatch.setattr(B, "google_destination", lambda href, opener=None: "https://news.example/steam-winter")
    calls = []

    def browser(url):
        calls.append(url)
        return PAGE.encode()

    search = web.WebSearch(fetch=lambda url, **_: b"", keyless=True, browser=browser)
    assert [name for name, _ in search.providers("standard")][:4] == ["google", "yahoo-jp", "ddg-lite", "bing"]
    result = search.search("冬季特賣 日期")
    assert "冬季特賣日期公布" in result and "news.example" in result
    assert calls == [B.google_url("冬季特賣 日期")]


YAHOO = """<div class="Contents__innerGroupBody"><div class="sw-CardBase"><div class="sw-Card Algo Algo-anotherSuggest"><section>
<div class="sw-Card__title"><a href="https://store.example/news/winter?l=tchinese" class="sw-Card__titleInner" data-cl-params="x"><br>
<h3 class="sw-Card__titleMain"><span>新：公佈<b>2026</b> 下半年<b>Steam</b> 活動時程</span></h3>
<div class="sw-Cite"><cite>https://store.example</cite></div></a></div>
<p class="sw-Card__summary"><span class="util-Text--sub">2026/1/15</span><span class="util-Delimiter">-</span><b>2026 Steam 冬季特賣</b>：12 月 17 日至 2027 年 1 月 4 日&nbsp;...</p>
</section></div></div>
<div class="sw-CardBase"><div class="sw-Card Algo"><section>
<div class="sw-Card__title"><a href="https://search.yahoo.co.jp/chat?q=x" class="sw-Card__titleInner"><h3><span>AI に聞いてみよう</span></h3></a></div>
<p class="sw-Card__summary">這一筆指回搜尋引擎自己的頁面，應該要被排除掉才對。</p></section></div></div></div>"""


def test_parse_yahoo_jp_reads_cards_with_direct_links():
    hits = B.parse_yahoo_jp(YAHOO.encode())
    assert [h.url for h in hits] == ["https://store.example/news/winter?l=tchinese"]
    assert hits[0].title == "新：公佈2026 下半年Steam 活動時程"
    assert hits[0].text == "2026/1/15 - 2026 Steam 冬季特賣：12 月 17 日至 2027 年 1 月 4 日 ..."


def test_yahoo_jp_block_page_is_reported():
    with pytest.raises(B.SearchBlocked):
        B.parse_yahoo_jp("<html>ご利用のネットワークから自動送信されたと思われるアクセスがありました</html>".encode())


def test_blocked_provider_cools_down_and_yahoo_takes_over():
    calls = []
    clock = [100.0]

    def browser(url):
        calls.append(url.split("?")[0])
        return b"<html>unusual traffic /sorry/</html>" if "google" in url else YAHOO.encode()

    search = web.WebSearch(fetch=lambda url, **_: b"", clock=lambda: clock[0], keyless=True, browser=browser)
    assert "store.example" in search.search("steam 冬季特賣")
    clock[0] += 60
    assert "store.example" in search.search("steam 冬季特賣 日期")
    assert calls == [B.GOOGLE_URL, B.YAHOO_JP_URL, B.YAHOO_JP_URL]
    clock[0] += web.BLOCK_COOLDOWN
    search.search("steam 冬季特賣 時程")
    assert calls[-2:] == [B.GOOGLE_URL, B.YAHOO_JP_URL]


def test_topic_filter_needs_a_specific_word_and_splits_joined_terms():
    assert web.topic_terms("steam2026 時間") == ["steam", "2026", "時間"]
    hits = [web.Hit("虎航接駁巴士時間", "機場接駁巴士時刻表 2026", "https://a.example/", "網頁"),
            web.Hit("Steam 冬季特賣", "2026 年 12 月 17 日開始的時間", "https://b.example/", "網頁")]
    assert web.on_topic(hits, "steam2026 時間") == hits[1:]


def test_topic_terms_split_words_that_join_latin_and_chinese():
    assert web.topic_terms("STEAM冬特 時間") == ["steam", "冬特", "時間"]
    assert web.topic_terms("iPhone17售價 台灣") == ["iphone", "17", "售價", "台灣"]
    assert web.topic_terms("covid-19 疫苗") == ["covid-19", "疫苗"]
    hits = [web.Hit("Steam 冬特懶人包", "Steam 冬特 12/18 開跑", "https://b.example/", "網頁")]
    assert web.on_topic(hits, "STEAM冬特 時間") == hits


def test_google_block_page_with_a_heading_is_still_reported():
    with pytest.raises(B.SearchBlocked):
        B.parse_google(b'<html><h3>Verification</h3><form id="captcha-form"></form></html>')


def test_yahoo_link_attribute_order_and_empty_titles():
    card = ('<div class="sw-Card Algo"><section><a id="r" class="sw-Card__titleInner" href="https://a.example/x"><h3><span>{}</span></h3></a>'
            '<p class="sw-Card__summary">這是一段足夠長的摘要文字，用來確認卡片會被正確讀進來。</p></section></div>')
    hits = B.parse_yahoo_jp((card.format("標題") + card.format("  ")).encode())
    assert [(h.title, h.url) for h in hits] == [("標題", "https://a.example/x")]


def test_engine_pages_and_broken_urls_are_skipped():
    for url in ("https://www.google.com./maps", "https://search.yahoo.co.jp./chat", "https://news.yahoo.co.jp/x", "https://[broken",
                "javascript:alert(1)", "", "https://a.example:bad/"):
        assert B.engine_page(url), url
    assert not B.engine_page("https://store.example/sale")


class _Opener:
    def __init__(self, code):
        self.code = code

    def open(self, request, timeout=None):
        import email.message
        import urllib.error
        headers = email.message.Message()
        headers["Location"] = "https://public.example/"
        raise urllib.error.HTTPError(request.full_url, self.code, "x", headers, None)


def test_goto_takes_location_only_from_redirects():
    assert B.google_destination("/goto?url=abc", _Opener(302)) == "https://public.example/"
    assert B.google_destination("/goto?url=abc", _Opener(404)) == ""
    assert B.google_destination("/url?q=&q=https://a.example/") == "https://a.example/"


def test_google_resolves_at_most_a_bounded_number_of_links():
    block = '<a href="/goto?url={0}"><h3>結果 {0}</h3></a><div class="VwiC3b"><span>這是一段足夠長的摘要內容，用來測試轉址次數的上限，第 {0} 筆。</span></div>'
    page = "".join(block.format(i) for i in range(30)).encode()
    calls = []

    def failing(href):
        calls.append(href)
        return ""

    assert B.parse_google(page, failing) == []
    assert len(calls) == B.MAX_RESOLVES
