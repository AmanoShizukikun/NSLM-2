import io

import pytest

from nslm.runtime import web


DDG = """<table>
<tr><td><a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fmuseum.example%2Fevents%3Fday%3D1%26room%3D2&amp;rut=abc" class='result-link'>星空 &amp; <b>展覽</b></a></td></tr>
<tr><td class='result-snippet'>甲&nbsp;館介紹 &#x661F;空。</td></tr>
<tr class='result-sponsored'><td><a class='result-link' href='https://ads.example/'>廣告</a></td></tr>
<tr><td class='result-snippet'>廣告摘要。</td></tr>
<tr><td><a class='result-link' href='http://library.example/events?a=1&amp;b=2'>市立圖書館</a></td></tr>
<tr><td class='result-snippet'>圖書館有講座。</td></tr>
</table>"""

BING = """<ol>
<li class='b_algo' data-id unquoted=SERP.1><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;u=a1aHR0cHM6Ly9tdXNldW0uZXhhbXBsZS9ldmVudHM_ZGF5PTEmcm9vbT0y">星空 &amp; <b>展覽</b></a></h2>
<div class='b_caption'><div><p>甲&nbsp;館介紹 &#x661F;空。</p></div></div></li>
<li class='b_ad'><ol><li class='b_algo'><h2><a href='https://ads.example/'>廣告</a></h2><p class='b_lineclamp2'>廣告摘要。</p></li></ol></li>
<li class='b_algo'><h2><a href='https://park.example/events?a=1&amp;b=2'>自然公園</a></h2>
<div class='b_lineclamp3'>公園有導覽。</div></li>
</ol>"""

MUSEUM = web.Hit("星空 & 展覽", "甲 館介紹 星空。", "https://museum.example/events?day=1&room=2", "網頁")


def test_ddg_lite_parser():
    assert web.parse_ddg_lite(DDG.encode()) == [
        MUSEUM, web.Hit("市立圖書館", "圖書館有講座。", "http://library.example/events?a=1&b=2", "網頁"),
    ]


def test_bing_parser():
    assert web.parse_bing(BING.encode()) == [
        MUSEUM, web.Hit("自然公園", "公園有導覽。", "https://park.example/events?a=1&b=2", "網頁"),
    ]


@pytest.mark.parametrize("href", [
    "https://duckduckgo.com/about",
    "//duckduckgo.com/y.js?ad=1",
    "//duckduckgo.com/l/?uddg=https%3A%2F%2Flite.duckduckgo.com%2F",
    "//duckduckgo.com/l/?uddg=javascript%3Avoid%280%29",
    "javascript:void(0)",
])
def test_ddg_lite_rejects_internal_or_non_web_links(href):
    body = f"<a class='result-link' href='{href}'>結果</a><td class='result-snippet'>摘要</td>"
    assert web.parse_ddg_lite(body.encode()) == []


@pytest.mark.parametrize("href", [
    "https://www.bing.com/ck/a?u=a1bad!",
    "https://www.bing.com/ck/a?u=a1YQ=",
    "https://www.bing.com/aclick?campaign=1",
    "ftp://example.com/result",
])
def test_bing_rejects_invalid_redirects_and_ads(href):
    body = f"<li class='b_algo'><h2><a href='{href}'>結果</a></h2><p class='b_lineclamp2'>摘要</p></li>"
    assert web.parse_bing(body.encode()) == []


def test_keyless_urls_and_http_headers(monkeypatch):
    ddg = web.ddg_lite_url("特賣 & 日期")
    bing = web.bing_url("特賣 & 日期")
    assert ddg == "https://lite.duckduckgo.com/lite/?q=%E7%89%B9%E8%B3%A3+%26+%E6%97%A5%E6%9C%9F&kl=tw-tzh"
    assert bing == "https://www.bing.com/search?q=%E7%89%B9%E8%B3%A3+%26+%E6%97%A5%E6%9C%9F&setlang=zh-hant&cc=TW"
    requests = []

    def urlopen(request, *, timeout):
        requests.append((request.get_header("User-agent"), request.get_header("Accept")))
        return io.BytesIO(b"")

    monkeypatch.setattr(web.urllib.request, "urlopen", urlopen)
    for url in [ddg, bing, web.wikipedia_url("特賣")]:
        web.http_get(url)
    assert requests[0] == requests[1] == (web.BROWSER_USER_AGENT, "text/html")
    assert requests[0][0].startswith("Mozilla/5.0")
    assert requests[2] == (web.USER_AGENT, "application/json")


def test_provider_order_and_default():
    def names(search, mode):
        return [name for name, _ in search.providers(mode)]

    assert names(web.WebSearch(), "standard") == ["wiki-zh"]
    assert names(web.WebSearch(), "extended") == ["wiki-zh", "wiki-en", "wiki-ja"]
    search = web.WebSearch(brave_key="key", searx="https://searx.example", keyless=True)
    assert names(search, "standard") == ["brave", "searx", "ddg-lite", "bing", "wiki-zh"]
    assert names(search, "extended") == ["brave", "searx", "ddg-lite", "bing", "wiki-zh", "wiki-en", "wiki-ja"]


@pytest.mark.parametrize("ddg_result", [True, False])
def test_standard_stops_at_first_provider_with_hits(ddg_result):
    calls = []
    ddg = web.ddg_lite_url("展覽")
    bing = web.bing_url("展覽")

    def fetch(url):
        calls.append(url)
        return {ddg: DDG.encode() if ddg_result else b"", bing: BING.encode()}[url]

    result = web.WebSearch(fetch=fetch, keyless=True).search("展覽")
    assert "星空 & 展覽" in result
    assert calls == ([ddg] if ddg_result else [ddg, bing])


def test_extended_merges_and_deduplicates():
    calls = []
    query = "展覽 講座 導覽"
    ddg = web.ddg_lite_url(query)
    bing = web.bing_url(query)

    def fetch(url):
        calls.append(url)
        return {ddg: DDG.encode(), bing: BING.encode()}.get(url, b"{}")

    result = web.WebSearch(fetch=fetch, keyless=True).search(query, "extended")
    assert result.count("星空 & 展覽") == 1
    assert "市立圖書館" in result and "自然公園" in result
    assert calls == [ddg, bing, *(web.wikipedia_url(query, lang) for lang in web.WIKI_LANGS)]


def test_standard_skips_keyless_results_that_miss_every_query_word():
    calls = []
    ddg, bing, wiki = web.ddg_lite_url("冬季特賣"), web.bing_url("冬季特賣"), web.wikipedia_url("冬季特賣", "zh")

    def fetch(url):
        calls.append(url)
        return {ddg: b"", bing: BING.encode()}.get(url, b"{}")

    result = web.WebSearch(fetch=fetch, keyless=True).search("冬季特賣")
    assert "星空" not in result and "自然公園" not in result
    assert calls == [ddg, bing, wiki]


def test_on_topic_needs_half_of_the_query_words():
    hits = [web.Hit("Steam 商店", "登入 Steam 帳號", "https://a.example/", "網頁"),
            web.Hit("Steam 冬季特賣日期", "12 月 18 日開始", "https://b.example/", "網頁")]
    assert web.on_topic(hits, "steam 2026 冬季特賣 日期") == hits[1:]
    assert web.on_topic(hits, "steam") == hits


def test_long_chinese_terms_match_by_pairs():
    assert web.topic_terms("台北跨年晚會卡司 2026") == ["台北", "跨年", "晚會", "卡司", "2026"]
    hit = web.Hit("2026 台北跨年晚會卡司公布", "演出名單", "https://a.example/", "網頁")
    assert web.on_topic([hit], "台北跨年晚會卡司") == [hit]
