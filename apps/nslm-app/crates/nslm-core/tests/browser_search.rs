use std::sync::{Arc, Mutex};

use nslm_core::browser_search as B;
use nslm_core::web::{WebFetch, WebSearch};

const PAGE: &str = r#"<html><body><div><h3 class="MheKwc">AI 模式的回覆</h3></div>
<div class="yuRUbf"><a href="/goto?url=CAESabc&amp;gsessionid=x"><h3 class="LC20lb">冬季特賣日期公布</h3>
<div><span class="VuuXrf">遊戲新聞</span><cite>https://news.example › steam</cite></div></a></div>
<div class="VwiC3b"><span>2026年12月1日 — </span><span>Steam <em>冬季特賣</em>將在 12 月 17 日開始，</span><span>持續兩週。</span></div>
<div class="yuRUbf"><a href="https://shop.example/sale"><h3>商店公告</h3></a></div>
<div class="VwiC3b"><span>官方商店公告冬季特賣的時程與折扣規則，請以商店頁面為準。</span></div>
<div class="yuRUbf"><a href="/url?q=https://www.google.com/maps&amp;sa=U"><h3>地圖</h3></a></div>
<div class="VwiC3b"><span>這是一筆指回搜尋引擎自己的結果，應該被排除掉。</span></div>
<div class="yuRUbf"><a href="https://short.example/"><h3>太短</h3></a></div><div class="VwiC3b"><span>短</span></div>
</body></html>"#;

fn resolve(href: &str) -> Option<String> {
    if href == "/goto?url=CAESabc&gsessionid=x" {
        return Some("https://news.example/steam-winter".into());
    }
    B::google_destination(href)
}

#[test]
fn parse_google_reads_titles_nested_snippets_and_real_urls() {
    let hits = B::parse_google(PAGE.as_bytes(), &resolve).expect("not blocked");
    let urls: Vec<&str> = hits.iter().map(|h| h.url.as_str()).collect();
    assert_eq!(urls, ["https://news.example/steam-winter", "https://shop.example/sale"]);
    assert_eq!(hits[0].title, "冬季特賣日期公布");
    assert_eq!(hits[0].text, "2026年12月1日 — Steam 冬季特賣將在 12 月 17 日開始，持續兩週。");
}

#[test]
fn parse_google_reports_a_block_page() {
    let blocked = B::parse_google(b"<html>Our systems have detected unusual traffic</html>", &resolve);
    assert_eq!(blocked, Err(B::BLOCKED.to_string()));
}

#[test]
fn url_redirect_form_is_decoded_without_network() {
    assert_eq!(B::google_destination("/url?q=https://a.example/x&sa=U").as_deref(), Some("https://a.example/x"));
    assert_eq!(B::google_destination("https://b.example/").as_deref(), Some("https://b.example/"));
}

#[test]
fn browser_provider_runs_before_keyless_sources_and_filters_off_topic() {
    let page = PAGE.replace("/goto?url=CAESabc&amp;gsessionid=x", "https://news.example/steam-winter");
    let calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen = calls.clone();
    let browser: WebFetch = Arc::new(move |url: &str| {
        seen.lock().unwrap().push(url.to_string());
        Ok(page.clone().into_bytes())
    });
    let fetched = Arc::new(Mutex::new(Vec::<String>::new()));
    let fetch_log = fetched.clone();
    let fetch: WebFetch = Arc::new(move |url: &str| {
        fetch_log.lock().unwrap().push(url.to_string());
        Ok(Vec::new())
    });
    let mut search = WebSearch::new("zh", None, fetch, Arc::new(|| 0.0)).with_keyless(true).with_browser(Some(browser));
    let result = search.search("冬季特賣 日期", "standard", None);
    assert!(result.contains("冬季特賣日期公布") && result.contains("news.example"), "{result}");
    assert_eq!(*calls.lock().unwrap(), [B::google_url("冬季特賣 日期")]);
    assert!(fetched.lock().unwrap().is_empty());
}

#[test]
fn a_blocked_browser_falls_back_to_keyless_sources() {
    let browser: WebFetch = Arc::new(|_: &str| Ok(b"<html>unusual traffic</html>".to_vec()));
    let fetched = Arc::new(Mutex::new(Vec::<String>::new()));
    let fetch_log = fetched.clone();
    let fetch: WebFetch = Arc::new(move |url: &str| {
        fetch_log.lock().unwrap().push(url.to_string());
        Ok(Vec::new())
    });
    let mut search = WebSearch::new("zh", None, fetch, Arc::new(|| 0.0)).with_keyless(true).with_browser(Some(browser));
    search.search("冬季特賣 日期", "standard", None);
    let fetched = fetched.lock().unwrap();
    assert!(fetched[0].starts_with("https://lite.duckduckgo.com/"), "{fetched:?}");
}

const YAHOO: &str = r#"<div class="Contents__innerGroupBody"><div class="sw-CardBase"><div class="sw-Card Algo Algo-anotherSuggest"><section>
<div class="sw-Card__title"><a href="https://store.example/news/winter?l=tchinese" class="sw-Card__titleInner" data-cl-params="x"><br>
<h3 class="sw-Card__titleMain"><span>新：公佈<b>2026</b> 下半年<b>Steam</b> 活動時程</span></h3>
<div class="sw-Cite"><cite>https://store.example</cite></div></a></div>
<p class="sw-Card__summary"><span class="util-Text--sub">2026/1/15</span><span class="util-Delimiter">-</span><b>2026 Steam 冬季特賣</b>：12 月 17 日至 2027 年 1 月 4 日&nbsp;...</p>
</section></div></div>
<div class="sw-CardBase"><div class="sw-Card Algo"><section>
<div class="sw-Card__title"><a href="https://search.yahoo.co.jp/chat?q=x" class="sw-Card__titleInner"><h3><span>AI に聞いてみよう</span></h3></a></div>
<p class="sw-Card__summary">這一筆指回搜尋引擎自己的頁面，應該要被排除掉才對。</p></section></div></div></div>"#;

#[test]
fn parse_yahoo_jp_reads_cards_with_direct_links() {
    let hits = B::parse_yahoo_jp(YAHOO.as_bytes()).expect("not blocked");
    let urls: Vec<&str> = hits.iter().map(|h| h.url.as_str()).collect();
    assert_eq!(urls, ["https://store.example/news/winter?l=tchinese"]);
    assert_eq!(hits[0].title, "新：公佈2026 下半年Steam 活動時程");
    assert_eq!(hits[0].text, "2026/1/15 - 2026 Steam 冬季特賣：12 月 17 日至 2027 年 1 月 4 日 ...");
}

#[test]
fn yahoo_jp_block_page_is_reported() {
    let page = "<html>ご利用のネットワークから自動送信されたと思われるアクセスがありました</html>";
    assert_eq!(B::parse_yahoo_jp(page.as_bytes()), Err(B::YAHOO_BLOCKED.to_string()));
}

#[test]
fn blocked_provider_cools_down_and_yahoo_takes_over() {
    let calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen = calls.clone();
    let browser: WebFetch = Arc::new(move |url: &str| {
        seen.lock().unwrap().push(url.split('?').next().unwrap_or_default().to_string());
        Ok(if url.contains("google") { b"<html>unusual traffic /sorry/</html>".to_vec() } else { YAHOO.as_bytes().to_vec() })
    });
    let clock = Arc::new(Mutex::new(100.0_f64));
    let now = clock.clone();
    let fetch: WebFetch = Arc::new(|_: &str| Ok(Vec::new()));
    let mut search = WebSearch::new("zh", None, fetch, Arc::new(move || *now.lock().unwrap()))
        .with_keyless(true)
        .with_browser(Some(browser));
    assert!(search.search("steam 冬季特賣", "standard", None).contains("store.example"));
    *clock.lock().unwrap() += 60.0;
    assert!(search.search("steam 冬季特賣 日期", "standard", None).contains("store.example"));
    let google = "https://www.google.com/search".to_string();
    let yahoo = B::YAHOO_JP_URL.to_string();
    assert_eq!(*calls.lock().unwrap(), [google.clone(), yahoo.clone(), yahoo.clone()]);
    *clock.lock().unwrap() += nslm_core::web::BLOCK_COOLDOWN;
    search.search("steam 冬季特賣 時程", "standard", None);
    let calls = calls.lock().unwrap();
    assert_eq!(calls[calls.len() - 2..], [google, yahoo]);
}

#[test]
fn topic_filter_needs_a_specific_word_and_splits_joined_terms() {
    use nslm_core::web::{on_topic, topic_terms, Hit};
    assert_eq!(topic_terms("steam2026 時間"), ["steam", "2026", "時間"]);
    let hit = |title: &str, text: &str, url: &str| Hit { title: title.into(), text: text.into(), url: url.into(), source: "網頁".into() };
    let hits = vec![hit("虎航接駁巴士時間", "機場接駁巴士時刻表 2026", "https://a.example/"), hit("Steam 冬季特賣", "2026 年 12 月 17 日開始的時間", "https://b.example/")];
    assert_eq!(on_topic(hits.clone(), "steam2026 時間"), hits[1..]);
}

#[test]
fn topic_terms_split_words_that_join_latin_and_chinese() {
    use nslm_core::web::{on_topic, topic_terms, Hit};
    assert_eq!(topic_terms("STEAM冬特 時間"), ["steam", "冬特", "時間"]);
    assert_eq!(topic_terms("iPhone17售價 台灣"), ["iphone", "17", "售價", "台灣"]);
    assert_eq!(topic_terms("covid-19 疫苗"), ["covid-19", "疫苗"]);
    let hits = vec![Hit { title: "Steam 冬特懶人包".into(), text: "Steam 冬特 12/18 開跑".into(), url: "https://b.example/".into(), source: "網頁".into() }];
    assert_eq!(on_topic(hits.clone(), "STEAM冬特 時間"), hits);
}

#[test]
#[ignore = "opens a real headless browser and queries Yahoo Japan"]
fn live_yahoo_search_through_headless_browser() {
    let executable = B::find_browser().expect("Edge or Chrome installed");
    let profile = B::browser_profile();
    let body = B::headless_dump(&executable, &profile, &B::yahoo_jp_url("Steam 冬季特賣 2026")).expect("browser output");
    let hits = B::parse_yahoo_jp(&body).expect("not blocked");
    assert!(hits.iter().any(|h| h.text.to_lowercase().contains("steam")), "{hits:?}");
}

#[test]
fn google_block_page_with_a_heading_is_still_reported() {
    let page = br#"<html><h3>Verification</h3><form id="captcha-form"></form></html>"#;
    assert_eq!(B::parse_google(page, &resolve), Err(B::BLOCKED.to_string()));
}

#[test]
fn yahoo_link_attribute_order_and_empty_titles() {
    let card = |title: &str| {
        format!(
            r#"<div class="sw-Card Algo"><section><a id="r" class="sw-Card__titleInner" href="https://a.example/x"><h3><span>{title}</span></h3></a><p class="sw-Card__summary">這是一段足夠長的摘要文字，用來確認卡片會被正確讀進來。</p></section></div>"#
        )
    };
    let hits = B::parse_yahoo_jp((card("標題") + &card("  ")).as_bytes()).expect("not blocked");
    let got: Vec<(&str, &str)> = hits.iter().map(|h| (h.title.as_str(), h.url.as_str())).collect();
    assert_eq!(got, [("標題", "https://a.example/x")]);
}

#[test]
fn engine_pages_and_broken_urls_are_skipped() {
    for url in [
        "https://www.google.com./maps",
        "https://search.yahoo.co.jp./chat",
        "https://news.yahoo.co.jp/x",
        "https://[broken",
        "javascript:alert(1)",
        "",
        "https://a.example:bad/",
    ] {
        assert!(B::engine_page(url), "{url}");
    }
    assert!(!B::engine_page("https://store.example/sale"));
}

#[test]
fn url_redirect_form_skips_empty_values() {
    assert_eq!(B::google_destination("/url?q=&q=https://a.example/").as_deref(), Some("https://a.example/"));
}

#[test]
fn google_resolves_at_most_a_bounded_number_of_links() {
    let page: String = (0..30)
        .map(|i| format!(r#"<a href="/goto?url={i}"><h3>結果 {i}</h3></a><div class="VwiC3b"><span>這是一段足夠長的摘要內容，用來測試轉址次數的上限，第 {i} 筆。</span></div>"#))
        .collect();
    let calls = Mutex::new(0usize);
    let failing = |_: &str| {
        *calls.lock().unwrap() += 1;
        None
    };
    assert_eq!(B::parse_google(page.as_bytes(), &failing), Ok(Vec::new()));
    assert_eq!(*calls.lock().unwrap(), B::MAX_RESOLVES);
}

#[test]
fn a_title_starting_far_into_a_long_chinese_link_is_found() {
    let filler = "字".repeat(1400);
    let page = format!(
        r#"<a href="https://a.example/">{filler}<h3>遠處的標題</h3></a><div class="VwiC3b"><span>這是一段足夠長的摘要內容，確認位元組與字元的計算一致。</span></div>"#
    );
    let hits = B::parse_google(page.as_bytes(), &resolve).expect("not blocked");
    assert_eq!(hits.len(), 1);
}
