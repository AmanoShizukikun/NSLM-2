use std::sync::{Arc, Mutex};

use nslm_core::web::{self, Hit, WebSearch};

const DDG: &str = r#"<table>
<tr><td><a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fmuseum.example%2Fevents%3Fday%3D1%26room%3D2&amp;rut=abc" class='result-link'>星空 &amp; <b>展覽</b></a></td></tr>
<tr><td class='result-snippet'>甲&nbsp;館介紹 &#x661F;空。</td></tr>
<tr class='result-sponsored'><td><a class='result-link' href='https://ads.example/'>廣告</a></td></tr>
<tr><td class='result-snippet'>廣告摘要。</td></tr>
<tr><td><a class='result-link' href='http://library.example/events?a=1&amp;b=2'>市立圖書館</a></td></tr>
<tr><td class='result-snippet'>圖書館有講座。</td></tr>
</table>"#;

const BING: &str = r#"<ol>
<li class='b_algo' data-id unquoted=SERP.1><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;u=a1aHR0cHM6Ly9tdXNldW0uZXhhbXBsZS9ldmVudHM_ZGF5PTEmcm9vbT0y">星空 &amp; <b>展覽</b></a></h2>
<div class='b_caption'><div><p>甲&nbsp;館介紹 &#x661F;空。</p></div></div></li>
<li class='b_ad'><ol><li class='b_algo'><h2><a href='https://ads.example/'>廣告</a></h2><p class='b_lineclamp2'>廣告摘要。</p></li></ol></li>
<li class='b_algo'><h2><a href='https://park.example/events?a=1&amp;b=2'>自然公園</a></h2>
<div class='b_lineclamp3'>公園有導覽。</div></li>
</ol>"#;

fn hit(title: &str, text: &str, url: &str) -> Hit {
    Hit { title: title.into(), text: text.into(), url: url.into(), source: "網頁".into() }
}

fn museum_hit() -> Hit {
    hit("星空 & 展覽", "甲 館介紹 星空。", "https://museum.example/events?day=1&room=2")
}

#[test]
fn ddg_lite_parser() {
    assert_eq!(web::parse_ddg_lite(DDG.as_bytes()), [
        museum_hit(), hit("市立圖書館", "圖書館有講座。", "http://library.example/events?a=1&b=2"),
    ]);
}

#[test]
fn bing_parser() {
    assert_eq!(web::parse_bing(BING.as_bytes()), [
        museum_hit(), hit("自然公園", "公園有導覽。", "https://park.example/events?a=1&b=2"),
    ]);
}

#[test]
fn ddg_lite_rejects_internal_or_non_web_links() {
    for href in [
        "https://duckduckgo.com/about",
        "//duckduckgo.com/y.js?ad=1",
        "//duckduckgo.com/l/?uddg=https%3A%2F%2Flite.duckduckgo.com%2F",
        "//duckduckgo.com/l/?uddg=javascript%3Avoid%280%29",
        "javascript:void(0)",
    ] {
        let body = format!("<a class='result-link' href='{href}'>結果</a><td class='result-snippet'>摘要</td>");
        assert!(web::parse_ddg_lite(body.as_bytes()).is_empty(), "{href}");
    }
}

#[test]
fn bing_rejects_invalid_redirects_and_ads() {
    for href in [
        "https://www.bing.com/ck/a?u=a1bad!",
        "https://www.bing.com/ck/a?u=a1YQ=",
        "https://www.bing.com/aclick?campaign=1",
        "ftp://example.com/result",
    ] {
        let body = format!("<li class='b_algo'><h2><a href='{href}'>結果</a></h2><p class='b_lineclamp2'>摘要</p></li>");
        assert!(web::parse_bing(body.as_bytes()).is_empty(), "{href}");
    }
}

#[test]
fn keyless_urls() {
    assert_eq!(web::ddg_lite_url("特賣 & 日期"), "https://lite.duckduckgo.com/lite/?q=%E7%89%B9%E8%B3%A3+%26+%E6%97%A5%E6%9C%9F&kl=tw-tzh");
    assert_eq!(web::bing_url("特賣 & 日期"), "https://www.bing.com/search?q=%E7%89%B9%E8%B3%A3+%26+%E6%97%A5%E6%9C%9F&setlang=zh-hant&cc=TW");
}

#[test]
fn providers_skip_keyless_by_default_and_preserve_order_when_enabled() {
    let query = "展覽";
    let searx = "https://searx.example";
    let calls = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&calls);
    let fetch = Arc::new(move |url: &str| {
        recorded.lock().unwrap().push(url.to_string());
        Ok(b"{}".to_vec())
    });
    let mut search = WebSearch::new("zh", Some(searx), fetch, Arc::new(|| 0.0));
    search.search(query, "standard", None);
    let searx_url = web::searx_url(searx, query);
    let wiki_url = web::wikipedia_url(query, "zh", 5);
    assert_eq!(*calls.lock().unwrap(), [searx_url.clone(), wiki_url.clone()]);
    calls.lock().unwrap().clear();

    let mut search = search.with_keyless(true);
    search.search(query, "standard", None);
    assert_eq!(*calls.lock().unwrap(), [searx_url, web::ddg_lite_url(query), web::bing_url(query), wiki_url]);
}

#[test]
fn standard_stops_at_first_provider_with_hits() {
    let query = "展覽";
    for ddg_result in [true, false] {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&calls);
        let ddg = web::ddg_lite_url(query);
        let bing = web::bing_url(query);
        let mut expected = vec![ddg.clone()];
        if !ddg_result {
            expected.push(bing.clone());
        }
        let fetch = Arc::new(move |url: &str| {
            recorded.lock().unwrap().push(url.to_string());
            let body = if url == ddg { if ddg_result { DDG } else { "" } } else if url == bing { BING } else { "{}" };
            Ok(body.as_bytes().to_vec())
        });
        let mut search = WebSearch::new("zh", None, fetch, Arc::new(|| 0.0)).with_keyless(true);
        assert!(search.search(query, "standard", None).contains("星空 & 展覽"));
        assert_eq!(*calls.lock().unwrap(), expected);
    }
}

#[test]
fn extended_merges_and_deduplicates() {
    let query = "展覽 講座 導覽";
    let ddg = web::ddg_lite_url(query);
    let bing = web::bing_url(query);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&calls);
    let mut expected = vec![ddg.clone(), bing.clone()];
    expected.extend(web::WIKI_LANGS.iter().map(|lang| web::wikipedia_url(query, lang, 5)));
    let fetch = Arc::new(move |url: &str| {
        recorded.lock().unwrap().push(url.to_string());
        let body = if url == ddg { DDG } else if url == bing { BING } else { "{}" };
        Ok(body.as_bytes().to_vec())
    });
    let mut search = WebSearch::new("zh", None, fetch, Arc::new(|| 0.0)).with_keyless(true);
    let result = search.search(query, "extended", None);
    assert_eq!(result.matches("星空 & 展覽").count(), 1);
    assert!(result.contains("市立圖書館") && result.contains("自然公園"));
    assert_eq!(*calls.lock().unwrap(), expected);
}

#[test]
fn standard_skips_keyless_results_that_miss_every_query_word() {
    let query = "冬季特賣";
    let ddg = web::ddg_lite_url(query);
    let bing = web::bing_url(query);
    let wiki = web::wikipedia_url(query, "zh", 5);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&calls);
    let (ddg_url, bing_url) = (ddg.clone(), bing.clone());
    let fetch = Arc::new(move |url: &str| {
        recorded.lock().unwrap().push(url.to_string());
        let body = if url == bing_url { BING } else if url == ddg_url { "" } else { "{}" };
        Ok(body.as_bytes().to_vec())
    });
    let mut search = WebSearch::new("zh", None, fetch, Arc::new(|| 0.0)).with_keyless(true);
    let result = search.search(query, "standard", None);
    assert!(!result.contains("星空") && !result.contains("自然公園"));
    assert_eq!(*calls.lock().unwrap(), [ddg, bing, wiki]);
}

#[test]
fn long_chinese_terms_match_by_pairs() {
    assert_eq!(web::topic_terms("台北跨年晚會卡司 2026"), ["台北", "跨年", "晚會", "卡司", "2026"]);
    let hit = Hit { title: "2026 台北跨年晚會卡司公布".into(), text: "演出名單".into(), url: "https://a.example/".into(), source: "網頁".into() };
    assert_eq!(web::on_topic(vec![hit.clone()], "台北跨年晚會卡司"), [hit]);
}
