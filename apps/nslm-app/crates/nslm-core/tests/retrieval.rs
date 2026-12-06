use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use nslm_core::retrieval::{
    alias_hits, codes, default_aliases, evidence, is_cjk, normalize, units, AliasTable, Doc, Index,
    B, K1, MAX_SUBQUERIES, MIN_SCORE, POOL, RERANK, RRF_K, TAG_WEIGHT, TITLE_WEIGHT,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct RetrievalFixture {
    normalize: Vec<StrCase>,
    codes: Vec<VecCase>,
    units: Vec<VecCase>,
    surface: Vec<SurfaceCase>,
    stores: Vec<StoreCase>,
    evidence: Vec<EvidenceCase>,
}

#[derive(Deserialize)]
struct StrCase {
    #[serde(rename = "in")]
    input: String,
    out: String,
}

#[derive(Deserialize)]
struct VecCase {
    #[serde(rename = "in")]
    input: String,
    out: Vec<String>,
}

#[derive(Deserialize)]
struct SurfaceCase {
    #[serde(rename = "in")]
    input: String,
    out: BTreeMap<String, Vec<String>>,
}

#[derive(Deserialize)]
struct StoreCase {
    name: String,
    aliases: bool,
    docs: Vec<DocCase>,
    cases: Vec<QueryCase>,
}

#[derive(Deserialize)]
struct DocCase {
    id: String,
    text: String,
    tags: String,
    time: String,
    title: String,
}

#[derive(Deserialize)]
struct QueryCase {
    query: String,
    context: String,
    k: usize,
    min_score: f64,
    hits: Vec<HitCase>,
}

#[derive(Debug, Deserialize)]
struct HitCase {
    index: usize,
    id: String,
    rel: f64,
    exact: usize,
    alias: usize,
    evidence: String,
}

#[derive(Deserialize)]
struct EvidenceCase {
    text: String,
    query: String,
    out: String,
}

fn load_fixture() -> RetrievalFixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("retrieval.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("讀不到 {}（先跑 scripts/gen_retrieval_fixtures.py）：{e}", path.display()));
    serde_json::from_str(&text).expect("retrieval.json 解析失敗")
}

#[test]
fn normalize_matches_python() {
    let f = load_fixture();
    assert!(!f.normalize.is_empty(), "normalize 樣本不能是空的");
    for (i, c) in f.normalize.iter().enumerate() {
        let got = normalize(&c.input);
        assert_eq!(
            got, c.out,
            "normalize 第 {i} 筆不符：輸入={:?}，期望={:?}，實際={:?}",
            c.input, c.out, got
        );
    }
}

#[test]
fn codes_matches_python() {
    let f = load_fixture();
    assert!(!f.codes.is_empty(), "codes 樣本不能是空的");
    for (i, c) in f.codes.iter().enumerate() {
        let got = codes(&c.input);
        assert_eq!(
            got, c.out,
            "codes 第 {i} 筆不符：輸入={:?}，期望={:?}，實際={:?}",
            c.input, c.out, got
        );
    }
}

#[test]
fn units_matches_python() {
    let f = load_fixture();
    assert!(!f.units.is_empty(), "units 樣本不能是空的");
    for (i, c) in f.units.iter().enumerate() {
        let got = units(&c.input);
        assert_eq!(
            got, c.out,
            "units 第 {i} 筆不符：輸入={:?}，期望={:?}，實際={:?}",
            c.input, c.out, got
        );
    }
}

#[test]
fn surface_matches_python() {
    let f = load_fixture();
    assert!(!f.surface.is_empty(), "surface 樣本不能是空的");
    let aliases = default_aliases();
    for (i, c) in f.surface.iter().enumerate() {
        let got: BTreeMap<String, Vec<String>> = aliases
            .surface(&c.input)
            .into_iter()
            .map(|(gid, forms)| (gid.to_string(), forms.into_iter().collect()))
            .collect();
        assert_eq!(
            got, c.out,
            "surface 第 {i} 筆不符：輸入={:?}，期望={:?}，實際={:?}",
            c.input, c.out, got
        );
    }
}

#[test]
fn stores_match_python() {
    let f = load_fixture();
    assert!(!f.stores.is_empty(), "stores 不能是空的");
    let empty = AliasTable::empty();
    let mut total_cases = 0usize;

    for store in &f.stores {
        let docs: Vec<Doc> = store
            .docs
            .iter()
            .map(|d| Doc {
                id: d.id.clone(),
                text: d.text.clone(),
                tags: d.tags.clone(),
                time: d.time.clone(),
                title: d.title.clone(),
            })
            .collect();
        let idx = Index::new(docs, if store.aliases { None } else { Some(&empty) });
        assert_eq!(idx.docs().len(), store.docs.len(), "庫={:?} 文件數不符", store.name);

        for case in &store.cases {
            let got = idx.search(&case.query, case.k, &case.context, case.min_score);
            assert_eq!(
                got.len(),
                case.hits.len(),
                "庫={:?} 查詢={:?} context={:?} k={} min_score={}：命中數不符，期望={:?}，實際={:?}",
                store.name,
                case.query,
                case.context,
                case.k,
                case.min_score,
                case.hits,
                got
            );
            for (pos, (g, w)) in got.iter().zip(case.hits.iter()).enumerate() {
                let got_id = &idx.docs()[g.index].id;
                assert_eq!(
                    g.index, w.index,
                    "庫={:?} 查詢={:?} 第 {pos} 筆 index 不符：期望={}（{:?}），實際={}（{:?}）",
                    store.name, case.query, w.index, w, g.index, g
                );
                assert_eq!(
                    got_id, &w.id,
                    "庫={:?} 查詢={:?} 第 {pos} 筆 id 不符：期望={:?}，實際={:?}",
                    store.name, case.query, w.id, got_id
                );
                assert_eq!(
                    g.exact, w.exact,
                    "庫={:?} 查詢={:?} 第 {pos} 筆 exact 不符：期望={}，實際={}",
                    store.name, case.query, w.exact, g.exact
                );
                assert_eq!(
                    g.alias, w.alias,
                    "庫={:?} 查詢={:?} 第 {pos} 筆 alias 不符：期望={}，實際={}",
                    store.name, case.query, w.alias, g.alias
                );
                assert_eq!(
                    g.evidence, w.evidence,
                    "庫={:?} 查詢={:?} 第 {pos} 筆 evidence 不符：期望={:?}，實際={:?}",
                    store.name, case.query, w.evidence, g.evidence
                );
                let rel_diff = (g.rel - w.rel).abs();
                assert!(
                    rel_diff < 1e-9,
                    "庫={:?} 查詢={:?} 第 {pos} 筆 rel 差距過大（{rel_diff}）：期望={}，實際={}",
                    store.name,
                    case.query,
                    w.rel,
                    g.rel
                );
            }
            total_cases += 1;
        }
    }
    assert!(total_cases >= 500, "查詢案例太少：{total_cases}");
}

#[test]
fn evidence_matches_python() {
    let f = load_fixture();
    assert!(!f.evidence.is_empty(), "evidence 樣本不能是空的");
    for (i, c) in f.evidence.iter().enumerate() {
        let got = evidence(&c.text, &c.query, 90);
        assert_eq!(
            got, c.out,
            "evidence 第 {i} 筆不符：查詢={:?} 文字={:?}，期望={:?}，實際={:?}",
            c.query, c.text, c.out, got
        );
    }
}

#[test]
fn public_helpers_and_constants() {
    assert_eq!(K1, 1.2);
    assert_eq!(B, 0.75);
    assert_eq!(RRF_K, 60);
    assert_eq!(POOL, 16);
    assert_eq!(RERANK, 10);
    assert_eq!(MAX_SUBQUERIES, 3);
    assert_eq!(MIN_SCORE, 0.12);
    assert_eq!(TAG_WEIGHT, 2);
    assert_eq!(TITLE_WEIGHT, 2);

    assert!(is_cjk('漢'));
    assert!(is_cjk('あ'));
    assert!(is_cjk('ア'));
    assert!(is_cjk('한'));
    assert!(is_cjk('𠮷'));
    assert!(!is_cjk('a'));
    assert!(!is_cjk('。'));

    let table = AliasTable::new(&[vec!["貓咪".into(), "喵星人".into()]]);
    let q: BTreeMap<usize, BTreeSet<String>> = table.surface(&normalize("貓咪"));
    let d_diff = table.surface(&normalize("喵星人"));
    let d_same = table.surface(&normalize("貓咪"));
    assert_eq!(alias_hits(&q, &d_diff), vec![0]);
    assert!(alias_hits(&q, &d_same).is_empty());
}
