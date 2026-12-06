use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;
use serde::Deserialize;

pub const K1: f64 = 1.2;
pub const B: f64 = 0.75;
pub const RRF_K: usize = 60;
pub const POOL: usize = 16;
pub const RERANK: usize = 10;
pub const MAX_SUBQUERIES: usize = 3;
pub const MIN_SCORE: f64 = 0.12;
pub const TAG_WEIGHT: usize = 2;
pub const TITLE_WEIGHT: usize = 2;

const DEFAULT_ALIASES_JSON: &str = include_str!("../data/aliases.json");

fn code_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*").expect("合法的英數詞正規表示式"))
}

fn variant(ch: char) -> char {
    match ch {
        '臺' => '台',
        '裏' => '裡',
        '綫' => '線',
        '衞' => '衛',
        '羣' => '群',
        '牀' => '床',
        '峯' => '峰',
        '麪' => '麵',
        '着' => '著',
        _ => ch,
    }
}

pub fn normalize(text: &str) -> String {
    let mut raw = String::with_capacity(text.len());
    for mut ch in text.chars() {
        let o = ch as u32;
        if (0xFF01..=0xFF5E).contains(&o) {
            if let Some(half) = char::from_u32(o - 0xFEE0) {
                ch = half;
            }
        } else if o == 0x3000 {
            ch = ' ';
        }
        ch = variant(ch);
        if ch.is_ascii() {
            ch = ch.to_ascii_lowercase();
        }
        raw.push(ch);
    }
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn is_cjk(ch: char) -> bool {
    let o = ch as u32;
    (0x3040..=0x30FF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0x4E00..=0x9FFF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0xAC00..=0xD7AF).contains(&o)
        || (0x20000..=0x2FFFF).contains(&o)
}

pub fn codes(norm_text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for m in code_re().find_iter(norm_text) {
        let cleaned = m.as_str().replace(['-', '_'], "");
        let t = cleaned.trim_matches('.');
        if !t.is_empty() {
            out.push(t.to_string());
        }
    }
    out
}

pub fn units(norm_text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut run: Vec<char> = Vec::new();
    let flush = |out: &mut Vec<String>, run: &mut Vec<char>| {
        for &c in run.iter() {
            out.push(c.to_string());
        }
        for w in run.windows(2) {
            let mut bg = String::with_capacity(w[0].len_utf8() + w[1].len_utf8());
            bg.push(w[0]);
            bg.push(w[1]);
            out.push(bg);
        }
        run.clear();
    };
    for ch in norm_text.chars() {
        if is_cjk(ch) {
            run.push(ch);
        } else if ch != ' ' {
            flush(&mut out, &mut run);
        }
    }
    flush(&mut out, &mut run);
    for c in codes(norm_text) {
        out.push(format!("#{c}"));
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct AliasTable {
    terms: Vec<(String, usize)>,
}

impl AliasTable {
    pub fn new(groups: &[Vec<String>]) -> Self {
        let mut terms = Vec::new();
        for (gid, g) in groups.iter().enumerate() {
            for t in g {
                let norm = normalize(t);
                if !norm.is_empty() {
                    terms.push((norm, gid));
                }
            }
        }
        terms.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Self { terms }
    }

    pub fn empty() -> Self {
        Self { terms: Vec::new() }
    }

    pub fn surface(&self, norm_text: &str) -> BTreeMap<usize, BTreeSet<String>> {
        let mut out: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
        for (t, gid) in &self.terms {
            if norm_text.contains(t.as_str()) {
                out.entry(*gid).or_default().insert(t.clone());
            }
        }
        out
    }
}

#[derive(Deserialize)]
struct AliasesFile {
    groups: Vec<Vec<String>>,
}

pub fn default_aliases() -> &'static AliasTable {
    static TABLE: OnceLock<AliasTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let parsed: AliasesFile = serde_json::from_str(DEFAULT_ALIASES_JSON).expect("內建 aliases.json 格式錯誤");
        AliasTable::new(&parsed.groups)
    })
}

pub fn alias_hits(
    q: &BTreeMap<usize, BTreeSet<String>>,
    d: &BTreeMap<usize, BTreeSet<String>>,
) -> Vec<usize> {
    q.iter()
        .filter_map(|(&g, q_set)| {
            let d_set = d.get(&g)?;
            if !d_set.is_subset(q_set) { Some(g) } else { None }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Doc {
    pub id: String,
    pub text: String,
    pub tags: String,
    pub time: String,
    pub title: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub index: usize,
    pub rel: f64,
    pub exact: usize,
    pub alias: usize,
    pub score: f64,
    pub evidence: String,
}

#[derive(Debug, Clone)]
struct Entry {
    tf: BTreeMap<String, usize>,
    length: usize,
    code_set: BTreeSet<String>,
    surface: BTreeMap<usize, BTreeSet<String>>,
    tags: Vec<String>,
}

fn quant(x: f64) -> f64 {
    (x * 1000.0 + 0.5).floor() / 1000.0
}

#[derive(Debug, Clone)]
pub struct Index {
    docs: Vec<Doc>,
    aliases: Cow<'static, AliasTable>,
    entries: Vec<Entry>,
    avg: f64,
    idf: BTreeMap<String, f64>,
    max_idf: f64,
}

impl Index {
    pub fn new(docs: Vec<Doc>, aliases: Option<&AliasTable>) -> Self {
        let aliases = match aliases {
            Some(a) => Cow::Owned(a.clone()),
            None => Cow::Borrowed(default_aliases()),
        };
        let mut entries = Vec::with_capacity(docs.len());
        let mut df: BTreeMap<String, usize> = BTreeMap::new();
        for d in &docs {
            let body = normalize(&d.text);
            let tags = normalize(&d.tags);
            let title = normalize(&d.title);
            let mut tf: BTreeMap<String, usize> = BTreeMap::new();
            for (part, w) in [(&body, 1usize), (&tags, TAG_WEIGHT), (&title, TITLE_WEIGHT)] {
                for u in units(part) {
                    *tf.entry(u).or_insert(0) += w;
                }
            }
            let full = [title.as_str(), body.as_str(), tags.as_str()]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let length: usize = tf.values().sum();
            let code_set: BTreeSet<String> = codes(&full).into_iter().collect();
            let surface = aliases.as_ref().surface(&full);
            let tag_list: Vec<String> = tags.split_whitespace().map(str::to_string).collect();
            for u in tf.keys() {
                *df.entry(u.clone()).or_insert(0) += 1;
            }
            entries.push(Entry { tf, length, code_set, surface, tags: tag_list });
        }
        let n = docs.len();
        let avg = if n > 0 {
            entries.iter().map(|e| e.length).sum::<usize>() as f64 / n as f64
        } else {
            0.0
        };
        let idf: BTreeMap<String, f64> = df
            .into_iter()
            .map(|(u, c)| {
                let val = quant((1.0 + ((n - c) as f64 + 0.5) / (c as f64 + 0.5)).ln());
                (u, val)
            })
            .collect();
        let max_idf = if n > 0 {
            quant((1.0 + (n as f64 + 0.5) / 0.5).ln())
        } else {
            0.0
        };
        Self { docs, aliases, entries, avg, idf, max_idf }
    }

    pub fn docs(&self) -> &[Doc] {
        &self.docs
    }

    fn bm25(&self, q_units: &[String]) -> Vec<(f64, usize)> {
        let qs: BTreeSet<&str> = q_units.iter().map(String::as_str).collect();
        let mut out = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            let mut s = 0.0;
            for &u in &qs {
                if let Some(&f) = e.tf.get(u) {
                    if f > 0 {
                        let f = f as f64;
                        let len = e.length as f64;
                        s += self.idf[u] * (f * (K1 + 1.0)) / (f + K1 * (1.0 - B + B * len / self.avg));
                    }
                }
            }
            if s > 0.0 {
                out.push((s, i));
            }
        }
        out.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        out.truncate(POOL);
        out
    }

    fn exact_search(&self, q_codes: &[String], q_surface: &BTreeMap<usize, BTreeSet<String>>) -> Vec<(f64, usize)> {
        let mut out = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            let mut s = 0.0;
            for c in q_codes {
                if e.code_set.contains(c.as_str()) {
                    let idf = self.idf.get(&format!("#{c}")).copied().unwrap_or(self.max_idf);
                    s += 2.0 * idf;
                }
            }
            s += 1.0 * alias_hits(q_surface, &e.surface).len() as f64;
            if s > 0.0 {
                out.push((s, i));
            }
        }
        out.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        out.truncate(POOL);
        out
    }

    fn rel(q_set: &BTreeSet<String>, sub: &str, e: &Entry) -> f64 {
        if q_set.is_empty() || e.tf.is_empty() {
            return 0.0;
        }
        let unit_hits = q_set.iter().filter(|u| e.tf.contains_key(u.as_str())).count();
        let tag_hits = e.tags.iter().filter(|t| sub.contains(t.as_str())).count();
        let hit = (unit_hits + 2 * tag_hits) as f64;
        quant(hit / ((q_set.len() as f64).sqrt() * (e.tf.len() as f64).sqrt()))
    }

    fn search_one(&self, sub: &str, extra_codes: &[String]) -> Vec<Hit> {
        let us = units(sub);
        let q_set: BTreeSet<String> = us.iter().cloned().collect();
        let q_codes_set: BTreeSet<String> = codes(sub).into_iter().chain(extra_codes.iter().cloned()).collect();
        let q_codes: Vec<String> = q_codes_set.into_iter().collect();
        let q_surface = self.aliases.as_ref().surface(sub);

        let mut rrf: BTreeMap<usize, f64> = BTreeMap::new();
        for lst in [self.bm25(&us), self.exact_search(&q_codes, &q_surface)] {
            for (r, (_, i)) in lst.into_iter().enumerate() {
                *rrf.entry(i).or_insert(0.0) += 1.0 / (RRF_K + r + 1) as f64;
            }
        }
        let mut cand: Vec<(usize, f64)> = rrf.into_iter().collect();
        cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        cand.truncate(RERANK);

        let mut hits = Vec::with_capacity(cand.len());
        for (i, fused) in cand {
            let e = &self.entries[i];
            let rel = Self::rel(&q_set, sub, e);
            let exact = q_codes.iter().filter(|c| e.code_set.contains(c.as_str())).count();
            let alias = alias_hits(&q_surface, &e.surface).len();
            let score = rel + 0.5 * (exact.min(2) as f64) + 0.1 * (alias.min(2) as f64) + fused;
            hits.push(Hit { index: i, rel, exact, alias, score, evidence: String::new() });
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| b.index.cmp(&a.index)));
        hits
    }

    pub fn search(&self, query: &str, k: usize, context: &str, min_score: f64) -> Vec<Hit> {
        let subs: Vec<String> = query
            .split(|c| matches!(c, '；' | ';' | '｜' | '|' | '\n'))
            .map(normalize)
            .filter(|s| !s.is_empty())
            .take(MAX_SUBQUERIES)
            .collect();
        if subs.is_empty() || self.docs.is_empty() {
            return Vec::new();
        }
        let ctx_codes: Vec<String> = codes(&normalize(context))
            .into_iter()
            .filter(|c| c.chars().any(|ch| ch.is_ascii_digit()))
            .collect();
        let per: Vec<Vec<Hit>> = subs
            .iter()
            .map(|s| {
                self.search_one(s, &ctx_codes)
                    .into_iter()
                    .filter(|h| h.rel >= min_score || h.exact > 0 || h.alias > 0)
                    .collect()
            })
            .collect();
        let k = k.max(1);
        let mut out: Vec<Hit> = Vec::new();
        let mut seen: BTreeSet<usize> = BTreeSet::new();
        for hs in &per {
            if let Some(first) = hs.first() {
                if !seen.contains(&first.index) && out.len() < k {
                    seen.insert(first.index);
                    out.push(first.clone());
                }
            }
        }
        let mut rest: Vec<Hit> = per
            .into_iter()
            .flatten()
            .filter(|h| !seen.contains(&h.index))
            .collect();
        rest.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| b.index.cmp(&a.index)));
        for h in rest {
            if out.len() >= k {
                break;
            }
            if seen.insert(h.index) {
                out.push(h);
            }
        }
        let full = subs.join(" ");
        for h in &mut out {
            h.evidence = evidence(&self.docs[h.index].text, &full, 90);
        }
        out
    }
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n') {
            let end = idx + ch.len_utf8();
            out.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

pub fn evidence(text: &str, norm_query: &str, max_chars: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= max_chars {
        return text;
    }
    let q: BTreeSet<String> = units(norm_query).into_iter().collect();
    let mut best: Option<&str> = None;
    let mut best_s: isize = -1;
    for raw_sent in split_sentences(&text) {
        let sent = raw_sent.trim();
        if sent.is_empty() {
            continue;
        }
        let sent_units: BTreeSet<String> = units(&normalize(sent)).into_iter().collect();
        let s = q.intersection(&sent_units).count() as isize;
        if s > best_s {
            best = Some(sent);
            best_s = s;
        }
    }
    let best = best.unwrap_or(&text);
    if best.chars().count() <= max_chars {
        best.to_string()
    } else {
        let mut out: String = best.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
