use std::sync::OnceLock;

use regex::Regex;

use crate::grammar::{ArgSpec, CallSpec, Kind};
use crate::retrieval::{Doc, Index, MIN_SCORE};

pub const NO_RESULT: &str = "（知識庫裡沒有相關資料）";
pub const MAX_PASSAGE: usize = 300;
pub const MAX_HITS: usize = 2;

fn heading_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s{0,3}#{1,6}\s*(.+?)\s*#*\s*$").expect("合法的標題正規表示式"))
}

fn para_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\n\s*\n").expect("合法的段落正規表示式"))
}

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn collapse_ws(s: &str) -> String {
    s.split(py_isspace)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '!' | '?') {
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

pub fn split_passages(text: &str, limit: usize) -> Vec<String> {
    let limit = limit.max(1);
    let mut out = Vec::new();
    for raw_para in para_re().split(text) {
        let para = collapse_ws(raw_para);
        if para.is_empty() {
            continue;
        }
        if para.chars().count() <= limit {
            out.push(para);
            continue;
        }
        let mut cur = String::new();
        let mut cur_len = 0usize;
        for sent in split_sentences(&para) {
            let mut s = sent;
            let mut s_len = s.chars().count();
            if !cur.is_empty() && cur_len + s_len > limit {
                out.push(std::mem::take(&mut cur));
                cur_len = 0;
            }
            while s_len > limit {
                let split_byte = s.char_indices().nth(limit).map_or(s.len(), |(i, _)| i);
                out.push(s[..split_byte].to_string());
                s = &s[split_byte..];
                s_len -= limit;
            }
            cur.push_str(s);
            cur_len += s_len;
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoreEntry {
    pub keys: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct KnowledgeBase {
    docs: Vec<Doc>,
    index: Option<Index>,
    titles: Vec<String>,
}

impl KnowledgeBase {
    pub fn new() -> Self {
        Self { docs: Vec::new(), index: None, titles: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub fn docs(&self) -> &[Doc] {
        &self.docs
    }

    pub fn add(&mut self, title: &str, text: &str, tags: &str) -> usize {
        let n0 = self.docs.len();
        let mut cur_title = title.to_string();
        if !title.is_empty() && !self.titles.iter().any(|t| t == title) {
            self.titles.push(title.to_string());
        }
        let mut buf: Vec<&str> = Vec::new();
        let flush = |docs: &mut Vec<Doc>, buf: &mut Vec<&str>, cur_title: &str| {
            for p in split_passages(&buf.join("\n"), MAX_PASSAGE) {
                let id = format!("k{}", docs.len() + 1);
                docs.push(Doc {
                    id,
                    text: p,
                    tags: tags.to_string(),
                    time: "?".to_string(),
                    title: cur_title.to_string(),
                });
            }
            buf.clear();
        };
        for line in text.lines() {
            if let Some(caps) = heading_re().captures(line) {
                flush(&mut self.docs, &mut buf, &cur_title);
                let h = &caps[1];
                cur_title = if title.is_empty() { h.to_string() } else { format!("{title}：{h}") };
            } else {
                buf.push(line);
            }
        }
        flush(&mut self.docs, &mut buf, &cur_title);
        self.index = None;
        self.docs.len() - n0
    }

    pub fn add_lore(&mut self, entries: &[LoreEntry], title: &str) -> usize {
        let n0 = self.docs.len();
        for e in entries {
            let text = collapse_ws(&e.text);
            if !text.is_empty() {
                let doc_title = if !title.is_empty() {
                    title.to_string()
                } else {
                    e.keys.first().cloned().unwrap_or_default()
                };
                let id = format!("k{}", self.docs.len() + 1);
                self.docs.push(Doc {
                    id,
                    text,
                    tags: e.keys.join(" "),
                    time: "?".to_string(),
                    title: doc_title,
                });
            }
        }
        self.index = None;
        self.docs.len() - n0
    }

    pub fn titles(&self) -> Vec<String> {
        self.titles.clone()
    }

    pub fn search(&mut self, query: &str, k: usize, context: &str, title: &str) -> String {
        if self.docs.is_empty() {
            return NO_RESULT.into();
        }
        let k = k.min(MAX_HITS).max(1);
        let filtered;
        let idx: &Index = if !title.is_empty() {
            let prefix = format!("{title}：");
            let subset: Vec<Doc> = self
                .docs
                .iter()
                .filter(|d| d.title == title || d.title.starts_with(&prefix))
                .cloned()
                .collect();
            filtered = Index::new(subset, None);
            &filtered
        } else {
            self.index.get_or_insert_with(|| Index::new(self.docs.clone(), None))
        };
        let hits = idx.search(query, k, context, MIN_SCORE);
        if hits.is_empty() {
            return NO_RESULT.into();
        }
        let docs = idx.docs();
        hits.into_iter()
            .map(|h| {
                let title = &docs[h.index].title;
                if title.is_empty() {
                    format!("- {}", h.evidence)
                } else {
                    format!("- [{title}] {}", h.evidence)
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

pub fn tool_spec() -> CallSpec {
    CallSpec::new(
        "kb_search",
        vec![ArgSpec::new("query", Kind::Str).max_len(120)],
        "查知識庫：設定、文件、說明這類不是使用者個人的資料",
    )
    .json()
}
