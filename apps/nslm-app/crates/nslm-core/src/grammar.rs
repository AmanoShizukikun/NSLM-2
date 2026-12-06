use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value};

pub const U8_DEAD: u8 = 8;
pub const U8_PEND: [u32; 9] = [0, 1, 2, 3, 2, 2, 3, 3, 0];
const U8_FILL: [u8; 8] = [0, 0x80, 0x80, 0x80, 0xA0, 0x80, 0x90, 0x80];

fn utf8_table() -> [[u8; 256]; 9] {
    let mut t = [[U8_DEAD; 256]; 9];
    for b in 0..256usize {
        let x = b as u8;
        t[0][b] = match x {
            0x00..=0x7F => 0,
            0xC2..=0xDF => 1,
            0xE0 => 4,
            0xED => 5,
            0xE1..=0xEF => 2,
            0xF0 => 6,
            0xF1..=0xF3 => 3,
            0xF4 => 7,
            _ => U8_DEAD,
        };
        if (0x80..=0xBF).contains(&x) {
            t[1][b] = 0;
            t[2][b] = 1;
            t[3][b] = 2;
        }
        if (0xA0..=0xBF).contains(&x) {
            t[4][b] = 1;
        }
        if (0x80..=0x9F).contains(&x) {
            t[5][b] = 1;
        }
        if (0x90..=0xBF).contains(&x) {
            t[6][b] = 2;
        }
        if (0x80..=0x8F).contains(&x) {
            t[7][b] = 2;
        }
    }
    t
}

thread_local! {
    static U8: [[u8; 256]; 9] = utf8_table();
}
fn u8_next(state: u8, b: u8) -> u8 {
    U8.with(|t| t[state as usize][b as usize])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteSet {
    Text,
    Str,
    Bare,
    JsonStr,
}

pub const BARE_CHARS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-:.";

impl ByteSet {
    pub fn contains(self, b: u8) -> bool {
        let control = b <= 0x08 || (0x0B..=0x1F).contains(&b) || b == 0x7F;
        match self {
            ByteSet::Text => !control && b != 0x0D,
            ByteSet::Str => !control && !matches!(b, 0x09 | 0x0A | 0x0D | 0x22),
            ByteSet::Bare => BARE_CHARS.as_bytes().contains(&b),
            ByteSet::JsonStr => !control && !matches!(b, 0x09 | 0x0A | 0x0D | 0x22 | 0x5C),
        }
    }
}

fn unicode_to_bytes() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = (u32::from(b'!')..=u32::from(b'~')).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter().zip(cs).map(|(&b, c)| (char::from_u32(c).unwrap_or('\0'), b as u8)).collect()
}

pub struct Vocab {
    pub token_bytes: Vec<Option<Vec<u8>>>,
    pub v: usize,
    pub nbytes: Vec<u32>,
    pub lmax: usize,
    utf8_next: Vec<Vec<u8>>,
    pub byte_token: [i64; 256],
    trie_children: Vec<Vec<(u8, usize)>>,
    trie_term: Vec<i64>,
    flags: Mutex<HashMap<ByteSet, Arc<Vec<bool>>>>,
}

impl Vocab {
    pub fn from_tokenizer_json(text: &str) -> Result<Vocab, String> {
        let data: Value = serde_json::from_str(text).map_err(|e| format!("tokenizer.json 讀不懂：{e}"))?;
        let vocab = data["model"]["vocab"].as_object().ok_or("tokenizer.json 沒有 model.vocab")?;
        let special: Vec<u64> = data["added_tokens"].as_array().map(|a| a.iter().filter_map(|t| t["id"].as_u64()).collect()).unwrap_or_default();
        let max_vocab = vocab.values().filter_map(Value::as_u64).max().unwrap_or(0);
        let size = max_vocab.max(special.iter().copied().max().unwrap_or(0)) as usize + 1;
        let u2b = unicode_to_bytes();
        let mut out: Vec<Option<Vec<u8>>> = vec![None; size];
        for (s, id) in vocab {
            let Some(i) = id.as_u64() else { continue };
            if special.contains(&i) {
                continue;
            }
            out[i as usize] = s.chars().map(|c| u2b.get(&c).copied()).collect::<Option<Vec<u8>>>();
        }
        Ok(Vocab::new(out))
    }

    pub fn new(token_bytes: Vec<Option<Vec<u8>>>) -> Vocab {
        let token_bytes: Vec<Option<Vec<u8>>> = token_bytes.into_iter().map(|b| b.filter(|b| !b.is_empty())).collect();
        let v = token_bytes.len();
        let nbytes: Vec<u32> = token_bytes.iter().map(|b| b.as_ref().map_or(0, |b| b.len() as u32)).collect();
        let lmax = nbytes.iter().copied().max().unwrap_or(0) as usize;
        let mut utf8_next = vec![vec![U8_DEAD; v]; 8];
        for (tid, b) in token_bytes.iter().enumerate() {
            let Some(b) = b else { continue };
            for (start, row) in utf8_next.iter_mut().enumerate() {
                let mut st = start as u8;
                for &x in b {
                    if st == U8_DEAD {
                        break;
                    }
                    st = u8_next(st, x);
                }
                row[tid] = st;
            }
        }
        let mut byte_token = [-1i64; 256];
        let mut children: Vec<Vec<(u8, usize)>> = vec![Vec::new()];
        let mut term: Vec<i64> = vec![-1];
        for (tid, b) in token_bytes.iter().enumerate() {
            let Some(b) = b else { continue };
            if b.len() == 1 {
                byte_token[b[0] as usize] = tid as i64;
            }
            let mut node = 0;
            for &x in b {
                node = match children[node].iter().find(|(c, _)| *c == x) {
                    Some(&(_, n)) => n,
                    None => {
                        let n = children.len();
                        children[node].push((x, n));
                        children.push(Vec::new());
                        term.push(-1);
                        n
                    }
                };
            }
            term[node] = tid as i64;
        }
        Vocab { token_bytes, v, nbytes, lmax, utf8_next, byte_token, trie_children: children, trie_term: term, flags: Mutex::new(HashMap::new()) }
    }

    pub fn is_text(&self, tid: usize) -> bool {
        self.nbytes.get(tid).is_some_and(|&n| n > 0)
    }

    pub fn utf8_after(&self, state: u8, tid: usize) -> u8 {
        if state >= U8_DEAD || tid >= self.v {
            return U8_DEAD;
        }
        self.utf8_next[state as usize][tid]
    }

    pub fn flags(&self, set: ByteSet) -> Arc<Vec<bool>> {
        let cached = self.flags.lock().unwrap().get(&set).cloned();
        if let Some(f) = cached {
            return f;
        }
        let f: Arc<Vec<bool>> = Arc::new(self.token_bytes.iter().map(|b| b.as_ref().is_some_and(|b| b.iter().all(|&x| set.contains(x)))).collect());
        self.flags.lock().unwrap().insert(set, f.clone());
        f
    }

    pub fn encode_bytes(&self, data: &[u8]) -> Result<Vec<u32>, String> {
        data.iter().map(|&b| u32::try_from(self.byte_token[b as usize]).map_err(|_| "詞表缺少單位元組 token".to_string())).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Bare,
    Int,
    Float,
    Bool,
    Enum,
    Id,
    Str,
    Datetime,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Bare => "bare",
            Kind::Int => "int",
            Kind::Float => "float",
            Kind::Bool => "bool",
            Kind::Enum => "enum",
            Kind::Id => "id",
            Kind::Str => "str",
            Kind::Datetime => "datetime",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArgSpec {
    pub name: String,
    pub kind: Kind,
    pub choices: Vec<String>,
    pub max_len: usize,
    pub required: bool,
}

pub fn valid_choice(c: &str) -> bool {
    !c.is_empty()
        && c.chars().count() <= 64
        && c.chars().all(|ch| {
            ch.is_ascii_alphanumeric()
                || matches!(ch, '_' | '-' | ':' | '.')
                || ('\u{3040}'..='\u{30FF}').contains(&ch)
                || ('\u{3400}'..='\u{9FFF}').contains(&ch)
        })
}

impl ArgSpec {
    pub fn new(name: &str, kind: Kind) -> ArgSpec {
        ArgSpec { name: name.into(), kind, choices: Vec::new(), max_len: 64, required: true }
    }
    pub fn max_len(mut self, n: usize) -> ArgSpec {
        self.max_len = n;
        self
    }
    pub fn optional(mut self) -> ArgSpec {
        self.required = false;
        self
    }
    pub fn choices(mut self, c: &[&str]) -> ArgSpec {
        for &x in c {
            assert!(valid_choice(x), "列舉值只能用 [A-Za-z0-9_-:.] 或中日文字，且不超過 64 字元：{x:?}");
        }
        self.choices = c.iter().map(|s| s.to_string()).collect();
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CallSpec {
    pub name: String,
    pub args: Vec<ArgSpec>,
    pub desc: String,
    pub json: bool,
    pub one_of: Vec<String>,
}

impl CallSpec {
    pub fn new(name: &str, args: Vec<ArgSpec>, desc: &str) -> CallSpec {
        CallSpec { name: name.into(), args, desc: desc.into(), json: false, one_of: Vec::new() }
    }
    pub fn one_of(mut self, names: &[&str]) -> CallSpec {
        self.one_of = names.iter().map(|n| n.to_string()).collect();
        self
    }
    pub fn json(mut self) -> CallSpec {
        self.json = true;
        self
    }

    pub fn tool_dict(&self) -> Value {
        json!({ "name": self.name, "desc": self.desc,
                "args": self.args.iter().map(|a| json!({ "name": a.name, "kind": a.kind.name(), "choices": a.choices, "required": a.required })).collect::<Vec<_>>() })
    }
}

pub fn usable_specs(specs: &[CallSpec]) -> Vec<CallSpec> {
    let mut out = Vec::new();
    'spec: for s in specs {
        let mut args = Vec::new();
        for a in &s.args {
            if matches!(a.kind, Kind::Enum | Kind::Id) && a.choices.is_empty() {
                if a.required {
                    continue 'spec;
                }
                continue;
            }
            args.push(a.clone());
        }
        let one_of = s.one_of.iter().filter(|n| args.iter().any(|a| &a.name == *n)).cloned().collect();
        out.push(CallSpec { name: s.name.clone(), args, desc: s.desc.clone(), json: s.json, one_of });
    }
    out
}

pub fn parse_call(raw: &str, specs: &[CallSpec]) -> Option<(String, Map<String, Value>)> {
    if raw.starts_with('{') {
        return parse_json_call(raw, specs);
    }
    let open = raw.find('(')?;
    let (name, inner) = (&raw[..open], raw.get(open + 1..raw.len().checked_sub(1)?)?);
    if !raw.ends_with(')') {
        return None;
    }
    let spec = specs.iter().find(|s| s.name == name)?;
    let mut args = Map::new();
    let mut rest = inner;
    while !rest.is_empty() {
        let eq = rest.find('=')?;
        let key = &rest[..eq];
        rest = &rest[eq + 1..];
        let (val, quoted) = if let Some(r) = rest.strip_prefix('"') {
            let end = r.find('"')?;
            let v = &r[..end];
            rest = &r[end + 1..];
            (v, true)
        } else {
            let end = rest.find(',').unwrap_or(rest.len());
            let v = &rest[..end];
            rest = &rest[end..];
            (v, false)
        };
        if let Some(r) = rest.strip_prefix(',') {
            rest = r;
        }
        let a = spec.args.iter().find(|a| a.name == key)?;
        let value = match a.kind {
            Kind::Str if quoted => Value::from(val),
            Kind::Int => Value::from(val.parse::<i64>().ok()?),
            Kind::Float => Value::from(val.parse::<f64>().ok()?),
            Kind::Bool => Value::from(val == "true"),
            _ if !quoted => Value::from(val),
            _ => return None,
        };
        args.insert(key.into(), value);
    }
    Some((name.into(), args))
}

pub const JSON_HEAD: &str = "{\"name\":\"";
pub const JSON_MID: &str = "\",\"arguments\":{";
pub const JSON_TAIL: &str = "}}";

fn parse_json_call(raw: &str, specs: &[CallSpec]) -> Option<(String, Map<String, Value>)> {
    let body = raw.strip_prefix(JSON_HEAD)?.strip_suffix(JSON_TAIL)?;
    let mid = body.find(JSON_MID)?;
    let (name, inner) = (&body[..mid], &body[mid + JSON_MID.len()..]);
    let spec = specs.iter().find(|s| s.name == name)?;
    let mut args = Map::new();
    let mut rest = inner;
    while !rest.is_empty() {
        let r = rest.strip_prefix('"')?;
        let end = r.find("\":")?;
        let key = &r[..end];
        rest = &r[end + 2..];
        let a = spec.args.iter().find(|a| a.name == key)?;
        let value = if let Some(r) = rest.strip_prefix('"') {
            let close = r.find('"')?;
            let v = &r[..close];
            rest = &r[close + 1..];
            if matches!(a.kind, Kind::Int | Kind::Float | Kind::Bool) {
                return None;
            }
            Value::from(v)
        } else {
            let end = rest.find(',').unwrap_or(rest.len());
            let v = &rest[..end];
            rest = &rest[end..];
            match a.kind {
                Kind::Int => Value::from(v.parse::<i64>().ok()?),
                Kind::Float => Value::from(v.parse::<f64>().ok()?),
                Kind::Bool => Value::from(v == "true"),
                _ => return None,
            }
        };
        if let Some(r) = rest.strip_prefix(',') {
            rest = r;
        }
        args.insert(key.into(), value);
    }
    Some((name.into(), args))
}

#[derive(Debug, Clone)]
pub struct FreeGroup {
    pub allowed: ByteSet,
    pub min_bytes: u32,
    pub max_bytes: u32,
    pub exits: Vec<(u8, usize)>,
    pub filler: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum St {
    D(usize),
    F { g: usize, used: u32, u8: u8 },
}

#[derive(Debug, Default)]
pub struct Dfa {
    pub trans: Vec<Vec<(u8, usize)>>,
    pub accept: Vec<bool>,
    free_of: HashMap<usize, usize>,
    pub groups: Vec<FreeGroup>,
    pub start: usize,
    memo: Mutex<HashMap<usize, Vec<u8>>>,
}

impl Dfa {
    fn new_state(&mut self, accept: bool) -> usize {
        self.trans.push(Vec::new());
        self.accept.push(accept);
        self.trans.len() - 1
    }
    fn get(&self, s: usize, b: u8) -> Option<usize> {
        self.trans[s].iter().find(|(x, _)| *x == b).map(|&(_, t)| t)
    }
    fn lit(&mut self, mut s: usize, data: &[u8]) -> usize {
        for &b in data {
            s = match self.get(s, b) {
                Some(t) => t,
                None => {
                    let t = self.new_state(false);
                    self.trans[s].push((b, t));
                    t
                }
            };
        }
        s
    }
    fn edge(&mut self, s: usize, b: u8, t: usize) {
        match self.get(s, b) {
            Some(old) => assert_eq!(old, t, "自動機不是決定性的：狀態 {s} 的位元組 {b} 已經指向 {old}"),
            None => self.trans[s].push((b, t)),
        }
    }
    fn free(&mut self, s: usize, group: FreeGroup) {
        assert!(self.trans[s].is_empty(), "自由文字區域的入口不能有其他轉移");
        self.groups.push(group);
        self.free_of.insert(s, self.groups.len() - 1);
    }

    pub fn norm(&self, s: usize) -> St {
        match self.free_of.get(&s) {
            Some(&g) => St::F { g, used: 0, u8: 0 },
            None => St::D(s),
        }
    }
    pub fn initial(&self) -> St {
        self.norm(self.start)
    }
    pub fn step(&self, st: St, b: u8) -> Option<St> {
        match st {
            St::D(s) => self.get(s, b).map(|t| self.norm(t)),
            St::F { g, used, u8 } => {
                let grp = &self.groups[g];
                if u8 == 0 && used >= grp.min_bytes {
                    if let Some(&(_, t)) = grp.exits.iter().find(|(x, _)| *x == b) {
                        return Some(self.norm(t));
                    }
                }
                if grp.allowed.contains(b) {
                    let n = u8_next(u8, b);
                    if n != U8_DEAD && used + 1 + U8_PEND[n as usize] <= grp.max_bytes {
                        return Some(St::F { g, used: used + 1, u8: n });
                    }
                }
                None
            }
        }
    }
    pub fn advance(&self, mut st: St, data: &[u8]) -> Option<St> {
        for &b in data {
            st = self.step(st, b)?;
        }
        Some(st)
    }
    pub fn accepting(&self, st: St) -> bool {
        matches!(st, St::D(s) if self.accept[s])
    }
    pub fn completion(&self, st: St) -> Vec<u8> {
        match st {
            St::D(s) => {
                let cached = self.memo.lock().unwrap().get(&s).cloned();
                if let Some(m) = cached {
                    return m;
                }
                let best = if self.accept[s] {
                    Vec::new()
                } else {
                    let mut best: Option<Vec<u8>> = None;
                    for &(b, t) in &self.trans[s] {
                        let mut cand = vec![b];
                        cand.extend(self.completion(self.norm(t)));
                        if best.as_ref().is_none_or(|x| cand.len() < x.len()) {
                            best = Some(cand);
                        }
                    }
                    best.unwrap_or_else(|| panic!("狀態 {s} 走不到接受狀態"))
                };
                self.memo.lock().unwrap().insert(s, best.clone());
                best
            }
            St::F { g, mut used, mut u8 } => {
                let grp = &self.groups[g];
                let mut head = Vec::new();
                while u8 != 0 {
                    let fill = U8_FILL[u8 as usize];
                    head.push(fill);
                    u8 = u8_next(u8, fill);
                    used += 1;
                }
                head.extend(std::iter::repeat_n(grp.filler, grp.min_bytes.saturating_sub(used) as usize));
                let mut best: Option<Vec<u8>> = None;
                for &(b, t) in &grp.exits {
                    let mut cand = vec![b];
                    cand.extend(self.completion(self.norm(t)));
                    if best.as_ref().is_none_or(|x| cand.len() < x.len()) {
                        best = Some(cand);
                    }
                }
                head.extend(best.expect("自由文字區域沒有出口"));
                head
            }
        }
    }
}

fn value(d: &mut Dfa, entry: usize, a: &ArgSpec, follow: &[(u8, usize)]) {
    match a.kind {
        Kind::Enum | Kind::Id | Kind::Bool => {
            let choices: Vec<String> = if a.kind == Kind::Bool { vec!["true".into(), "false".into()] } else { a.choices.clone() };
            for c in choices {
                let end = d.lit(entry, c.as_bytes());
                for &(b, t) in follow {
                    d.edge(end, b, t);
                }
            }
        }
        Kind::Int | Kind::Float => {
            let minus = d.new_state(false);
            d.edge(entry, b'-', minus);
            let digits: Vec<usize> = (0..9).map(|_| d.new_state(false)).collect();
            for src in [entry, minus] {
                for c in b'0'..=b'9' {
                    d.edge(src, c, digits[0]);
                }
            }
            for i in 0..8 {
                for c in b'0'..=b'9' {
                    d.edge(digits[i], c, digits[i + 1]);
                }
            }
            let mut ends = digits.clone();
            if a.kind == Kind::Float {
                let dot = d.new_state(false);
                let frac: Vec<usize> = (0..6).map(|_| d.new_state(false)).collect();
                for &s in &digits {
                    d.edge(s, b'.', dot);
                }
                for c in b'0'..=b'9' {
                    d.edge(dot, c, frac[0]);
                }
                for i in 0..5 {
                    for c in b'0'..=b'9' {
                        d.edge(frac[i], c, frac[i + 1]);
                    }
                }
                ends.extend(frac);
            }
            for s in ends {
                for &(b, t) in follow {
                    d.edge(s, b, t);
                }
            }
        }
        Kind::Bare => d.free(entry, FreeGroup { allowed: ByteSet::Bare, min_bytes: 1, max_bytes: a.max_len as u32, exits: follow.to_vec(), filler: b'0' }),
        Kind::Datetime => panic!("datetime 只能用在 JSON 寫法的工具呼叫"),
        Kind::Str => {
            let body = d.new_state(false);
            d.edge(entry, b'"', body);
            let close = d.new_state(false);
            for &(b, t) in follow {
                d.edge(close, b, t);
            }
            d.free(body, FreeGroup { allowed: ByteSet::Str, min_bytes: 0, max_bytes: a.max_len as u32, exits: vec![(b'"', close)], filler: b'0' });
        }
    }
}

fn json_value(d: &mut Dfa, entry: usize, a: &ArgSpec, follow: &[(u8, usize)]) {
    if matches!(a.kind, Kind::Int | Kind::Float | Kind::Bool) {
        value(d, entry, a, follow);
        return;
    }
    let q = d.new_state(false);
    d.edge(entry, b'"', q);
    match a.kind {
        Kind::Datetime => {
            let mut s = q;
            for ch in "0000-00-00 00:00".bytes() {
                let t = d.new_state(false);
                if ch == b'0' {
                    for b in b'0'..=b'9' {
                        d.edge(s, b, t);
                    }
                } else {
                    d.edge(s, ch, t);
                }
                s = t;
            }
            let end = d.new_state(false);
            d.edge(s, b'"', end);
            for &(b, t) in follow {
                d.edge(end, b, t);
            }
        }
        Kind::Enum | Kind::Id => {
            for c in &a.choices {
                let mut lit = c.as_bytes().to_vec();
                lit.push(b'"');
                let end = d.lit(q, &lit);
                for &(b, t) in follow {
                    d.edge(end, b, t);
                }
            }
        }
        Kind::Bare | Kind::Str => {
            let close = d.new_state(false);
            for &(b, t) in follow {
                d.edge(close, b, t);
            }
            let (allowed, min_bytes) = if a.kind == Kind::Bare { (ByteSet::Bare, 1) } else { (ByteSet::JsonStr, 0) };
            d.free(q, FreeGroup { allowed, min_bytes, max_bytes: a.max_len as u32, exits: vec![(b'"', close)], filler: b'0' });
        }
        _ => unreachable!(),
    }
}

pub fn build_json_dfa(specs: &[CallSpec]) -> Dfa {
    let specs = usable_specs(specs);
    let mut d = Dfa::default();
    d.start = d.new_state(false);
    let acc = d.new_state(true);
    let close1 = d.new_state(false);
    d.edge(close1, b'}', acc);
    fn slot(d: &mut Dfa, args: &[ArgSpec], n_req: usize, close1: usize, after_comma: &mut HashMap<usize, usize>, j: usize, s: usize) {
        let n = args.len();
        let cands: Vec<usize> = if j < n_req { vec![j] } else { (j..n).collect() };
        for k in cands {
            let key = format!("\"{}\":", args[k].name);
            let entry = d.lit(s, key.as_bytes());
            let mut follow: Vec<(u8, usize)> = Vec::new();
            if k + 1 < n {
                let next = match after_comma.get(&(k + 1)) {
                    Some(&x) => x,
                    None => {
                        let x = d.new_state(false);
                        after_comma.insert(k + 1, x);
                        slot(d, args, n_req, close1, after_comma, k + 1, x);
                        x
                    }
                };
                follow.push((b',', next));
            }
            if k + 1 >= n_req {
                follow.push((b'}', close1));
            }
            json_value(d, entry, &args[k], &follow);
        }
    }
    for spec in &specs {
        let n = spec.args.len();
        let n_req = spec.args.iter().filter(|a| a.required).count();
        let mut after_comma = HashMap::new();
        let head = format!("{JSON_HEAD}{}{JSON_MID}", spec.name);
        let open = d.lit(d.start, head.as_bytes());
        if n_req == 0 {
            d.edge(open, b'}', close1);
        }
        if n > 0 {
            slot(&mut d, &spec.args, n_req, close1, &mut after_comma, 0, open);
        }
    }
    assert!(!d.trans[d.start].is_empty(), "沒有任何可用的工具");
    d
}

pub fn build_call_dfa(specs: &[CallSpec]) -> Dfa {
    let specs = usable_specs(specs);
    let mut d = Dfa::default();
    d.start = d.new_state(false);
    let acc = d.new_state(true);
    fn slot(d: &mut Dfa, args: &[ArgSpec], n_req: usize, acc: usize, after_comma: &mut HashMap<usize, usize>, j: usize, s: usize) {
        let n = args.len();
        let cands: Vec<usize> = if j < n_req { vec![j] } else { (j..n).collect() };
        for k in cands {
            let mut key = args[k].name.as_bytes().to_vec();
            key.push(b'=');
            let entry = d.lit(s, &key);
            let mut follow: Vec<(u8, usize)> = Vec::new();
            if k + 1 < n {
                let next = match after_comma.get(&(k + 1)) {
                    Some(&x) => x,
                    None => {
                        let x = d.new_state(false);
                        after_comma.insert(k + 1, x);
                        slot(d, args, n_req, acc, after_comma, k + 1, x);
                        x
                    }
                };
                follow.push((b',', next));
            }
            if k + 1 >= n_req {
                follow.push((b')', acc));
            }
            value(d, entry, &args[k], &follow);
        }
    }
    for spec in &specs {
        let n = spec.args.len();
        let n_req = spec.args.iter().filter(|a| a.required).count();
        let mut after_comma = HashMap::new();
        let mut head = spec.name.as_bytes().to_vec();
        head.push(b'(');
        let open = d.lit(d.start, &head);
        if n_req == 0 {
            d.edge(open, b')', acc);
        }
        if n > 0 {
            slot(&mut d, &spec.args, n_req, acc, &mut after_comma, 0, open);
        }
    }
    assert!(!d.trans[d.start].is_empty(), "沒有任何可用的呼叫");
    d
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MaskKey {
    D(usize),
    F { g: usize, u8: u8, remaining: u32, can_exit: bool },
}

pub struct Matcher {
    pub dfa: Dfa,
    cache: Mutex<HashMap<MaskKey, Arc<Vec<bool>>>>,
    max_completion: usize,
}

impl Matcher {
    pub fn new(dfa: Dfa) -> Matcher {
        let max_completion = (0..dfa.trans.len()).map(|s| dfa.completion(dfa.norm(s)).len()).max().unwrap_or(0) + 3;
        Matcher { dfa, cache: Mutex::new(HashMap::new()), max_completion }
    }

    pub fn max_completion(&self) -> usize {
        self.max_completion
    }

    fn walk(&self, vocab: &Vocab, st: St, node: usize, out: &mut Vec<usize>) {
        let mut stack = vec![(node, st)];
        while let Some((n, s)) = stack.pop() {
            for &(b, c) in &vocab.trie_children[n] {
                let Some(s2) = self.dfa.step(s, b) else { continue };
                if vocab.trie_term[c] >= 0 {
                    out.push(vocab.trie_term[c] as usize);
                }
                if !vocab.trie_children[c].is_empty() {
                    stack.push((c, s2));
                }
            }
        }
    }

    pub fn allowed(&self, vocab: &Vocab, st: St) -> Arc<Vec<bool>> {
        let key = match st {
            St::D(s) => MaskKey::D(s),
            St::F { g, used, u8 } => {
                let grp = &self.dfa.groups[g];
                MaskKey::F { g, u8, remaining: (grp.max_bytes - used).min(vocab.lmax as u32 + 3), can_exit: u8 == 0 && used >= grp.min_bytes }
            }
        };
        let cached = self.cache.lock().unwrap().get(&key).cloned();
        if let Some(m) = cached {
            return m;
        }
        let mut m = vec![false; vocab.v];
        match st {
            St::D(_) => {
                let mut ids = Vec::new();
                self.walk(vocab, st, 0, &mut ids);
                for i in ids {
                    m[i] = true;
                }
            }
            St::F { g, used, u8 } => {
                let grp = &self.dfa.groups[g];
                let remaining = grp.max_bytes - used;
                let flags = vocab.flags(grp.allowed);
                for (tid, slot) in m.iter_mut().enumerate() {
                    let nxt = vocab.utf8_after(u8, tid);
                    *slot = nxt != U8_DEAD && flags[tid] && vocab.nbytes[tid] + U8_PEND[nxt as usize] <= remaining;
                }
                if u8 == 0 && used >= grp.min_bytes {
                    let mut ids = Vec::new();
                    for &(b, t) in &grp.exits {
                        let Some(&(_, c)) = vocab.trie_children[0].iter().find(|(x, _)| *x == b) else { continue };
                        let s2 = self.dfa.norm(t);
                        if vocab.trie_term[c] >= 0 {
                            ids.push(vocab.trie_term[c] as usize);
                        }
                        if !vocab.trie_children[c].is_empty() {
                            self.walk(vocab, s2, c, &mut ids);
                        }
                    }
                    for i in ids {
                        m[i] = true;
                    }
                }
            }
        }
        let m = Arc::new(m);
        self.cache.lock().unwrap().insert(key, m.clone());
        m
    }

    pub fn advance(&self, vocab: &Vocab, st: St, tid: usize) -> Option<St> {
        let data = vocab.token_bytes.get(tid)?.as_ref()?;
        self.dfa.advance(st, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_validation_accepts_cjk_and_rejects_symbols() {
        for ok in ["today", "next_wed", "上午", "下週三", "每天", "カタカナ", "ひらがな", "a-1:2.3_b"] {
            assert!(valid_choice(ok), "should accept: {ok}");
        }
        let too_long = "字".repeat(65);
        for bad in ["", "a b", "下週三!", "\"quote\"", "a/b", too_long.as_str()] {
            assert!(!valid_choice(bad), "should reject: {bad}");
        }
    }

    #[test]
    fn json_dfa_handles_utf8_cjk_enums() {
        let spec = CallSpec::new(
            "remind_add",
            vec![
                ArgSpec::new("text", Kind::Str).max_len(180),
                ArgSpec::new("hour", Kind::Int),
                ArgSpec::new("period", Kind::Enum).choices(&["上午", "下午"]).optional(),
                ArgSpec::new("day", Kind::Enum).choices(&["今天", "明天", "下週三"]).optional(),
                ArgSpec::new("repeat", Kind::Enum).choices(&["每天", "平日", "每週"]).optional(),
            ],
            "",
        )
        .json();
        let dfa = build_json_dfa(&[spec.clone()]);
        let ok = r#"{"name":"remind_add","arguments":{"text":"開會","hour":2,"period":"下午","day":"下週三","repeat":"每週"}}"#;
        let st = dfa.advance(dfa.initial(), ok.as_bytes()).expect("合法的中文列舉呼叫應該走得通");
        assert!(dfa.accepting(st));
        let (name, args) = parse_call(ok, &[spec.clone()]).expect("parse_call 應該解析成功");
        assert_eq!(name, "remind_add");
        assert_eq!(args["day"], "下週三");
        assert_eq!(args["period"], "下午");
        assert_eq!(args["repeat"], "每週");

        let bad = r#"{"name":"remind_add","arguments":{"text":"開會","hour":2,"day":"大後天"}}"#;
        assert!(dfa.advance(dfa.initial(), bad.as_bytes()).is_none());
    }
}
