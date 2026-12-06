use chrono::{DateTime, Local};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    fs,
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
};

struct JournalFormat;
impl serde_json::ser::Formatter for JournalFormat {
    fn begin_array_value<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_key<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_value<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}
fn journal_line(row: &Value) -> io::Result<String> {
    let mut buf = vec![];
    row.serialize(&mut serde_json::Serializer::with_formatter(&mut buf, JournalFormat))?;
    Ok(String::from_utf8(buf).expect("JSON 使用 UTF-8"))
}
pub fn safe_id(id: &str) -> &str {
    let matched = id.strip_suffix('\n').unwrap_or(id);
    if !matched.is_empty()
        && matched.len() <= 64
        && matched.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        id
    } else {
        ""
    }
}
#[derive(Debug, Default)]
pub struct SessionStore {
    root: Option<PathBuf>,
    mem: VecDeque<(String, Value)>,
}
pub type SharedStore = Arc<Mutex<SessionStore>>;
impl SessionStore {
    pub fn open(root: PathBuf) -> io::Result<Self> {
        fs::create_dir_all(&root)?;
        Ok(Self { root: Some(root), ..Self::default() })
    }
    fn file(&self, id: &str, suffix: &str) -> Option<PathBuf> {
        self.root.as_ref().filter(|_| !safe_id(id).is_empty()).map(|p| p.join(format!("{id}{suffix}")))
    }
    pub fn append(&self, id: &str, record: Value) -> io::Result<()> {
        let Some(path) = self.file(id, ".jsonl") else { return Ok(()) };
        let mut row = json!({"ts":Local::now().format("%Y-%m-%d %H:%M:%S").to_string()});
        if let Some(m) = record.as_object() {
            row.as_object_mut().unwrap().extend(m.clone())
        }
        let mut line = journal_line(&row)?;
        if line.chars().count() > 20000 {
            line = journal_line(
                &json!({"ts":row["ts"],"kind":row.get("kind").unwrap_or(&json!("?")),"truncated":true,"head":line.chars().take(4000).collect::<String>()}),
            )?
        }
        writeln!(fs::OpenOptions::new().append(true).create(true).open(path)?, "{line}")
    }
    pub fn read(&self, id: &str, limit: usize) -> io::Result<Vec<Value>> {
        let Some(path) = self.file(id, ".jsonl").filter(|p| p.exists()) else { return Ok(vec![]) };
        let mut out: Vec<_> = fs::read_to_string(path)?.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        if limit > 0 && out.len() > limit {
            out.drain(..out.len() - limit);
        }
        Ok(out)
    }
    pub fn state(&self, id: &str) -> Value {
        match self.file(id, ".state.json") {
            Some(p) => fs::read(p).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).filter(Value::is_object),
            None => self.mem.iter().find(|(k, _)| k == id).map(|(_, v)| v.clone()),
        }
        .unwrap_or_else(|| json!({}))
    }
    pub fn save_state(&mut self, id: &str, state: &Value) -> io::Result<()> {
        if let Some(p) = self.file(id, ".state.json") {
            let tmp = p.with_extension("tmp");
            let mut f = fs::File::create(&tmp)?;
            let format = serde_json::ser::PrettyFormatter::with_indent(b" ");
            state.serialize(&mut serde_json::Serializer::with_formatter(&mut f, format))?;
            f.sync_all()?;
            drop(f);
            fs::rename(tmp, p)
        } else {
            if let Some((_, v)) = self.mem.iter_mut().find(|(k, _)| k == id) {
                *v = state.clone()
            } else {
                self.mem.push_back((id.into(), state.clone()));
                if self.mem.len() > 64 {
                    self.mem.pop_front();
                }
            }
            Ok(())
        }
    }
    pub fn list(&self) -> io::Result<Vec<Value>> {
        let mut out = vec![];
        if let Some(root) = &self.root {
            for e in fs::read_dir(root)? {
                let e = e?;
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) != Some("jsonl") {
                    continue;
                }
                let Some(id) = p.file_stem().and_then(|s| s.to_str()) else { continue };
                let updated: DateTime<Local> = e.metadata()?.modified()?.into();
                let Ok(journal) = fs::read_to_string(&p) else { continue };
                let turns = journal.lines().filter(|line| line.contains(r#""kind": "turn""#)).count();
                out.push(json!({"id":id,"updated":updated.format("%Y-%m-%d %H:%M").to_string(),"turns":turns}));
            }
        }
        out.sort_by(|a, b| b["updated"].as_str().cmp(&a["updated"].as_str()));
        Ok(out)
    }
    pub fn fork(&self, src: &str, dst: &str) -> io::Result<bool> {
        let mut ok = false;
        for suffix in [".jsonl", ".state.json"] {
            if let (Some(a), Some(b)) = (self.file(src, suffix), self.file(dst, suffix)) {
                if a.exists() && !b.exists() {
                    fs::copy(a, b)?;
                    ok = true
                }
            }
        }
        Ok(ok)
    }
    pub fn delete(&mut self, id: &str) -> io::Result<bool> {
        let mut ok = false;
        for suffix in [".jsonl", ".state.json"] {
            if let Some(p) = self.file(id, suffix).filter(|p| p.exists()) {
                fs::remove_file(p)?;
                ok = true
            }
        }
        self.mem.retain(|(k, _)| k != id && k != &format!("~{id}"));
        Ok(ok)
    }
}
