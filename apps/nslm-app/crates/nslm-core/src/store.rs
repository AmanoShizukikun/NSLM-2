//! 本機儲存：對話、設定、自訂角色卡、記憶。
//!
//! 介面那邊的資料模型和網頁版一樣——幾個鍵，各存一段 JSON 文字（網頁版放 localStorage）。這裡一個鍵一個檔：
//! - 寫入是原子的：先寫 `.tmp`、fsync，再換名字蓋過去；寫到一半斷電或當掉，舊檔還在
//! - 蓋過去之前把舊檔留成 `.bak`；主檔讀不出來（空的、不是 JSON）時用備份救回
//! - 只收合法的 JSON：壞掉的內容不會蓋掉好的檔
//!
//! 這些檔是使用者的私人對話：只放在應用程式自己的資料夾，不上傳。

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::Error;

/// 單一個值的上限（所有對話存在同一個鍵裡，所以給得寬）
pub const MAX_VALUE_BYTES: usize = 256 * 1024 * 1024;
const PREFIX: &str = "k_";
const EXT: &str = ".json";
const BAK: &str = ".json.bak";
const TMP: &str = ".json.tmp";

#[derive(Debug)]
pub struct Store {
    dir: PathBuf,
}

/// [`Store::load_all`] 的結果
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Loaded {
    pub values: BTreeMap<String, String>,
    /// 主檔壞了、從備份救回的鍵（介面可以提醒使用者）
    pub recovered: Vec<String>,
}

impl Store {
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self, Error> {
        let dir = dir.into();
        fs::create_dir_all(&dir).map_err(|e| io_err("建立資料夾", &dir, e))?;
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// 讀全部（應用程式啟動時一次讀完，之後介面自己留一份在記憶體裡）。
    pub fn load_all(&self) -> Result<Loaded, Error> {
        let mut keys = BTreeSet::new();
        for entry in fs::read_dir(&self.dir).map_err(|e| io_err("讀取資料夾", &self.dir, e))? {
            let name = entry.map_err(|e| io_err("讀取資料夾", &self.dir, e))?.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(rest) = name.strip_prefix(PREFIX) else { continue };
            let Some(enc) = rest.strip_suffix(BAK).or_else(|| rest.strip_suffix(EXT)) else { continue };
            if let Some(key) = decode_key(enc) {
                keys.insert(key);
            }
        }
        let mut out = Loaded::default();
        for key in keys {
            if let Some((value, recovered)) = self.read(&key) {
                if recovered {
                    out.recovered.push(key.clone());
                }
                out.values.insert(key, value);
            }
        }
        Ok(out)
    }

    pub fn get(&self, key: &str) -> Result<Option<String>, Error> {
        check_key(key)?;
        Ok(self.read(key).map(|(v, _)| v))
    }

    /// 寫入一個鍵；`value` 要是合法的 JSON 文字。
    pub fn set(&self, key: &str, value: &str) -> Result<(), Error> {
        check_key(key)?;
        if value.len() > MAX_VALUE_BYTES {
            return Err(Error::Store(format!("「{key}」太大了（{} MB）", value.len() / (1024 * 1024))));
        }
        if !is_json(value) {
            return Err(Error::Store(format!("「{key}」的內容不是合法的 JSON，沒有寫入")));
        }
        let (main, bak, tmp) = self.paths(key);
        {
            let mut f = File::create(&tmp).map_err(|e| io_err("寫入", &tmp, e))?;
            f.write_all(value.as_bytes()).map_err(|e| io_err("寫入", &tmp, e))?;
            f.sync_all().map_err(|e| io_err("寫入", &tmp, e))?;
        }
        // 主檔是好的才留成備份（壞掉的主檔不要蓋掉好的備份）
        if read_valid(&main).is_some() {
            fs::rename(&main, &bak).map_err(|e| io_err("備份", &main, e))?;
        }
        if let Err(e) = fs::rename(&tmp, &main) {
            let _ = fs::remove_file(&tmp);
            return Err(io_err("寫入", &main, e));
        }
        Ok(())
    }

    pub fn remove(&self, key: &str) -> Result<(), Error> {
        check_key(key)?;
        let (main, bak, tmp) = self.paths(key);
        for p in [main, bak, tmp] {
            match fs::remove_file(&p) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(io_err("刪除", &p, e)),
            }
        }
        Ok(())
    }

    fn paths(&self, key: &str) -> (PathBuf, PathBuf, PathBuf) {
        let stem = format!("{PREFIX}{}", encode_key(key));
        (self.dir.join(format!("{stem}{EXT}")), self.dir.join(format!("{stem}{BAK}")), self.dir.join(format!("{stem}{TMP}")))
    }

    /// (值, 是不是從備份救回來的)
    fn read(&self, key: &str) -> Option<(String, bool)> {
        let (main, bak, _) = self.paths(key);
        read_valid(&main).map(|v| (v, false)).or_else(|| read_valid(&bak).map(|v| (v, true)))
    }
}

fn check_key(key: &str) -> Result<(), Error> {
    if key.is_empty() || key.len() > 120 {
        return Err(Error::Store("鍵的長度要在 1 到 120 之間".into()));
    }
    Ok(())
}

fn is_json(text: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
}

fn read_valid(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    is_json(&text).then_some(text)
}

fn io_err(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::Store(format!("{what} {} 失敗（{e}）", path.display()))
}

/// 鍵 → 檔名：小寫英數與 `.`、`_`、`-` 照寫，其餘（含大寫——Windows 的檔名不分大小寫）寫成 `%XX`。
fn encode_key(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    for b in key.bytes() {
        if b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn decode_key(enc: &str) -> Option<String> {
    let bytes = enc.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = enc.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let s = Store::open(dir.path().join("store")).unwrap();
        (dir, s)
    }

    #[test]
    fn roundtrip_and_reopen() {
        let (dir, s) = store();
        assert_eq!(s.get("nslmsrv.convs.v1").unwrap(), None);
        s.set("nslmsrv.convs.v1", r#"[{"id":"a","title":"長門櫻","messages":[]}]"#).unwrap();
        s.set("nslmsrv.settings.v2", r#"{"theme":"dark"}"#).unwrap();
        s.set("nslmsrv.active.v1", "null").unwrap();
        let again = Store::open(dir.path().join("store")).unwrap();
        let all = again.load_all().unwrap();
        assert!(all.recovered.is_empty());
        assert_eq!(all.values.len(), 3);
        assert_eq!(all.values["nslmsrv.convs.v1"], r#"[{"id":"a","title":"長門櫻","messages":[]}]"#);
        assert_eq!(all.values["nslmsrv.active.v1"], "null");
    }

    #[test]
    fn rejects_invalid_json_and_keeps_old_value() {
        let (_d, s) = store();
        s.set("k", r#"{"a":1}"#).unwrap();
        for bad in ["", "{\"a\":", "undefined", "{\"a\":1} trailing"] {
            assert!(matches!(s.set("k", bad), Err(Error::Store(_))), "應該拒絕：{bad:?}");
        }
        assert_eq!(s.get("k").unwrap().as_deref(), Some(r#"{"a":1}"#));
        assert!(s.set("", "1").is_err());
    }

    #[test]
    fn recovers_from_backup_when_main_is_corrupt() {
        let (_d, s) = store();
        s.set("convs", r#"["v1"]"#).unwrap();
        s.set("convs", r#"["v2"]"#).unwrap();
        let (main, bak, _) = s.paths("convs");
        assert_eq!(fs::read_to_string(&bak).unwrap(), r#"["v1"]"#);
        // 主檔被寫壞（截斷）
        fs::write(&main, r#"["v2"#).unwrap();
        assert_eq!(s.get("convs").unwrap().as_deref(), Some(r#"["v1"]"#));
        let all = s.load_all().unwrap();
        assert_eq!(all.recovered, ["convs"]);
        assert_eq!(all.values["convs"], r#"["v1"]"#);
        // 再寫一次：壞掉的主檔不會蓋掉好的備份
        s.set("convs", r#"["v3"]"#).unwrap();
        assert_eq!(fs::read_to_string(&bak).unwrap(), r#"["v1"]"#);
        assert_eq!(s.get("convs").unwrap().as_deref(), Some(r#"["v3"]"#));
        // 主檔不見、只剩備份
        fs::remove_file(&main).unwrap();
        assert_eq!(s.load_all().unwrap().recovered, ["convs"]);
    }

    #[test]
    fn leftover_tmp_is_ignored_and_overwritten() {
        let (_d, s) = store();
        s.set("a", "1").unwrap();
        let (_, _, tmp) = s.paths("a");
        fs::write(&tmp, "garbage").unwrap(); // 上次寫到一半當掉留下的
        assert_eq!(s.load_all().unwrap().values["a"], "1");
        s.set("a", "2").unwrap();
        assert!(!tmp.exists());
        assert_eq!(s.get("a").unwrap().as_deref(), Some("2"));
    }

    #[test]
    fn odd_keys_map_to_safe_distinct_files() {
        let (_d, s) = store();
        let keys = ["a/b", "A/B", "..", "con", "CON", "鍵 名", "x%41", "xA"];
        for (i, k) in keys.iter().enumerate() {
            s.set(k, &i.to_string()).unwrap();
        }
        let all = s.load_all().unwrap();
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(all.values[*k], i.to_string(), "鍵：{k}");
        }
        assert_eq!(all.values.len(), keys.len());
        for entry in fs::read_dir(s.dir()).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            assert!(name.starts_with("k_") && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-%ABCDEF".contains(&b)), "{name}");
        }
    }

    #[test]
    fn remove_deletes_main_and_backup() {
        let (_d, s) = store();
        s.set("a", "1").unwrap();
        s.set("a", "2").unwrap();
        s.remove("a").unwrap();
        s.remove("a").unwrap(); // 不存在也不算錯
        assert_eq!(s.get("a").unwrap(), None);
        assert!(s.load_all().unwrap().values.is_empty());
    }
}
