use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::OnceLock;

use libloading::Library;

use crate::engine::{Engine, EngineError};

pub const SHIM_ABI: i32 = 1;
pub const SHIM_FILE: &str = if cfg!(windows) {
    "nslm-llama.dll"
} else if cfg!(target_os = "macos") {
    "libnslm-llama.dylib"
} else {
    "libnslm-llama.so"
};
pub const DEFAULT_BATCH: usize = 512;
const TEXT_CAP: usize = 512;

type AbiVersionFn = unsafe extern "C" fn() -> i32;
type InitFn = unsafe extern "C" fn(*const c_char) -> i32;
type DeviceInfoFn = unsafe extern "C" fn(i32, *mut c_char, i32, *mut c_char, i32, *mut i32, *mut u64, *mut u64) -> i32;
type LoadFn = unsafe extern "C" fn(*const c_char, *const c_char, i32, i32, i32, *mut c_char, i32) -> *mut c_void;
type CountFn = unsafe extern "C" fn(*mut c_void) -> i32;
type EvalFn = unsafe extern "C" fn(*mut c_void, *const i32, i32, i32, *mut f32, *mut c_char, i32) -> i32;
type TruncateFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type HandleFn = unsafe extern "C" fn(*mut c_void);

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceKind {
    Cpu,
    Gpu,
    Igpu,
    Accel,
}

impl DeviceKind {
    fn from_ggml(kind: i32) -> Self {
        match kind {
            1 => Self::Gpu,
            2 => Self::Igpu,
            3 => Self::Accel,
            _ => Self::Cpu,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LlamaDevice {
    pub name: String,
    pub description: String,
    pub kind: DeviceKind,
    pub memory_mb: u64,
}

impl LlamaDevice {
    pub fn is_gpu(&self) -> bool {
        matches!(self.kind, DeviceKind::Gpu | DeviceKind::Igpu)
    }
}

pub struct Llama {
    _lib: Library,
    load: LoadFn,
    n_vocab: CountFn,
    n_ctx: CountFn,
    eval: EvalFn,
    truncate: TruncateFn,
    reset: HandleFn,
    free: HandleFn,
    devices: Vec<LlamaDevice>,
}

fn text(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().trim().to_string()
}

fn symbol<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
    unsafe { lib.get::<T>(name) }
        .map(|s| *s)
        .map_err(|e| format!("{SHIM_FILE} 缺少 {}：{e}", String::from_utf8_lossy(name.strip_suffix(b"\0").unwrap_or(name))))
}

fn open_library(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{Library as WinLibrary, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR};
        unsafe { WinLibrary::load_with_flags(path, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) }.map(Library::from)
    }
    #[cfg(not(windows))]
    {
        unsafe { Library::new(path) }
    }
}

impl Llama {
    fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join(SHIM_FILE);
        if !path.is_file() {
            return Err(format!("找不到 {}", path.display()));
        }
        let lib = open_library(&path).map_err(|e| format!("載入 {} 失敗：{e}", path.display()))?;
        let abi: AbiVersionFn = symbol(&lib, b"nslm_abi_version\0")?;
        let version = unsafe { abi() };
        if version != SHIM_ABI {
            return Err(format!("{SHIM_FILE} 的介面版本是 {version}，這個程式要 {SHIM_ABI}"));
        }
        let init: InitFn = symbol(&lib, b"nslm_init\0")?;
        let device_info: DeviceInfoFn = symbol(&lib, b"nslm_device_info\0")?;
        let mut llama = Self {
            load: symbol(&lib, b"nslm_load\0")?,
            n_vocab: symbol(&lib, b"nslm_n_vocab\0")?,
            n_ctx: symbol(&lib, b"nslm_n_ctx\0")?,
            eval: symbol(&lib, b"nslm_eval\0")?,
            truncate: symbol(&lib, b"nslm_truncate\0")?,
            reset: symbol(&lib, b"nslm_reset\0")?,
            free: symbol(&lib, b"nslm_free\0")?,
            devices: Vec::new(),
            _lib: lib,
        };
        let backend_dir = CString::new(dir.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let count = unsafe { init(backend_dir.as_ptr()) };
        for i in 0..count.max(0) {
            let mut name = [0 as c_char; TEXT_CAP];
            let mut description = [0 as c_char; TEXT_CAP];
            let (mut kind, mut total, mut free) = (0i32, 0u64, 0u64);
            let rc = unsafe {
                device_info(i, name.as_mut_ptr(), TEXT_CAP as i32, description.as_mut_ptr(), TEXT_CAP as i32, &mut kind, &mut total, &mut free)
            };
            if rc == 0 {
                llama.devices.push(LlamaDevice {
                    name: text(&name),
                    description: text(&description),
                    kind: DeviceKind::from_ggml(kind),
                    memory_mb: total / (1024 * 1024),
                });
            }
        }
        Ok(llama)
    }

    pub fn devices(&self) -> &[LlamaDevice] {
        &self.devices
    }

    pub fn gpus(&self) -> Vec<LlamaDevice> {
        self.devices.iter().filter(|d| d.is_gpu()).cloned().collect()
    }

    pub fn cpu(&self) -> Option<&LlamaDevice> {
        self.devices.iter().find(|d| d.kind == DeviceKind::Cpu)
    }
}

static LLAMA: OnceLock<Result<Llama, String>> = OnceLock::new();

pub fn llama(dir: &Path) -> Result<&'static Llama, String> {
    LLAMA.get_or_init(|| Llama::open(dir)).as_ref().map_err(Clone::clone)
}

pub fn shim_dir(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|d| d.join(SHIM_FILE).is_file())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufOptions {
    pub n_ctx: usize,
    pub threads: usize,
    pub batch: usize,
    pub device: Option<String>,
}

impl Default for GgufOptions {
    fn default() -> Self {
        Self { n_ctx: 4096, threads: 2, batch: DEFAULT_BATCH, device: None }
    }
}

pub struct GgufEngine {
    llama: &'static Llama,
    handle: NonNull<c_void>,
    pos: usize,
    max_len: usize,
    batch: usize,
    logits: Vec<f32>,
    device: Option<String>,
}

unsafe impl Send for GgufEngine {}

fn engine_error(buf: &[c_char], fallback: &str) -> EngineError {
    let msg = text(buf);
    EngineError::Other(if msg.is_empty() { fallback.to_string() } else { msg })
}

impl GgufEngine {
    pub fn load(llama: &'static Llama, model: &Path, opts: &GgufOptions) -> Result<Self, EngineError> {
        let path = CString::new(model.to_string_lossy().as_bytes()).map_err(|e| EngineError::Other(e.to_string()))?;
        let device = CString::new(opts.device.clone().unwrap_or_default()).map_err(|e| EngineError::Other(e.to_string()))?;
        let mut err = [0 as c_char; TEXT_CAP];
        let raw = unsafe {
            (llama.load)(path.as_ptr(), device.as_ptr(), opts.n_ctx as i32, opts.threads.max(1) as i32, opts.batch.max(1) as i32, err.as_mut_ptr(), TEXT_CAP as i32)
        };
        let handle = NonNull::new(raw).ok_or_else(|| engine_error(&err, "llama.cpp 載入模型失敗"))?;
        let vocab = unsafe { (llama.n_vocab)(handle.as_ptr()) }.max(0) as usize;
        let max_len = unsafe { (llama.n_ctx)(handle.as_ptr()) }.max(0) as usize;
        Ok(Self { llama, handle, pos: 0, max_len, batch: opts.batch.max(1), logits: vec![0.0; vocab], device: opts.device.clone() })
    }

    pub fn vocab_size(&self) -> usize {
        self.logits.len()
    }

    pub fn device(&self) -> Option<&str> {
        self.device.as_deref()
    }
}

impl Engine for GgufEngine {
    fn max_len(&self) -> usize {
        self.max_len
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn prefill_chunk(&self) -> usize {
        self.batch
    }

    fn can_truncate(&self) -> bool {
        true
    }

    fn reset(&mut self) {
        unsafe { (self.llama.reset)(self.handle.as_ptr()) };
        self.pos = 0;
    }

    fn truncate(&mut self, pos: usize) -> Result<(), EngineError> {
        if pos > self.pos {
            return Err(EngineError::Other(format!("不能截斷到 {pos}：目前只到 {}", self.pos)));
        }
        if unsafe { (self.llama.truncate)(self.handle.as_ptr(), pos as i32) } != 0 {
            return Err(EngineError::Other(format!("llama.cpp 無法把上下文截斷到 {pos}")));
        }
        self.pos = pos;
        Ok(())
    }

    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        if ids.is_empty() {
            return Err(EngineError::Other("step 至少要一個 token".into()));
        }
        if self.pos + ids.len() > self.max_len {
            return Err(EngineError::ContextFull { pos: self.pos, add: ids.len(), max: self.max_len });
        }
        let tokens: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        let mut err = [0 as c_char; TEXT_CAP];
        let rc = unsafe {
            (self.llama.eval)(self.handle.as_ptr(), tokens.as_ptr(), tokens.len() as i32, self.pos as i32, self.logits.as_mut_ptr(), err.as_mut_ptr(), TEXT_CAP as i32)
        };
        if rc != 0 {
            return Err(engine_error(&err, "llama.cpp 推理失敗"));
        }
        self.pos += ids.len();
        Ok(self.logits.clone())
    }
}

impl Drop for GgufEngine {
    fn drop(&mut self) {
        unsafe { (self.llama.free)(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_kinds_follow_ggml_order() {
        assert_eq!(DeviceKind::from_ggml(0), DeviceKind::Cpu);
        assert_eq!(DeviceKind::from_ggml(1), DeviceKind::Gpu);
        assert_eq!(DeviceKind::from_ggml(2), DeviceKind::Igpu);
        assert_eq!(DeviceKind::from_ggml(3), DeviceKind::Accel);
    }

    #[test]
    fn shim_dir_takes_the_first_folder_that_has_the_shim() {
        let with = tempfile::tempdir().unwrap();
        let without = tempfile::tempdir().unwrap();
        std::fs::write(with.path().join(SHIM_FILE), b"").unwrap();
        assert_eq!(shim_dir([without.path().into(), with.path().into()]), Some(with.path().to_path_buf()));
        assert_eq!(shim_dir([with.path().into()]), Some(with.path().to_path_buf()));
        assert_eq!(shim_dir([without.path().to_path_buf()]), None);
    }

    #[test]
    fn opening_a_folder_without_the_shim_reports_the_path() {
        let dir = tempfile::tempdir().unwrap();
        let err = Llama::open(dir.path()).err().unwrap();
        assert!(err.contains(SHIM_FILE), "{err}");
    }
}
