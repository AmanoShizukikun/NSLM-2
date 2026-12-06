#![cfg(all(feature = "gguf", feature = "onnx"))]

use std::path::PathBuf;
use std::time::Instant;

use nslm_core::engine::{feed, Engine};
use nslm_core::gguf_engine::{llama, GgufEngine, GgufOptions};
use nslm_core::ort_engine::{environment, EngineOptions, OrtEngine};
use nslm_core::tokenizer::Tokenizer;

const PROMPT: &str = "<|im_start|>system\n妳是長門櫻，住在常夜界的狐狸巫女，說話溫柔，稱呼使用者為主人。<|im_end|>\n\
<|im_start|>user\n今天下班好累，可以陪我聊聊天嗎？順便告訴我台北101有多高，還有怎麼煮一碗好吃的番茄蛋花湯。<|im_end|>\n\
<|im_start|>assistant\n主人辛苦了～長門櫻當然願意陪您聊天呢！台北101的高度是508公尺，曾經是世界最高的大樓。\
番茄蛋花湯的做法很簡單：先把番茄切塊用少許油炒出湯汁，加水煮滾後放一點鹽和糖調味，最後把打散的蛋液慢慢倒進去。<|im_end|>\n\
<|im_start|>user\n謝謝妳，那明天早上八點提醒我去跑步好嗎？另外我最近在學 Python，list comprehension 要怎麼寫？<|im_end|>\n\
<|im_start|>assistant\n好的主人！長門櫻記下來了。list comprehension 的寫法是 [x * 2 for x in range(10) if x % 2 == 0]，\
它會把偶數乘以二放進新的串列。主人學得這麼認真，長門櫻好佩服呢～還有什麼想問的嗎？<|im_end|>\n\
<|im_start|>user\n最後一個問題：日本的首都是哪裡？用英文和日文各說一次。<|im_end|>\n<|im_start|>assistant\n";
const STEPS: usize = 48;
const N_CTX: usize = 1024;

struct Setup {
    llama_dir: PathBuf,
    gguf: PathBuf,
    reference: PathBuf,
    ort: PathBuf,
    devices: Vec<Option<String>>,
}

fn setup() -> Option<Setup> {
    let devices = std::env::var("NSLM_GGUF_DEVICES").unwrap_or_else(|_| "cpu".into());
    Some(Setup {
        llama_dir: PathBuf::from(std::env::var_os("NSLM_LLAMA_DIR")?),
        gguf: PathBuf::from(std::env::var_os("NSLM_GGUF_MODEL")?),
        reference: PathBuf::from(std::env::var_os("NSLM_GGUF_REFERENCE")?),
        ort: PathBuf::from(std::env::var_os("NSLM_ORT_DYLIB")?),
        devices: devices.split(',').map(str::trim).filter(|d| !d.is_empty()).map(|d| (d != "cpu").then(|| d.to_string())).collect(),
    })
}

fn top1(logits: &[f32]) -> usize {
    (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

struct Agreement {
    same: usize,
    total: usize,
    worst: f32,
}

impl Agreement {
    fn add(&mut self, a: &[f32], b: &[f32]) {
        self.same += usize::from(top1(a) == top1(b));
        self.total += 1;
        self.worst = self.worst.max(max_diff(a, b));
    }

    fn rate(&self) -> f64 {
        self.same as f64 / self.total.max(1) as f64
    }
}

#[test]
#[ignore]
fn gguf_engine_tracks_the_float_reference() {
    let Some(s) = setup() else {
        eprintln!("略過：設定 NSLM_LLAMA_DIR、NSLM_GGUF_MODEL、NSLM_GGUF_REFERENCE（fp32 ONNX 資料夾）、NSLM_ORT_DYLIB 才會跑");
        return;
    };
    let lib = llama(&s.llama_dir).unwrap();
    eprintln!("裝置：{:?}", lib.devices());
    let env = environment(&s.ort).unwrap();
    let tok = Tokenizer::from_file(s.reference.join("tokenizer.json")).unwrap();
    let prompt = tok.encode(PROMPT);
    assert!(prompt.len() > 160, "提示要比滑動窗口長：{}", prompt.len());
    let exact = s.gguf.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with("-F32.gguf"));

    for device in &s.devices {
        let label = device.clone().unwrap_or_else(|| "cpu".into());
        let mut reference = OrtEngine::load(env, &s.reference, &EngineOptions { threads: 2, max_len: Some(N_CTX), ..EngineOptions::default() }).unwrap();
        let t0 = Instant::now();
        let mut eng = GgufEngine::load(lib, &s.gguf, &GgufOptions { n_ctx: N_CTX, threads: 4, batch: 128, device: device.clone() }).unwrap();
        eprintln!("{label}：載入 {:.2} 秒", t0.elapsed().as_secs_f64());
        assert_eq!(eng.max_len(), N_CTX);
        assert_eq!(eng.vocab_size(), reference.vocab_size());
        assert_eq!(eng.device(), device.as_deref());

        let mut agree = Agreement { same: 0, total: 0, worst: 0.0 };
        let mut a = feed(&mut reference, &prompt).unwrap();
        let t1 = Instant::now();
        let mut b = feed(&mut eng, &prompt).unwrap();
        let prefill_s = t1.elapsed().as_secs_f64();
        agree.add(&a, &b);
        let mut decode_s = 0.0;
        for _ in 0..STEPS {
            let next = top1(&a) as u32;
            a = feed(&mut reference, &[next]).unwrap();
            let t = Instant::now();
            b = feed(&mut eng, &[next]).unwrap();
            decode_s += t.elapsed().as_secs_f64();
            agree.add(&a, &b);
        }
        assert_eq!(eng.pos(), prompt.len() + STEPS);

        eng.truncate(prompt.len()).unwrap();
        reference.reset();
        feed(&mut reference, &prompt).unwrap();
        let alt = top1(&a) as u32 + 1;
        agree.add(&feed(&mut reference, &[alt]).unwrap(), &feed(&mut eng, &[alt]).unwrap());
        assert!(eng.truncate(eng.pos() + 1).is_err(), "不能截斷到目前位置之後");

        eng.reset();
        reference.reset();
        assert_eq!(eng.pos(), 0);
        agree.add(&feed(&mut reference, &prompt[..40]).unwrap(), &feed(&mut eng, &prompt[..40]).unwrap());

        eprintln!(
            "{label}：top-1 一致 {}/{}（{:.1}%），logits 最大差 {:.3}，prefill {} token {:.0} tok/s，生成 {:.0} tok/s",
            agree.same,
            agree.total,
            agree.rate() * 100.0,
            agree.worst,
            prompt.len(),
            prompt.len() as f64 / prefill_s,
            STEPS as f64 / decode_s
        );
        if exact && device.is_none() {
            assert_eq!(agree.same, agree.total, "{label}：F32 在 CPU 上要每一步都一樣");
            assert!(agree.worst < 0.05, "{label}：logits 差 {}", agree.worst);
        } else {
            assert!(agree.rate() >= 0.9, "{label}：top-1 一致只有 {:.1}%", agree.rate() * 100.0);
        }
    }
}
