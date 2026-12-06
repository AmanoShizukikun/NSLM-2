#[derive(Debug, Clone, PartialEq)]
pub struct GenConfig {
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub repetition_penalty: f64,
    pub repetition_window: usize,
    pub max_think_tokens: usize,
    pub seed: Option<u64>,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self { max_new_tokens: 256, temperature: 0.8, top_p: 0.9, top_k: 50, repetition_penalty: 1.05, repetition_window: 64, max_think_tokens: 96, seed: None }
    }
}

#[derive(Debug, Clone)]
pub struct NumpyRng {
    state: u128,
    inc: u128,
}

const PCG_MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

impl NumpyRng {
    pub fn new(seed: Option<u64>) -> Self {
        let entropy: Vec<u32> = match seed {
            Some(s) => {
                let mut words = vec![s as u32];
                if s >> 32 != 0 {
                    words.push((s >> 32) as u32);
                }
                words
            }
            None => os_entropy(),
        };
        let w = seed_sequence_state(&entropy, 8);
        let v = |i: usize| u64::from(w[2 * i]) | (u64::from(w[2 * i + 1]) << 32);
        let initstate = (u128::from(v(0)) << 64) | u128::from(v(1));
        let initseq = (u128::from(v(2)) << 64) | u128::from(v(3));
        let mut rng = Self { state: 0, inc: (initseq << 1) | 1 };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let (hi, lo) = ((self.state >> 64) as u64, self.state as u64);
        (hi ^ lo).rotate_right((self.state >> 122) as u32)
    }

    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn os_entropy() -> Vec<u32> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut words = Vec::with_capacity(4);
    for salt in 0..2u64 {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(nanos ^ salt);
        let x = h.finish();
        words.push(x as u32);
        words.push((x >> 32) as u32);
    }
    words
}

fn seed_sequence_state(entropy: &[u32], n_words: usize) -> Vec<u32> {
    const POOL: usize = 4;
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_L: u32 = 0xca01_f9dd;
    const MIX_R: u32 = 0x4973_f715;
    fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
        let mut v = value ^ *hash_const;
        *hash_const = hash_const.wrapping_mul(MULT_A);
        v = v.wrapping_mul(*hash_const);
        v ^ (v >> 16)
    }
    fn mix(x: u32, y: u32) -> u32 {
        let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
        r ^ (r >> 16)
    }
    let mut pool = [0u32; POOL];
    let mut hash_const = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hash_const);
    }
    for src in 0..POOL {
        for dst in 0..POOL {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src], &mut hash_const));
            }
        }
    }
    for &e in entropy.iter().skip(POOL) {
        for slot in pool.iter_mut() {
            *slot = mix(*slot, hashmix(e, &mut hash_const));
        }
    }
    let mut hash_const = INIT_B;
    (0..n_words)
        .map(|i| {
            let mut v = pool[i % POOL] ^ hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hash_const);
            v ^ (v >> 16)
        })
        .collect()
}

fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

pub fn sample_masked(logits: &[f32], rng: &mut NumpyRng, cfg: &GenConfig, recent: &[u32], allowed: &[bool]) -> u32 {
    let masked: Vec<f32> = logits.iter().enumerate().map(|(i, &v)| if allowed.get(i).copied().unwrap_or(false) { v } else { f32::NEG_INFINITY }).collect();
    sample_next(&masked, rng, cfg, recent, &[])
}

pub fn sample_next(logits: &[f32], rng: &mut NumpyRng, cfg: &GenConfig, recent: &[u32], banned: &[u32]) -> u32 {
    let n = logits.len();
    let mut x: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
    for &b in banned {
        if let Some(slot) = x.get_mut(b as usize) {
            *slot = f64::NEG_INFINITY;
        }
    }
    if cfg.repetition_penalty != 1.0 && !recent.is_empty() {
        let mut uniq: Vec<u32> = recent.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        for r in uniq {
            if let Some(v) = x.get_mut(r as usize) {
                *v = if *v > 0.0 { *v / cfg.repetition_penalty } else { *v * cfg.repetition_penalty };
            }
        }
    }
    if cfg.temperature <= 0.0 {
        return argmax(&x);
    }
    for v in &mut x {
        *v /= cfg.temperature;
    }
    if cfg.top_k > 0 && (cfg.top_k as usize) < n {
        let k = cfg.top_k as usize;
        let mut sorted = x.clone();
        let (_, kth, _) = sorted.select_nth_unstable_by(n - k, f64::total_cmp);
        let kth = *kth;
        for v in &mut x {
            if *v < kth {
                *v = f64::NEG_INFINITY;
            }
        }
    }
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<f64> = x.iter().map(|&v| (v - max).exp()).collect();
    let total = pairwise_sum(&p);
    for v in &mut p {
        *v /= total;
    }
    if cfg.top_p < 1.0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        let mut q = vec![0.0f64; n];
        let mut cum = 0.0f64;
        for &i in &order {
            cum += p[i];
            if cum - p[i] < cfg.top_p {
                q[i] = p[i];
            }
        }
        let total = pairwise_sum(&q);
        for v in &mut q {
            *v /= total;
        }
        p = q;
    }
    let mut cdf = Vec::with_capacity(n);
    let mut acc = 0.0f64;
    for &v in &p {
        acc += v;
        cdf.push(acc);
    }
    let last = cdf[n - 1];
    for c in &mut cdf {
        *c /= last;
    }
    let u = rng.random();
    cdf.partition_point(|&c| c <= u).min(n - 1) as u32
}

fn argmax(x: &[f64]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_matches_plain_sum_closely() {
        for n in [0usize, 1, 7, 8, 9, 127, 128, 129, 1000, 32000] {
            let a: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 997.0).collect();
            let plain: f64 = a.iter().sum();
            assert!((pairwise_sum(&a) - plain).abs() <= 1e-9 * plain.max(1.0), "n={n}");
        }
    }

    #[test]
    fn greedy_and_banned() {
        let logits = [0.5f32, 3.0, 2.0, 3.0];
        let mut rng = NumpyRng::new(Some(1));
        let greedy = GenConfig { temperature: 0.0, ..GenConfig::default() };
        assert_eq!(sample_next(&logits, &mut rng, &greedy, &[], &[]), 1);
        assert_eq!(sample_next(&logits, &mut rng, &greedy, &[], &[1]), 3);
        assert_eq!(sample_next(&logits, &mut rng, &greedy, &[1, 3, 3], &[]), 1);
        let top1 = GenConfig { top_k: 1, ..GenConfig::default() };
        for _ in 0..20 {
            assert_eq!(sample_next(&[0.1f32, 0.2, 5.0, 0.3], &mut rng, &top1, &[], &[]), 2);
        }
    }

    #[test]
    fn unseeded_generators_differ() {
        let (mut a, mut b) = (NumpyRng::new(None), NumpyRng::new(None));
        assert_ne!((a.next_u64(), a.next_u64()), (b.next_u64(), b.next_u64()));
        let x = a.random();
        assert!((0.0..1.0).contains(&x));
    }
}
