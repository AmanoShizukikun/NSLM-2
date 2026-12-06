pub fn big_cores() -> Vec<usize> {
    let freqs = core_max_freqs();
    let (Some(&lo), Some(&hi)) = (freqs.iter().map(|(_, f)| f).min(), freqs.iter().map(|(_, f)| f).max()) else {
        return Vec::new();
    };
    if lo == hi {
        return Vec::new();
    }
    let mid = lo + (hi - lo) / 2;
    freqs.into_iter().filter(|&(_, f)| f > mid).map(|(i, _)| i).collect()
}

pub fn default_threads(fallback: usize) -> usize {
    match big_cores().len() {
        0 => fallback,
        n => n.min(4),
    }
}

pub fn pin_current_thread(cores: &[usize]) -> bool {
    if cores.is_empty() {
        return false;
    }
    pin(cores)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn core_max_freqs() -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    for i in 0..256 {
        let path = format!("/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq");
        match std::fs::read_to_string(&path).ok().and_then(|s| s.trim().parse::<u64>().ok()) {
            Some(f) => out.push((i, f)),
            None if i == 0 => return Vec::new(),
            None => {
                if !(i + 1..i + 4).any(|j| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{j}")).exists()) {
                    break;
                }
            }
        }
    }
    out
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn core_max_freqs() -> Vec<(usize, u64)> {
    Vec::new()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn pin(cores: &[usize]) -> bool {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cores {
            if c < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(c, &mut set);
            }
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn pin(_cores: &[usize]) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane_everywhere() {
        let n = default_threads(2);
        assert!((1..=4).contains(&n));
        assert!(!pin_current_thread(&[]));
        let big = big_cores();
        assert!(big.len() <= 256);
    }
}
