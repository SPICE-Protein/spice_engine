//! Environment / host / system context captured *before* an MD profile runs.
//!
//! Snapshot of everything needed to interpret the numbers: which machine and
//! build, how busy the host is right now, and the exact system / run
//! parameters. Captured at the start of `profiler md` so the report shows the
//! conditions at run time, not after the profile changed the state.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::engine::SpiceEngine;
use crate::engine::md_core::ComputationDevice;

/// Host / build identity (platform, CPU, build profile, engine config).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MachineInfo {
    pub os: String,
    pub arch: String,
    pub cpu_model: String,
    pub cpu_cores_physical: Option<u32>,
    pub cpu_cores_logical: usize,
    pub memory_total_mb: u64,
    pub cpu_freq_mhz: Option<u64>,
    pub build_profile: String,
    pub target: String,
    pub simd: String,
    pub pointer_bits: u32,
    pub engine_version: String,
    pub device: String,
    pub rayon_threads: usize,
}

/// Point-in-time host load (captured before the profile).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HostState {
    pub load_1m: Option<f32>,
    pub load_5m: Option<f32>,
    pub load_15m: Option<f32>,
    /// Available memory in MB (reclaimable/free, i.e. `MemAvailable` on Linux,
    /// `active+inactive+free+speculative+purgeable` approximation on macOS).
    pub mem_available_mb: Option<u64>,
    /// Memory wired / non-reclaimable in MB (macOS `wired`, Linux `MemTotal - MemAvailable`).
    pub mem_used_mb: Option<u64>,
    pub swap_total_mb: Option<u64>,
    pub swap_used_mb: Option<u64>,
    pub thermal_state: Option<String>,
    /// System-wide CPU utilisation estimate 0..=100 sampled over a short window.
    pub cpu_util_pct: Option<f32>,
    /// Resident set size of this process in MB.
    pub process_rss_mb: Option<u64>,
    /// Linux PSI CPU "some avg10" (% of time at least one task stalled on CPU).
    pub psi_cpu_avg10: Option<f32>,
    /// Seconds since the epoch when the snapshot was taken.
    pub captured_unix: u64,
}

/// System + run parameters at profile time.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SystemParams {
    pub atoms: usize,
    pub waters: usize,
    pub ions: usize,
    pub residues: usize,
    pub solute_atoms: usize,
    pub chains: usize,
    pub box_extent_a: [f32; 3],
    pub box_volume_a3: f32,
    pub density_amu_a3: Option<f64>,
    pub net_charge_e: Option<f32>,
    pub ionic_strength_m: Option<f32>,
    pub temperature_target_k: f32,
    pub pressure_target_bar: Option<f32>,
    pub dt_ps: f32,
    pub integrator: String,
    pub thermostat: String,
    pub hydrogen_constraint: String,
    pub force_field: String,
    pub content: String,
    pub neighbor_skin_a: f32,
    pub coulomb_cutoff_a: f32,
    pub lj_cutoff_a: f32,
    pub spme_mesh_spacing_a: f32,
    pub spme_alpha_per_a: f32,
    pub trajectory_enabled: bool,
    pub ph: f32,
}

/// Timing-profile settings that were applied.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RunSettings {
    pub steps: usize,
    pub warmup: usize,
    pub temp_k: f32,
    pub sweeps: Vec<String>,
    pub sweep_steps: usize,
    pub pme_cache: bool,
    pub structure: Option<String>,
}

impl RunSettings {
    pub fn usage_line(&self) -> String {
        let mut parts = vec![
            format!("profiler md steps={}", self.steps),
            format!("warmup={}", self.warmup),
            format!("temp={}", fmt_f32(self.temp_k)),
        ];
        if !self.sweeps.is_empty() {
            parts.push(format!("sweep={}", self.sweeps.join("+")));
            parts.push(format!("sweep_steps={}", self.sweep_steps));
        }
        if self.pme_cache {
            parts.push("pme_cache=true".to_string());
        }
        if let Some(ref s) = self.structure {
            parts.push(format!("structure={s}"));
        }
        parts.join(" ")
    }
}

fn fmt_f32(v: f32) -> String {
    if v.fract() == 0.0 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

#[cfg(target_os = "linux")]
fn parse_meminfo_kb(text: &str, key: &str) -> Option<u64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let rest = rest.trim_start_matches(':').trim();
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb);
        }
    }
    None
}

/// Detect the host platform, CPU model, RAM and build configuration.
pub fn detect_machine(engine: &SpiceEngine) -> MachineInfo {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let target = format!("{arch}-{}", std::env::consts::OS);
    let build_profile = if cfg!(debug_assertions) {
        "debug".to_string()
    } else {
        "release".to_string()
    };
    let simd = detect_simd();
    let cpu_model = detect_cpu_model()
        .or_else(|| {
            // Fall back to the architecture when no model string is available.
            Some(format!("{arch} (model unknown)"))
        })
        .unwrap_or_else(|| "unknown".to_string());
    let cores_logical = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    let (cores_physical, mem_total_mb, freq_mhz) = detect_hw_facts();
    let device = match &engine.dev {
        ComputationDevice::Cpu => "CPU".to_string(),
    };
    MachineInfo {
        os,
        arch,
        cpu_model,
        cpu_cores_physical: cores_physical,
        cpu_cores_logical: cores_logical,
        memory_total_mb: mem_total_mb.unwrap_or(0),
        cpu_freq_mhz: freq_mhz,
        build_profile,
        target,
        simd,
        pointer_bits: usize::BITS,
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        device,
        rayon_threads: rayon::current_num_threads(),
    }
}

fn detect_simd() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        let mut feats = Vec::new();
        if is_x86_feature_detected!("avx2") {
            feats.push("AVX2");
        }
        if is_x86_feature_detected!("avx512f") {
            feats.push("AVX512F");
        }
        if is_x86_feature_detected!("fma") {
            feats.push("FMA");
        }
        if feats.is_empty() {
            "SSE2".to_string()
        } else {
            feats.join("+")
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        "NEON".to_string()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "scalar".to_string()
    }
}

fn detect_cpu_model() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("model name") {
                return Some(v.trim_start_matches([':', ' ', '\t']).trim().to_string());
            }
        }
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        return None;
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

fn detect_hw_facts() -> (Option<u32>, Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let mem = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|t| parse_meminfo_kb(&t, "MemTotal"))
            .map(|kb| kb / 1024);
        // Physical cores: count unique "core id" + "physical id" pairs; fall back to none.
        let mut physical = None;
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::HashSet::new();
            let mut phys = String::new();
            for line in text.lines() {
                if let Some(v) = line.strip_prefix("physical id") {
                    phys = v.trim_start_matches([':', ' ', '\t']).trim().to_string();
                }
                if let Some(v) = line.strip_prefix("core id") {
                    let c = v.trim_start_matches([':', ' ', '\t']).trim().to_string();
                    cores.insert((phys.clone(), c));
                }
            }
            if !cores.is_empty() {
                physical = Some(cores.len() as u32);
            }
        }
        let freq = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|text| {
                text.lines().find_map(|l| {
                    l.strip_prefix("cpu MHz").and_then(|v| {
                        v.trim_start_matches([':', ' ', '\t'])
                            .trim()
                            .parse::<f64>()
                            .ok()
                    })
                })
            })
            .map(|mhz| mhz.round() as u64);
        (physical, mem, freq)
    }
    #[cfg(target_os = "macos")]
    {
        let sysctl_u64 = |key: &str| -> Option<u64> {
            std::process::Command::new("sysctl")
                .args(["-n", key])
                .output()
                .ok()
                .and_then(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .trim()
                        .parse::<u64>()
                        .ok()
                })
        };
        let physical = sysctl_u64("hw.physicalcpu").map(|v| v as u32);
        let mem = sysctl_u64("hw.memsize").map(|b| b / (1024 * 1024));
        let freq = sysctl_u64("hw.cpufrequency").map(|hz| hz / 1_000_000);
        (physical, mem, freq)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        (None, None, None)
    }
}

/// Capture a point-in-time snapshot of host load before the profile starts.
pub fn capture_host_state() -> HostState {
    let captured_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut st = HostState {
        captured_unix,
        ..Default::default()
    };

    // Load average (both OSes expose `sysctl`/`/proc/loadavg`).
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/loadavg") {
            let parts: Vec<&str> = text.split_whitespace().collect();
            st.load_1m = parts.first().and_then(|v| v.parse().ok());
            st.load_5m = parts.get(1).and_then(|v| v.parse().ok());
            st.load_15m = parts.get(2).and_then(|v| v.parse().ok());
        }
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let total = parse_meminfo_kb(&text, "MemTotal");
            let avail = parse_meminfo_kb(&text, "MemAvailable");
            st.mem_available_mb = avail.map(|kb| kb / 1024);
            if let (Some(t), Some(a)) = (total, avail) {
                st.mem_used_mb = Some(t.saturating_sub(a) / 1024);
            }
            let s_total = parse_meminfo_kb(&text, "SwapTotal");
            let s_free = parse_meminfo_kb(&text, "SwapFree");
            st.swap_total_mb = s_total.map(|kb| kb / 1024);
            if let (Some(t), Some(f)) = (s_total, s_free) {
                st.swap_used_mb = Some(t.saturating_sub(f) / 1024);
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "vm.loadavg"])
            .output()
        {
            // e.g. "{ 3.0 2.5 2.0 }"
            let s = String::from_utf8_lossy(&out.stdout);
            let nums: Vec<f32> = s
                .replace(['{', '}'], " ")
                .split_whitespace()
                .filter_map(|v| v.parse().ok())
                .collect();
            if nums.len() >= 3 {
                st.load_1m = Some(nums[0]);
                st.load_5m = Some(nums[1]);
                st.load_15m = Some(nums[2]);
            }
        }
        let sysctl_u64 = |key: &str| -> Option<u64> {
            std::process::Command::new("sysctl")
                .args(["-n", key])
                .output()
                .ok()
                .and_then(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .trim()
                        .parse::<u64>()
                        .ok()
                })
        };
        let total_b = sysctl_u64("hw.memsize").unwrap_or(0);
        let total_mb = total_b / (1024 * 1024);
        // Approximate "available" from vm_stat page counts.
        let (available_mb, wired_mb) = macos_memory_snapshot();
        st.mem_available_mb = available_mb;
        st.mem_used_mb = available_mb
            .map(|a| total_mb.saturating_sub(a))
            .or(wired_mb);
        // `sysctl -n vm.swapusage` prints e.g. "total = 2048.00M  used = 512.00M  ..."
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "vm.swapusage"])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout);
            let field_mb = |name: &str| -> Option<u64> {
                let idx = s.find(name)?;
                let rest = &s[idx + name.len()..];
                let num: String = rest
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.')
                    .collect();
                let mut val: f64 = num.parse().ok()?;
                let unit = rest
                    .trim_start()
                    .get(num.len()..)
                    .and_then(|r| r.chars().next());
                match unit {
                    Some('G') | Some('g') => val *= 1024.0,
                    Some('K') | Some('k') => val /= 1024.0,
                    _ => {}
                }
                Some(val.round() as u64)
            };
            st.swap_total_mb = field_mb("total =");
            st.swap_used_mb = field_mb("used =");
        }
        // Thermal state: pmset reports "CPU_Speed_Limit" only when throttled.
        if let Ok(out) = std::process::Command::new("pmset")
            .args(["-g", "therm"])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = s.lines().find(|l| l.contains("CPU_Speed_Limit")) {
                let val = line.split('=').nth(1).map(|v| v.trim().to_string());
                if let Some(v) = val {
                    if let Ok(limit) = v.parse::<u32>() {
                        st.thermal_state = Some(if limit >= 100 {
                            format!("no throttle (CPU_Speed_Limit={limit}%)")
                        } else {
                            format!("throttled (CPU_Speed_Limit={limit}%)")
                        });
                    }
                }
            } else {
                st.thermal_state =
                    Some("no thermal warning / no CPU speed limit reported".to_string());
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        // Pressure stall info (PSI) "some" avg10 gives contention even when utilisation looks low.
        if let Some(text) = std::fs::read_to_string("/proc/pressure/cpu").ok() {
            if let Some(line) = text.lines().find(|l| l.starts_with("some")) {
                if let Some(v) = line
                    .split_whitespace()
                    .find_map(|p| p.strip_prefix("avg10="))
                    .and_then(|v| v.parse::<f32>().ok())
                {
                    st.psi_cpu_avg10 = Some(v);
                }
            }
        }
    }

    st.process_rss_mb = process_rss_mb();
    st.cpu_util_pct = sample_cpu_util_pct();
    st
}

/// Resident set size of the current process in MB.
fn process_rss_mb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024);
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        // `ps -o rss= -p PID` gives RSS in KB on macOS.
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        let kb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some(kb / 1024)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn macos_memory_snapshot() -> (Option<u64>, Option<u64>) {
    // `vm_stat` is always present and gives page counts without unsafe FFI.
    let Ok(out) = std::process::Command::new("vm_stat").output() else {
        return (None, None);
    };
    let s = String::from_utf8_lossy(&out.stdout);
    let page_size: u64 = s
        .lines()
        .find(|l| l.contains("page size of"))
        .and_then(|l| {
            l.split("page size of")
                .nth(1)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or(4096);
    let pages = |name: &str| -> Option<u64> {
        s.lines()
            .find(|l| l.trim_start().starts_with(name))
            .and_then(|l| l.split(':').nth(1))
            .map(|v| v.trim().trim_end_matches('.').parse::<u64>().ok())
            .flatten()
    };
    let free = pages("Pages free");
    let active = pages("Pages active");
    let inactive = pages("Pages inactive");
    let speculative = pages("Pages speculative");
    let purgeable = pages("Pages purgeable");
    let wired = pages("Pages wired down");
    let avail = match (free, inactive, speculative) {
        (Some(f), Some(i), Some(sp)) => {
            Some(((f + i + sp + purgeable.unwrap_or(0)) * page_size) / (1024 * 1024))
        }
        _ => None,
    };
    let _ = active;
    let wired_mb = wired.map(|w| (w * page_size) / (1024 * 1024));
    (avail, wired_mb)
}

#[cfg(not(target_os = "macos"))]
fn macos_memory_snapshot() -> (Option<u64>, Option<u64>) {
    (None, None)
}

/// Sample CPU utilisation using a short poll of system load.
/// Linux: `/proc/stat` jiffies over 100 ms. macOS: falls back to `top -l 2`.
fn sample_cpu_util_pct() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        fn read_total_idle() -> Option<(u64, u64)> {
            let text = std::fs::read_to_string("/proc/stat").ok()?;
            let line = text.lines().next()?;
            let vals: Vec<u64> = line
                .split_whitespace()
                .skip(1)
                .filter_map(|v| v.parse().ok())
                .collect();
            if vals.len() < 4 {
                return None;
            }
            let idle = vals[3] + vals.get(4).copied().unwrap_or(0);
            let total: u64 = vals.iter().sum();
            Some((total, idle))
        }
        let (t0, i0) = read_total_idle()?;
        std::thread::sleep(std::time::Duration::from_millis(120));
        let (t1, i1) = read_total_idle()?;
        let dt = t1.saturating_sub(t0);
        let di = i1.saturating_sub(i0);
        if dt == 0 {
            return Some(0.0);
        }
        Some((100.0 * (1.0 - di as f32 / dt as f32)).clamp(0.0, 100.0))
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("top")
            .args(["-l", "2", "-n", "10", "-stats", "pid,cpu"])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&out.stdout);
        // Second sample: parse the "CPU usage: X% user, Y% sys, Z% idle" line.
        let mut last_idle = None;
        let mut last_user = 0.0f32;
        let mut last_sys = 0.0f32;
        for line in s.lines() {
            if let Some(rest) = line.trim().strip_prefix("CPU usage:") {
                let fields: Vec<&str> = rest.split(',').collect();
                for f in fields {
                    let f = f.trim();
                    if let Some(v) = f.strip_suffix("% idle") {
                        last_idle = v.trim().parse::<f32>().ok();
                    } else if let Some(v) = f.strip_suffix("% user") {
                        last_user = v.trim().parse::<f32>().unwrap_or(0.0);
                    } else if let Some(v) = f.strip_suffix("% sys") {
                        last_sys = v.trim().parse::<f32>().unwrap_or(0.0);
                    }
                }
            }
        }
        let idle = last_idle?;
        Some(
            (last_user + last_sys + (100.0 - last_user - last_sys - idle).max(0.0))
                .clamp(0.0, 100.0),
        )
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

fn integrator_name(integrator: &crate::engine::md_core::Integrator) -> String {
    use crate::engine::md_core::Integrator;
    match integrator {
        Integrator::Leapfrog { .. } => "leapfrog".to_string(),
        Integrator::VerletVelocity { .. } => "verlet_velocity".to_string(),
        Integrator::LangevinMiddle { gamma } => format!("langevin_middle (gamma={gamma})"),
    }
}

/// Snapshot the system / run parameters of `engine` before profiling.
pub fn capture_system_params(
    engine: &SpiceEngine,
    _args: &crate::profiler::MdProfilerArgs,
) -> SystemParams {
    use crate::metrics::{Metric, MetricsOptions};
    let s = &engine.state;
    let data = engine.read_metrics(
        &[
            Metric::Density,
            Metric::NetChargeE,
            Metric::EffectiveIonicStrengthM,
        ],
        Some(&MetricsOptions::default()),
    );
    let ext = s.cell.extent;
    let volume = (ext.x * ext.y * ext.z) as f32;
    let solute_atoms: usize = engine
        .topology
        .residues
        .iter()
        .map(|r| r.atom_indices.len())
        .sum();
    let ions = s.atoms.len().saturating_sub(solute_atoms);
    SystemParams {
        atoms: s.atoms.len(),
        waters: s.water.len(),
        ions,
        residues: engine.topology.residues.len(),
        solute_atoms,
        chains: engine
            .topology
            .residues
            .iter()
            .map(|r| r.chain_id.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        box_extent_a: [ext.x, ext.y, ext.z],
        box_volume_a3: volume,
        density_amu_a3: data.density,
        net_charge_e: data.net_charge_e,
        ionic_strength_m: data.effective_ionic_strength_m,
        temperature_target_k: s.cfg.temp_target,
        pressure_target_bar: s
            .cfg
            .barostat_cfg
            .as_ref()
            .map(|b| b.pressure_target as f32),
        dt_ps: engine.dt_ps,
        integrator: integrator_name(&s.cfg.integrator),
        thermostat: match &s.cfg.integrator {
            crate::engine::md_core::Integrator::LangevinMiddle { gamma } => {
                format!("langevin (gamma={gamma} /ps)")
            }
            crate::engine::md_core::Integrator::VerletVelocity { thermostat } => match thermostat {
                Some(tau) => format!("berendsen-style velocity verlet (tau={tau} ps)"),
                None => "none (NVE)".to_string(),
            },
            crate::engine::md_core::Integrator::Leapfrog { thermostat } => match thermostat {
                Some(tau) => format!("leapfrog with thermostat (tau={tau} ps)"),
                None => "none (NVE)".to_string(),
            },
        },
        hydrogen_constraint: format!("{:?}", s.cfg.hydrogen_constraint),
        force_field: engine.force_field.name().to_string(),
        content: format!("{:?}", engine.computation_content),
        neighbor_skin_a: s.cfg.neighbor_skin,
        coulomb_cutoff_a: s.cfg.coulomb_cutoff,
        lj_cutoff_a: s.cfg.lj_cutoff,
        spme_mesh_spacing_a: s.cfg.spme_mesh_spacing,
        spme_alpha_per_a: s.cfg.spme_alpha,
        trajectory_enabled: engine.is_trajectory_enabled(),
        ph: engine.env.ph,
    }
}
