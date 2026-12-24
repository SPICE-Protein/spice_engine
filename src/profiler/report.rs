//! Human-readable rendering of an [`MdProfilerReport`].
//!
//! `to_lines` returns the machine-friendly `key=value` lines (stable contract
//! for scripts / tests); `to_text` is the pretty report shown by `profiler md`
//! in the TUI / REPL / headless CLI: machine platform, pre-run host state,
//! system parameters, usage, production timing, phase split bar chart, step
//! classes, and (optional) sweeps. Plain ASCII, no terminal width assumptions.

use super::context::{HostState, MachineInfo, RunSettings, SystemParams};
use super::md::{MdProfilerReport, PhaseSample};

const WIDTH: usize = 78;

fn rule(ch: char) -> String {
    ch.to_string().repeat(WIDTH)
}

fn section(title: &str) -> String {
    let label = format!("── {title} ");
    let fill = WIDTH.saturating_sub(label.chars().count());
    format!("{label}{}", "─".repeat(fill))
}

fn kv_line(key: &str, value: &str) -> String {
    format!("  {key:<22}{value}")
}

fn fmt_mb(v: u64) -> String {
    if v >= 1024 {
        format!("{:.1} GB", v as f64 / 1024.0)
    } else {
        format!("{v} MB")
    }
}

fn human_time(unix: u64) -> String {
    // Local time is not available without a tz crate; print UTC + epoch offset.
    let secs = unix % 86_400;
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    let days = unix / 86_400;
    format!("{days}d {h:02}:{m:02}:{s:02} UTC (epoch {unix})")
}

fn render_usage(r: &MdProfilerReport) -> Vec<String> {
    let mut out = vec![section("Usage")];
    let line = r
        .settings
        .as_ref()
        .map(|s| s.usage_line())
        .unwrap_or_else(|| {
            format!(
                "profiler md steps={} warmup={} temp={}",
                r.steps, r.warmup, r.temp_k
            )
        });
    out.push(format!("  command     {line}"));
    out.push(
        "  full usage  profiler md [steps=500] [warmup=50] [temp=310] [pme_cache=false]"
            .to_string(),
    );
    out.push("              [sweep=none|skin|pme|all] [structure=path.cif]".to_string());
    out.push(
        "              [skin=1,2,3,4] [pme=1.25:0.22,1.0:0.26] [sweep_steps=<steps>]".to_string(),
    );
    out.push(
        "  notes       profiler md profiles the loaded state in place and advances it by"
            .to_string(),
    );
    out.push(
        "              warmup + steps; sweeps build throw-away systems from the structure."
            .to_string(),
    );
    out.push("              alias: profile md; help profiler".to_string());
    out
}

fn render_machine(m: &MachineInfo) -> Vec<String> {
    let mut out = vec![section("Machine / platform")];
    out.push(kv_line(
        "os",
        &format!("{}  {}  ({} {})", m.os, m.arch, m.target, m.pointer_bits),
    ));
    let mut cpu = m.cpu_model.clone();
    if let Some(p) = m.cpu_cores_physical {
        cpu.push_str(&format!(
            "  [{} physical / {} logical cores]",
            p, m.cpu_cores_logical
        ));
    } else {
        cpu.push_str(&format!("  [{} logical cores]", m.cpu_cores_logical));
    }
    if let Some(f) = m.cpu_freq_mhz {
        cpu.push_str(&format!("  @ {f} MHz"));
    }
    out.push(kv_line("cpu", &cpu));
    out.push(kv_line(
        "memory",
        &format!("{} total", fmt_mb(m.memory_total_mb)),
    ));
    out.push(kv_line(
        "build",
        &format!(
            "{} profile, {}  (simd: {}, rayon threads: {}, pointer: {}-bit)",
            m.build_profile, m.engine_version, m.simd, m.rayon_threads, m.pointer_bits
        ),
    ));
    out.push(kv_line(
        "device",
        &format!("{} (computation backend)", m.device),
    ));
    out
}

fn render_host(h: &HostState) -> Vec<String> {
    let mut out = vec![section("Host state before run")];
    let load = match (h.load_1m, h.load_5m, h.load_15m) {
        (Some(a), Some(b), Some(c)) => format!("{a:.2}  {b:.2}  {c:.2}   (1m / 5m / 15m)"),
        _ => "n/a".to_string(),
    };
    out.push(kv_line("load average", &load));
    let mut mem = match (h.mem_available_mb, h.mem_used_mb) {
        (Some(a), Some(u)) => format!("{} available, {} in use", fmt_mb(a), fmt_mb(u)),
        (Some(a), None) => format!("{} available", fmt_mb(a)),
        _ => "n/a".to_string(),
    };
    if let Some(s) = h.swap_used_mb {
        if s == 0 {
            mem.push_str(", swap unused");
        } else {
            mem.push_str(&format!(", swap {} used", fmt_mb(s)));
            if let Some(t) = h.swap_total_mb {
                mem.push_str(&format!(" / {}", fmt_mb(t)));
            }
        }
    } else if let Some(t) = h.swap_total_mb {
        mem.push_str(&format!(", swap {} total", fmt_mb(t)));
    }
    out.push(kv_line("memory", &mem));
    if let Some(u) = h.cpu_util_pct {
        let mut s = format!("{u:.1}%  (sampled over ~100 ms)");
        if let Some(psi) = h.psi_cpu_avg10 {
            s.push_str(&format!(", PSI CPU some avg10={psi:.1}%"));
        }
        out.push(kv_line("cpu utilisation", &s));
    }
    if let Some(rss) = h.process_rss_mb {
        out.push(kv_line("process RSS", &fmt_mb(rss)));
    }
    if let Some(t) = &h.thermal_state {
        out.push(kv_line("thermal state", t));
    }
    out.push(kv_line("captured", &human_time(h.captured_unix)));
    out
}

fn render_system(s: &SystemParams) -> Vec<String> {
    let mut out = vec![section("System parameters")];
    out.push(kv_line(
        "structure",
        &format!(
            "{} residues, {} chains, {} solute atoms, {} waters, {} ions",
            s.residues, s.chains, s.solute_atoms, s.waters, s.ions
        ),
    ));
    let mut box_line = format!(
        "[{:.2}, {:.2}, {:.2}] Å   V = {:.1} Å³",
        s.box_extent_a[0], s.box_extent_a[1], s.box_extent_a[2], s.box_volume_a3
    );
    if let Some(d) = s.density_amu_a3 {
        box_line.push_str(&format!("   ρ = {d:.4} amu/Å³"));
    }
    out.push(kv_line("box", &box_line));
    let mut q = Vec::new();
    if let Some(n) = s.net_charge_e {
        q.push(format!("net charge {n:+.1} e"));
    }
    if let Some(i) = s.ionic_strength_m {
        q.push(format!("effective ionic strength {i:.3} M"));
    }
    if !q.is_empty() {
        out.push(kv_line("electrostatics", &q.join(", ")));
    }
    out.push(kv_line(
        "thermo",
        &format!(
            "T target {} K, P target {}, dt {} ps, integrator {}, thermostat {}",
            s.temperature_target_k,
            s.pressure_target_bar
                .map(|p| format!("{p} bar"))
                .unwrap_or_else(|| "none (NVT)".to_string()),
            s.dt_ps,
            s.integrator,
            s.thermostat
        ),
    ));
    out.push(kv_line(
        "force field",
        &format!(
            "{}, {}, hydrogen constraint {}, pH {:.1}",
            s.force_field, s.content, s.hydrogen_constraint, s.ph
        ),
    ));
    out.push(kv_line(
        "cutoffs / PME",
        &format!(
            "skin {} Å, Coulomb {} Å, LJ {} Å, SPME spacing {} Å, α {} Å⁻¹",
            s.neighbor_skin_a,
            s.coulomb_cutoff_a,
            s.lj_cutoff_a,
            s.spme_mesh_spacing_a,
            s.spme_alpha_per_a
        ),
    ));
    out.push(kv_line(
        "trajectory",
        &format!(
            "{}",
            if s.trajectory_enabled {
                "enabled"
            } else {
                "disabled"
            }
        ),
    ));
    out
}

fn render_timing(r: &MdProfilerReport) -> Vec<String> {
    let mut out = vec![section("Production timing (per step, after warm-up)")];
    out.push(kv_line(
        "steps",
        &format!(
            "{} measured, {} warm-up, {} K, total {:.3} s",
            r.steps,
            r.warmup,
            r.temp_k,
            r.wall_mean_ms * r.steps as f64 / 1000.0
        ),
    ));
    out.push(kv_line(
        "wall mean",
        &format!(
            "{:.3} ms   (min {:.3}, max {:.3})",
            r.wall_mean_ms, r.wall_min_ms, r.wall_max_ms
        ),
    ));
    out.push(kv_line(
        "percentiles",
        &format!(
            "p50 {:.3} ms   p95 {:.3} ms   p99 {:.3} ms",
            r.wall_p50_ms, r.wall_p95_ms, r.wall_p99_ms
        ),
    ));
    if r.phase_samples > 0 {
        let dt_fs = r
            .system
            .as_ref()
            .map(|s| s.dt_ps as f64 * 1000.0)
            .unwrap_or(2.0);
        let steps_per_s = 1000.0 / r.wall_mean_ms.max(1e-9);
        let ns_per_day = steps_per_s * dt_fs * 1e-6 * 86_400.0;
        out.push(kv_line(
            "throughput",
            &format!("{steps_per_s:.1} steps/s   {ns_per_day:.2} ns/day (at dt={dt_fs:.1} fs)"),
        ));
    }
    if let Some(ref reason) = r.crashed {
        out.push(format!("  CRASHED     {reason}"));
    }
    out
}

fn render_phases(r: &MdProfilerReport) -> Vec<String> {
    let p: &PhaseSample = &r.phase;
    let mut out = vec![section("Engine phase split (mean µs/step)")];
    let rows: Vec<(&str, f64)> = vec![
        ("bonded", p.bonded as f64),
        ("nonbonded short", p.nonbonded_short as f64),
        ("Ewald long (PME)", p.ewald_long as f64),
        (
            "neighbor check",
            p.neighbor_all.saturating_sub(p.neighbor_rebuild) as f64,
        ),
        ("neighbor rebuild", p.neighbor_rebuild as f64),
        ("integration", p.integration as f64),
        ("ambient", p.ambient as f64),
        ("thermostat", p.thermostat as f64),
        ("barostat", p.barostat as f64),
        ("snapshot", p.snapshot as f64),
        ("other (residual)", p.other.max(0) as f64),
    ];
    let total = (p.total.max(0) as f64).max(1.0);
    let max = rows.iter().map(|(_, v)| *v).fold(0.0f64, f64::max).max(1.0);
    let bar_w = 24usize;
    for (name, v) in &rows {
        let n = ((v / max) * bar_w as f64).round() as usize;
        let bar = "#".repeat(n.min(bar_w));
        out.push(format!(
            "  {name:<18} {v:>9.0} µs  {:>5.1}%  {bar}",
            100.0 * v / total
        ));
    }
    out.push(format!("  {:<18} {:>9} µs  total", "sum", p.total));
    if p.kinetic > 0 || p.water_settle > 0 {
        out.push(format!(
            "  (kinetic {} µs, water_settle {} µs — inside integration)",
            p.kinetic, p.water_settle
        ));
    }
    out
}

fn render_classes(r: &MdProfilerReport) -> Vec<String> {
    let mut out = vec![section("Step classes")];
    if r.classes.is_empty() {
        out.push("  (no samples)".to_string());
        return out;
    }
    out.push(
        "  kind          count   mean ms   max ms   share   virial (b/s/l/c)            nonfinite"
            .to_string(),
    );
    let total = r.steps.max(1) as f64;
    for c in &r.classes {
        out.push(format!(
            "  {:<12} {:>6} {:>9.3} {:>9.3} {:>6.1}%   {:>9.1}/{:>9.1}/{:>8.1}/{:>10.1}  {}",
            c.kind,
            c.count,
            c.mean_ms,
            c.max_ms,
            100.0 * c.count as f64 / total,
            c.virial_bonded,
            c.virial_short,
            c.virial_long,
            c.virial_constraints,
            c.virial_nonfinite
        ));
    }
    out.push(format!(
        "  step_class_counts ordinary={} pme={} rebuild={} pme_rebuild={}",
        r.ordinary_steps, r.pme_steps, r.rebuild_steps, r.pme_rebuild_steps
    ));
    out.push(format!(
        "  neighbor_rebuild_count={}  pme_ratio={:.3} (Ewald share of measured time)  virial_nonfinite_steps={}",
        r.neighbor_rebuild_count, r.pme_ratio, r.virial_nonfinite_steps
    ));
    out
}

fn render_layout(r: &MdProfilerReport) -> Vec<String> {
    let mut out = vec![section("Pair-stream layout")];
    out.push(kv_line(
        "atoms / waters",
        &format!("{} atoms (solute+ions), {} waters", r.atoms, r.waters),
    ));
    out.push(kv_line("total pairs", &format!("{}", r.total_pairs)));
    out.push(kv_line(
        "pair streams",
        &format!(
            "simd {}  scalar {}  water-simd {}  water-water-simd {}  water-water-scalar-tail {}",
            r.simd_pairs,
            r.scalar_pairs,
            r.water_simd_pairs,
            r.water_water_simd_pairs,
            r.water_water_tail
        ),
    ));
    let _ = r.water_water_candidates;
    out
}

fn render_sweeps(r: &MdProfilerReport) -> Vec<String> {
    let mut out = Vec::new();
    if !r.skin_sweep.is_empty() {
        out.push(section("Neighbor-skin sweep"));
        out.push("  skin Å   wall mean ms   neighbor_all µs   rebuild µs   rebuilds".to_string());
        for &(skin, wall, nb_all, rebuild, count) in &r.skin_sweep {
            out.push(format!(
                "  {skin:>6.2}   {wall:>12.3}   {nb_all:>15}   {rebuild:>10}   {count:>8}"
            ));
        }
    }
    if !r.pme_sweep.is_empty() {
        out.push(section("PME parameter sweep (mesh spacing Å, alpha Å⁻¹)"));
        out.push(
            "  spacing   alpha   mean ms   Ewald µs   energy kcal/mol   long virial".to_string(),
        );
        for &(spacing, alpha, mean_ms, ewald_us, energy, long_virial) in &r.pme_sweep {
            out.push(format!(
                "  {spacing:>7.2}   {alpha:>5.3}   {mean_ms:>7.3}   {ewald_us:>8}   {energy:>16.3}   {long_virial:>11.3}"
            ));
        }
    }
    if let Some(ref line) = r.pme_cache {
        out.push(section("PME cache regression"));
        out.push(format!("  {line}"));
    }
    out
}

/// Pretty report text (human-facing). Machine-readable `key=value` lines live
/// in [`MdProfilerReport::to_lines`].
pub fn to_text(r: &MdProfilerReport) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(rule('═'));
    lines.push(format!(
        " SPICE Engine · MD profiler  (engine v{}, {} profile, {})",
        r.machine
            .as_ref()
            .map(|m| m.engine_version.as_str())
            .unwrap_or(env!("CARGO_PKG_VERSION")),
        r.machine
            .as_ref()
            .map(|m| m.build_profile.as_str())
            .unwrap_or("?"),
        r.machine.as_ref().map(|m| m.target.as_str()).unwrap_or("?")
    ));
    lines.push(rule('═'));
    if let Some(ref m) = r.machine {
        lines.extend(render_machine(m));
    }
    if let Some(ref h) = r.host {
        lines.push(String::new());
        lines.extend(render_host(h));
    }
    if let Some(ref s) = r.system {
        lines.push(String::new());
        lines.extend(render_system(s));
    }
    lines.push(String::new());
    lines.extend(render_usage(r));
    lines.push(String::new());
    lines.extend(render_timing(r));
    lines.push(String::new());
    lines.extend(render_phases(r));
    lines.push(String::new());
    lines.extend(render_classes(r));
    lines.push(String::new());
    lines.extend(render_layout(r));
    let sweeps = render_sweeps(r);
    if !sweeps.is_empty() {
        lines.push(String::new());
        lines.extend(sweeps);
    }
    lines.push(rule('═'));
    lines.join("\n")
}

/// Machine-readable `key=value` summary lines for programmatic consumers.
pub fn to_kv_lines(r: &MdProfilerReport) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(ref m) = r.machine {
        out.push(format!(
            "machine os={} arch={} target={} build={} engine_version={} cpu_model=\"{}\" cores_physical={} cores_logical={} memory_total_mb={} simd={} device={} rayon_threads={}",
            m.os,
            m.arch,
            m.target,
            m.build_profile,
            m.engine_version,
            m.cpu_model,
            m.cpu_cores_physical
                .map(|v| v.to_string())
                .unwrap_or_else(|| "n/a".into()),
            m.cpu_cores_logical,
            m.memory_total_mb,
            m.simd,
            m.device,
            m.rayon_threads
        ));
    }
    if let Some(ref h) = r.host {
        out.push(format!(
            "host load_1m={} load_5m={} load_15m={} mem_available_mb={} mem_used_mb={} swap_total_mb={} swap_used_mb={} cpu_util_pct={} process_rss_mb={} thermal=\"{}\" captured_unix={}",
            h.load_1m.map(|v| format!("{v:.2}")).unwrap_or_else(|| "n/a".into()),
            h.load_5m.map(|v| format!("{v:.2}")).unwrap_or_else(|| "n/a".into()),
            h.load_15m.map(|v| format!("{v:.2}")).unwrap_or_else(|| "n/a".into()),
            h.mem_available_mb.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into()),
            h.mem_used_mb.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into()),
            h.swap_total_mb.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into()),
            h.swap_used_mb.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into()),
            h.cpu_util_pct.map(|v| format!("{v:.1}")).unwrap_or_else(|| "n/a".into()),
            h.process_rss_mb.map(|v| v.to_string()).unwrap_or_else(|| "n/a".into()),
            h.thermal_state.clone().unwrap_or_default(),
            h.captured_unix,
        ));
    }
    if let Some(ref s) = r.system {
        out.push(format!(
            "system residues={} chains={} solute_atoms={} waters={} ions={} box=\"{}x{}x{}\" volume_a3={:.1} density_amu_a3={} net_charge_e={} ionic_strength_m={} temp_target_k={} pressure_target_bar={} dt_ps={} integrator=\"{}\" force_field={} content={} hydrogen_constraint=\"{}\" skin_a={} coulomb_cutoff_a={} lj_cutoff_a={} spme_spacing_a={} spme_alpha_inv_a={} trajectory={} ph={}",
            s.residues,
            s.chains,
            s.atoms,
            s.waters,
            s.ions,
            s.box_extent_a[0],
            s.box_extent_a[1],
            s.box_extent_a[2],
            s.box_volume_a3,
            s.density_amu_a3.map(|v| format!("{v:.4}")).unwrap_or_else(|| "n/a".into()),
            s.net_charge_e.map(|v| format!("{v:.2}")).unwrap_or_else(|| "n/a".into()),
            s.ionic_strength_m.map(|v| format!("{v:.4}")).unwrap_or_else(|| "n/a".into()),
            s.temperature_target_k,
            s.pressure_target_bar.map(|v| format!("{v}")).unwrap_or_else(|| "none".into()),
            s.dt_ps,
            s.integrator,
            s.force_field,
            s.content,
            s.hydrogen_constraint,
            s.neighbor_skin_a,
            s.coulomb_cutoff_a,
            s.lj_cutoff_a,
            s.spme_mesh_spacing_a,
            s.spme_alpha_per_a,
            if s.trajectory_enabled { "on" } else { "off" },
            s.ph,
        ));
    }
    out
}

/// Compact summary lines (kept for the `benchmark_md` test vocabulary).
pub fn legacy_lines(r: &MdProfilerReport) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!(
        "steps={} warmup={} temp_k={:.2} wall_mean_ms={:.3} wall_p50_ms={:.3} wall_p95_ms={:.3} wall_p99_ms={:.3} wall_min_ms={:.3} wall_max_ms={:.3}",
        r.steps,
        r.warmup,
        r.temp_k,
        r.wall_mean_ms,
        r.wall_p50_ms,
        r.wall_p95_ms,
        r.wall_p99_ms,
        r.wall_min_ms,
        r.wall_max_ms
    ));
    let p = &r.phase;
    out.push(format!(
        "phase_mean_us bonded={} nonbonded_short={} ewald_long={} neighbor_all={} neighbor_rebuild={} integration={} ambient={} kinetic={} water_settle={} thermostat={} barostat={} snapshot={} other={} total={}",
        p.bonded,
        p.nonbonded_short,
        p.ewald_long,
        p.neighbor_all,
        p.neighbor_rebuild,
        p.integration,
        p.ambient,
        p.kinetic,
        p.water_settle,
        p.thermostat,
        p.barostat,
        p.snapshot,
        p.other,
        p.total
    ));
    for c in &r.classes {
        out.push(format!(
            "class kind={} count={} mean_ms={:.3} max_ms={:.3}",
            c.kind, c.count, c.mean_ms, c.max_ms
        ));
    }
    out.push(format!(
        "virial_nonfinite_steps={}",
        r.virial_nonfinite_steps
    ));
    out.push(format!(
        "step_class_counts ordinary={} pme={} rebuild={} pme_rebuild={}",
        r.ordinary_steps, r.pme_steps, r.rebuild_steps, r.pme_rebuild_steps
    ));
    out.push(format!(
        "neighbor_rebuild_count={} pme_ratio={:.3} total_pairs={} simd_pairs={} scalar_pairs={} water_simd_pairs={} water_water_simd_pairs={} water_water_tail={}",
        r.neighbor_rebuild_count,
        r.pme_ratio,
        r.total_pairs,
        r.simd_pairs,
        r.scalar_pairs,
        r.water_simd_pairs,
        r.water_water_simd_pairs,
        r.water_water_tail
    ));
    out
}

/// JSON view of the run context (machine / host / system / settings).
pub fn context_json(r: &MdProfilerReport) -> serde_json::Value {
    use serde_json::json;
    json!({
        "machine": r.machine.as_ref().map(machine_json),
        "host": r.host.as_ref().map(host_json),
        "system": r.system.as_ref().map(system_json),
        "settings": r.settings.as_ref().map(settings_json),
    })
}

fn machine_json(m: &MachineInfo) -> serde_json::Value {
    use serde_json::json;
    json!({
        "os": m.os, "arch": m.arch, "target": m.target,
        "build_profile": m.build_profile, "engine_version": m.engine_version,
        "cpu_model": m.cpu_model, "cpu_cores_physical": m.cpu_cores_physical,
        "cpu_cores_logical": m.cpu_cores_logical, "cpu_freq_mhz": m.cpu_freq_mhz,
        "memory_total_mb": m.memory_total_mb, "simd": m.simd, "device": m.device,
        "rayon_threads": m.rayon_threads, "pointer_bits": m.pointer_bits,
    })
}

fn host_json(h: &HostState) -> serde_json::Value {
    use serde_json::json;
    json!({
        "load_1m": h.load_1m, "load_5m": h.load_5m, "load_15m": h.load_15m,
        "mem_available_mb": h.mem_available_mb, "mem_used_mb": h.mem_used_mb,
        "swap_total_mb": h.swap_total_mb, "swap_used_mb": h.swap_used_mb,
        "cpu_util_pct": h.cpu_util_pct, "process_rss_mb": h.process_rss_mb,
        "thermal_state": h.thermal_state, "psi_cpu_avg10": h.psi_cpu_avg10,
        "captured_unix": h.captured_unix,
    })
}

fn system_json(s: &SystemParams) -> serde_json::Value {
    use serde_json::json;
    json!({
        "residues": s.residues, "chains": s.chains, "atoms": s.atoms,
        "waters": s.waters, "ions": s.ions,
        "box_extent_a": s.box_extent_a, "box_volume_a3": s.box_volume_a3,
        "density_amu_a3": s.density_amu_a3, "net_charge_e": s.net_charge_e,
        "ionic_strength_m": s.ionic_strength_m,
        "temperature_target_k": s.temperature_target_k,
        "pressure_target_bar": s.pressure_target_bar,
        "dt_ps": s.dt_ps, "integrator": s.integrator, "thermostat": s.thermostat,
        "hydrogen_constraint": s.hydrogen_constraint,
        "force_field": s.force_field, "content": s.content,
        "neighbor_skin_a": s.neighbor_skin_a,
        "coulomb_cutoff_a": s.coulomb_cutoff_a, "lj_cutoff_a": s.lj_cutoff_a,
        "spme_mesh_spacing_a": s.spme_mesh_spacing_a,
        "spme_alpha_per_a": s.spme_alpha_per_a,
        "trajectory_enabled": s.trajectory_enabled, "ph": s.ph,
    })
}

fn settings_json(s: &RunSettings) -> serde_json::Value {
    use serde_json::json;
    json!({
        "usage_line": s.usage_line(), "steps": s.steps, "warmup": s.warmup,
        "temp_k": s.temp_k, "sweeps": s.sweeps, "sweep_steps": s.sweep_steps,
        "pme_cache": s.pme_cache, "structure": s.structure,
    })
}
