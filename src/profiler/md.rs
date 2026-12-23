//! Detailed MD step profiler (`profiler md`).
//!
//! This is the engine-side implementation of `tests/benchmark_md.rs`:
//! production-step wall-time distribution (mean / p50 / p95 / p99), the
//! engine's per-phase internal timers (bonded, short-range nonbonded, Ewald
//! long-range, neighbor check/rebuild, integration, thermostat, barostat,
//! snapshots, residual), per-step-class breakdown (`ordinary`, `pme`,
//! `rebuild`, `pme+rebuild`), nonbonded pair-stream layout, virial finiteness,
//! and the optional sweeps (neighbor skin, PME mesh spacing / alpha, PME cache
//! regression).
//!
//! It measures the *current* engine state in place: it does not rebuild or
//! re-solvate the system, and it advances the simulation by the warm-up and
//! production steps it runs (same as `benchmark_md.rs`). For the sweeps that
//! change build-time parameters it builds separate throw-away systems from a
//! structure file.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use bio_files::MmCif;

use crate::builder::{BuildOptions, build_system};
use crate::engine::SpiceEngine;
use crate::engine::md_core::ComputationDevice;
use crate::forcefield::parameters::FfParamSet;

use super::context::{self, HostState, MachineInfo, RunSettings, SystemParams};

/// Arguments for `profiler md [...]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MdProfilerArgs {
    /// Number of measured production steps (after the warm-up).
    pub steps: usize,
    /// Number of warm-up steps excluded from statistics.
    pub warmup: usize,
    /// Temperature (K) used to re-seed velocities after warm-up.
    pub temp_k: f32,
    /// Optional source structure for the sweep sub-profiles
    /// (`sweep=skin|pme|all`). When absent the sweeps use `data/test/2LYZ.cif`
    /// if it exists.
    pub structure: Option<String>,
    /// Neighbor-skin values (Å) for the skin sweep.
    pub skin: Vec<f32>,
    /// `(mesh_spacing_A, alpha_A^-1)` pairs for the PME sweep.
    pub pme: Vec<(f32, f32)>,
    /// Steps per sweep point (after a 3-step warm-up) for the sweep sub-profiles.
    /// `None` = use `steps` (same run length as the production profile).
    pub sweep_steps: Option<usize>,
    /// Skip the sweeps (`sweep=none`). Off by default: `profiler md` runs the
    /// production-step profile *and* the full skin + PME sweeps, like the
    /// original `benchmark_md` suite.
    pub no_sweep: bool,
    /// Only run the PME cache regression (10 steps, asserts every step uses
    /// fresh reciprocal-space forces).
    pub pme_cache: bool,
    /// Accepted for compatibility with future verbosity switches; the
    /// profiler currently always records the full report.
    pub quiet: bool,
    /// Water execution policy for benchmark A/B: auto, on, or off.
    pub water_simd: String,
    /// Water-water accumulator policy: dense or sparse.
    pub water_ww_accumulator: String,
}

impl Default for MdProfilerArgs {
    fn default() -> Self {
        Self {
            steps: 500,
            warmup: 50,
            temp_k: 310.0,
            structure: None,
            skin: vec![1.0, 2.0, 3.0, 4.0],
            pme: vec![(1.25, 0.22), (1.0, 0.26), (0.8, 0.30)],
            sweep_steps: None,
            no_sweep: false,
            pme_cache: false,
            quiet: false,
            water_simd: "auto".into(),
            water_ww_accumulator: "dense".into(),
        }
    }
}

/// One phase-timing sample, in microseconds per step (as computed by
/// `ComputationTime::time_per_step`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhaseSample {
    pub bonded: u32,
    pub nonbonded_short: u32,
    pub ewald_long: u32,
    pub neighbor_all: u32,
    pub neighbor_rebuild: u32,
    pub integration: u32,
    pub ambient: u32,
    pub kinetic: u32,
    pub water_settle: u32,
    pub thermostat: u32,
    pub barostat: u32,
    pub snapshot: u32,
    pub total: u32,
    pub other: i32,
}

/// Per-step-class statistics (for `ordinary` / `pme` / `rebuild` / `pme+rebuild`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepClassSummary {
    pub kind: String,
    pub count: usize,
    pub mean_ms: f64,
    pub max_ms: f64,
    pub virial_bonded: f64,
    pub virial_short: f64,
    pub virial_long: f64,
    pub virial_constraints: f64,
    pub virial_nonfinite: usize,
}

/// Complete MD profiler report. Printed as human-readable log lines and
/// convertible to a JSON value (for the `CommandReport`).
#[derive(Debug, Clone, PartialEq)]
pub struct MdProfilerReport {
    pub build_ms: f64,
    pub steps: usize,
    pub warmup: usize,
    pub temp_k: f32,
    pub wall_mean_ms: f64,
    pub wall_p50_ms: f64,
    pub wall_p95_ms: f64,
    pub wall_p99_ms: f64,
    pub wall_min_ms: f64,
    pub wall_max_ms: f64,
    /// Average of `ComputationTime::time_per_step` across every sampled step.
    pub phase: PhaseSample,
    pub phase_samples: usize,
    pub classes: Vec<StepClassSummary>,
    pub virial_nonfinite_steps: usize,
    pub virial_first: Option<[f64; 4]>,
    pub virial_last: Option<[f64; 4]>,
    pub ordinary_steps: usize,
    pub pme_steps: usize,
    pub rebuild_steps: usize,
    pub pme_rebuild_steps: usize,
    pub neighbor_rebuild_count: usize,
    pub pme_ratio: f64,
    pub atoms: usize,
    pub waters: usize,
    pub total_pairs: usize,
    pub simd_pairs: usize,
    pub scalar_pairs: usize,
    pub water_simd_pairs: usize,
    pub water_water_simd_pairs: usize,
    pub water_water_candidates: usize,
    pub water_water_tail: usize,
    pub crashed: Option<String>,
    /// Optional skin sweep results: `(skin_A, wall_mean_ms, neighbor_all_us, rebuild_us, rebuild_count)`
    pub skin_sweep: Vec<(f32, f64, u32, u32, u16)>,
    /// Optional PME sweep results: `(spacing_A, alpha, wall_mean_ms, ewald_us, energy_kcal, long_virial)`
    pub pme_sweep: Vec<(f32, f32, f64, u32, f64, f64)>,
    /// Optional PME cache regression lines.
    pub pme_cache: Option<String>,
    /// Host / build identity captured before the profile.
    pub machine: Option<MachineInfo>,
    /// Point-in-time host load captured before the profile (None = not captured).
    pub host: Option<HostState>,
    /// System + run parameters captured before the profile.
    pub system: Option<SystemParams>,
    /// Settings that produced this report (for the usage line).
    pub settings: Option<RunSettings>,
}

impl MdProfilerReport {
    /// Format the report as log lines (same field vocabulary as
    /// `tests/benchmark_md.rs --nocapture`).
    pub fn to_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        out.push("=== md profiler ===".to_string());
        out.extend(super::report::to_kv_lines(self));
        out.push(format!("build_ms={:.3}", self.build_ms));
        out.extend(super::report::legacy_lines(self));
        if let Some(ref reason) = self.crashed {
            out.push(format!("CRASHED: {reason}"));
        }
        let p = &self.phase;
        out.push(format!(
            "phase_mean_us bonded={} nonbonded_short={} ewald_long={} neighbor_all={} neighbor_rebuild={} integration={} ambient={} kinetic={} water_settle={} thermostat={} barostat={} snapshot={} other={} total={} samples={}",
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
            p.total,
            self.phase_samples
        ));
        for c in &self.classes {
            out.push(format!(
                "class kind={} count={} mean_ms={:.3} max_ms={:.3}",
                c.kind, c.count, c.mean_ms, c.max_ms
            ));
        }
        out.push(format!(
            "virial_nonfinite_steps={}",
            self.virial_nonfinite_steps
        ));
        out.push(format!(
            "virial_first={:?} virial_last={:?}",
            self.virial_first, self.virial_last
        ));
        for c in &self.classes {
            out.push(format!(
                "class_virial kind={} mean={{bonded:{:.3},short:{:.3},long:{:.3},constraints:{:.3}}} nonfinite={}",
                c.kind,
                c.virial_bonded,
                c.virial_short,
                c.virial_long,
                c.virial_constraints,
                c.virial_nonfinite
            ));
        }
        out.push(format!(
            "step_class_counts ordinary={} pme={} rebuild={} pme_rebuild={}",
            self.ordinary_steps, self.pme_steps, self.rebuild_steps, self.pme_rebuild_steps
        ));
        out.push(format!(
            "neighbor_rebuild_count={} pme_ratio={:.3} simd_pairs={} scalar_pairs={} water_simd_pairs={} water_water_simd_pairs={} water_water_candidates={} water_water_tail={} total_pairs={}",
            self.neighbor_rebuild_count,
            self.pme_ratio,
            self.simd_pairs,
            self.scalar_pairs,
            self.water_simd_pairs,
            self.water_water_simd_pairs,
            self.water_water_candidates,
            self.water_water_tail,
            self.total_pairs
        ));
        out.push(format!(
            "layout atoms={} water={} pairs={} simd_pairs={} scalar_pairs={} water_simd_pairs={} water_water_simd_pairs={} water_water_candidates={} water_water_tail={}",
            self.atoms,
            self.waters,
            self.total_pairs,
            self.simd_pairs,
            self.scalar_pairs,
            self.water_simd_pairs,
            self.water_water_simd_pairs,
            self.water_water_candidates,
            self.water_water_tail
        ));
        if !self.skin_sweep.is_empty() {
            out.push("=== neighbor skin sweep ===".to_string());
            for &(skin, wall, nb_all, rebuild, count) in &self.skin_sweep {
                out.push(format!(
                    "skin_A={skin:.2} wall_mean_ms={wall:.3} neighbor_all_us={nb_all} rebuild_us={rebuild} rebuild_count={count}"
                ));
            }
        }
        if !self.pme_sweep.is_empty() {
            out.push("=== PME parameter sweep (mesh_spacing_A, alpha_A^-1) ===".to_string());
            for &(spacing, alpha, mean_ms, ewald_us, energy, long_virial) in &self.pme_sweep {
                out.push(format!(
                    "spacing_A={spacing:.2} alpha_A^-1={alpha:.3} mean_ms={mean_ms:.3} ewald_mean_us={ewald_us} energy_mean_kcal={energy:.3} long_virial_mean={long_virial:.3}"
                ));
            }
        }
        if let Some(ref line) = self.pme_cache {
            out.push(line.clone());
        }
        out
    }

    /// Pretty human-facing report (sections for machine, pre-run host state,
    /// system parameters, usage, timing, phase chart, step classes, layout).
    pub fn to_text(&self) -> String {
        super::report::to_text(self)
    }

    /// Machine-readable `key=value` context lines (machine, host, system).
    pub fn to_kv_lines(&self) -> Vec<String> {
        super::report::to_kv_lines(self)
    }

    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        json!({
            "build_ms": self.build_ms,
            "steps": self.steps,
            "warmup": self.warmup,
            "temp_k": self.temp_k,
            "wall_mean_ms": self.wall_mean_ms,
            "wall_p50_ms": self.wall_p50_ms,
            "wall_p95_ms": self.wall_p95_ms,
            "wall_p99_ms": self.wall_p99_ms,
            "wall_min_ms": self.wall_min_ms,
            "wall_max_ms": self.wall_max_ms,
            "phase_mean_us": {
                "bonded": self.phase.bonded,
                "nonbonded_short": self.phase.nonbonded_short,
                "ewald_long": self.phase.ewald_long,
                "neighbor_all": self.phase.neighbor_all,
                "neighbor_rebuild": self.phase.neighbor_rebuild,
                "integration": self.phase.integration,
                "ambient": self.phase.ambient,
                "kinetic": self.phase.kinetic,
                "water_settle": self.phase.water_settle,
                "thermostat": self.phase.thermostat,
                "barostat": self.phase.barostat,
                "snapshot": self.phase.snapshot,
                "other": self.phase.other,
                "total": self.phase.total,
            },
            "classes": self.classes.iter().map(|c| json!({
                "kind": c.kind,
                "count": c.count,
                "mean_ms": c.mean_ms,
                "max_ms": c.max_ms,
                "virial": [c.virial_bonded, c.virial_short, c.virial_long, c.virial_constraints],
                "virial_nonfinite": c.virial_nonfinite,
            })).collect::<Vec<_>>(),
            "virial_nonfinite_steps": self.virial_nonfinite_steps,
            "virial_first": self.virial_first,
            "virial_last": self.virial_last,
            "step_class_counts": {
                "ordinary": self.ordinary_steps,
                "pme": self.pme_steps,
                "rebuild": self.rebuild_steps,
                "pme_rebuild": self.pme_rebuild_steps,
            },
            "neighbor_rebuild_count": self.neighbor_rebuild_count,
            "pme_ratio": self.pme_ratio,
            "atoms": self.atoms,
            "waters": self.waters,
            "total_pairs": self.total_pairs,
            "simd_pairs": self.simd_pairs,
            "scalar_pairs": self.scalar_pairs,
            "water_simd_pairs": self.water_simd_pairs,
            "water_water_simd_pairs": self.water_water_simd_pairs,
            "water_water_candidates": self.water_water_candidates,
            "water_water_tail": self.water_water_tail,
            "crashed": self.crashed,
            "skin_sweep": self.skin_sweep.iter().map(|&(s, w, n, r, c)| json!({"skin_A": s, "wall_mean_ms": w, "neighbor_all_us": n, "rebuild_us": r, "rebuild_count": c})).collect::<Vec<_>>(),
            "pme_sweep": self.pme_sweep.iter().map(|&(s, a, m, e, en, v)| json!({"spacing_A": s, "alpha_A_inv": a, "mean_ms": m, "ewald_mean_us": e, "energy_mean_kcal": en, "long_virial_mean": v})).collect::<Vec<_>>(),
            "pme_cache": self.pme_cache,
            "context": super::report::context_json(self),
        })
    }
}

fn empty_report(args: &MdProfilerArgs, engine: &SpiceEngine, build_ms: f64) -> MdProfilerReport {
    let s = &engine.state;
    MdProfilerReport {
        build_ms,
        steps: args.steps,
        warmup: args.warmup,
        temp_k: args.temp_k,
        wall_mean_ms: 0.0,
        wall_p50_ms: 0.0,
        wall_p95_ms: 0.0,
        wall_p99_ms: 0.0,
        wall_min_ms: 0.0,
        wall_max_ms: 0.0,
        phase: PhaseSample::default(),
        phase_samples: 0,
        classes: Vec::new(),
        virial_nonfinite_steps: 0,
        virial_first: None,
        virial_last: None,
        ordinary_steps: 0,
        pme_steps: 0,
        rebuild_steps: 0,
        pme_rebuild_steps: 0,
        neighbor_rebuild_count: 0,
        pme_ratio: 0.0,
        atoms: s.atoms.len(),
        waters: s.water.len(),
        total_pairs: s.nb_pair_count(),
        simd_pairs: s.simd_pair_count(),
        scalar_pairs: s.scalar_pair_count(),
        water_simd_pairs: s.water_simd_pair_count(),
        water_water_simd_pairs: s.water_water_simd_pair_count(),
        water_water_candidates: s.water_water_candidate_count(),
        water_water_tail: s.water_water_scalar_tail_count(),
        crashed: None,
        skin_sweep: Vec::new(),
        pme_sweep: Vec::new(),
        pme_cache: None,
        machine: None,
        host: None,
        system: None,
        settings: None,
    }
}

/// Profile an already-built engine in place. Advances the engine by
/// `warmup + steps` steps (and re-seeds velocities at `temp_k` after the
/// warm-up, exactly like `benchmark_md.rs`).
pub fn run_md_profiler_engine(
    engine: &mut SpiceEngine,
    args: &MdProfilerArgs,
) -> MdProfilerReport {
    let mut report = empty_report(args, engine, 0.0);
    // Capture the run context BEFORE anything moves: host load moves during a
    // profile, and the system parameters (step, box, energies) advance with it.
    report.machine = Some(context::detect_machine(engine));
    report.host = Some(context::capture_host_state());
    report.system = Some(context::capture_system_params(engine, args));
    report.settings = Some(RunSettings {
        steps: args.steps,
        warmup: args.warmup,
        temp_k: args.temp_k,
        sweeps: if args.no_sweep {
            Vec::new()
        } else {
            let mut v = Vec::new();
            if !args.skin.is_empty() {
                v.push("skin".to_string());
            }
            if !args.pme.is_empty() {
                v.push("pme".to_string());
            }
            v
        },
        sweep_steps: args.sweep_steps.unwrap_or(args.steps).max(1),
        pme_cache: args.pme_cache,
        structure: args.structure.clone(),
    });
    // Phase timers normally sample every COMPUTATION_TIME_RATIO (20) steps;
    // for the duration of the profile accumulate them on every step so short
    // runs still get an honest per-phase split. Restored on exit.
    let prev_dense = engine.state.cfg.overrides.dense_phase_timing;
    engine.state.cfg.overrides.dense_phase_timing = true;
    struct DenseGuard<'a> {
        engine: &'a mut SpiceEngine,
        prev: bool,
    }
    impl Drop for DenseGuard<'_> {
        fn drop(&mut self) {
            self.engine.state.cfg.overrides.dense_phase_timing = self.prev;
        }
    }
    let dense_guard = DenseGuard {
        engine,
        prev: prev_dense,
    };
    let engine: &mut SpiceEngine = &mut *dense_guard.engine;

    for i in 0..args.warmup {
        let result = engine.step(None);
        if result.crashed {
            report.crashed = Some(format!(
                "warm-up crashed at step {}: {}",
                result.step_count,
                result.crash_reason.as_deref().unwrap_or("unknown")
            ));
            return report;
        }
        let _ = i;
    }
    engine.state.computation_time = Default::default();
    engine
        .state
        .initialize_velocities(args.temp_k, true);

    let steps = args.steps.max(1);
    let mut wall_ms = Vec::with_capacity(steps);
    let mut kind_times = BTreeMap::<String, Vec<f64>>::new();
    let mut kind_virial = BTreeMap::<String, [f64; 4]>::new();
    let mut kind_virial_nonfinite = BTreeMap::<String, usize>::new();

    for _ in 0..steps {
        let start = Instant::now();
        let result = engine.step(None);
        let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
        if result.crashed {
            report.crashed = Some(format!(
                "production crashed at step {}: {}",
                result.step_count,
                result.crash_reason.as_deref().unwrap_or("unknown")
            ));
            break;
        }
        wall_ms.push(elapsed);
        let kind = engine.state.step_kind().to_string();
        kind_times.entry(kind.clone()).or_default().push(elapsed);
        match kind.as_str() {
            "ordinary" => report.ordinary_steps += 1,
            "pme" => report.pme_steps += 1,
            "rebuild" => report.rebuild_steps += 1,
            "pme+rebuild" => report.pme_rebuild_steps += 1,
            _ => {}
        }
        let (vb, vs, vl, vc) = engine.state.virial_components();
        let virials = [vb, vs, vl, vc];
        if !virials.iter().all(|v| v.is_finite()) {
            report.virial_nonfinite_steps += 1;
            *kind_virial_nonfinite.entry(kind.clone()).or_default() += 1;
        }
        if report.virial_first.is_none() {
            report.virial_first = Some(virials);
        }
        report.virial_last = Some(virials);
        let sums = kind_virial.entry(kind).or_default();
        for (sum, value) in sums.iter_mut().zip(virials) {
            if value.is_finite() {
                *sum += value;
            }
        }

    }

    let n = wall_ms.len();
    if n > 0 {
        wall_ms.sort_by(f64::total_cmp);
        let sum: f64 = wall_ms.iter().sum();
        let pct = |p: f64| -> f64 {
            let index = ((n - 1) as f64 * p).round() as usize;
            wall_ms[index]
        };
        report.wall_mean_ms = sum / n as f64;
        report.wall_p50_ms = pct(0.50);
        report.wall_p95_ms = pct(0.95);
        report.wall_p99_ms = pct(0.99);
        report.wall_min_ms = wall_ms[0];
        report.wall_max_ms = wall_ms[n - 1];
    }
    report.steps = n;
    if n > 0 {
        let t = &engine.state.computation_time;
        let inv = 1.0 / n as f64;
        // Same semantics as `ComputationTimeSums::time_per_step(n)`: raw sums
        // divided by the step count (not the engine's `step_count`, which
        // includes warm-up / earlier simulation history).
        let us = |v: u64| (v as f64 * inv).round() as u32;
        let bonded = us(t.bonded_sum);
        let nonbonded_short = us(t.non_bonded_short_range_sum);
        let ewald_long = us(t.ewald_long_range_sum);
        let neighbor_all = us(t.neighbor_all_sum);
        let neighbor_rebuild = us(t.neighbor_rebuild_sum);
        let integration = us(t.integration_sum);
        let ambient = us(t.ambient_sum);
        let kinetic = us(t.kinetic_sum);
        let water_settle = us(t.water_settle_sum);
        let thermostat = us(t.thermostat_sum);
        let barostat = us(t.barostat_sum);
        let snapshot = us(t.snapshot_sum);
        let total = us(t.total);
        let other = total as i32
            - (bonded
                + nonbonded_short
                + ewald_long
                + neighbor_all
                + integration
                + ambient
                + snapshot) as i32;
        report.phase = PhaseSample {
            bonded,
            nonbonded_short,
            ewald_long,
            neighbor_all,
            neighbor_rebuild,
            integration,
            ambient,
            kinetic,
            water_settle,
            thermostat,
            barostat,
            snapshot,
            total,
            other,
        };
        report.phase_samples = n;
    }

    for (kind, samples) in &kind_times {
        let count = samples.len();
        let mean = samples.iter().sum::<f64>() / count as f64;
        let max = samples.iter().copied().fold(0.0, f64::max);
        let sums = kind_virial.get(kind).copied().unwrap_or_default();
        report.classes.push(StepClassSummary {
            kind: kind.clone(),
            count,
            mean_ms: mean,
            max_ms: max,
            virial_bonded: sums[0] / count as f64,
            virial_short: sums[1] / count as f64,
            virial_long: sums[2] / count as f64,
            virial_constraints: sums[3] / count as f64,
            virial_nonfinite: kind_virial_nonfinite.get(kind).copied().unwrap_or(0),
        });
    }

    let s = &engine.state;
    report.neighbor_rebuild_count = s.computation_time.neighbor_rebuild_count as usize;
    report.pme_ratio = s.computation_time.ewald_long_range_sum as f64
        / s.computation_time.total.max(1) as f64;
    report.atoms = s.atoms.len();
    report.waters = s.water.len();
    report.total_pairs = s.nb_pair_count();
    report.simd_pairs = s.simd_pair_count();
    report.scalar_pairs = s.scalar_pair_count();
    report.water_simd_pairs = s.water_simd_pair_count();
    report.water_water_simd_pairs = s.water_water_simd_pair_count();
    report.water_water_candidates = s.water_water_candidate_count();
    report.water_water_tail = s.water_water_scalar_tail_count();
    report
}

/// PME cache regression probe: run `steps` steps and verify every measured
/// step produced fresh reciprocal-space forces (finite energy and long-range
/// virial, PME used on every step, bounded rebuild count).
pub fn run_pme_cache_probe(engine: &mut SpiceEngine, steps: usize) -> Result<String, String> {
    // The engine only fills `ewald_long_range_sum` when its timing sample
    // lands (every COMPUTATION_TIME_RATIO steps); accumulate on every step
    // while the probe runs so `ewald_us` is meaningful for any step count.
    let prev_dense = engine.state.cfg.overrides.dense_phase_timing;
    engine.state.cfg.overrides.dense_phase_timing = true;
    struct DenseGuard<'a> {
        engine: &'a mut SpiceEngine,
        prev: bool,
    }
    impl Drop for DenseGuard<'_> {
        fn drop(&mut self) {
            self.engine.state.cfg.overrides.dense_phase_timing = self.prev;
        }
    }
    let guard = DenseGuard {
        engine,
        prev: prev_dense,
    };
    let engine: &mut SpiceEngine = &mut *guard.engine;
    for _ in 0..3 {
        let r = engine.step(None);
        if r.crashed {
            return Err(format!(
                "PME cache probe warm-up crashed at step {}",
                r.step_count
            ));
        }
    }
    engine.state.computation_time = Default::default();
    let mut pme_steps = 0usize;
    for _ in 0..steps.max(1) {
        let result = engine.step(None);
        if result.crashed {
            return Err("PME cache probe crashed".into());
        }
        if !result.u_t_kcal.is_finite() {
            return Err(format!(
                "non-finite energy at step {}",
                result.step_count
            ));
        }
        if !engine.state.virial_components().2.is_finite() {
            return Err(format!(
                "non-finite long-range virial at step {}",
                result.step_count
            ));
        }
        if !engine.state.last_step_used_pme() {
            return Err(format!(
                "step {} did not use fresh PME forces",
                result.step_count
            ));
        }
        pme_steps += 1;
    }
    let rebuilds = engine.state.computation_time.neighbor_rebuild_count as usize;
    if rebuilds > pme_steps {
        return Err(format!("unexpected rebuild count: {rebuilds}"));
    }
    Ok(format!(
        "pme_cache_policy=refresh_every_step pme_steps={pme_steps} ewald_us={} long_virial={:.6} rebuilds={rebuilds}",
        engine.state.computation_time.ewald_long_range_sum,
        engine.state.virial_components().2
    ))
}

/// Build a structure for sweeps (default: `data/test/2LYZ.cif`).
fn load_sweep_structure(args: &MdProfilerArgs) -> Result<MmCif, String> {
    let path = args
        .structure
        .clone()
        .unwrap_or_else(|| "data/test/2LYZ.cif".to_string());
    MmCif::load(Path::new(&path)).map_err(|e| format!("load structure '{path}': {e}"))
}

/// Run the full profiler: in-place production profile plus optional sweeps.
pub fn run_md_profiler(engine: &mut SpiceEngine, args: &MdProfilerArgs) -> MdProfilerReport {
    let mut report = run_md_profiler_engine(engine, args);

    if args.pme_cache {
        match run_pme_cache_probe(engine, 10) {
            Ok(line) => report.pme_cache = Some(line),
            Err(e) => report.pme_cache = Some(format!("pme_cache_error={e}")),
        }
    }

    if args.no_sweep || args.pme_cache {
        return report;
    }

    let params = match FfParamSet::new_amber() {
        Ok(p) => p,
        Err(e) => {
            report.pme_cache = Some(format!("sweep_error=amber params: {e}"));
            return report;
        }
    };
    let structure = match load_sweep_structure(args) {
        Ok(s) => s,
        Err(e) => {
            report.skin_sweep.clear();
            report.pme_cache = Some(format!("sweep_error={e}"));
            return report;
        }
    };

    // Neighbor skin sweep.
    if !args.skin.is_empty() {
        for &skin in &args.skin {
            let mut opts = BuildOptions::default();
            opts.neighbor_skin = skin;
            let mut eng = match build_system(&ComputationDevice::Cpu, &params, structure.clone(), &opts)
            {
                Ok(e) => e,
                Err(e) => {
                    report.skin_sweep.push((skin, f64::NAN, 0, 0, 0));
                    let _ = e;
                    continue;
                }
            };
            eng.state.cfg.overrides.dense_phase_timing = true;
            // A few warm-up steps are excluded from the sweep measurement, just
            // like the production profile's warm-up.
            let mut ok = true;
            for _ in 0..3 {
                if eng.step(None).crashed {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            eng.state.computation_time = Default::default();
            let n = args.sweep_steps.unwrap_or(args.steps).max(1);
            let mut sweep_rebuilds = 0usize;
            // Direct measurement (independent of the engine's sampled counters).
            let mut sweep_rebuild_us: u64 = 0;
            let start = Instant::now();
            let mut crashed = false;
            for _ in 0..n {
                let step_start = Instant::now();
                if eng.step(None).crashed {
                    crashed = true;
                    break;
                }
                if eng.state.last_step_neighbor_rebuilt() {
                    sweep_rebuilds += 1;
                    sweep_rebuild_us += step_start.elapsed().as_micros() as u64;
                }
            }
            if crashed {
                continue;
            }
            let wall = start.elapsed().as_secs_f64() * 1_000.0 / n as f64;
            // The engine's own counters (rebuilt count / rebuild sum) only
            // update on timing-sampled steps; derive the measured count from
            // the per-step flags so short sweep runs report real values.
            let rebuilds_measured = sweep_rebuilds as u16;
            let rebuild_sum_measured = sweep_rebuild_us;
            let nb_all_sum = eng.state.computation_time.neighbor_all_sum;
            report.skin_sweep.push((
                skin,
                wall,
                (nb_all_sum / n as u64) as u32,
                (rebuild_sum_measured / n as u64) as u32,
                rebuilds_measured,
            ));
        }
    }

    // PME parameter sweep.
    if !args.pme.is_empty() {
        for &(spacing, alpha) in &args.pme {
            let mut opts = BuildOptions::default();
            opts.spme_mesh_spacing = spacing;
            opts.spme_alpha = alpha;
            let mut eng = match build_system(&ComputationDevice::Cpu, &params, structure.clone(), &opts)
            {
                Ok(e) => e,
                Err(_) => continue,
            };
            eng.state.cfg.overrides.dense_phase_timing = true;
            // A few warm-up steps are excluded from the sweep measurement, just
            // like the production profile's warm-up.
            let mut ok = true;
            for _ in 0..3 {
                if eng.step(None).crashed {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            eng.state.computation_time = Default::default();
            let n = args.sweep_steps.unwrap_or(args.steps).max(1);
            let mut wall = Vec::with_capacity(n);
            let mut energy_sum = 0.0;
            let mut long_virial_sum = 0.0;
            let mut crashed = false;
            for _ in 0..n {
                let start = Instant::now();
                let r = eng.step(None);
                if r.crashed {
                    crashed = true;
                    break;
                }
                wall.push(start.elapsed().as_secs_f64() * 1_000.0);
                energy_sum += r.u_t_kcal;
                long_virial_sum += eng.state.virial_components().2;
            }
            if crashed || wall.is_empty() {
                continue;
            }
            let mean_ms = wall.iter().sum::<f64>() / wall.len() as f64;
            let phase = (eng.state.computation_time.ewald_long_range_sum / n as u64) as u32;
            report.pme_sweep.push((
                spacing,
                alpha,
                mean_ms,
                phase,
                energy_sum / wall.len() as f64,
                long_virial_sum / wall.len() as f64,
            ));
        }
    }

    report
}
