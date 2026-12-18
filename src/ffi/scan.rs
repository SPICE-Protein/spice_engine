//! Python bindings (PyO3 + rust-numpy) — the P4 FFI surface.
//!
//! Python side feeds in-memory atom arrays (`PyStructure`) built from its data
//! pipeline (Parquet → numpy), then drives `PyEngine`:
//! step (optional bias-force action), metrics (five-dimensional `M`),
//! pseudo-labels (time-averaged Cα), reset / set_temperature.
//!
//! v1.3.7 ergonomics: `se.Env` is a reusable build-recipe object — pass it as
//! `env=` to `Engine.build` / `Engine.mutate_with_solvent_reuse` instead of
//! re-typing the environment scalars on every call (the legacy positional
//! style remains fully supported). Observability getters:
//! `effective_ionic_strength_m`, `pressure_bar`, `env_info`,
//! `exclusion_diagnostics`; `set_trend_monitor(preset="rl_fail_fast")`.
//! v1.3.8 observability probes: `electrostatic_potential`, `atom_sasa`,
//! `atom_names` / `select_atoms` / `contact_count` / `bottleneck_radius`,
//! and mutate's optional `repack_ions=True` salt mode.
//! See `docs/capabilities.md` for the full surface.
//!
//! Build with maturin: `maturin develop --features python` (or `--release`).

use std::sync::OnceLock;
use std::time::Instant;

use na_seq::Element;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyDeprecationWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use std::path::PathBuf;

use crate::actions::ForceAction;
use crate::builder::BuildOptions;
use crate::engine::{SpiceEngine, TrajectoryConfig, TrajectoryFormat};
use crate::env::{BuildScalars, EnvParams, EnvSpec, ResolvedBuild, resolve_build_args};
use crate::equilibrate::EquilConfig;
use crate::metrics::{Metric, Metrics, MetricsConfig, MetricsData, MetricsOptions};
use crate::structure::{AtomInput, StructureInput, build_from_input};

/// Lazily loaded Amber parameter set (load once per process).
fn param_set() -> &'static crate::engine::md_core::params::FfParamSet {
    static PS: OnceLock<crate::engine::md_core::params::FfParamSet> = OnceLock::new();
    PS.get_or_init(|| {
        crate::engine::md_core::params::FfParamSet::new_amber().expect("load amber params")
    })
}

fn err<T>(msg: impl Into<String>) -> PyResult<T> {
    Err(PyValueError::new_err(msg.into()))
}

/// In-memory molecular structure (atom arrays), fed by Python.

use super::{PyEnv, PyMetric, PyMetricsData, PyStructure};

#[pyfunction]
pub fn mutate_sequence(seq: &str, position: usize, to: char) -> PyResult<String> {
    crate::mutate::apply_mutations(seq, &[crate::mutate::Mutation::new(position, to)])
        .map_err(PyValueError::new_err)
}

/// Validate that a sequence contains only standard amino acids.
#[pyfunction]
pub fn validate_sequence(seq: &str) -> PyResult<()> {
    crate::mutate::validate_sequence(seq).map_err(PyValueError::new_err)
}

/// Shared scan pipeline: build each point's system under `grid`, run `n_steps`
/// MD steps, report stability. Runs in parallel (one build per worker).
fn scan_impl<'py>(
    py: Python<'py>,
    structure: &Bound<'py, PyStructure>,
    grid: crate::domain::EnvGrid,
    n_steps: usize,
    equil_steps: usize,
    repeats: usize,
    relax_iters: Option<usize>,
    tolerance: f32,
    prune_crashed: bool,
    anchor_temp: f32,
    adaptive_repeats: bool,
    trend_detector: bool,
    trend_window: usize,
    trend_z_threshold: f64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let cfg = crate::domain::StabilityConfig {
        n_steps,
        equil_steps,
        repeats,
        relax_iters,
        tolerance,
        prune_crashed,
        anchor_temp,
        adaptive_repeats,
        trend: crate::domain::TrendConfig {
            enabled: trend_detector,
            window: trend_window,
            z_threshold: trend_z_threshold,
            ..Default::default()
        },
        ..Default::default()
    };
    let opts = BuildOptions::default();
    let structure = structure.borrow();
    let pts = crate::domain::scan_stability(
        &crate::engine::md_core::ComputationDevice::Cpu,
        param_set(),
        &structure.inner,
        &grid,
        &opts,
        &cfg,
    );
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        let d = PyDict::new(py);
        d.set_item("temp", p.env.temp_k)?;
        d.set_item("ph", p.env.ph)?;
        d.set_item("pressure", p.env.pressure_bar)?;
        d.set_item("ionic", p.env.ionic_strength_m)?;
        d.set_item("mg", p.env.mg_cl2_m)?;
        d.set_item("ca", p.env.ca_cl2_m)?;
        d.set_item("sr", p.env.sr_cl2_m)?;
        d.set_item("ba", p.env.ba_cl2_m)?;
        d.set_item("stable", p.stable)?;
        d.set_item("crashed", p.crashed)?;
        d.set_item("build_failed", p.build_failed)?;
        d.set_item("terminated_reason", p.terminated_reason.clone())?;
        match &p.metrics {
            Some(m) => {
                d.set_item("m1", m.m1)?;
                d.set_item("m2", m.m2)?;
                d.set_item("m3", m.m3)?;
                d.set_item("m4", m.m4)?;
                d.set_item("m5", m.m5)?;
                d.set_item("rg", m.rg)?;
            }
            None => {
                for k in ["m1", "m2", "m3", "m4", "m5", "rg"] {
                    d.set_item(k, f64::NAN)?;
                }
            }
        }
        out.push(d);
    }
    Ok(out)
}

/// Batch-scan the stability domain over an explicit (temp × ph) point grid.
/// Each point builds the system, runs `n_steps` MD steps and reports whether the
/// protein stayed folded. Runs in parallel (one build per worker).
#[pyfunction]
#[pyo3(signature = (
    structure,
    temps,
    phs,
    pressures = None,
    ionics = None,
    mg_molars = None,
    ca_molars = None,
    n_steps = 20,
    equil_steps = 10,
    repeats = 3,
    relax_iters = None,
    tolerance = 2.0,
    prune_crashed = true,
    anchor_temp = 310.0,
    adaptive_repeats = true,
    trend_detector = true,
    trend_window = 100,
    trend_z_threshold = 3.0
))]
pub fn scan_stability<'py>(
    py: Python<'py>,
    structure: &Bound<'py, PyStructure>,
    temps: Vec<f32>,
    phs: Vec<f32>,
    pressures: Option<Vec<f32>>,
    ionics: Option<Vec<f32>>,
    mg_molars: Option<Vec<f32>>,
    ca_molars: Option<Vec<f32>>,
    n_steps: usize,
    equil_steps: usize,
    repeats: usize,
    relax_iters: Option<usize>,
    tolerance: f32,
    prune_crashed: bool,
    anchor_temp: f32,
    adaptive_repeats: bool,
    trend_detector: bool,
    trend_window: usize,
    trend_z_threshold: f64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let grid = crate::domain::EnvGrid {
        temps,
        phs,
        pressures: pressures.unwrap_or_else(|| vec![1.0]),
        ionics: ionics.unwrap_or_else(|| vec![0.0]),
        mg_molars: mg_molars.unwrap_or_else(|| vec![0.0]),
        ca_molars: ca_molars.unwrap_or_else(|| vec![0.0]),
    };
    scan_impl(
        py,
        structure,
        grid,
        n_steps,
        equil_steps,
        repeats,
        relax_iters,
        tolerance,
        prune_crashed,
        anchor_temp,
        adaptive_repeats,
        trend_detector,
        trend_window,
        trend_z_threshold,
    )
}

/// Batch-scan the stability domain over per-axis `(start, end, step)` ranges,
/// so each SPICE dimension uses its own resolution — e.g. fine temperature
/// steps (5 K) but coarse pH steps (1.0, since protonation is discrete).
#[pyfunction]
#[pyo3(signature = (
    structure,
    temp_range,
    ph_range,
    pressure_range = None,
    ionic_range = None,
    mg_range = None,
    ca_range = None,
    n_steps = 20,
    equil_steps = 10,
    repeats = 3,
    relax_iters = None,
    tolerance = 2.0,
    prune_crashed = true,
    anchor_temp = 310.0,
    adaptive_repeats = true,
    trend_detector = true,
    trend_window = 100,
    trend_z_threshold = 3.0
))]
pub fn scan_stability_ranges<'py>(
    py: Python<'py>,
    structure: &Bound<'py, PyStructure>,
    temp_range: (f32, f32, f32),
    ph_range: (f32, f32, f32),
    pressure_range: Option<(f32, f32, f32)>,
    ionic_range: Option<(f32, f32, f32)>,
    mg_range: Option<(f32, f32, f32)>,
    ca_range: Option<(f32, f32, f32)>,
    n_steps: usize,
    equil_steps: usize,
    repeats: usize,
    relax_iters: Option<usize>,
    tolerance: f32,
    prune_crashed: bool,
    anchor_temp: f32,
    adaptive_repeats: bool,
    trend_detector: bool,
    trend_window: usize,
    trend_z_threshold: f64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let grid = crate::domain::EnvGrid::from_ranges(
        temp_range,
        ph_range,
        pressure_range,
        ionic_range,
        mg_range,
        ca_range,
    );
    if grid.is_empty() {
        return Ok(Vec::new());
    }
    scan_impl(
        py,
        structure,
        grid,
        n_steps,
        equil_steps,
        repeats,
        relax_iters,
        tolerance,
        prune_crashed,
        anchor_temp,
        adaptive_repeats,
        trend_detector,
        trend_window,
        trend_z_threshold,
    )
}

/// Dict of an environment point.
fn env_dict<'py>(py: Python<'py>, e: &EnvParams) -> Bound<'py, PyDict> {
    let d = PyDict::new(py);
    d.set_item("temp", e.temp_k).unwrap();
    d.set_item("ph", e.ph).unwrap();
    d.set_item("pressure", e.pressure_bar).unwrap();
    d.set_item("ionic", e.ionic_strength_m).unwrap();
    d.set_item("mg", e.mg_cl2_m).unwrap();
    d.set_item("ca", e.ca_cl2_m).unwrap();
    d.set_item("sr", e.sr_cl2_m).unwrap();
    d.set_item("ba", e.ba_cl2_m).unwrap();
    d.set_item("redox_reducing", e.redox_reducing).unwrap();
    d.set_item("efield", Vec::from(e.efield)).unwrap();
    d.set_item("efield_omega", e.efield_omega).unwrap();
    d
}

/// Bidirectional stability-domain probe: from an (assumed stable) anchor
/// environment, walk each axis outward in both + and − directions until the
/// point is judged unstable, a build fails, or `max_steps` is reached. Each ray
/// runs in parallel. Pass `step=None` to skip an axis.
#[pyfunction]
#[pyo3(signature = (
    structure,
    anchor_ph,
    anchor_temp,
    anchor_pressure = 1.0,
    anchor_ionic = 0.0,
    anchor_mg = 0.0,
    anchor_ca = 0.0,
    temp_step = Some(10.0),
    temp_max = 10,
    temp_precision = None,
    ph_step = Some(0.5),
    ph_max = 10,
    ph_precision = None,
    pressure_step = None,
    pressure_max = 10,
    pressure_precision = None,
    ionic_step = None,
    ionic_max = 10,
    ionic_precision = None,
    mg_step = None,
    mg_max = 10,
    ca_step = None,
    ca_max = 10,
    n_steps = 20,
    equil_steps = 10,
    repeats = 3,
    relax_iters = None,
    tolerance = 2.0
))]
pub fn scan_radial<'py>(
    py: Python<'py>,
    structure: &Bound<'py, PyStructure>,
    anchor_ph: f32,
    anchor_temp: f32,
    anchor_pressure: f32,
    anchor_ionic: f32,
    anchor_mg: f32,
    anchor_ca: f32,
    temp_step: Option<f32>,
    temp_max: usize,
    temp_precision: Option<f32>,
    ph_step: Option<f32>,
    ph_max: usize,
    ph_precision: Option<f32>,
    pressure_step: Option<f32>,
    pressure_max: usize,
    pressure_precision: Option<f32>,
    ionic_step: Option<f32>,
    ionic_max: usize,
    ionic_precision: Option<f32>,
    mg_step: Option<f32>,
    mg_max: usize,
    ca_step: Option<f32>,
    ca_max: usize,
    n_steps: usize,
    equil_steps: usize,
    repeats: usize,
    relax_iters: Option<usize>,
    tolerance: f32,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    use crate::domain::{Axis, AxisProbe, Direction};

    let anchor = EnvParams::new(anchor_ph, anchor_temp, anchor_pressure, anchor_ionic)
        .with_divalent(anchor_mg, anchor_ca, 0.0, 0.0);
    let mut probes = Vec::new();
    if let Some(ts) = temp_step {
        probes.push(AxisProbe {
            axis: Axis::Temp,
            step: ts,
            max_steps: temp_max,
            precision: Some(temp_precision.unwrap_or(ts)),
        });
    }
    if let Some(ps) = ph_step {
        probes.push(AxisProbe {
            axis: Axis::Ph,
            step: ps,
            max_steps: ph_max,
            precision: Some(ph_precision.unwrap_or(ps)),
        });
    }
    if let Some(s) = pressure_step {
        probes.push(AxisProbe {
            axis: Axis::Pressure,
            step: s,
            max_steps: pressure_max,
            precision: Some(pressure_precision.unwrap_or(s)),
        });
    }
    if let Some(s) = ionic_step {
        probes.push(AxisProbe {
            axis: Axis::Ionic,
            step: s,
            max_steps: ionic_max,
            precision: Some(ionic_precision.unwrap_or(s)),
        });
    }
    if let Some(s) = mg_step {
        probes.push(AxisProbe {
            axis: Axis::Mg,
            step: s,
            max_steps: mg_max,
            precision: Some(s),
        });
    }
    if let Some(s) = ca_step {
        probes.push(AxisProbe {
            axis: Axis::Ca,
            step: s,
            max_steps: ca_max,
            precision: Some(s),
        });
    }
    let cfg = crate::domain::StabilityConfig {
        n_steps,
        equil_steps,
        repeats,
        relax_iters,
        tolerance,
        ..Default::default()
    };
    let opts = BuildOptions::default();
    let structure = structure.borrow();
    let rays = crate::domain::scan_radial(
        &crate::engine::md_core::ComputationDevice::Cpu,
        param_set(),
        &structure.inner,
        anchor,
        &probes,
        &opts,
        &cfg,
    );

    let mut out = Vec::with_capacity(rays.len());
    for r in rays {
        let d = PyDict::new(py);
        d.set_item("axis", r.axis.name())?;
        d.set_item(
            "direction",
            if r.direction == Direction::Positive {
                "+"
            } else {
                "-"
            },
        )?;
        d.set_item("anchor", env_dict(py, &r.anchor))?;
        match r.boundary_stable() {
            Some(p) => d.set_item("boundary_stable", env_dict(py, &p.env))?,
            None => d.set_item("boundary_stable", py.None())?,
        }
        match r.first_unstable() {
            Some(p) => d.set_item("first_unstable", env_dict(py, &p.env))?,
            None => d.set_item("first_unstable", py.None())?,
        }
        d.set_item("n_stable", r.points.iter().filter(|p| p.stable).count())?;
        d.set_item("n_probed", r.points.len())?;

        let pts: Vec<Bound<'py, PyDict>> = r
            .points
            .iter()
            .map(|p| {
                let pd = PyDict::new(py);
                pd.set_item("temp", p.env.temp_k).unwrap();
                pd.set_item("ph", p.env.ph).unwrap();
                pd.set_item("stable", p.stable).unwrap();
                pd.set_item("crashed", p.crashed).unwrap();
                pd.set_item("build_failed", p.build_failed).unwrap();
                // v1.3.7: metric keys are ALWAYS present (NaN when no
                // metrics were computed) — the scan_stability convention.
                // Unguarded `p['m2']` readers (py_domain_grid.py) no longer
                // hit KeyError on pruned/pre-crash points.
                match &p.metrics {
                    Some(m) => {
                        pd.set_item("m1", m.m1).unwrap();
                        pd.set_item("m2", m.m2).unwrap();
                        pd.set_item("m3", m.m3).unwrap();
                        pd.set_item("m4", m.m4).unwrap();
                        pd.set_item("m5", m.m5).unwrap();
                        pd.set_item("rg", m.rg).unwrap();
                    }
                    None => {
                        let nan = f64::NAN;
                        for k in ["m1", "m2", "m3", "m4", "m5", "rg"] {
                            pd.set_item(k, nan).unwrap();
                        }
                    }
                }
                pd
            })
            .collect();
        d.set_item("points", pts)?;
        out.push(d);
    }
    Ok(out)
}


#[pyfunction]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// ChimeraX-style command / metric autocomplete for SPICE Engine Command.
#[pyfunction]
pub fn complete_command(prefix: &str) -> Vec<String> {
    crate::command::complete_command(prefix)
}

pub(super) fn command_report_to_pydict<'py>(
    py: Python<'py>,
    r: crate::command::CommandReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("logs", r.logs)?;
    match r.metrics {
        Some(m) => d.set_item("metrics", PyMetricsData::from_rust(m))?,
        None => d.set_item("metrics", py.None())?,
    }
    let plot: Vec<&'static str> = r
        .plot_metrics
        .iter()
        .map(|m| crate::command::metric_canonical_name(*m))
        .collect();
    let watch: Vec<&'static str> = r
        .watch_metrics
        .iter()
        .map(|m| crate::command::metric_canonical_name(*m))
        .collect();
    d.set_item("plot_metrics", plot)?;
    d.set_item("watch_metrics", watch)?;
    d.set_item("plot_window", r.plot_window)?;
    d.set_item("steps_executed", r.steps_executed)?;
    d.set_item("traj_enabled", r.traj_enabled)?;
    d.set_item("paused", r.paused)?;
    d.set_item("should_quit", r.should_quit)?;
    d.set_item("script_request", r.script_request)?;
    d.set_item("load_state_request", r.load_state_request)?;
    if let Some(o) = r.open_request {
        let od = PyDict::new(py);
        od.set_item("path", o.path)?;
        od.set_item("ph", o.ph)?;
        od.set_item("temp_k", o.temp_k)?;
        od.set_item("pressure_bar", o.pressure_bar)?;
        od.set_item("ionic_strength_m", o.ionic_strength_m)?;
        od.set_item("box_pad_a", o.box_pad_a)?;
        od.set_item("relax_iters", o.relax_iters)?;
        od.set_item("tolerance", o.tolerance)?;
        od.set_item("strict_incomplete", o.strict_incomplete)?;
        d.set_item("open_request", od)?;
    } else {
        d.set_item("open_request", py.None())?;
    }
    Ok(d)
}
