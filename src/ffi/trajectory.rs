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
fn param_set() -> &'static crate::forcefield::parameters::FfParamSet {
    static PS: OnceLock<crate::forcefield::parameters::FfParamSet> = OnceLock::new();
    PS.get_or_init(|| {
        crate::forcefield::parameters::FfParamSet::new_amber().expect("load amber params")
    })
}

fn err<T>(msg: impl Into<String>) -> PyResult<T> {
    Err(PyValueError::new_err(msg.into()))
}

/// In-memory molecular structure (atom arrays), fed by Python.

#[pyclass(
    name = "TrajectoryFormat",
    module = "spice_engine",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyTrajectoryFormat {
    Dcd,
    Xtc,
    Trr,
    Pdb,
}

impl PyTrajectoryFormat {
    pub(super) fn to_rust(self) -> TrajectoryFormat {
        match self {
            Self::Dcd => TrajectoryFormat::Dcd,
            Self::Xtc => TrajectoryFormat::Xtc,
            Self::Trr => TrajectoryFormat::Trr,
            Self::Pdb => TrajectoryFormat::Pdb,
        }
    }
}

/// Optional trajectory recording configuration (all intervals default to `None` / disabled).
#[pyclass(name = "TrajectoryConfig", module = "spice_engine", from_py_object)]
#[derive(Clone)]
pub struct PyTrajectoryConfig {
    #[pyo3(get, set)]
    memory_every: Option<usize>,
    #[pyo3(get, set)]
    dcd_every: Option<usize>,
    #[pyo3(get, set)]
    trr_every: Option<usize>,
    #[pyo3(get, set)]
    xtc_every: Option<usize>,
    #[pyo3(get, set)]
    velocities_every: Option<usize>,
    #[pyo3(get, set)]
    forces_every: Option<usize>,
    #[pyo3(get, set)]
    energy_every: Option<usize>,
    #[pyo3(get, set)]
    out_dir: Option<String>,
    #[pyo3(get, set)]
    file_prefix: Option<String>,
    #[pyo3(get, set)]
    flush_interval: Option<usize>,
    #[pyo3(get, set)]
    include_water: bool,
}

#[pymethods]
impl PyTrajectoryConfig {
    #[new]
    #[pyo3(signature = (
        memory_every = None,
        dcd_every = None,
        trr_every = None,
        xtc_every = None,
        velocities_every = None,
        forces_every = None,
        energy_every = None,
        out_dir = None,
        file_prefix = None,
        flush_interval = None,
        include_water = true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        memory_every: Option<usize>,
        dcd_every: Option<usize>,
        trr_every: Option<usize>,
        xtc_every: Option<usize>,
        velocities_every: Option<usize>,
        forces_every: Option<usize>,
        energy_every: Option<usize>,
        out_dir: Option<String>,
        file_prefix: Option<String>,
        flush_interval: Option<usize>,
        include_water: bool,
    ) -> Self {
        Self {
            memory_every,
            dcd_every,
            trr_every,
            xtc_every,
            velocities_every,
            forces_every,
            energy_every,
            out_dir,
            file_prefix,
            flush_interval,
            include_water,
        }
    }
}

impl PyTrajectoryConfig {
    pub(super) fn to_rust(&self) -> TrajectoryConfig {
        TrajectoryConfig {
            memory_every: self.memory_every,
            dcd_every: self.dcd_every,
            trr_every: self.trr_every,
            xtc_every: self.xtc_every,
            velocities_every: self.velocities_every,
            forces_every: self.forces_every,
            energy_every: self.energy_every,
            out_dir: self.out_dir.as_ref().map(PathBuf::from),
            file_prefix: self.file_prefix.clone(),
            flush_interval: self.flush_interval,
            include_water: self.include_water,
        }
    }
}
