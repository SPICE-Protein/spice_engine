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

#[pyclass(name = "Metric", module = "spice_engine", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyMetric {
    M1,
    M2,
    M3,
    M4,
    M5,
    StabilityMargin,

    PotentialEnergyKcal,
    PotentialEnergyKj,
    KineticEnergyKcal,
    TotalEnergyKcal,
    PotentialEnergyBondedKcal,
    PotentialEnergyNonbondedKcal,
    PotentialEnergyBetweenMolsKcal,
    UHistoryKcal,
    DhDl,

    TemperatureK,
    SoluteTemperatureK,
    WaterTemperatureK,
    PressureBar,
    VirialComponents,
    BoxExtent,
    BoxVolume,
    Density,
    NetChargeE,
    EffectiveIonicStrengthM,

    RadiusOfGyration,
    RefRadiusOfGyration,
    SecondaryStructureRefCount,
    SecondaryStructureKeptCount,
    SurfaceChargedResidueCount,
    RmsfCa,
    PerResidueRmsfCa,
    TimeAveragedCa,
    CoordsCa,
    CoordsAll,
    VelocitiesAll,
    ForcesAll,
    PerResidueMaxForce,
    WaterCoords,
    WaterVelocities,

    AtomSasa,
    TotalSasa,
    HydrogenBonds,
    HydrogenBondCount,
    Pockets,

    StepCount,
    TimePs,
    LastClampedCount,
    LastClampedMag,
}

impl PyMetric {
    pub(super) fn to_rust(self) -> Metric {
        match self {
            Self::M1 => Metric::M1,
            Self::M2 => Metric::M2,
            Self::M3 => Metric::M3,
            Self::M4 => Metric::M4,
            Self::M5 => Metric::M5,
            Self::StabilityMargin => Metric::StabilityMargin,

            Self::PotentialEnergyKcal => Metric::PotentialEnergyKcal,
            Self::PotentialEnergyKj => Metric::PotentialEnergyKj,
            Self::KineticEnergyKcal => Metric::KineticEnergyKcal,
            Self::TotalEnergyKcal => Metric::TotalEnergyKcal,
            Self::PotentialEnergyBondedKcal => Metric::PotentialEnergyBondedKcal,
            Self::PotentialEnergyNonbondedKcal => Metric::PotentialEnergyNonbondedKcal,
            Self::PotentialEnergyBetweenMolsKcal => Metric::PotentialEnergyBetweenMolsKcal,
            Self::UHistoryKcal => Metric::UHistoryKcal,
            Self::DhDl => Metric::DhDl,

            Self::TemperatureK => Metric::TemperatureK,
            Self::SoluteTemperatureK => Metric::SoluteTemperatureK,
            Self::WaterTemperatureK => Metric::WaterTemperatureK,
            Self::PressureBar => Metric::PressureBar,
            Self::VirialComponents => Metric::VirialComponents,
            Self::BoxExtent => Metric::BoxExtent,
            Self::BoxVolume => Metric::BoxVolume,
            Self::Density => Metric::Density,
            Self::NetChargeE => Metric::NetChargeE,
            Self::EffectiveIonicStrengthM => Metric::EffectiveIonicStrengthM,

            Self::RadiusOfGyration => Metric::RadiusOfGyration,
            Self::RefRadiusOfGyration => Metric::RefRadiusOfGyration,
            Self::SecondaryStructureRefCount => Metric::SecondaryStructureRefCount,
            Self::SecondaryStructureKeptCount => Metric::SecondaryStructureKeptCount,
            Self::SurfaceChargedResidueCount => Metric::SurfaceChargedResidueCount,
            Self::RmsfCa => Metric::RmsfCa,
            Self::PerResidueRmsfCa => Metric::PerResidueRmsfCa,
            Self::TimeAveragedCa => Metric::TimeAveragedCa,
            Self::CoordsCa => Metric::CoordsCa,
            Self::CoordsAll => Metric::CoordsAll,
            Self::VelocitiesAll => Metric::VelocitiesAll,
            Self::ForcesAll => Metric::ForcesAll,
            Self::PerResidueMaxForce => Metric::PerResidueMaxForce,
            Self::WaterCoords => Metric::WaterCoords,
            Self::WaterVelocities => Metric::WaterVelocities,

            Self::AtomSasa => Metric::AtomSasa,
            Self::TotalSasa => Metric::TotalSasa,
            Self::HydrogenBonds => Metric::HydrogenBonds,
            Self::HydrogenBondCount => Metric::HydrogenBondCount,
            Self::Pockets => Metric::Pockets,

            Self::StepCount => Metric::StepCount,
            Self::TimePs => Metric::TimePs,
            Self::LastClampedCount => Metric::LastClampedCount,
            Self::LastClampedMag => Metric::LastClampedMag,
        }
    }
}

/// Unrestricted options for `Engine.read_metrics(...)`.
#[pyclass(name = "MetricsOptions", module = "spice_engine", from_py_object)]
#[derive(Clone)]
pub struct PyMetricsOptions {
    #[pyo3(get, set)]
    u_window: usize,
    #[pyo3(get, set)]
    u_skip: usize,
    #[pyo3(get, set)]
    hbond_n_o: f64,
    #[pyo3(get, set)]
    clash_ratio: f64,
    #[pyo3(get, set)]
    surface_radius: f64,
    #[pyo3(get, set)]
    surface_max_neighbors: usize,
    #[pyo3(get, set)]
    stability_thresholds: [f64; 5],
    #[pyo3(get, set)]
    sasa_probe_radius: f64,
    #[pyo3(get, set)]
    sasa_n_sphere: usize,
    #[pyo3(get, set)]
    pocket_grid_spacing: f32,
    #[pyo3(get, set)]
    reference_rg: Option<f64>,
    #[pyo3(get, set)]
    reference_ss: Option<Vec<(usize, usize)>>,
}

#[pymethods]
impl PyMetricsOptions {
    #[new]
    #[pyo3(signature = (
        u_window = 100,
        u_skip = 0,
        hbond_n_o = 3.5,
        clash_ratio = 0.6,
        surface_radius = 6.0,
        surface_max_neighbors = 30,
        stability_thresholds = [1e5, 0.15, 0.55, 0.05, 1.0],
        sasa_probe_radius = 1.4,
        sasa_n_sphere = 100,
        pocket_grid_spacing = 1.0,
        reference_rg = None,
        reference_ss = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        u_window: usize,
        u_skip: usize,
        hbond_n_o: f64,
        clash_ratio: f64,
        surface_radius: f64,
        surface_max_neighbors: usize,
        stability_thresholds: [f64; 5],
        sasa_probe_radius: f64,
        sasa_n_sphere: usize,
        pocket_grid_spacing: f32,
        reference_rg: Option<f64>,
        reference_ss: Option<Vec<(usize, usize)>>,
    ) -> Self {
        Self {
            u_window,
            u_skip,
            hbond_n_o,
            clash_ratio,
            surface_radius,
            surface_max_neighbors,
            stability_thresholds,
            sasa_probe_radius,
            sasa_n_sphere,
            pocket_grid_spacing,
            reference_rg,
            reference_ss,
        }
    }
}

impl PyMetricsOptions {
    pub(super) fn to_rust(&self) -> MetricsOptions {
        let mut cfg = MetricsConfig::default();
        cfg.u_window = self.u_window;
        cfg.u_skip = self.u_skip;
        cfg.hbond_n_o = self.hbond_n_o;
        cfg.clash_ratio = self.clash_ratio;
        cfg.surface_radius = self.surface_radius;
        cfg.surface_max_neighbors = self.surface_max_neighbors;

        MetricsOptions {
            config: cfg,
            stability_thresholds: self.stability_thresholds,
            sasa_probe_radius: self.sasa_probe_radius,
            sasa_n_sphere: self.sasa_n_sphere,
            pocket_grid_spacing: self.pocket_grid_spacing,
            reference_rg: self.reference_rg,
            reference_ss: self.reference_ss.clone(),
        }
    }
}

fn hbond_atom_type_name(t: crate::engine::md_core::snapshot::HBondAtomType) -> String {
    use crate::engine::md_core::snapshot::HBondAtomType;
    match t {
        HBondAtomType::Standard => "Standard".to_string(),
        HBondAtomType::WaterO => "WaterO".to_string(),
        HBondAtomType::WaterH0 => "WaterH0".to_string(),
        HBondAtomType::WaterH1 => "WaterH1".to_string(),
    }
}

/// Detected hydrogen bond entity.
#[pyclass(name = "HydrogenBond", module = "spice_engine", from_py_object)]
#[derive(Clone)]
pub struct PyHydrogenBond {
    #[pyo3(get)]
    donor_type: String,
    #[pyo3(get)]
    donor_index: usize,
    #[pyo3(get)]
    acceptor_type: String,
    #[pyo3(get)]
    acceptor_index: usize,
    #[pyo3(get)]
    hydrogen_type: String,
    #[pyo3(get)]
    hydrogen_index: usize,
    #[pyo3(get)]
    strength: f32,
}

impl PyHydrogenBond {
    pub(super) fn from_rust(hb: crate::engine::md_core::snapshot::HydrogenBond) -> Self {
        Self {
            donor_type: hbond_atom_type_name(hb.donor.0),
            donor_index: hb.donor.1,
            acceptor_type: hbond_atom_type_name(hb.acceptor.0),
            acceptor_index: hb.acceptor.1,
            hydrogen_type: hbond_atom_type_name(hb.hydrogen.0),
            hydrogen_index: hb.hydrogen.1,
            strength: hb.strength,
        }
    }
}

/// Detected ligand-binding pocket entity.
#[pyclass(name = "Pocket", module = "spice_engine", from_py_object)]
#[derive(Clone)]
pub struct PyPocket {
    #[pyo3(get)]
    id: usize,
    #[pyo3(get)]
    center: [f32; 3],
    #[pyo3(get)]
    volume: f32,
    #[pyo3(get)]
    druggability: f32,
    #[pyo3(get)]
    surface_residues: Vec<usize>,
    #[pyo3(get)]
    voxels: Vec<[f32; 3]>,
}

impl PyPocket {
    pub(super) fn from_rust(p: crate::pocket::NativePocket) -> Self {
        Self {
            id: p.id,
            center: p.center,
            volume: p.volume,
            druggability: p.druggability,
            surface_residues: p.surface_residues,
            voxels: p.voxels,
        }
    }
}

/// Pull-based metrics payload returned by `Engine.read_metrics(...)`.
/// Only requested metrics are populated (`None` otherwise).
#[pyclass(name = "MetricsData", module = "spice_engine", skip_from_py_object)]
#[derive(Clone)]
pub struct PyMetricsData {
    #[pyo3(get)]
    m1: Option<f64>,
    #[pyo3(get)]
    m2: Option<f64>,
    #[pyo3(get)]
    m3: Option<f64>,
    #[pyo3(get)]
    m4: Option<f64>,
    #[pyo3(get)]
    m5: Option<f64>,
    #[pyo3(get)]
    stability_margin: Option<f64>,

    #[pyo3(get)]
    potential_energy_kcal: Option<f64>,
    #[pyo3(get)]
    potential_energy_kj: Option<f64>,
    #[pyo3(get)]
    kinetic_energy_kcal: Option<f64>,
    #[pyo3(get)]
    total_energy_kcal: Option<f64>,
    #[pyo3(get)]
    potential_energy_bonded_kcal: Option<f64>,
    #[pyo3(get)]
    potential_energy_nonbonded_kcal: Option<f64>,
    #[pyo3(get)]
    potential_energy_between_mols_kcal: Option<Vec<f64>>,
    #[pyo3(get)]
    u_history_kcal: Option<Vec<f64>>,
    #[pyo3(get)]
    dh_dl: Option<f64>,

    #[pyo3(get)]
    temperature_k: Option<f64>,
    #[pyo3(get)]
    solute_temperature_k: Option<f64>,
    #[pyo3(get)]
    water_temperature_k: Option<f64>,
    #[pyo3(get)]
    pressure_bar: Option<f64>,
    #[pyo3(get)]
    virial_components: Option<(f64, f64, f64, f64)>,
    #[pyo3(get)]
    box_extent: Option<[f32; 3]>,
    #[pyo3(get)]
    box_volume: Option<f32>,
    #[pyo3(get)]
    density: Option<f64>,
    #[pyo3(get)]
    net_charge_e: Option<f32>,
    #[pyo3(get)]
    effective_ionic_strength_m: Option<f32>,

    #[pyo3(get)]
    radius_of_gyration: Option<f64>,
    #[pyo3(get)]
    ref_radius_of_gyration: Option<f64>,
    #[pyo3(get)]
    secondary_structure_ref_count: Option<usize>,
    #[pyo3(get)]
    secondary_structure_kept_count: Option<usize>,
    #[pyo3(get)]
    surface_charged_residue_count: Option<usize>,
    #[pyo3(get)]
    rmsf_ca: Option<f64>,
    #[pyo3(get)]
    per_residue_rmsf_ca: Option<Vec<f64>>,
    #[pyo3(get)]
    time_averaged_ca: Option<Vec<[f32; 3]>>,
    #[pyo3(get)]
    coords_ca: Option<Vec<[f32; 3]>>,
    #[pyo3(get)]
    coords_all: Option<Vec<[f32; 3]>>,
    #[pyo3(get)]
    velocities_all: Option<Vec<[f32; 3]>>,
    #[pyo3(get)]
    forces_all: Option<Vec<[f32; 3]>>,
    #[pyo3(get)]
    per_residue_max_force: Option<Vec<f32>>,
    #[pyo3(get)]
    water_coords: Option<Vec<[[f32; 3]; 3]>>,
    #[pyo3(get)]
    water_velocities: Option<Vec<[f32; 3]>>,

    #[pyo3(get)]
    atom_sasa: Option<Vec<f64>>,
    #[pyo3(get)]
    total_sasa: Option<f64>,
    #[pyo3(get)]
    hydrogen_bonds: Option<Vec<PyHydrogenBond>>,
    #[pyo3(get)]
    hydrogen_bond_count: Option<usize>,
    #[pyo3(get)]
    pockets: Option<Vec<PyPocket>>,

    #[pyo3(get)]
    step_count: Option<usize>,
    #[pyo3(get)]
    time_ps: Option<f64>,
    #[pyo3(get)]
    last_clamped_count: Option<usize>,
    #[pyo3(get)]
    last_clamped_mag: Option<f32>,
}

impl PyMetricsData {
    pub(super) fn from_rust(d: MetricsData) -> Self {
        Self {
            m1: d.m1,
            m2: d.m2,
            m3: d.m3,
            m4: d.m4,
            m5: d.m5,
            stability_margin: d.stability_margin,

            potential_energy_kcal: d.potential_energy_kcal,
            potential_energy_kj: d.potential_energy_kj,
            kinetic_energy_kcal: d.kinetic_energy_kcal,
            total_energy_kcal: d.total_energy_kcal,
            potential_energy_bonded_kcal: d.potential_energy_bonded_kcal,
            potential_energy_nonbonded_kcal: d.potential_energy_nonbonded_kcal,
            potential_energy_between_mols_kcal: d.potential_energy_between_mols_kcal,
            u_history_kcal: d.u_history_kcal,
            dh_dl: d.dh_dl,

            temperature_k: d.temperature_k,
            solute_temperature_k: d.solute_temperature_k,
            water_temperature_k: d.water_temperature_k,
            pressure_bar: d.pressure_bar,
            virial_components: d.virial_components,
            box_extent: d.box_extent,
            box_volume: d.box_volume,
            density: d.density,
            net_charge_e: d.net_charge_e,
            effective_ionic_strength_m: d.effective_ionic_strength_m,

            radius_of_gyration: d.radius_of_gyration,
            ref_radius_of_gyration: d.ref_radius_of_gyration,
            secondary_structure_ref_count: d.secondary_structure_ref_count,
            secondary_structure_kept_count: d.secondary_structure_kept_count,
            surface_charged_residue_count: d.surface_charged_residue_count,
            rmsf_ca: d.rmsf_ca,
            per_residue_rmsf_ca: d.per_residue_rmsf_ca,
            time_averaged_ca: d.time_averaged_ca,
            coords_ca: d.coords_ca,
            coords_all: d.coords_all,
            velocities_all: d.velocities_all,
            forces_all: d.forces_all,
            per_residue_max_force: d.per_residue_max_force,
            water_coords: d.water_coords,
            water_velocities: d.water_velocities,

            atom_sasa: d.atom_sasa,
            total_sasa: d.total_sasa,
            hydrogen_bonds: d
                .hydrogen_bonds
                .map(|v| v.into_iter().map(PyHydrogenBond::from_rust).collect()),
            hydrogen_bond_count: d.hydrogen_bond_count,
            pockets: d
                .pockets
                .map(|v| v.into_iter().map(PyPocket::from_rust).collect()),

            step_count: d.step_count,
            time_ps: d.time_ps,
            last_clamped_count: d.last_clamped_count,
            last_clamped_mag: d.last_clamped_mag,
        }
    }
}

#[pymethods]
impl PyMetricsData {
    /// Convert populated (non-None) fields into a plain Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        macro_rules! set_opt {
            ($field:ident) => {
                if let Some(ref v) = self.$field {
                    d.set_item(stringify!($field), v.clone())?;
                }
            };
        }
        set_opt!(m1);
        set_opt!(m2);
        set_opt!(m3);
        set_opt!(m4);
        set_opt!(m5);
        set_opt!(stability_margin);

        set_opt!(potential_energy_kcal);
        set_opt!(potential_energy_kj);
        set_opt!(kinetic_energy_kcal);
        set_opt!(total_energy_kcal);
        set_opt!(potential_energy_bonded_kcal);
        set_opt!(potential_energy_nonbonded_kcal);
        set_opt!(potential_energy_between_mols_kcal);
        set_opt!(u_history_kcal);
        set_opt!(dh_dl);

        set_opt!(temperature_k);
        set_opt!(solute_temperature_k);
        set_opt!(water_temperature_k);
        set_opt!(pressure_bar);
        set_opt!(virial_components);
        set_opt!(box_extent);
        set_opt!(box_volume);
        set_opt!(density);
        set_opt!(net_charge_e);
        set_opt!(effective_ionic_strength_m);

        set_opt!(radius_of_gyration);
        set_opt!(ref_radius_of_gyration);
        set_opt!(secondary_structure_ref_count);
        set_opt!(secondary_structure_kept_count);
        set_opt!(surface_charged_residue_count);
        set_opt!(rmsf_ca);
        set_opt!(per_residue_rmsf_ca);
        set_opt!(time_averaged_ca);
        set_opt!(coords_ca);
        set_opt!(coords_all);
        set_opt!(velocities_all);
        set_opt!(forces_all);
        set_opt!(per_residue_max_force);
        set_opt!(water_coords);
        set_opt!(water_velocities);

        set_opt!(atom_sasa);
        set_opt!(total_sasa);
        set_opt!(hydrogen_bonds);
        set_opt!(hydrogen_bond_count);
        set_opt!(pockets);

        set_opt!(step_count);
        set_opt!(time_ps);
        set_opt!(last_clamped_count);
        set_opt!(last_clamped_mag);

        Ok(d)
    }
}
