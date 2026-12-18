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

#[pyclass(name = "Structure", module = "spice_engine", skip_from_py_object)]
#[derive(Clone)]
pub struct PyStructure {
    pub inner: StructureInput,
}

#[pymethods]
impl PyStructure {
    #[new]
    fn new() -> Self {
        Self {
            inner: StructureInput::default(),
        }
    }

    /// Build from parallel numpy arrays (all length N):
    ///   atom_names: [N] str   (e.g. "CA", "N", "O", "CB")
    ///   elements:   [N] str   (e.g. "C", "N", "O", "S")
    ///   res_seq:    [N] int
    ///   res_names:  [N] str   (3-letter, e.g. "ALA")
    ///   coords:     [N, 3] f32  (Å)
    ///   occupancy:  [N] f32 (optional; default 1.0). MUST be provided for
    ///               altloc-heavy structures — `dedup_altloc` keeps the
    ///               highest-occupancy conformer; dropping occupancy mixes
    ///               overlapping conformers (hard clash that blows up MD).
    #[staticmethod]
    #[pyo3(signature = (atom_names, elements, res_seq, res_names, coords, occupancy=None))]
    fn from_atoms(
        atom_names: Vec<String>,
        elements: Vec<String>,
        res_seq: Vec<i32>,
        res_names: Vec<String>,
        coords: PyReadonlyArray2<'_, f32>,
        occupancy: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<Self> {
        let shape = coords.as_array().shape().to_vec();
        if shape[1] != 3 {
            return err(format!("coords must be [N,3], got {shape:?}"));
        }
        let n = shape[0];
        if atom_names.len() != n
            || elements.len() != n
            || res_seq.len() != n
            || res_names.len() != n
        {
            return err(format!(
                "array length mismatch: atoms={} elms={} res_seq={} res_names={} coords={n}",
                atom_names.len(),
                elements.len(),
                res_seq.len(),
                res_names.len()
            ));
        }
        let occ = occupancy.as_ref().map(|o| {
            let a = o.as_array();
            if a.len() != n {
                return Err(format!("occupancy length {} != coords {n}", a.len()));
            }
            Ok(a.iter().copied().collect::<Vec<f32>>())
        });
        let occ = match occ {
            Some(Ok(v)) => v,
            Some(Err(e)) => return err(e),
            None => vec![1.0f32; n],
        };
        let c = coords.as_array();
        let mut input = StructureInput::default();
        for i in 0..n {
            let element = na_seq::Element::from_letter(&elements[i])
                .map_err(|_| PyValueError::new_err(format!("bad element '{}'", elements[i])))?;
            input.push(AtomInput {
                chain_id: "A".to_string(),
                res_seq: res_seq[i],
                res_name: res_names[i].clone(),
                atom_name: atom_names[i].clone(),
                element,
                x: c[[i, 0]],
                y: c[[i, 1]],
                z: c[[i, 2]],
                occupancy: occ[i],
            });
        }
        Ok(Self { inner: input })
    }

    /// Convenience: load an mmCIF from disk (testing / ad-hoc; the production
    /// path is Python's own pipeline feeding `from_atoms`).
    #[staticmethod]
    fn from_mmcif(path: &str) -> PyResult<Self> {
        let mm = bio_files::MmCif::load(std::path::Path::new(path))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut input = StructureInput::default();
        for r in &mm.residues {
            if matches!(r.res_type, bio_files::ResidueType::Water) {
                continue;
            }
            let res_name = match &r.res_type {
                bio_files::ResidueType::AminoAcid(aa) => {
                    aa.to_str(na_seq::AaIdent::ThreeLetters).to_string()
                }
                _ => continue,
            };
            for sn in &r.atom_sns {
                let Some(a) = mm.atoms.iter().find(|a| &a.serial_number == sn) else {
                    continue;
                };
                input.push(AtomInput {
                    chain_id: "A".to_string(),
                    res_seq: r.serial_number as i32,
                    res_name: res_name.clone(),
                    atom_name: a
                        .type_in_res
                        .as_ref()
                        .map(|t| t.to_string())
                        .or_else(|| a.type_in_res_general.clone())
                        .unwrap_or_default(),
                    element: a.element,
                    x: a.posit.x as f32,
                    y: a.posit.y as f32,
                    z: a.posit.z as f32,
                    occupancy: a.occupancy.unwrap_or(1.0),
                });
            }
        }
        Ok(Self { inner: input })
    }

    fn sequence(&self) -> PyResult<String> {
        self.inner.sequence().map_err(PyValueError::new_err)
    }

    fn residue_count(&self) -> usize {
        self.inner.residue_count()
    }
}

/// Build-environment recipe (v1.3.7). ONE `Env` drives both
/// `Engine.build(structure, env=e)` and
/// `Engine.mutate_with_solvent_reuse(structure, env=e)`: the long scalar
/// chain is defined once and can never drift between the two calls. All
/// fields are plain attributes — build once, tweak one knob, rebuild:
///
/// ```python
/// e = se.Env(ph=7.0, temp_k=310.0, pressure=0.0, ionic_strength_m=0.15)
/// eng = se.Engine.build(structure, env=e)
/// e.temp_k = 350.0                     # attribute is `temp_k`, not `temp`
/// hot = eng.mutate_with_solvent_reuse(structure, env=e)
/// ```
///
/// Passing `env=` together with any individual scalar raises (no silent
/// override ambiguity). The legacy positional style
/// `(structure, ph, temp, pressure, ionic_strength_m, relax_iters, tolerance)`
/// stays fully supported and un-deprecated.
#[pyclass(name = "Env", module = "spice_engine", skip_from_py_object)]
#[derive(Clone)]
pub struct PyEnv {
    #[pyo3(get, set)]
    ph: f32,
    #[pyo3(get, set)]
    temp_k: f32,
    #[pyo3(get, set)]
    pressure_bar: f32,
    #[pyo3(get, set)]
    ionic_strength_m: f32,
    /// Iteration cap of the build-tail L-BFGS minimization.
    #[pyo3(get, set)]
    relax_iters: usize,
    /// Minimization convergence tolerance.
    #[pyo3(get, set)]
    tolerance: f32,
    #[pyo3(get, set)]
    strict_incomplete: bool,
    #[pyo3(get, set)]
    mg_cl2_m: f32,
    #[pyo3(get, set)]
    ca_cl2_m: f32,
    #[pyo3(get, set)]
    sr_cl2_m: f32,
    #[pyo3(get, set)]
    ba_cl2_m: f32,
    #[pyo3(get, set)]
    redox_reducing: f32,
    /// JSON channel to the cosolvent presets/custom-spec parser.
    #[pyo3(get, set)]
    cosolvents_json: String,
    /// JSON channel to the general-salt registry parser.
    #[pyo3(get, set)]
    salts_json: String,
    /// Solvent box padding (Å) around the solute; 0 = engine default (10 Å,
    /// folded-state-sized). Denature/refold (PFDE) runs must raise this so
    /// the unfolded contour fits inside the cell (see env::EnvSpec::box_pad_a).
    #[pyo3(get, set)]
    box_pad_a: f32,
}

#[pymethods]
impl PyEnv {
    #[new]
    #[pyo3(signature = (ph = 7.0, temp_k = 310.0, pressure_bar = 1.0, ionic_strength_m = 0.0,
                        relax_iters = 2000, tolerance = 2.0, strict_incomplete = true,
                        mg_cl2_m = 0.0, ca_cl2_m = 0.0, sr_cl2_m = 0.0, ba_cl2_m = 0.0,
                        redox_reducing = 0.0, cosolvents_json = "", salts_json = "",
                        box_pad_a = 0.0))]
    // Python constructor mirrors every EnvSpec field; clippy's Rust-idiom
    // arg-count advice does not apply to a kwargs surface.
    #[allow(clippy::too_many_arguments)]
    fn new(
        ph: f32,
        temp_k: f32,
        pressure_bar: f32,
        ionic_strength_m: f32,
        relax_iters: usize,
        tolerance: f32,
        strict_incomplete: bool,
        mg_cl2_m: f32,
        ca_cl2_m: f32,
        sr_cl2_m: f32,
        ba_cl2_m: f32,
        redox_reducing: f32,
        cosolvents_json: &str,
        salts_json: &str,
        box_pad_a: f32,
    ) -> Self {
        Self {
            ph,
            temp_k,
            pressure_bar,
            ionic_strength_m,
            relax_iters,
            tolerance,
            strict_incomplete,
            mg_cl2_m,
            ca_cl2_m,
            sr_cl2_m,
            ba_cl2_m,
            redox_reducing,
            cosolvents_json: cosolvents_json.to_string(),
            salts_json: salts_json.to_string(),
            box_pad_a,
        }
    }

    /// Convenience alias: `Env(pressure=...)` reads like every other call
    /// site in the project; the canonical attribute stays `pressure_bar`.
    #[getter]
    fn pressure(&self) -> f32 {
        self.pressure_bar
    }

    #[setter]
    fn set_pressure(&mut self, v: f32) {
        self.pressure_bar = v;
    }

    /// The recipe as a plain dict (keys = attribute names).
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("ph", self.ph)?;
        d.set_item("temp_k", self.temp_k)?;
        d.set_item("pressure_bar", self.pressure_bar)?;
        d.set_item("ionic_strength_m", self.ionic_strength_m)?;
        d.set_item("relax_iters", self.relax_iters)?;
        d.set_item("tolerance", self.tolerance)?;
        d.set_item("strict_incomplete", self.strict_incomplete)?;
        d.set_item("mg_cl2_m", self.mg_cl2_m)?;
        d.set_item("ca_cl2_m", self.ca_cl2_m)?;
        d.set_item("sr_cl2_m", self.sr_cl2_m)?;
        d.set_item("ba_cl2_m", self.ba_cl2_m)?;
        d.set_item("redox_reducing", self.redox_reducing)?;
        d.set_item("cosolvents_json", &self.cosolvents_json)?;
        d.set_item("salts_json", &self.salts_json)?;
        d.set_item("box_pad_a", self.box_pad_a)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let salt = match (self.mg_cl2_m, self.ca_cl2_m, self.sr_cl2_m, self.ba_cl2_m) {
            (0.0, 0.0, 0.0, 0.0) => String::new(),
            (mg, ca, sr, ba) => format!(" mg={mg} ca={ca} sr={sr} ba={ba}"),
        };
        let cosolv = if self.cosolvents_json.is_empty() {
            String::new()
        } else {
            " +cosolvents".to_string()
        };
        let salts = if self.salts_json.is_empty() {
            String::new()
        } else {
            " +salts_json".to_string()
        };
        let boxp = if self.box_pad_a > 0.0 {
            format!(" box_pad_a={}", self.box_pad_a)
        } else {
            String::new()
        };
        format!(
            "<Env ph={} temp_k={} pressure_bar={} ionic_strength_m={} relax_iters={} tolerance={} strict={}{}{}{}{}>",
            self.ph,
            self.temp_k,
            self.pressure_bar,
            self.ionic_strength_m,
            self.relax_iters,
            self.tolerance,
            self.strict_incomplete,
            salt,
            cosolv,
            salts,
            boxp,
        )
    }
}

impl PyEnv {
    fn to_spec(&self) -> EnvSpec {
        EnvSpec {
            ph: self.ph,
            temp_k: self.temp_k,
            pressure_bar: self.pressure_bar,
            ionic_strength_m: self.ionic_strength_m,
            relax_iters: self.relax_iters,
            tolerance: self.tolerance,
            strict_incomplete: self.strict_incomplete,
            mg_cl2_m: self.mg_cl2_m,
            ca_cl2_m: self.ca_cl2_m,
            sr_cl2_m: self.sr_cl2_m,
            ba_cl2_m: self.ba_cl2_m,
            redox_reducing: self.redox_reducing,
            cosolvents_json: self.cosolvents_json.clone(),
            salts_json: self.salts_json.clone(),
            box_pad_a: self.box_pad_a,
        }
    }
}

/// Shared "scalars OR Env" front-door for build & mutate_with_solvent_reuse
/// (v1.3.7). Resolution rules live in the pure kernel
/// (`env::resolve_build_args`); this only marshals Python types and raises
/// the DeprecationWarning for explicitly-passed trailing scalars.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_env(
    py: Python<'_>,
    env: Option<PyRef<'_, PyEnv>>,
    ph: Option<f32>,
    temp: Option<f32>,
    pressure: Option<f32>,
    ionic_strength_m: Option<f32>,
    relax_iters: Option<usize>,
    tolerance: Option<f32>,
    strict_incomplete: Option<bool>,
    mg_molar: Option<f32>,
    ca_molar: Option<f32>,
    sr_molar: Option<f32>,
    ba_molar: Option<f32>,
    redox_reducing: Option<f32>,
    cosolvents_json: Option<&str>,
    salts_json: Option<&str>,
) -> PyResult<ResolvedBuild> {
    let scalars = BuildScalars {
        ph,
        temp,
        pressure,
        ionic_strength_m,
        relax_iters,
        tolerance,
        strict_incomplete,
        mg_molar,
        ca_molar,
        sr_molar,
        ba_molar,
        redox_reducing,
        cosolvents_json: cosolvents_json.map(str::to_owned),
        salts_json: salts_json.map(str::to_owned),
    };
    let spec = env.map(|e| e.to_spec());
    let resolved = resolve_build_args(&scalars, spec.as_ref()).map_err(PyValueError::new_err)?;
    warn_deprecated_scalars(py, &resolved)?;
    Ok(resolved)
}

/// Turn resolved scalars into `BuildOptions` (shared by build & mutate).
pub(super) fn build_options(r: &ResolvedBuild) -> PyResult<BuildOptions> {
    let d = BuildOptions::default();
    Ok(BuildOptions {
        env: r.env,
        cosolvents: crate::engine::md_core::cosolvent_presets::parse_cosolvents_json(
            &r.cosolvents_json,
        )
        .map_err(PyValueError::new_err)?,
        // v1.3.2 general electrolyte channel, e.g.
        // `[{"cation":"K+","anion":"Cl-","molarity":0.15}]` — names
        // resolve through the provenance-locked ion registry and the
        // stoichiometry is derived from their charges.
        salts: crate::engine::md_core::species::parse_salts_json(&r.salts_json)
            .map_err(PyValueError::new_err)?,
        relax_iters: Some(r.relax_iters),
        energy_minimization_tolerance: r.tolerance,
        strict_incomplete_residues: r.strict_incomplete,
        // 0.0 sentinel = engine default (10 A). Env-only knob; see
        // env::EnvSpec::box_pad_a for why denature/refold needs a big box.
        box_padding_angstrom: if r.box_pad_a > 0.0 {
            r.box_pad_a
        } else {
            d.box_padding_angstrom
        },
        ..d
    })
}

/// v1.3.7: trailing env scalars passed straight to build/mutate still work
/// but earn a DeprecationWarning pointing at `se.Env(...)`.
fn warn_deprecated_scalars(py: Python<'_>, r: &ResolvedBuild) -> PyResult<()> {
    if r.deprecated_used.is_empty() {
        return Ok(());
    }
    let category = py.get_type::<PyDeprecationWarning>();
    let msg = std::ffi::CString::new(format!(
        "spice_engine: {} passed directly to build()/mutate_with_solvent_reuse() \
         is deprecated - fold it into a reusable se.Env(...) object and pass env=... \
         (see docs/capabilities.md)",
        r.deprecated_used.join(", ")
    ))
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    PyErr::warn(py, &category, msg.as_c_str(), 2)
}
