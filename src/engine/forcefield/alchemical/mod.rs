//! Alchemical free-energy calculations for high-level solvation and LogP workflows.
//! This computes a result after varying simulation interactions between solute and solvent,
//! and measuring potential energy at each variation.
//!
//! # Overview
//!
//! Solvation free energies and partition coefficients can be estimated from
//! alchemical free-energy simulations using thermodynamic integration (TI):
//!
//! - Run **N separate MD simulations** at different λ values (e.g., 0.0, 0.05, ... 1.0),
//!     λ = 0 means the solute interacts normally with the solvent; λ = 1 means it is fully decoupled.
//!
//! - At each simulation frame, record **∂H/∂λ** — the derivative of the Hamiltonian
//!    with respect to λ, accumulated during the non-bonded force calculation.
//!    This is stored per frame in [`crate::engine::md_core::snapshot::SnapshotEnergyData::dh_dl`].
//!
//! - Average ⟨∂H/∂λ⟩ over each λ window's trajectory into a [`LambdaWindow`].
//!
//! - Compute **ΔG = ∫₀¹ ⟨∂H/∂λ⟩_λ dλ** via [`free_energy_ti`].
//!
//! # Running a λ window
//!
//! Use [`MdState::configure_alchemical_window`] before running each λ window. It
//! validates the molecule index and λ value and rebuilds the cached non-bonded
//! pair list so cross interactions with the alchemical molecule are marked for
//! alchemical handling.
//!
//! # Soft-core potentials
//! [GROMACS docs](https://manual.gromacs.org/nightly/reference-manual/functions/free-energy-interactions.html#soft-core-interactions-beutler-et-al)
//!
//! Near λ = 0 or 1, simple linear LJ coupling gives noisy endpoint derivatives
//! when two atoms overlap. For alchemical cross interactions we replace linear
//! LJ scaling with the Beutler et al. soft-core form used by GROMACS:
//!
//! ```text
//! V_sc(r, λ) = (1 - λ) V_LJ(r_A)
//! r_A = (r^6 + α σ_sc^6 λ^p)^(1/6)
//! ```
//!
//! Electrostatics are switched off before LJ soft-core decoupling to avoid the
//! unstable state where softened LJ permits charged-site overlap while Coulomb is
//! still active.
//!
//!
pub mod boresch;
pub mod estimators;
pub mod workflow;

pub use boresch::{BoreschAnchors, BoreschRestraint, V0_ANGSTROM3};
pub use estimators::{
    BarEstimate, FepEstimate, KB_KCAL_MOL_K, MbarEstimate, collect_window_with_autocorr,
    detect_equilibration, free_energy_bar, free_energy_fep_backward, free_energy_fep_forward,
    free_energy_mbar, free_energy_mbar_kcal, statistical_inefficiency, subsample_indices,
};
pub use workflow::{
    AbfeResult, AlchemicalLegConfig, AlchemicalLegResult, combine_abfe_cycle, run_decoupling_leg,
    run_restraint_leg,
};

use std::{
    error::Error,
    fmt::{self, Display, Formatter},
};

use crate::engine::md_core::{ComputationDevice, MdState, snapshot::Snapshot};

/// Beutler/GROMACS-style LJ soft-core alpha used for alchemical decoupling.
///
/// GROMACS exposes this as `sc-alpha`; common LJ decoupling setups use `0.5`.
pub const SOFT_CORE_ALPHA: f32 = 0.5;

/// Lambda power `p` in `r_A = (r^6 + alpha * sigma^6 * lambda^p)^(1/6)`.
///
/// GROMACS supports 1 and 2; 1 is the modern smoother default.
pub const SOFT_CORE_POWER: i32 = 1;

/// Minimum soft-core sigma in Angstrom.
///
/// GROMACS' default `sc-sigma` is 0.3 nm, which is 3.0 Angstrom.
pub const SOFT_CORE_SIGMA_MIN: f32 = 3.0;

/// Map a single 0..1 decoupling coordinate onto a staged solvent-decoupling path.
///
/// Stage 1, lambda 0.0..0.5: keep LJ fully coupled and linearly turn off Coulomb.
/// Stage 2, lambda 0.5..1.0: keep Coulomb off and soft-core decouple LJ.
///
/// This avoids the unstable state where softened LJ lets charged sites overlap
/// while most Coulomb attraction/repulsion is still active.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecouplingSchedule {
    pub coulomb_scale: f32,
    pub coulomb_dscale_dlambda: f32,
    pub lj_lambda: f32,
    pub lj_dlambda_dlambda: f32,
}

pub fn staged_decoupling_schedule(lambda: f64) -> DecouplingSchedule {
    let lambda = (lambda as f32).clamp(0.0, 1.0);

    if lambda < 0.5 {
        DecouplingSchedule {
            coulomb_scale: 1.0 - 2.0 * lambda,
            coulomb_dscale_dlambda: -2.0,
            lj_lambda: 0.0,
            lj_dlambda_dlambda: 0.0,
        }
    } else {
        DecouplingSchedule {
            coulomb_scale: 0.0,
            coulomb_dscale_dlambda: 0.0,
            lj_lambda: 2.0 * lambda - 1.0,
            lj_dlambda_dlambda: 2.0,
        }
    }
}

#[derive(Default, Clone)]
pub struct StateAlchemical {
    /// Index into `mol_start_indices` of the molecule being alchemically decoupled.
    ///
    /// When `Some(m)`, `take_snapshot` computes ∂H/∂λ for molecule m and stores it
    /// in each `Snapshot::dh_dl`.  Set `None` (the default) for ordinary MD.
    pub mol_idx: Option<usize>,
    /// Current lambda value for alchemical simulations, in [0, 1].
    ///
    /// λ = 0: solute fully coupled; λ = 1: solute fully decoupled.
    /// For thermodynamic integration, hold this fixed for the duration of one
    /// simulation window and sweep across multiple windows.
    pub lambda: f64,
    /// Instantaneous alchemical non-bonded derivative for the current step, in kcal/mol.
    ///
    /// This includes soft-core short-range LJ contributions and linearly scaled
    /// Coulomb/SPME cross contributions for the configured alchemical molecule.
    pub dh_dl: f64,
    /// Unscaled SPME reciprocal-space cross-interaction energy for the alchemical molecule.
    pub recip_cross_energy: f64,
    /// Optional 6-DOF Boresch orientational/positional restraint for ABFE complex legs.
    pub boresch: Option<boresch::BoreschRestraint>,
    /// Restraint coupling parameter λ_restr in [0, 1] (`0` = off, `1` = full harmonic restraint).
    pub restraint_lambda: f64,
    /// Unscaled instantaneous Boresch restraint energy V_restr(x), in kcal/mol.
    pub boresch_energy: f64,
    /// Instantaneous derivative ∂H/∂λ_restr = V_restr(x), in kcal/mol.
    pub dh_dl_restraint: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum AlchemicalError {
    EmptySnapshots,
    MissingDhDl,
    InvalidLambda(f64),
    InvalidTemperature(f64),
    InvalidFreeEnergy(f64),
    NotEnoughWindows(usize),
    NonFiniteMeanDhDl { lambda: f64, mean_dh_dl: f64 },
    UnsortedWindows { previous: f64, next: f64 },
    InvalidMoleculeIndex { mol_idx: usize, mol_count: usize },
    AlchemicalMoleculeNotSet,
    UnsupportedDevice(&'static str),
}

impl Display for AlchemicalError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySnapshots => write!(f, "snapshot slice is empty"),
            Self::MissingDhDl => write!(f, "no dh/dlambda values were recorded in the snapshots"),
            Self::InvalidLambda(lambda) => {
                write!(f, "lambda must be finite and in [0, 1], got {lambda}")
            }
            Self::InvalidTemperature(temperature) => {
                write!(
                    f,
                    "temperature must be finite and positive, got {temperature}"
                )
            }
            Self::InvalidFreeEnergy(dg) => write!(f, "free energy must be finite, got {dg}"),
            Self::NotEnoughWindows(n) => {
                write!(f, "at least two lambda windows are required, got {n}")
            }
            Self::NonFiniteMeanDhDl { lambda, mean_dh_dl } => write!(
                f,
                "mean dh/dlambda must be finite for lambda {lambda}, got {mean_dh_dl}"
            ),
            Self::UnsortedWindows { previous, next } => write!(
                f,
                "lambda windows must be strictly increasing, got {previous} followed by {next}"
            ),
            Self::InvalidMoleculeIndex { mol_idx, mol_count } => write!(
                f,
                "alchemical molecule index {mol_idx} is out of range for {mol_count} molecules"
            ),
            Self::AlchemicalMoleculeNotSet => {
                write!(f, "no alchemical molecule has been configured")
            }
            Self::UnsupportedDevice(message) => write!(f, "{message}"),
        }
    }
}

impl Error for AlchemicalError {}

/// Data collected from one MD run at a single fixed λ value.
///
/// Build this from a trajectory slice via [`collect_window`].
#[derive(Clone, Debug)]
pub struct LambdaWindow {
    /// The fixed λ value for this simulation window, in [0, 1].
    pub lambda: f64,
    /// Mean ∂H/∂λ for this window in kcal/mol, averaged over all trajectory frames.
    /// H here is the Hamiltonian: The total energy of the system.
    pub mean_dh_dl: f64,
    /// Standard error of the mean
    pub sem_dh_dl: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TiEstimate {
    /// Thermodynamic-integration free energy in kcal/mol.
    pub free_energy: f64,
    /// Propagated standard error in kcal/mol, if every λ window has a SEM.
    pub standard_error: f64,
}

/// Build a [`LambdaWindow`] from a slice of snapshots taken at one fixed λ value.
///
/// All snapshots must come from the same λ window. Uses the `dh_dl` field that
/// is recorded when snapshot energy data is written.
///
/// Snapshots without energy data are ignored, which is useful for trajectories
/// that contain positions more frequently than energies. An error is returned
/// when no usable `dh_dl` samples are present.
pub fn collect_window(
    lambda: f64,
    snapshots: &[Snapshot],
) -> Result<LambdaWindow, AlchemicalError> {
    let dh_dl: Vec<f64> = snapshots
        .iter()
        .filter_map(|s| s.energy_data.as_ref()?.dh_dl.map(f64::from))
        .collect();

    if dh_dl.is_empty() {
        return Err(AlchemicalError::MissingDhDl);
    }

    for &value in &dh_dl {
        if !value.is_finite() {
            return Err(AlchemicalError::NonFiniteMeanDhDl {
                lambda,
                mean_dh_dl: value,
            });
        }
    }

    let n = dh_dl.len() as f64;
    let mean = dh_dl.iter().sum::<f64>() / n;

    let sem = {
        let variance = dh_dl.iter().map(|v| (*v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (variance / n).sqrt()
    };

    Ok(LambdaWindow {
        lambda,
        mean_dh_dl: mean,
        sem_dh_dl: sem,
    })
}

/// Compute ΔG via **Thermodynamic Integration** (TI) using the trapezoidal rule.
///
/// ΔG = ∫₀¹ ⟨∂H/∂λ⟩_λ dλ ≈ Σᵢ ½(⟨∂H/∂λ⟩ᵢ + ⟨∂H/∂λ⟩ᵢ₊₁) · Δλᵢ
///
/// `windows` must be sorted by `lambda` in ascending order and span [0, 1]
/// (or whatever range was simulated — partial ranges give partial ΔG).
///
/// Returns ΔG in **kcal/mol**.  A positive value means decoupling costs energy
/// (solute prefers the solvent); a negative value means it is favourable to remove.
pub fn free_energy_ti(windows: &[LambdaWindow]) -> Result<f64, AlchemicalError> {
    if windows.len() < 2 {
        return Err(AlchemicalError::NotEnoughWindows(windows.len()));
    }

    for window in windows {
        if !window.mean_dh_dl.is_finite() {
            return Err(AlchemicalError::NonFiniteMeanDhDl {
                lambda: window.lambda,
                mean_dh_dl: window.mean_dh_dl,
            });
        }
    }

    for pair in windows.windows(2) {
        if pair[1].lambda <= pair[0].lambda {
            return Err(AlchemicalError::UnsortedWindows {
                previous: pair[0].lambda,
                next: pair[1].lambda,
            });
        }
    }

    Ok(windows
        .windows(2)
        .map(|w| 0.5 * (w[0].mean_dh_dl + w[1].mean_dh_dl) * (w[1].lambda - w[0].lambda))
        .sum())
}

pub fn free_energy_ti_with_sem(windows: &[LambdaWindow]) -> Result<TiEstimate, AlchemicalError> {
    Ok(TiEstimate {
        free_energy: free_energy_ti(windows)?,
        standard_error: integrate_ti_sem(windows).unwrap(),
    })
}

/// Mean fully-coupled alchemical interaction proxy from snapshots.
///
/// Use this for λ = 0 bookkeeping runs where the alchemical molecule remains physically
/// coupled, but `dh/dlambda` is recorded to estimate its interaction with the environment.
/// The sign is converted so more negative values indicate stronger attraction.
pub fn mean_coupled_interaction_kcal(snapshots: &[Snapshot]) -> Option<f32> {
    let mut sum = 0.0;
    let mut count = 0;

    for dh_dl in snapshots
        .iter()
        .filter_map(|snap| snap.energy_data.as_ref()?.dh_dl)
        .filter(|dh_dl| dh_dl.is_finite() && *dh_dl != 0.0)
    {
        sum += -dh_dl;
        count += 1;
    }

    (count > 0).then_some(sum / count as f32)
}

fn integrate_ti_sem(windows: &[LambdaWindow]) -> Option<f64> {
    let mut variance = 0.0;

    for pair in windows.windows(2) {
        let delta_lambda = pair[1].lambda - pair[0].lambda;
        let prefactor = 0.5 * delta_lambda;
        let sem_0 = pair[0].sem_dh_dl;
        let sem_1 = pair[1].sem_dh_dl;

        variance += prefactor.powi(2) * (sem_0.powi(2) + sem_1.powi(2));
    }

    Some(variance.sqrt())
}

// todo: Other than the build_all_neighbors call, this would make more sense as a
// todo: method on AlchemicalState
impl MdState {
    /// Enable alchemical decoupling for one molecule at a fixed λ value. This is the
    /// entry point to enable an alchemical computation for an MD run. The application
    /// sequences the λ values by setting up MD runs, and calling this with the appropraite
    /// λ.
    ///
    /// It validates the molecule index, stores the λ value, clears cached reciprocal data, and
    /// rebuilds non-bonded pairs so cross interactions with the selected molecule
    /// use alchemical LJ/Coulomb force handling.
    pub fn configure_alchemical_window(
        &mut self,
        dev: &ComputationDevice,
        mol_idx: usize,
        lambda: f64,
    ) -> Result<(), AlchemicalError> {
        if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
            return Err(AlchemicalError::InvalidLambda(lambda));
        }

        let mol_count = self.mol_start_indices.len();
        if mol_idx >= mol_count {
            return Err(AlchemicalError::InvalidMoleculeIndex { mol_idx, mol_count });
        }

        self.alchemical.mol_idx = Some(mol_idx);

        self.alchemical.lambda = lambda;
        self.alchemical.dh_dl = 0.0;
        self.spme_force_prev = None;

        // Changing the alchemical molecule flips `alch_interaction` on
        // existing pairs (geometry is unchanged), and the pair streams are
        // derived inside build_all_neighbors → setup_pairs. A narrower
        // "re-classify only" refresh is possible but deliberately NOT built:
        // measured on the reuse path, this rebuild is not the bottleneck
        // (head+neighbors+PME ≈0.4–0.8 s on 2LYZ — tests/rl_5ps_budget.rs
        // ledger), so the extra cache-invalidation complexity would buy noise,
        // not speed. Revisit only if alchemical windows become hot.
        self.build_all_neighbors(dev);

        Ok(())
    }

    /// Disable alchemical scaling and rebuild non-bonded pairs.
    pub fn clear_alchemical_window(&mut self, dev: &ComputationDevice) {
        self.alchemical.mol_idx = None;
        self.alchemical.lambda = 0.0;
        self.alchemical.dh_dl = 0.0;
        self.spme_force_prev = None;

        self.build_all_neighbors(dev);
    }

    pub(crate) fn alchemical_atom_range(&self) -> Option<(usize, usize)> {
        let mol_idx = self.alchemical.mol_idx?;
        let start = *self.mol_start_indices.get(mol_idx)?;

        let end = self
            .mol_start_indices
            .get(mol_idx + 1)
            .copied()
            .unwrap_or(self.atoms.len());

        Some((start, end))
    }

    /// Configure a 6-DOF Boresch restraint for ABFE complex simulations.
    pub fn configure_boresch_restraint(
        &mut self,
        restraint: boresch::BoreschRestraint,
        restraint_lambda: f64,
    ) -> Result<(), AlchemicalError> {
        if !restraint_lambda.is_finite() || !(0.0..=1.0).contains(&restraint_lambda) {
            return Err(AlchemicalError::InvalidLambda(restraint_lambda));
        }
        let n_atoms = self.atoms.len();
        for idx in restraint.anchors.as_array() {
            if idx >= n_atoms {
                return Err(AlchemicalError::InvalidMoleculeIndex {
                    mol_idx: idx,
                    mol_count: n_atoms,
                });
            }
        }
        self.alchemical.boresch = Some(restraint);
        self.alchemical.restraint_lambda = restraint_lambda;
        self.alchemical.boresch_energy = 0.0;
        self.alchemical.dh_dl_restraint = 0.0;
        Ok(())
    }

    /// Remove any active Boresch restraint.
    pub fn clear_boresch_restraint(&mut self) {
        self.alchemical.boresch = None;
        self.alchemical.restraint_lambda = 0.0;
        self.alchemical.boresch_energy = 0.0;
        self.alchemical.dh_dl_restraint = 0.0;
    }

    /// Evaluate and apply Boresch 6-DOF harmonic restraint forces and energy when active.
    pub(crate) fn apply_boresch_restraint(&mut self) {
        let Some(restraint) = self.alchemical.boresch else {
            return;
        };
        let pos: Vec<lin_alg::f32::Vec3> = self.atoms.iter().map(|a| a.posit).collect();
        let (e_unscaled, forces) = restraint.energy_and_forces(&pos, &self.cell);
        let rlam = self.alchemical.restraint_lambda.clamp(0.0, 1.0) as f32;
        for (idx, f) in forces {
            self.atoms[idx].force += f * rlam;
        }
        let e_scaled = (rlam as f64) * e_unscaled;
        self.potential_energy += e_scaled;
        self.potential_energy_bonded += e_scaled;
        self.alchemical.boresch_energy = e_unscaled;
        self.alchemical.dh_dl_restraint = e_unscaled;
    }

    /// Evaluate exact λ-dependent alchemical cross-energy + Boresch restraint energy at each
    /// target `(lambda, restraint_lambda)` state on the current configuration (for FEP/BAR/MBAR).
    /// Non-alchemical bonded and solvent terms cancel identically in `U_j(x) - U_i(x)`.
    pub fn evaluate_alchemical_energies(
        &self,
        lambdas: &[f64],
        restr_lambdas: Option<&[f64]>,
    ) -> Vec<f64> {
        use crate::engine::md_core::non_bonded::f_nonbonded_cpu;

        let mut out = Vec::with_capacity(lambdas.len());
        let mut dummy_virial = 0.0f64;

        for (k, &lam) in lambdas.iter().enumerate() {
            let lam_clamped = lam.clamp(0.0, 1.0);
            let mut e_sr = 0.0f64;

            if self.alchemical.mol_idx.is_some() {
                for p in &self.scalar_pairs {
                    if !p.alch_interaction {
                        continue;
                    }
                    let a_t = p.tgt.get(&self.atoms, &self.water);
                    let a_s = p.src.get(&self.atoms, &self.water);
                    let (_f, ee, _dd) = f_nonbonded_cpu(
                        &mut dummy_virial,
                        a_t,
                        a_s,
                        &self.cell,
                        p.scale_14,
                        &p.lj_indices,
                        &self.lj_tables,
                        p.calc_lj,
                        p.calc_coulomb,
                        &self.cfg.overrides,
                        self.cfg.spme_alpha,
                        self.cfg.coulomb_cutoff,
                        self.cfg.lj_cutoff,
                        Some(lam_clamped as f32),
                    );
                    e_sr += ee as f64;
                }
            }

            let sched = staged_decoupling_schedule(lam_clamped);
            let e_recip = (sched.coulomb_scale as f64) * self.alchemical.recip_cross_energy;
            let rlam = restr_lambdas
                .and_then(|v| v.get(k).copied())
                .unwrap_or(self.alchemical.restraint_lambda);
            let e_restr = rlam.clamp(0.0, 1.0) * self.alchemical.boresch_energy;

            out.push(e_sr + e_recip + e_restr);
        }
        out
    }
}
