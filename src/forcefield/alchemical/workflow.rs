//! High-level alchemical free-energy workflows:
//! - Staged decoupling leg (`run_decoupling_leg`) for solvation / LogP / complex decoupling
//! - Boresch restraint leg (`run_restraint_leg`) for ABFE
//! - Thermodynamic cycle combination (`combine_abfe_cycle`)

use super::{
    AlchemicalError, BoreschRestraint, LambdaWindow, MbarEstimate, TiEstimate, free_energy_bar,
    free_energy_fep_backward, free_energy_fep_forward, free_energy_mbar_kcal,
    free_energy_ti_with_sem, statistical_inefficiency,
};
use crate::engine::md_core::{ComputationDevice, MdState, barostat::SimBox};
use lin_alg::f32::Vec3;

#[derive(Clone, Debug)]
pub struct AlchemicalLegConfig {
    /// Sorted λ schedule in `[0.0, 1.0]`.
    pub lambdas: Vec<f64>,
    /// Equilibration MD steps per λ window.
    pub equil_steps: usize,
    /// Production MD steps per λ window.
    pub prod_steps: usize,
    /// Sampling interval (in MD steps) during production.
    pub sample_interval: usize,
    /// MD timestep in picoseconds (default `0.002`).
    pub dt_ps: f32,
    /// Simulation temperature in Kelvin (default `298.15`).
    pub temp_k: f64,
}

impl Default for AlchemicalLegConfig {
    fn default() -> Self {
        Self {
            lambdas: vec![
                0.0, 0.125, 0.25, 0.375, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0,
            ],
            equil_steps: 200,
            prod_steps: 500,
            sample_interval: 10,
            dt_ps: 0.002,
            temp_k: 298.15,
        }
    }
}

impl AlchemicalLegConfig {
    pub fn default_restraint() -> Self {
        Self {
            lambdas: vec![0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct AlchemicalLegResult {
    pub lambdas: Vec<f64>,
    pub ti: TiEstimate,
    pub fep_forward: f64,
    pub fep_backward: f64,
    pub bar_total: f64,
    pub bar_err: f64,
    pub mbar: MbarEstimate,
    pub per_window_g: Vec<f64>,
}

fn validate_leg_cfg(cfg: &AlchemicalLegConfig) -> Result<(), AlchemicalError> {
    if cfg.lambdas.len() < 2 {
        return Err(AlchemicalError::NotEnoughWindows(cfg.lambdas.len()));
    }
    for &lam in &cfg.lambdas {
        if !lam.is_finite() || !(0.0..=1.0).contains(&lam) {
            return Err(AlchemicalError::InvalidLambda(lam));
        }
    }
    for pair in cfg.lambdas.windows(2) {
        if pair[1] <= pair[0] {
            return Err(AlchemicalError::UnsortedWindows {
                previous: pair[0],
                next: pair[1],
            });
        }
    }
    if !cfg.temp_k.is_finite() || cfg.temp_k <= 0.0 {
        return Err(AlchemicalError::InvalidTemperature(cfg.temp_k));
    }
    Ok(())
}

fn finish_leg_analysis(
    lambdas: Vec<f64>,
    windows: Vec<LambdaWindow>,
    per_window_g: Vec<f64>,
    per_window_samples: Vec<Vec<Vec<f64>>>,
    temp_k: f64,
) -> Result<AlchemicalLegResult, AlchemicalError> {
    let k_states = lambdas.len();
    let ti = free_energy_ti_with_sem(&windows)?;

    let mut fep_forward = 0.0;
    let mut fep_backward = 0.0;
    let mut bar_total = 0.0;
    let mut bar_var = 0.0;

    for k in 0..(k_states - 1) {
        let wf: Vec<f64> = per_window_samples[k]
            .iter()
            .map(|e| e[k + 1] - e[k])
            .collect();
        let wr: Vec<f64> = per_window_samples[k + 1]
            .iter()
            .map(|e| e[k] - e[k + 1])
            .collect();
        fep_forward += free_energy_fep_forward(&wf, temp_k)?.free_energy;
        fep_backward += free_energy_fep_backward(&wr, temp_k)?.free_energy;
        let bar = free_energy_bar(&wf, &wr, temp_k)?;
        bar_total += bar.free_energy;
        bar_var += bar.standard_error * bar.standard_error;
    }

    let n_k: Vec<usize> = per_window_samples.iter().map(|s| s.len()).collect();
    let n_total: usize = n_k.iter().sum();
    let mut e_kn = vec![Vec::with_capacity(n_total); k_states];
    for samples in &per_window_samples {
        for e_row in samples {
            for state_idx in 0..k_states {
                e_kn[state_idx].push(e_row[state_idx]);
            }
        }
    }
    let mbar = free_energy_mbar_kcal(&e_kn, &n_k, temp_k)?;

    Ok(AlchemicalLegResult {
        lambdas,
        ti,
        fep_forward,
        fep_backward,
        bar_total,
        bar_err: bar_var.sqrt(),
        mbar,
        per_window_g,
    })
}

/// Run a full alchemical decoupling leg for molecule `mol_idx` across `cfg.lambdas`,
/// returning TI, Zwanzig FEP (forward/backward), BAR, and MBAR + overlap diagnostics.
pub fn run_decoupling_leg(
    state: &mut MdState,
    dev: &ComputationDevice,
    mol_idx: usize,
    cfg: &AlchemicalLegConfig,
) -> Result<AlchemicalLegResult, AlchemicalError> {
    validate_leg_cfg(cfg)?;
    let ref_pos: Vec<Vec3> = state.atoms.iter().map(|a| a.posit).collect();
    let ref_cell: SimBox = state.cell;
    let interval = cfg.sample_interval.max(1);
    let k_states = cfg.lambdas.len();

    let mut windows = Vec::with_capacity(k_states);
    let mut per_window_g = Vec::with_capacity(k_states);
    let mut per_window_samples: Vec<Vec<Vec<f64>>> = Vec::with_capacity(k_states);

    for &lam in &cfg.lambdas {
        state.set_state_rebuild(dev, &ref_pos, &ref_cell);
        state.configure_alchemical_window(dev, mol_idx, lam)?;

        for _ in 0..cfg.equil_steps {
            state.step(dev, cfg.dt_ps, None);
        }

        let mut dh_dl_vals = Vec::new();
        let mut e_samples = Vec::new();
        for step_idx in 0..cfg.prod_steps {
            state.step(dev, cfg.dt_ps, None);
            if step_idx % interval == 0 {
                dh_dl_vals.push(state.alchemical.dh_dl);
                e_samples.push(state.evaluate_alchemical_energies(&cfg.lambdas, None));
            }
        }
        if dh_dl_vals.is_empty() {
            dh_dl_vals.push(state.alchemical.dh_dl);
            e_samples.push(state.evaluate_alchemical_energies(&cfg.lambdas, None));
        }

        let g = statistical_inefficiency(&dh_dl_vals);
        let n = dh_dl_vals.len() as f64;
        let mean = dh_dl_vals.iter().sum::<f64>() / n;
        let sem = if dh_dl_vals.len() > 1 {
            let var = dh_dl_vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
            (var / (n / g).max(1.0)).sqrt()
        } else {
            0.0
        };

        windows.push(LambdaWindow {
            lambda: lam,
            mean_dh_dl: mean,
            sem_dh_dl: sem,
        });
        per_window_g.push(g);
        per_window_samples.push(e_samples);
    }

    state.set_state_rebuild(dev, &ref_pos, &ref_cell);
    state.clear_alchemical_window(dev);

    finish_leg_analysis(
        cfg.lambdas.clone(),
        windows,
        per_window_g,
        per_window_samples,
        cfg.temp_k,
    )
}

/// Run a Boresch restraint turn-on leg at fully coupled `lambda = 0.0` across `cfg.lambdas`.
pub fn run_restraint_leg(
    state: &mut MdState,
    dev: &ComputationDevice,
    mol_idx: usize,
    restraint: &BoreschRestraint,
    cfg: &AlchemicalLegConfig,
) -> Result<AlchemicalLegResult, AlchemicalError> {
    validate_leg_cfg(cfg)?;
    let ref_pos: Vec<Vec3> = state.atoms.iter().map(|a| a.posit).collect();
    let ref_cell: SimBox = state.cell;
    let interval = cfg.sample_interval.max(1);
    let k_states = cfg.lambdas.len();
    let zeros = vec![0.0; k_states];

    let mut windows = Vec::with_capacity(k_states);
    let mut per_window_g = Vec::with_capacity(k_states);
    let mut per_window_samples: Vec<Vec<Vec<f64>>> = Vec::with_capacity(k_states);

    for &rlam in &cfg.lambdas {
        state.set_state_rebuild(dev, &ref_pos, &ref_cell);
        state.configure_alchemical_window(dev, mol_idx, 0.0)?;
        state.configure_boresch_restraint(*restraint, rlam)?;

        for _ in 0..cfg.equil_steps {
            state.step(dev, cfg.dt_ps, None);
        }

        let mut dh_dl_vals = Vec::new();
        let mut e_samples = Vec::new();
        for step_idx in 0..cfg.prod_steps {
            state.step(dev, cfg.dt_ps, None);
            if step_idx % interval == 0 {
                dh_dl_vals.push(state.alchemical.dh_dl_restraint);
                e_samples.push(state.evaluate_alchemical_energies(&zeros, Some(&cfg.lambdas)));
            }
        }
        if dh_dl_vals.is_empty() {
            dh_dl_vals.push(state.alchemical.dh_dl_restraint);
            e_samples.push(state.evaluate_alchemical_energies(&zeros, Some(&cfg.lambdas)));
        }

        let g = statistical_inefficiency(&dh_dl_vals);
        let n = dh_dl_vals.len() as f64;
        let mean = dh_dl_vals.iter().sum::<f64>() / n;
        let sem = if dh_dl_vals.len() > 1 {
            let var = dh_dl_vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
            (var / (n / g).max(1.0)).sqrt()
        } else {
            0.0
        };

        windows.push(LambdaWindow {
            lambda: rlam,
            mean_dh_dl: mean,
            sem_dh_dl: sem,
        });
        per_window_g.push(g);
        per_window_samples.push(e_samples);
    }

    state.set_state_rebuild(dev, &ref_pos, &ref_cell);
    state.clear_boresch_restraint();
    state.clear_alchemical_window(dev);

    finish_leg_analysis(
        cfg.lambdas.clone(),
        windows,
        per_window_g,
        per_window_samples,
        cfg.temp_k,
    )
}

#[derive(Clone, Debug)]
pub struct AbfeResult {
    /// Standard absolute binding free energy ΔG°_bind (MBAR) in kcal/mol.
    pub dg_bind_mbar: f64,
    /// Propagated standard error of `dg_bind_mbar` in kcal/mol.
    pub dg_bind_mbar_err: f64,
    /// Standard absolute binding free energy ΔG°_bind (TI) in kcal/mol.
    pub dg_bind_ti: f64,
    /// Standard absolute binding free energy ΔG°_bind (BAR) in kcal/mol.
    pub dg_bind_bar: f64,
    /// Solvent decoupling ΔG_solv^decouple (MBAR) in kcal/mol.
    pub dg_solv_decouple: f64,
    /// Complex decoupling ΔG_complex^decouple (MBAR) in kcal/mol.
    pub dg_complex_decouple: f64,
    /// Complex restraint turn-on ΔG_complex^restr,on (MBAR) in kcal/mol.
    pub dg_complex_restr_on: f64,
    /// Boresch (2003) analytical restraint release ΔG_restr^off,analytic in kcal/mol.
    pub dg_restr_off_analytic: f64,
}

/// Combine the double-decoupling ABFE cycle:
/// `ΔG°_bind = ΔG_solv^decouple - ΔG_complex^decouple - ΔG_complex^restr,on - ΔG_restr^off,analytic`
pub fn combine_abfe_cycle(
    solv_decouple: &AlchemicalLegResult,
    complex_decouple: &AlchemicalLegResult,
    complex_restr_on: &AlchemicalLegResult,
    boresch_off_analytic: f64,
) -> AbfeResult {
    let dg_bind_mbar = solv_decouple.mbar.delta_f
        - complex_decouple.mbar.delta_f
        - complex_restr_on.mbar.delta_f
        - boresch_off_analytic;
    let dg_bind_mbar_err = (solv_decouple.mbar.delta_f_err.powi(2)
        + complex_decouple.mbar.delta_f_err.powi(2)
        + complex_restr_on.mbar.delta_f_err.powi(2))
    .sqrt();

    let dg_bind_ti = solv_decouple.ti.free_energy
        - complex_decouple.ti.free_energy
        - complex_restr_on.ti.free_energy
        - boresch_off_analytic;
    let dg_bind_bar = solv_decouple.bar_total
        - complex_decouple.bar_total
        - complex_restr_on.bar_total
        - boresch_off_analytic;

    AbfeResult {
        dg_bind_mbar,
        dg_bind_mbar_err,
        dg_bind_ti,
        dg_bind_bar,
        dg_solv_decouple: solv_decouple.mbar.delta_f,
        dg_complex_decouple: complex_decouple.mbar.delta_f,
        dg_complex_restr_on: complex_restr_on.mbar.delta_f,
        dg_restr_off_analytic: boresch_off_analytic,
    }
}
