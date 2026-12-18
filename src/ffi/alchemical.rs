//! Python bindings for alchemical free-energy calculations (FEP, BAR, MBAR, Boresch, ABFE).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::engine::PyEngine;
use crate::engine::md_core::alchemical::{
    AlchemicalLegConfig, BoreschAnchors, BoreschRestraint, free_energy_bar,
    free_energy_fep_backward, free_energy_fep_forward, free_energy_mbar_kcal,
    run_decoupling_leg, statistical_inefficiency,
};

#[pyfunction]
#[pyo3(signature = (delta_u_kcal, temp_k=298.15, backward=false))]
pub fn py_free_energy_fep(
    delta_u_kcal: Vec<f64>,
    temp_k: f64,
    backward: bool,
) -> PyResult<(f64, f64)> {
    let res = if backward {
        free_energy_fep_backward(&delta_u_kcal, temp_k)
    } else {
        free_energy_fep_forward(&delta_u_kcal, temp_k)
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((res.free_energy, res.standard_error))
}

#[pyfunction]
#[pyo3(signature = (w_f_kcal, w_r_kcal, temp_k=298.15))]
pub fn py_free_energy_bar(
    w_f_kcal: Vec<f64>,
    w_r_kcal: Vec<f64>,
    temp_k: f64,
) -> PyResult<(f64, f64)> {
    let res = free_energy_bar(&w_f_kcal, &w_r_kcal, temp_k)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((res.free_energy, res.standard_error))
}

#[pyfunction]
#[pyo3(signature = (e_kn_kcal, n_k, temp_k=298.15))]
pub fn py_free_energy_mbar<'py>(
    py: Python<'py>,
    e_kn_kcal: Vec<Vec<f64>>,
    n_k: Vec<usize>,
    temp_k: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = free_energy_mbar_kcal(&e_kn_kcal, &n_k, temp_k)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("free_energies", res.free_energies)?;
    d.set_item("delta_f", res.delta_f)?;
    d.set_item("delta_f_err", res.delta_f_err)?;
    d.set_item("overlap_matrix", res.overlap_matrix)?;
    d.set_item("min_adjacent_overlap", res.min_adjacent_overlap)?;
    d.set_item("converged", res.converged)?;
    Ok(d)
}

#[pyfunction]
pub fn py_statistical_inefficiency(series: Vec<f64>) -> f64 {
    statistical_inefficiency(&series)
}

#[pyfunction]
#[pyo3(signature = (r0, theta_a0_rad, theta_b0_rad, k_r=10.0, k_ang=10.0, temp_k=298.15))]
pub fn py_boresch_analytical_correction(
    r0: f64,
    theta_a0_rad: f64,
    theta_b0_rad: f64,
    k_r: f64,
    k_ang: f64,
    temp_k: f64,
) -> PyResult<f64> {
    let rest = BoreschRestraint {
        anchors: BoreschAnchors {
            r1: 0,
            r2: 1,
            r3: 2,
            l1: 3,
            l2: 4,
            l3: 5,
        },
        r0,
        theta_a0: theta_a0_rad,
        theta_b0: theta_b0_rad,
        phi_a0: 0.0,
        phi_b0: 0.0,
        phi_c0: 0.0,
        k_r,
        k_theta_a: k_ang,
        k_theta_b: k_ang,
        k_phi_a: k_ang,
        k_phi_b: k_ang,
        k_phi_c: k_ang,
    };
    rest.analytical_correction_off(temp_k)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn run_decoupling_dict<'py>(
    engine: &mut PyEngine,
    py: Python<'py>,
    mol_idx: usize,
    lambdas: Option<Vec<f64>>,
    equil_steps: usize,
    prod_steps: usize,
    sample_interval: usize,
    dt_ps: f32,
    temp_k: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mut cfg = AlchemicalLegConfig::default();
    if let Some(lams) = lambdas {
        cfg.lambdas = lams;
    }
    cfg.equil_steps = equil_steps;
    cfg.prod_steps = prod_steps;
    cfg.sample_interval = sample_interval;
    cfg.dt_ps = dt_ps;
    cfg.temp_k = temp_k;

    let res = run_decoupling_leg(&mut engine.engine.state, &engine.engine.dev, mol_idx, &cfg)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let d = PyDict::new(py);
    d.set_item("ti", res.ti.free_energy)?;
    d.set_item("ti_err", res.ti.standard_error)?;
    d.set_item("fep_forward", res.fep_forward)?;
    d.set_item("fep_backward", res.fep_backward)?;
    d.set_item("bar", res.bar_total)?;
    d.set_item("bar_err", res.bar_err)?;
    d.set_item("mbar", res.mbar.delta_f)?;
    d.set_item("mbar_err", res.mbar.delta_f_err)?;
    d.set_item("min_adjacent_overlap", res.mbar.min_adjacent_overlap)?;
    d.set_item("overlap_matrix", res.mbar.overlap_matrix)?;
    Ok(d)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_free_energy_fep, m)?)?;
    m.add_function(wrap_pyfunction!(py_free_energy_bar, m)?)?;
    m.add_function(wrap_pyfunction!(py_free_energy_mbar, m)?)?;
    m.add_function(wrap_pyfunction!(py_statistical_inefficiency, m)?)?;
    m.add_function(wrap_pyfunction!(py_boresch_analytical_correction, m)?)?;
    Ok(())
}
