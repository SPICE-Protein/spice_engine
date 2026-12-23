//! Statistical-mechanics estimators for alchemical free-energy calculations:
//! - Autocorrelation & equilibration detection (Chodera et al. 2007; Chodera 2016)
//! - Zwanzig exponential averaging / FEP (Zwanzig 1954)
//! - Bennett Acceptance Ratio / BAR (Bennett 1976; Shirts & Pande 2005)
//! - Multistate Bennett Acceptance Ratio / MBAR + overlap matrix (Shirts & Chodera 2008; Klimovich et al. 2015)

use super::{AlchemicalError, LambdaWindow};
use crate::engine::md_core::snapshot::Snapshot;

/// Boltzmann constant in kcal/(mol·K) (CODATA 2018 exact SI value).
pub const KB_KCAL_MOL_K: f64 = 0.001_987_204_258_640_83;

fn validate_temp(temp_k: f64) -> Result<f64, AlchemicalError> {
    if !temp_k.is_finite() || temp_k <= 0.0 {
        return Err(AlchemicalError::InvalidTemperature(temp_k));
    }
    Ok(1.0 / (KB_KCAL_MOL_K * temp_k))
}

fn log_sum_exp(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NEG_INFINITY;
    }
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let sum: f64 = vals.iter().map(|&v| (v - m).exp()).sum();
    m + sum.ln()
}

// ---------------------------------------------------------------------------
// Chodera (2007, 2016) Autocorrelation & Equilibration Detection
// ---------------------------------------------------------------------------

/// Compute the statistical inefficiency `g = 1 + 2 * sum_{t=1}^{t_max} (1 - t/N) C(t)`
/// following Chodera et al. (*J. Chem. Theory Comput.* 2007, 3, 26–41), truncating at
/// the first non-positive autocorrelation `C(t) <= 0`. Returns `g >= 1.0`.
pub fn statistical_inefficiency(series: &[f64]) -> f64 {
    let n = series.len();
    if n < 4 {
        return 1.0;
    }
    let nf = n as f64;
    let mean = series.iter().sum::<f64>() / nf;
    let var = series.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / nf;
    if !var.is_finite() || var <= 1e-18 {
        return 1.0;
    }

    let mut g = 1.0;
    let mut t = 1usize;
    while t < n - 1 {
        let count = n - t;
        let mut cov = 0.0;
        for i in 0..count {
            cov += (series[i] - mean) * (series[i + t] - mean);
        }
        let c_t = cov / (count as f64 * var);
        if !c_t.is_finite() || c_t <= 0.0 {
            break;
        }
        g += 2.0 * (1.0 - (t as f64) / nf) * c_t;
        t += 1;
    }
    g.max(1.0)
}

/// Automated equilibration detection (Chodera, *J. Chem. Theory Comput.* 2016, 12, 1799–1805):
/// finds the burn-in index `t0` that maximizes `N_eff = (N - t0) / g(t0)`.
/// Returns `(t0, g, n_eff)`.
pub fn detect_equilibration(series: &[f64]) -> (usize, f64, f64) {
    let n = series.len();
    if n < 8 {
        return (0, 1.0, n as f64);
    }
    let stride = (n / 50).max(1);
    let mut best = (0usize, 1.0f64, 0.0f64);
    let mut t0 = 0usize;
    while t0 <= n / 2 {
        let sub = &series[t0..];
        let g = statistical_inefficiency(sub);
        let neff = (sub.len() as f64) / g;
        if neff > best.2 {
            best = (t0, g, neff);
        }
        t0 += stride;
    }
    best
}

/// Uniformly subsample indices `[0..len)` by stride `g.max(1.0)`.
pub fn subsample_indices(len: usize, g: f64) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    let step = g.max(1.0);
    let mut out = Vec::new();
    let mut pos = 0.0f64;
    while (pos.floor() as usize) < len {
        let idx = pos.floor() as usize;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
        pos += step;
    }
    out
}

/// Build a [`LambdaWindow`] from trajectory snapshots, adjusting `sem_dh_dl` by the
/// Chodera statistical inefficiency `g` (`N_eff = N / g`). Returns `(window, g)`.
pub fn collect_window_with_autocorr(
    lambda: f64,
    snapshots: &[Snapshot],
) -> Result<(LambdaWindow, f64), AlchemicalError> {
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
    let g = statistical_inefficiency(&dh_dl);
    let neff = (n / g).max(1.0);
    let sem = if dh_dl.len() > 1 {
        let variance = dh_dl.iter().map(|v| (*v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (variance / neff).sqrt()
    } else {
        0.0
    };

    Ok((
        LambdaWindow {
            lambda,
            mean_dh_dl: mean,
            sem_dh_dl: sem,
        },
        g,
    ))
}

// ---------------------------------------------------------------------------
// Zwanzig (1954) Exponential Averaging (FEP)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct FepEstimate {
    pub free_energy: f64,
    pub standard_error: f64,
}

/// Forward Zwanzig FEP estimator:
/// `ΔG = -k_B T ln <exp(-β ΔU)>` where `delta_u_kcal[i] = U_1(x_i) - U_0(x_i)`
/// evaluated on equilibrium samples drawn from state `0`.
pub fn free_energy_fep_forward(
    delta_u_kcal: &[f64],
    temp_k: f64,
) -> Result<FepEstimate, AlchemicalError> {
    let beta = validate_temp(temp_k)?;
    if delta_u_kcal.is_empty() {
        return Err(AlchemicalError::EmptySnapshots);
    }
    let mut neg_beta_du = Vec::with_capacity(delta_u_kcal.len());
    for &du in delta_u_kcal {
        if !du.is_finite() {
            return Err(AlchemicalError::InvalidFreeEnergy(du));
        }
        neg_beta_du.push(-beta * du);
    }

    let n = neg_beta_du.len() as f64;
    let max_x = neg_beta_du
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = neg_beta_du.iter().map(|&x| (x - max_x).exp()).collect();
    let w_mean = weights.iter().sum::<f64>() / n;
    let dg = -(max_x + w_mean.ln()) / beta;

    let sem = if weights.len() > 1 && w_mean > 0.0 {
        let var_w = weights.iter().map(|&w| (w - w_mean).powi(2)).sum::<f64>() / (n - 1.0);
        let sem_w = (var_w / n).sqrt();
        (sem_w / w_mean) / beta
    } else {
        0.0
    };

    Ok(FepEstimate {
        free_energy: dg,
        standard_error: sem,
    })
}

/// Backward Zwanzig FEP estimator:
/// `ΔG(0 -> 1) = +k_B T ln <exp(-β ΔU_rev)>` where `delta_u_reverse_kcal[i] = U_0(x_i) - U_1(x_i)`
/// evaluated on equilibrium samples drawn from state `1`.
pub fn free_energy_fep_backward(
    delta_u_reverse_kcal: &[f64],
    temp_k: f64,
) -> Result<FepEstimate, AlchemicalError> {
    let est = free_energy_fep_forward(delta_u_reverse_kcal, temp_k)?;
    Ok(FepEstimate {
        free_energy: -est.free_energy,
        standard_error: est.standard_error,
    })
}

// ---------------------------------------------------------------------------
// Bennett (1976) Acceptance Ratio (BAR)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct BarEstimate {
    pub free_energy: f64,
    pub standard_error: f64,
    pub converged: bool,
    pub iterations: usize,
}

/// Bennett Acceptance Ratio (Bennett 1976, *J. Comput. Phys.* 22, 245–268; Shirts & Pande 2005):
/// - `w_f_kcal`: `U_1(x) - U_0(x)` sampled from state `0` (`N_F` samples)
/// - `w_r_kcal`: `U_0(x) - U_1(x)` sampled from state `1` (`N_R` samples)
/// Returns `ΔG(0 -> 1)` and asymptotic standard error in kcal/mol.
pub fn free_energy_bar(
    w_f_kcal: &[f64],
    w_r_kcal: &[f64],
    temp_k: f64,
) -> Result<BarEstimate, AlchemicalError> {
    let beta = validate_temp(temp_k)?;
    if w_f_kcal.is_empty() || w_r_kcal.is_empty() {
        return Err(AlchemicalError::EmptySnapshots);
    }
    for &w in w_f_kcal.iter().chain(w_r_kcal.iter()) {
        if !w.is_finite() {
            return Err(AlchemicalError::InvalidFreeEnergy(w));
        }
    }

    let nf = w_f_kcal.len() as f64;
    let nr = w_r_kcal.len() as f64;
    let m_bias = (nf / nr).ln();

    let fermi = |x: f64| -> f64 {
        if x > 40.0 {
            (-x).exp()
        } else if x < -40.0 {
            1.0
        } else {
            1.0 / (1.0 + x.exp())
        }
    };

    // h(df) is strictly monotonically increasing in df.
    let eval_h_dh = |df: f64| -> (f64, f64) {
        let mut h = 0.0;
        let mut dh = 0.0;
        for &wf in w_f_kcal {
            let f = fermi(m_bias + beta * wf - df);
            h += f;
            dh += f * (1.0 - f);
        }
        for &wr in w_r_kcal {
            let f = fermi(-m_bias + beta * wr + df);
            h -= f;
            dh += f * (1.0 - f);
        }
        (h, dh)
    };

    // Initial bracket via forward/backward FEP midpoint, expanded if needed.
    let mut lo = -500.0;
    let mut hi = 500.0;
    while eval_h_dh(lo).0 > 0.0 {
        lo *= 2.0;
    }
    while eval_h_dh(hi).0 < 0.0 {
        hi *= 2.0;
    }

    let mut df = 0.5 * (lo + hi);
    let mut converged = false;
    let mut iterations = 0usize;

    for it in 1..=200 {
        iterations = it;
        let (h, dh) = eval_h_dh(df);
        if h < 0.0 {
            lo = lo.max(df);
        } else {
            hi = hi.min(df);
        }
        if h.abs() < 1e-12 || (hi - lo).abs() < 1e-12 {
            converged = true;
            break;
        }
        let next = if dh > 1e-15 {
            df - h / dh
        } else {
            0.5 * (lo + hi)
        };
        df = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }

    // Bennett / Shirts & Pande (2005) asymptotic variance:
    // var(df) = 1 / sum(f*(1-f)) - (N_F + N_R) / (N_F * N_R)
    let (_h, a_sum) = eval_h_dh(df);
    let var_df = if a_sum > 1e-15 {
        (1.0 / a_sum - (nf + nr) / (nf * nr)).max(0.0)
    } else {
        0.0
    };

    Ok(BarEstimate {
        free_energy: df / beta,
        standard_error: var_df.sqrt() / beta,
        converged,
        iterations,
    })
}

// ---------------------------------------------------------------------------
// Shirts & Chodera (2008) MBAR + Klimovich et al. (2015) Overlap Matrix
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct MbarEstimate {
    /// Dimensionless-converted free energies `f_k / beta` in kcal/mol (`free_energies[0] == 0.0`).
    pub free_energies: Vec<f64>,
    /// Free energy difference `free_energies[K - 1] - free_energies[0]` in kcal/mol.
    pub delta_f: f64,
    /// Asymptotic standard error of `delta_f` in kcal/mol (Shirts & Chodera 2008 Eq. 8).
    pub delta_f_err: f64,
    /// Full `K x K` asymptotic covariance matrix in `(kcal/mol)^2`.
    pub covariance_kcal2: Vec<Vec<f64>>,
    /// `K x K` overlap matrix `O_{ij} = N_j sum_n W_{ni} W_{nj}` (row-stochastic).
    pub overlap_matrix: Vec<Vec<f64>>,
    /// Minimum adjacent-state overlap `min_i min(O[i][i+1], O[i+1][i])`.
    /// Klimovich et al. (2015) recommend `>= 0.03`.
    pub min_adjacent_overlap: f64,
    pub converged: bool,
    pub iterations: usize,
}

/// Pure-Rust Jacobi eigensolver for a real symmetric `k x k` matrix `A`.
/// Returns `(eigenvalues, eigenvectors_columns)` where `A = V diag(lambda) V^T`.
fn jacobi_symmetric_eigen(a: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut d = a.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }
    if n <= 1 {
        let evals = if n == 1 { vec![d[0][0]] } else { Vec::new() };
        return (evals, v);
    }

    let max_sweeps = 100 * n * n;
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = d[i][j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-13 {
            break;
        }
        let app = d[p][p];
        let aqq = d[q][q];
        let apq = d[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        d[p][p] = app - t * apq;
        d[q][q] = aqq + t * apq;
        d[p][q] = 0.0;
        d[q][p] = 0.0;

        for r in 0..n {
            if r != p && r != q {
                let drp = d[r][p];
                let drq = d[r][q];
                d[r][p] = c * drp - s * drq;
                d[p][r] = d[r][p];
                d[r][q] = s * drp + c * drq;
                d[q][r] = d[r][q];
            }
        }
        for r in 0..n {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    let evals = (0..n).map(|i| d[i][i]).collect();
    (evals, v)
}

/// Solve a dense linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut max_v = a[i][i].abs();
        for r in (i + 1)..n {
            if a[r][i].abs() > max_v {
                max_v = a[r][i].abs();
                piv = r;
            }
        }
        if max_v < 1e-14 {
            return None;
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = a[i][i];
        for r in (i + 1)..n {
            let factor = a[r][i] / diag;
            if factor == 0.0 {
                continue;
            }
            for c in i..n {
                a[r][c] -= factor * a[i][c];
            }
            b[r] -= factor * b[i];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for c in (i + 1)..n {
            sum -= a[i][c] * x[c];
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}

/// Multistate Bennett Acceptance Ratio (Shirts & Chodera 2008, *J. Chem. Phys.* 129, 124105).
///
/// - `u_kn`: `K x N_total` matrix of **reduced** (dimensionless) potentials `u_k(x_n) = beta * U_k(x_n)`
/// - `n_k`: sample counts `[N_0, ..., N_{K-1}]` whose sum equals `N_total`
/// - `temp_k`: temperature in Kelvin (used to convert dimensionless results to kcal/mol)
pub fn free_energy_mbar(
    u_kn: &[Vec<f64>],
    n_k: &[usize],
    temp_k: f64,
) -> Result<MbarEstimate, AlchemicalError> {
    let beta = validate_temp(temp_k)?;
    let k_states = n_k.len();
    if k_states < 2 || u_kn.len() != k_states {
        return Err(AlchemicalError::NotEnoughWindows(k_states));
    }
    let n_total: usize = n_k.iter().sum();
    if n_total == 0 || u_kn.iter().any(|row| row.len() != n_total) {
        return Err(AlchemicalError::EmptySnapshots);
    }
    for row in u_kn {
        for &u in row {
            if !u.is_finite() {
                return Err(AlchemicalError::InvalidFreeEnergy(u));
            }
        }
    }

    let active_states: Vec<usize> = (0..k_states).filter(|&k| n_k[k] > 0).collect();
    if active_states.len() < 2 {
        return Err(AlchemicalError::NotEnoughWindows(active_states.len()));
    }

    let log_n: Vec<f64> = n_k
        .iter()
        .map(|&n| {
            if n > 0 {
                (n as f64).ln()
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    // Initialize f_k with chain of adjacent Zwanzig averages so Newton converges rapidly.
    let mut f = vec![0.0f64; k_states];
    let mut offset = 0usize;
    for k in 0..(k_states - 1) {
        let nk = n_k[k];
        if nk > 0 {
            let vals: Vec<f64> = (offset..offset + nk)
                .map(|n| -(u_kn[k + 1][n] - u_kn[k][n]))
                .collect();
            f[k + 1] = f[k] - (log_sum_exp(&vals) - (nk as f64).ln());
            offset += nk;
        } else {
            f[k + 1] = f[k];
        }
    }
    let f0 = f[0];
    for fk in &mut f {
        *fk -= f0;
    }

    // Helper: compute log_denom[n] = ln sum_k N_k exp(f_k - u_k(x_n)),
    // W[n][k] = exp(f_k - u_k(x_n) - log_denom[n]), and self-consistent update f_sc[i].
    let compute_weights_and_sc = |f_cur: &[f64]| -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut w = vec![vec![0.0; k_states]; n_total];
        let mut terms = vec![0.0; k_states];
        let mut log_sum_w = vec![f64::NEG_INFINITY; k_states];

        for n in 0..n_total {
            for k in 0..k_states {
                terms[k] = if n_k[k] > 0 {
                    log_n[k] + f_cur[k] - u_kn[k][n]
                } else {
                    f64::NEG_INFINITY
                };
            }
            let ld = log_sum_exp(&terms);
            for k in 0..k_states {
                let lw = f_cur[k] - u_kn[k][n] - ld;
                w[n][k] = lw.exp();
            }
            for i in 0..k_states {
                let val = -u_kn[i][n] - ld;
                if log_sum_w[i] == f64::NEG_INFINITY {
                    log_sum_w[i] = val;
                } else {
                    let m = log_sum_w[i].max(val);
                    log_sum_w[i] = m + ((log_sum_w[i] - m).exp() + (val - m).exp()).ln();
                }
            }
        }
        let mut f_sc: Vec<f64> = log_sum_w.into_iter().map(|v| -v).collect();
        let shift = f_sc[0];
        for v in &mut f_sc {
            *v -= shift;
        }
        (w, f_sc)
    };

    // Solve g(f) = 0 with gauge f[0] = 0 using Newton-Raphson + self-consistent fallback.
    // Gradient of convex MBAR objective L(f) wrt f_i (i >= 1):
    //   grad_i = N_i * (1 - sum_n W_{ni})
    // Hessian:
    //   H_{ij} = delta_{ij} N_i sum_n W_{ni} - N_i N_j sum_n W_{ni} W_{nj}
    let mut converged = false;
    let mut iterations = 0usize;
    let dim = k_states - 1;

    for it in 1..=250 {
        iterations = it;
        let (w, f_sc) = compute_weights_and_sc(&f);
        let max_diff = f
            .iter()
            .zip(&f_sc)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        if max_diff < 1e-10 {
            f = f_sc;
            converged = true;
            break;
        }

        // Try Newton step on reduced coordinates (1..K).
        let mut took_newton = false;
        if dim > 0 {
            let mut sum_w = vec![0.0; k_states];
            for n in 0..n_total {
                for k in 0..k_states {
                    sum_w[k] += w[n][k];
                }
            }
            let mut grad = vec![0.0; dim];
            let mut hess = vec![vec![0.0; dim]; dim];
            for i in 0..dim {
                let si = i + 1;
                let ni = n_k[si] as f64;
                grad[i] = ni * (1.0 - sum_w[si]);
                for j in i..dim {
                    let sj = j + 1;
                    let nj = n_k[sj] as f64;
                    let mut wtw = 0.0;
                    for n in 0..n_total {
                        wtw += w[n][si] * w[n][sj];
                    }
                    let val = if i == j {
                        ni * sum_w[si] - ni * nj * wtw
                    } else {
                        -ni * nj * wtw
                    };
                    hess[i][j] = val;
                    hess[j][i] = val;
                }
            }
            let rhs: Vec<f64> = grad.iter().map(|&g| -g).collect();
            if let Some(step) = solve_linear_system(hess, rhs) {
                let step_norm = step.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
                if step_norm.is_finite() && step_norm < 20.0 {
                    let mut cand = f.clone();
                    for i in 0..dim {
                        cand[i + 1] += step[i];
                    }
                    let (_, cand_sc) = compute_weights_and_sc(&cand);
                    let cand_diff = cand
                        .iter()
                        .zip(&cand_sc)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    if cand_diff < max_diff {
                        f = cand;
                        took_newton = true;
                    }
                }
            }
        }
        if !took_newton {
            f = f_sc;
        }
    }

    let (w, _) = compute_weights_and_sc(&f);

    // Overlap matrix O_{ij} = N_j * sum_n W_{ni} * W_{nj} (Klimovich et al. 2015).
    let mut wtw = vec![vec![0.0; k_states]; k_states];
    for n in 0..n_total {
        for i in 0..k_states {
            let wni = w[n][i];
            for j in i..k_states {
                let prod = wni * w[n][j];
                wtw[i][j] += prod;
                if j != i {
                    wtw[j][i] += prod;
                }
            }
        }
    }
    let mut overlap_matrix = vec![vec![0.0; k_states]; k_states];
    for i in 0..k_states {
        for j in 0..k_states {
            overlap_matrix[i][j] = (n_k[j] as f64) * wtw[i][j];
        }
    }
    let min_adjacent_overlap = (0..k_states - 1)
        .map(|i| overlap_matrix[i][i + 1].min(overlap_matrix[i + 1][i]))
        .fold(f64::INFINITY, f64::min);

    // Asymptotic covariance Theta (Shirts & Chodera 2008 Eq. 8):
    // M_{ij} = sqrt(N_i N_j) (W^T W)_{ij} = V diag(lambda) V^T,
    // Theta_{ij} = (1 / sqrt(N_i N_j)) * sum_{lambda < 1 - 1e-10} [lambda / (1 - lambda)] V_{ia} V_{ja}.
    let mut m_mat = vec![vec![0.0; k_states]; k_states];
    for i in 0..k_states {
        for j in 0..k_states {
            m_mat[i][j] = ((n_k[i] * n_k[j]) as f64).sqrt() * wtw[i][j];
        }
    }
    let (evals, evecs) = jacobi_symmetric_eigen(&m_mat);
    let mut theta_dimless = vec![vec![0.0; k_states]; k_states];
    for alpha in 0..k_states {
        let lam = evals[alpha];
        if lam < 1.0 - 1e-10 && lam > 0.0 {
            let coeff = lam / (1.0 - lam);
            for i in 0..k_states {
                for j in i..k_states {
                    let contrib = coeff * evecs[i][alpha] * evecs[j][alpha];
                    theta_dimless[i][j] += contrib;
                    if j != i {
                        theta_dimless[j][i] += contrib;
                    }
                }
            }
        }
    }
    let mut covariance_kcal2 = vec![vec![0.0; k_states]; k_states];
    let inv_beta2 = 1.0 / (beta * beta);
    for i in 0..k_states {
        for j in 0..k_states {
            if n_k[i] > 0 && n_k[j] > 0 {
                let scale = 1.0 / ((n_k[i] * n_k[j]) as f64).sqrt();
                theta_dimless[i][j] *= scale;
                covariance_kcal2[i][j] = theta_dimless[i][j] * inv_beta2;
            }
        }
    }

    let free_energies: Vec<f64> = f.iter().map(|&fk| fk / beta).collect();
    let delta_f = free_energies[k_states - 1] - free_energies[0];
    let var_0_last = covariance_kcal2[0][0] + covariance_kcal2[k_states - 1][k_states - 1]
        - 2.0 * covariance_kcal2[0][k_states - 1];
    let delta_f_err = var_0_last.max(0.0).sqrt();

    Ok(MbarEstimate {
        free_energies,
        delta_f,
        delta_f_err,
        covariance_kcal2,
        overlap_matrix,
        min_adjacent_overlap,
        converged,
        iterations,
    })
}

/// Convenience wrapper for [`free_energy_mbar`] accepting energies in **kcal/mol**
/// rather than reduced dimensionless units.
pub fn free_energy_mbar_kcal(
    e_kn_kcal: &[Vec<f64>],
    n_k: &[usize],
    temp_k: f64,
) -> Result<MbarEstimate, AlchemicalError> {
    let beta = validate_temp(temp_k)?;
    let u_kn: Vec<Vec<f64>> = e_kn_kcal
        .iter()
        .map(|row| row.iter().map(|&e| beta * e).collect())
        .collect();
    free_energy_mbar(&u_kn, n_k, temp_k)
}
