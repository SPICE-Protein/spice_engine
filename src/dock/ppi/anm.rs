//! Anisotropic Network Model (ANM, Atilgan et al. *Biophys. J.* 2001) normal-mode
//! conformational ensemble generator for Unbound PPI conformational selection.
//!
//! Uses sparse matrix-vector products + Gershgorin upper bound + orthogonal subspace
//! iteration (with analytical 6 rigid-body zero modes projected out) to extract the
//! lowest non-trivial vibrational modes in O(M) milliseconds.

use super::super::math::{Vec3, cross, dist_sqr, sub};
use super::protein::PpiProtein;

const ANM_CUTOFF: f64 = 15.0;
const ANM_CUTOFF2: f64 = ANM_CUTOFF * ANM_CUTOFF;

struct SparseEntry {
    j: usize,
    k: [[f64; 3]; 3],
}

fn mat_vec_anm(adj: &[Vec<SparseEntry>], diag: &[[[f64; 3]; 3]], v: &[f64]) -> Vec<f64> {
    let m = diag.len();
    let mut out = vec![0.0; 3 * m];
    for i in 0..m {
        let bi = 3 * i;
        let vi0 = v[bi];
        let vi1 = v[bi + 1];
        let vi2 = v[bi + 2];
        let d = &diag[i];
        let mut s0 = d[0][0] * vi0 + d[0][1] * vi1 + d[0][2] * vi2;
        let mut s1 = d[1][0] * vi0 + d[1][1] * vi1 + d[1][2] * vi2;
        let mut s2 = d[2][0] * vi0 + d[2][1] * vi1 + d[2][2] * vi2;
        for e in &adj[i] {
            let bj = 3 * e.j;
            let vj0 = v[bj];
            let vj1 = v[bj + 1];
            let vj2 = v[bj + 2];
            s0 += e.k[0][0] * vj0 + e.k[0][1] * vj1 + e.k[0][2] * vj2;
            s1 += e.k[1][0] * vj0 + e.k[1][1] * vj1 + e.k[1][2] * vj2;
            s2 += e.k[2][0] * vj0 + e.k[2][1] * vj1 + e.k[2][2] * vj2;
        }
        out[bi] = s0;
        out[bi + 1] = s1;
        out[bi + 2] = s2;
    }
    out
}

fn dot_vec(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize_vec(v: &mut [f64]) -> f64 {
    let n = dot_vec(v, v).sqrt();
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    n
}

fn project_out(basis: &[Vec<f64>], v: &mut [f64]) {
    for b in basis {
        let c = dot_vec(b, v);
        for (vi, &bi) in v.iter_mut().zip(b) {
            *vi -= c * bi;
        }
    }
}

/// Compute up to `n_modes` lowest non-trivial ANM displacement modes (each `Vec<Vec3>` over Cα)
/// scaled to `target_rmsd_angstrom` (e.g. `1.5` Å).
pub fn compute_anm_ca_modes(
    ca_coords: &[Vec3],
    n_modes: usize,
    target_rmsd_angstrom: f64,
) -> Vec<Vec<Vec3>> {
    let m = ca_coords.len();
    if m < 10 || n_modes == 0 {
        return Vec::new();
    }
    let dim = 3 * m;

    let mut adj: Vec<Vec<SparseEntry>> = (0..m).map(|_| Vec::new()).collect();
    let mut diag = vec![[[0.0f64; 3]; 3]; m];

    for i in 0..m {
        for j in (i + 1)..m {
            let d2 = dist_sqr(ca_coords[i], ca_coords[j]);
            if d2 <= ANM_CUTOFF2 && d2 > 1e-6 {
                let dvec = sub(ca_coords[j], ca_coords[i]);
                let inv_d2 = 1.0 / d2;
                let mut k_ij = [[0.0; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        let val = -dvec[r] * dvec[c] * inv_d2;
                        k_ij[r][c] = val;
                        diag[i][r][c] -= val;
                        diag[j][r][c] -= val;
                    }
                }
                adj[i].push(SparseEntry { j, k: k_ij });
                adj[j].push(SparseEntry { j: i, k: k_ij });
            }
        }
    }

    // Gershgorin upper bound for λ_max(H)
    let mut lambda_max = 1.0f64;
    for i in 0..m {
        for r in 0..3 {
            let mut row_sum = diag[i][r][0].abs() + diag[i][r][1].abs() + diag[i][r][2].abs();
            for e in &adj[i] {
                row_sum += e.k[r][0].abs() + e.k[r][1].abs() + e.k[r][2].abs();
            }
            lambda_max = lambda_max.max(row_sum);
        }
    }
    lambda_max *= 1.05;

    // Build orthonormal 6 rigid-body zero-mode basis U0
    let mut centroid = [0.0; 3];
    for &p in ca_coords {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
    }
    centroid[0] /= m as f64;
    centroid[1] /= m as f64;
    centroid[2] /= m as f64;

    let mut u0: Vec<Vec<f64>> = Vec::with_capacity(6);
    for axis in 0..3 {
        let mut v = vec![0.0; dim];
        for i in 0..m {
            v[3 * i + axis] = 1.0;
        }
        project_out(&u0, &mut v);
        if normalize_vec(&mut v) > 1e-9 {
            u0.push(v);
        }
    }
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for ax in axes {
        let mut v = vec![0.0; dim];
        for i in 0..m {
            let c = cross(sub(ca_coords[i], centroid), ax);
            v[3 * i] = c[0];
            v[3 * i + 1] = c[1];
            v[3 * i + 2] = c[2];
        }
        project_out(&u0, &mut v);
        if normalize_vec(&mut v) > 1e-9 {
            u0.push(v);
        }
    }

    // Subspace iteration on B = λ_max I - H to extract smallest non-zero modes
    let k = n_modes.min(m.saturating_sub(6)).min(6);
    if k == 0 {
        return Vec::new();
    }
    let mut basis: Vec<Vec<f64>> = (0..k)
        .map(|col| {
            let mut v: Vec<f64> = (0..dim)
                .map(|r| (((r * 37 + col * 101 + 13) % 97) as f64 / 97.0) - 0.5)
                .collect();
            project_out(&u0, &mut v);
            normalize_vec(&mut v);
            v
        })
        .collect();

    for _ in 0..45 {
        let mut next = Vec::with_capacity(k);
        for v in &basis {
            let hv = mat_vec_anm(&adj, &diag, v);
            let mut w: Vec<f64> = v
                .iter()
                .zip(&hv)
                .map(|(&vi, &hvi)| lambda_max * vi - hvi)
                .collect();
            project_out(&u0, &mut w);
            project_out(&next, &mut w);
            if normalize_vec(&mut w) > 1e-10 {
                next.push(w);
            }
        }
        if next.len() == k {
            basis = next;
        } else {
            break;
        }
    }

    // Order modes by Rayleigh quotient (lowest frequency first) and scale to target RMSD.
    let mut modes_with_rq: Vec<(f64, Vec<Vec3>)> = basis
        .into_iter()
        .map(|v| {
            let hv = mat_vec_anm(&adj, &diag, &v);
            let rq = dot_vec(&v, &hv);
            // Since ||v|| = 1, RMSD of (scale * v) over M Cα nodes is scale / sqrt(M)
            let scale = target_rmsd_angstrom * (m as f64).sqrt();
            let disp: Vec<Vec3> = (0..m)
                .map(|i| [v[3 * i] * scale, v[3 * i + 1] * scale, v[3 * i + 2] * scale])
                .collect();
            (rq, disp)
        })
        .collect();
    modes_with_rq.sort_by(|a, b| a.0.total_cmp(&b.0));
    modes_with_rq.into_iter().map(|(_, d)| d).collect()
}

/// Generate interface-weighted ANM displacements and constrained pair combinations.
/// `ca_weights` is one relevance weight per receptor Cα; high-weight modes are
/// preferred even when they are not the globally lowest-frequency modes.
pub fn generate_relevant_anm_atom_displacements(
    prot: &PpiProtein,
    n_modes: usize,
    target_rmsd: f64,
    ca_weights: &[f64],
    max_conformers: usize,
) -> Vec<Vec<Vec3>> {
    if prot.ca_indices.len() < 12 || n_modes == 0 || max_conformers == 0 {
        return Vec::new();
    }
    let ca_coords: Vec<Vec3> = prot.ca_indices.iter().map(|&i| prot.atoms[i].pos).collect();
    let raw = compute_anm_ca_modes(
        &ca_coords,
        n_modes.saturating_mul(3).max(n_modes),
        target_rmsd,
    );
    if raw.is_empty() {
        return Vec::new();
    }
    let weights: Vec<f64> = (0..ca_coords.len())
        .map(|i| ca_weights.get(i).copied().unwrap_or(1.0).max(0.05))
        .collect();
    let wsum = weights.iter().sum::<f64>().max(1.0);
    let mut ranked: Vec<(f64, usize)> = raw
        .iter()
        .enumerate()
        .map(|(i, mode)| {
            let relevance = mode
                .iter()
                .zip(&weights)
                .map(|(d, &w)| w * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))
                .sum::<f64>()
                / wsum;
            let global = mode
                .iter()
                .map(|d| d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                .sum::<f64>();
            let locality = (relevance / (global / ca_coords.len().max(1) as f64 + 1e-12)).min(4.0);
            let frequency_prior = 1.0 / (1.0 + 0.18 * i as f64);
            (locality * frequency_prior, i)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let selected: Vec<&Vec<Vec3>> = ranked
        .iter()
        .take(n_modes.min(raw.len()))
        .map(|&(_, i)| &raw[i])
        .collect();

    let max_res = prot.atoms.iter().map(|a| a.residue_idx).max().unwrap_or(0);
    let mut res_to_ca = vec![None; max_res + 1];
    for (ca_k, &atom_i) in prot.ca_indices.iter().enumerate() {
        res_to_ca[prot.atoms[atom_i].residue_idx] = Some(ca_k);
    }
    let map_mode = |mode: &[Vec3], scale: f64| -> Vec<Vec3> {
        prot.atoms
            .iter()
            .map(|a| {
                res_to_ca
                    .get(a.residue_idx)
                    .and_then(|x| *x)
                    .map_or([0.0; 3], |k| {
                        [mode[k][0] * scale, mode[k][1] * scale, mode[k][2] * scale]
                    })
            })
            .collect()
    };
    let mut out = Vec::with_capacity(max_conformers);
    for mode in &selected {
        for sign in [1.0, -1.0] {
            if out.len() >= max_conformers {
                return out;
            }
            out.push(map_mode(mode, sign));
        }
    }
    // Pair combinations model hinge + loop motion while renormalizing the global
    // displacement so combinations do not silently exceed the requested RMSD.
    for i in 0..selected.len().min(4) {
        for j in (i + 1)..selected.len().min(4) {
            for (si, sj) in [(1.0, 1.0), (1.0, -1.0)] {
                if out.len() >= max_conformers {
                    return out;
                }
                let mut ca_combo = vec![[0.0; 3]; ca_coords.len()];
                for k in 0..ca_combo.len() {
                    ca_combo[k] = [
                        si * selected[i][k][0] + sj * selected[j][k][0],
                        si * selected[i][k][1] + sj * selected[j][k][1],
                        si * selected[i][k][2] + sj * selected[j][k][2],
                    ];
                }
                let rms = (ca_combo
                    .iter()
                    .map(|d| d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                    .sum::<f64>()
                    / ca_combo.len().max(1) as f64)
                    .sqrt();
                if rms > 1e-9 {
                    out.push(map_mode(&ca_combo, target_rmsd / rms));
                }
            }
        }
    }
    out
}

/// Generate `±` ANM displacement vectors mapped to every heavy atom of `prot` via its residue's Cα.
pub fn generate_anm_atom_displacements(
    prot: &PpiProtein,
    n_modes: usize,
    target_rmsd: f64,
) -> Vec<Vec<Vec3>> {
    if prot.ca_indices.len() < 12 {
        return Vec::new();
    }
    let ca_coords: Vec<Vec3> = prot.ca_indices.iter().map(|&i| prot.atoms[i].pos).collect();
    let modes = compute_anm_ca_modes(&ca_coords, n_modes, target_rmsd);
    if modes.is_empty() {
        return Vec::new();
    }

    let max_res = prot.atoms.iter().map(|a| a.residue_idx).max().unwrap_or(0);
    let mut res_to_ca = vec![None; max_res + 1];
    for (ca_k, &atom_i) in prot.ca_indices.iter().enumerate() {
        res_to_ca[prot.atoms[atom_i].residue_idx] = Some(ca_k);
    }

    let mut out = Vec::with_capacity(modes.len() * 2);
    for mode in modes {
        for sign in [1.0, -1.0] {
            let disp: Vec<Vec3> = prot
                .atoms
                .iter()
                .map(|a| {
                    if let Some(ca_k) = res_to_ca[a.residue_idx] {
                        let d = mode[ca_k];
                        [sign * d[0], sign * d[1], sign * d[2]]
                    } else {
                        [0.0, 0.0, 0.0]
                    }
                })
                .collect();
            out.push(disp);
        }
    }
    out
}
