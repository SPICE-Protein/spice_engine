//! Exact GB-OBC2 (Hawkins–Cramer–Truhlar + Onufriev–Bashford–Case 2004 `igb=5` + Still 1990)
//! polar solvation binding free energy evaluator for PPI pose post-processing.

use std::collections::HashMap;

use super::super::atom::{
    XS_C_H, XS_C_P, XS_N_A, XS_N_D, XS_N_DA, XS_N_P, XS_O_A, XS_O_D, XS_O_DA, XS_O_P, XS_S_P,
};
use super::super::math::{Vec3, dist_sqr};
use super::protein::PpiProtein;

const RHO_OFFSET: f64 = 0.09;
const OBC_ALPHA: f64 = 1.0;
const OBC_BETA: f64 = 0.8;
const OBC_GAMMA: f64 = 4.85;
const EPS_IN: f64 = 4.0;
const EPS_OUT: f64 = 78.5;
const COUL_K: f64 = 332.0637;
const K_GB: f64 = -0.5 * COUL_K * (1.0 / EPS_IN - 1.0 / EPS_OUT);
const GB_CUTOFF: f64 = 16.0;
const GB_CUTOFF2: f64 = GB_CUTOFF * GB_CUTOFF;
const INTRA_CUTOFF2: f64 = 14.0 * 14.0;

#[inline]
fn intrinsic_radius_and_scale(xs: u8) -> (f64, f64) {
    match xs {
        XS_C_H | XS_C_P => (1.70, 0.72),
        XS_N_P | XS_N_D | XS_N_A | XS_N_DA => (1.55, 0.79),
        XS_O_P | XS_O_D | XS_O_A | XS_O_DA => (1.50, 0.85),
        XS_S_P => (1.80, 0.96),
        _ => (1.70, 0.80),
    }
}

/// Exact HCT pairwise descreening integral (Hawkins, Cramer & Truhlar 1995/1996).
#[inline]
fn hct_pair(rho_tilde_i: f64, s_j: f64, r: f64) -> f64 {
    if r + s_j <= rho_tilde_i || r < 1e-6 {
        return 0.0;
    }
    let l_ij = rho_tilde_i.max((r - s_j).abs());
    let u_ij = r + s_j;
    let inv_l2 = 1.0 / (l_ij * l_ij);
    let inv_u2 = 1.0 / (u_ij * u_ij);
    let mut h = 0.5
        * (1.0 / l_ij - 1.0 / u_ij
            + 0.25 * r * (inv_u2 - inv_l2)
            + 0.5 * (l_ij / u_ij).ln() / r
            + 0.25 * s_j * s_j * (inv_l2 - inv_u2) / r);
    if rho_tilde_i < s_j - r {
        h += 0.5 * (1.0 / rho_tilde_i - 1.0 / l_ij);
    }
    h.max(0.0)
}

/// OBC2 effective Born radius (Onufriev, Bashford & Case 2004, `igb=5`).
#[inline]
fn obc2_born_radius(rho: f64, rho_tilde: f64, i_sum: f64) -> f64 {
    let psi = rho_tilde * i_sum;
    let t = (OBC_ALPHA * psi - OBC_BETA * psi * psi + OBC_GAMMA * psi * psi * psi).tanh();
    let inv_r = (1.0 / rho_tilde - t / rho).max(1.0 / 30.0);
    (1.0 / inv_r).clamp(rho, 30.0)
}

/// Still (1990) effective GB interaction distance `f_GB(r, R_i, R_j)`.
#[inline]
fn f_gb(r2: f64, r_i: f64, r_j: f64) -> f64 {
    let prod = r_i * r_j;
    (r2 + prod * (-r2 / (4.0 * prod)).exp()).sqrt()
}

/// Decomposed GB-OBC2 polar binding free energy (kcal/mol).
#[derive(Clone, Copy, Debug, Default)]
pub struct GbsaBindingEnergy {
    pub delta_g_self: f64,
    pub delta_g_intra: f64,
    pub delta_e_coul: f64,
    pub delta_g_gb_cross: f64,
    pub delta_g_pol: f64,
}

struct SpatialGrid {
    cell: f64,
    lo: Vec3,
    map: HashMap<[i64; 3], Vec<usize>>,
}

impl SpatialGrid {
    fn new(coords: &[Vec3], cell: f64) -> Self {
        let lo = coords.iter().fold([f64::MAX; 3], |m, p| {
            [m[0].min(p[0]), m[1].min(p[1]), m[2].min(p[2])]
        });
        let mut map: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (i, &p) in coords.iter().enumerate() {
            let k = [
                ((p[0] - lo[0]) / cell).floor() as i64,
                ((p[1] - lo[1]) / cell).floor() as i64,
                ((p[2] - lo[2]) / cell).floor() as i64,
            ];
            map.entry(k).or_default().push(i);
        }
        SpatialGrid { cell, lo, map }
    }

    fn near(&self, p: Vec3, mut f: impl FnMut(usize)) {
        let kx = ((p[0] - self.lo[0]) / self.cell).floor() as i64;
        let ky = ((p[1] - self.lo[1]) / self.cell).floor() as i64;
        let kz = ((p[2] - self.lo[2]) / self.cell).floor() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = self.map.get(&[kx + dx, ky + dy, kz + dz]) {
                        for &i in v {
                            f(i);
                        }
                    }
                }
            }
        }
    }
}

/// Precomputed monomer Born radii and spatial hash for fast rigid/relaxed PPI GB-OBC2 scoring.
pub struct GbsaContext<'a> {
    rec: &'a PpiProtein,
    lig: &'a PpiProtein,
    rec_rho: Vec<f64>,
    rec_rho_t: Vec<f64>,
    rec_s: Vec<f64>,
    rec_i_free: Vec<f64>,
    rec_r_free: Vec<f64>,
    rec_charged: Vec<usize>,
    lig_rho: Vec<f64>,
    lig_rho_t: Vec<f64>,
    lig_s: Vec<f64>,
    lig_i_free: Vec<f64>,
    lig_r_free: Vec<f64>,
    lig_charged: Vec<usize>,
    rec_grid: SpatialGrid,
}

fn precompute_monomer(
    prot: &PpiProtein,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>) {
    let n = prot.atoms.len();
    let mut rho = Vec::with_capacity(n);
    let mut rho_t = Vec::with_capacity(n);
    let mut s_vec = Vec::with_capacity(n);
    let mut charged = Vec::new();
    let mut coords = Vec::with_capacity(n);

    for (i, a) in prot.atoms.iter().enumerate() {
        let (r0, scale) = intrinsic_radius_and_scale(a.xs);
        let rt = (r0 - RHO_OFFSET).max(0.5);
        rho.push(r0);
        rho_t.push(rt);
        s_vec.push(scale * rt);
        coords.push(a.pos);
        if a.charge.abs() > 1e-4 {
            charged.push(i);
        }
    }

    let grid = SpatialGrid::new(&coords, GB_CUTOFF);
    let mut i_free = vec![0.0; n];
    let mut r_free = vec![0.0; n];
    for i in 0..n {
        let pi = coords[i];
        let rti = rho_t[i];
        let mut sum = 0.0;
        grid.near(pi, |j| {
            if j == i {
                return;
            }
            let d2 = dist_sqr(pi, coords[j]);
            if d2 < GB_CUTOFF2 && d2 > 1e-10 {
                sum += hct_pair(rti, s_vec[j], d2.sqrt());
            }
        });
        i_free[i] = sum;
        r_free[i] = obc2_born_radius(rho[i], rti, sum);
    }

    (rho, rho_t, s_vec, i_free, r_free, charged)
}

impl<'a> GbsaContext<'a> {
    pub fn new(rec: &'a PpiProtein, lig: &'a PpiProtein) -> Self {
        let (rec_rho, rec_rho_t, rec_s, rec_i_free, rec_r_free, rec_charged) =
            precompute_monomer(rec);
        let (lig_rho, lig_rho_t, lig_s, lig_i_free, lig_r_free, lig_charged) =
            precompute_monomer(lig);
        let rec_coords: Vec<Vec3> = rec.atoms.iter().map(|a| a.pos).collect();
        let rec_grid = SpatialGrid::new(&rec_coords, GB_CUTOFF);

        Self {
            rec,
            lig,
            rec_rho,
            rec_rho_t,
            rec_s,
            rec_i_free,
            rec_r_free,
            rec_charged,
            lig_rho,
            lig_rho_t,
            lig_s,
            lig_i_free,
            lig_r_free,
            lig_charged,
            rec_grid,
        }
    }

    pub fn eval_binding_energy(&self, lig_coords: &[Vec3]) -> GbsaBindingEnergy {
        let nr = self.rec.atoms.len();
        let nl = self.lig.atoms.len();
        let mut di_rec = vec![0.0; nr];
        let mut di_lig = vec![0.0; nl];

        // 1. Cross HCT descreening increments + direct intermolecular Coulomb accumulator.
        let mut delta_e_coul = 0.0;
        let mut cross_pairs: Vec<(usize, usize, f64, f64)> = Vec::new();
        for (lj, &lp) in lig_coords.iter().enumerate() {
            let lrt = self.lig_rho_t[lj];
            let ls = self.lig_s[lj];
            let lq = self.lig.atoms[lj].charge;
            let mut sum_l = 0.0;
            self.rec_grid.near(lp, |ri| {
                let d2 = dist_sqr(lp, self.rec.atoms[ri].pos);
                if d2 >= GB_CUTOFF2 {
                    return;
                }
                let r = d2.sqrt().max(1e-6);
                sum_l += hct_pair(lrt, self.rec_s[ri], r);
                di_rec[ri] += hct_pair(self.rec_rho_t[ri], ls, r);
                let rq = self.rec.atoms[ri].charge;
                if lq.abs() > 1e-4 && rq.abs() > 1e-4 {
                    let r_eff = r.max(1.8);
                    delta_e_coul += COUL_K * rq * lq / (EPS_IN * r_eff);
                    cross_pairs.push((ri, lj, r_eff * r_eff, rq * lq));
                }
            });
            di_lig[lj] = sum_l;
        }

        // 2. Complex effective Born radii (only recompute where di > 0).
        let mut r_rec_cplx = self.rec_r_free.clone();
        let mut rec_moved = vec![false; nr];
        for i in 0..nr {
            if di_rec[i] > 0.0 {
                let rc = obc2_born_radius(
                    self.rec_rho[i],
                    self.rec_rho_t[i],
                    self.rec_i_free[i] + di_rec[i],
                );
                if (rc - self.rec_r_free[i]).abs() > 0.02 {
                    rec_moved[i] = true;
                }
                r_rec_cplx[i] = rc;
            }
        }
        let mut r_lig_cplx = self.lig_r_free.clone();
        let mut lig_moved = vec![false; nl];
        for j in 0..nl {
            if di_lig[j] > 0.0 {
                let lc = obc2_born_radius(
                    self.lig_rho[j],
                    self.lig_rho_t[j],
                    self.lig_i_free[j] + di_lig[j],
                );
                if (lc - self.lig_r_free[j]).abs() > 0.02 {
                    lig_moved[j] = true;
                }
                r_lig_cplx[j] = lc;
            }
        }

        // 3. Self-desolvation penalty (ΔG_self).
        let mut delta_g_self = 0.0;
        for &i in &self.rec_charged {
            if di_rec[i] > 0.0 {
                let q = self.rec.atoms[i].charge;
                delta_g_self += K_GB * q * q * (1.0 / r_rec_cplx[i] - 1.0 / self.rec_r_free[i]);
            }
        }
        for &j in &self.lig_charged {
            if di_lig[j] > 0.0 {
                let q = self.lig.atoms[j].charge;
                delta_g_self += K_GB * q * q * (1.0 / r_lig_cplx[j] - 1.0 / self.lig_r_free[j]);
            }
        }

        // 4. Intramolecular GB screening shift (ΔG_intra) for interface charged atoms.
        let mut delta_g_intra = 0.0;
        for &a in &self.rec_charged {
            if !rec_moved[a] {
                continue;
            }
            let pa = self.rec.atoms[a].pos;
            let qa = self.rec.atoms[a].charge;
            for &b in &self.rec_charged {
                if b == a || (rec_moved[b] && b < a) {
                    continue;
                }
                let d2 = dist_sqr(pa, self.rec.atoms[b].pos);
                if d2 < INTRA_CUTOFF2 && d2 > 1e-8 {
                    let qb = self.rec.atoms[b].charge;
                    let fc = f_gb(d2, r_rec_cplx[a], r_rec_cplx[b]);
                    let ff = f_gb(d2, self.rec_r_free[a], self.rec_r_free[b]);
                    delta_g_intra += 2.0 * K_GB * qa * qb * (1.0 / fc - 1.0 / ff);
                }
            }
        }
        for &a in &self.lig_charged {
            if !lig_moved[a] {
                continue;
            }
            let pa = lig_coords[a];
            let qa = self.lig.atoms[a].charge;
            for &b in &self.lig_charged {
                if b == a || (lig_moved[b] && b < a) {
                    continue;
                }
                let d2 = dist_sqr(pa, lig_coords[b]);
                if d2 < INTRA_CUTOFF2 && d2 > 1e-8 {
                    let qb = self.lig.atoms[b].charge;
                    let fc = f_gb(d2, r_lig_cplx[a], r_lig_cplx[b]);
                    let ff = f_gb(d2, self.lig_r_free[a], self.lig_r_free[b]);
                    delta_g_intra += 2.0 * K_GB * qa * qb * (1.0 / fc - 1.0 / ff);
                }
            }
        }

        // 5. Intermolecular GB cross screening (ΔG_gb_cross).
        let mut delta_g_gb_cross = 0.0;
        for (ri, lj, r2_eff, qq) in cross_pairs {
            let f = f_gb(r2_eff, r_rec_cplx[ri], r_lig_cplx[lj]);
            delta_g_gb_cross += 2.0 * K_GB * qq / f;
        }

        let delta_g_pol = delta_g_self + delta_g_intra + delta_e_coul + delta_g_gb_cross;
        GbsaBindingEnergy {
            delta_g_self,
            delta_g_intra,
            delta_e_coul,
            delta_g_gb_cross,
            delta_g_pol,
        }
    }
}
