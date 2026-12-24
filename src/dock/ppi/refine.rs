//! Stage 3 & 4 of PPI docking:
//! - 6-DOF rigid-body all-atom BFGS refinement (analytic force & torque via Vina `Precalc`)
//! - Buried surface area `ΔSASA` via `spice_engine::engine::analysis::atom_sasa` (Shrake–Rupley)
//! - Physical interface metrics (Vina inter score, screened Coulomb, contacts, clashes)

use std::collections::{HashMap, HashSet};

use lin_alg::f32::Vec3 as Vec3f;

use super::super::atom::{
    XS_C_H, XS_C_P, XS_N_A, XS_N_D, XS_N_DA, XS_N_P, XS_O_A, XS_O_D, XS_O_DA, XS_O_P, XS_S_P,
    xs_is_acceptor, xs_is_donor,
};
use super::super::math::*;
use super::super::scoring::{Precalc, ScoringKind, ad4_diel};
use super::anm::generate_anm_atom_displacements;
use super::pairwise::eval_mj_interface;
use super::protein::{BackboneRole, PpiAtom, PpiProtein};
use super::so3::transform_coords;
use super::surface_chem::{JET2_PC, PpiRegime};
use crate::engine::md_core::analysis::atom_sasa;

#[derive(Clone, Debug)]
pub struct RefinedPpiPose {
    pub q: Quat,
    pub translation: Vec3,
    /// Transformed heavy-atom coordinates of the ligand protein (Å).
    pub coords: Vec<Vec3>,
    pub fft_score: f64,
    pub cluster_size: usize,
    /// All-atom Vina intermolecular interaction energy (kcal/mol; more negative = better).
    pub vina_inter: f64,
    /// Screened Coulomb electrostatic energy across the interface (kcal/mol).
    pub elec_kcal: f64,
    /// Residue-level Miyazawa–Jernigan (1996) statistical contact energy across the interface (kcal/mol).
    pub mj_energy: f64,
    /// ZRANK2-style Atomic Contact Energy (ACE) desolvation score across the interface (kcal/mol).
    pub ace_desolv: f64,
    /// Soft-capped repulsive vdW overlap energy (kcal/mol).
    pub vdw_rep: f64,
    /// Buried solvent-accessible surface area ΔSASA = SASA_rec + SASA_lig − SASA_complex (Å²).
    pub buried_sasa: f64,
    /// Number of heavy-atom intermolecular contacts within 4.5 Å.
    pub interface_contacts: usize,
    /// Number of favorable polar / H-bond / salt-bridge contacts within 3.8 Å.
    pub polar_contacts: usize,
    /// Number of severe steric clashes (< 2.2 Å).
    pub clashes: usize,
    /// Sum of `JET2_PC[rec_aa] * JET2_PC[lig_aa]` over unique contacting residue pairs (< 4.8 Å).
    pub hotspot_score: f64,
    /// Exact GB-OBC2 polar binding free energy `ΔG_pol` (kcal/mol).
    pub gbsa_pol: f64,
    /// Final external/custom ranking score when Lua rescoring was used; otherwise the
    /// internal composite score is stored here.
    pub rank_score: f64,
    /// Local interface reorganization proxy from soft-to-hard refinement.
    pub interface_reorg_proxy: f64,
    pub is_uniform_fallback: bool,
    pub is_isolated_basin: bool,
    pub provenance_id: usize,
}

/// Spatial hash of receptor heavy atoms for O(N_interface) pairwise energy & gradient evaluation.
pub struct RecBins {
    cell: f64,
    lo: Vec3,
    map: HashMap<[i64; 3], Vec<usize>>,
}

impl RecBins {
    pub fn new(rec: &PpiProtein, cell: f64) -> Self {
        let pos: Vec<Vec3> = rec.atoms.iter().map(|a| a.pos).collect();
        Self::from_positions(&pos, cell)
    }

    pub fn from_positions(positions: &[Vec3], cell: f64) -> Self {
        let lo = positions.iter().fold([f64::MAX; 3], |m, p| {
            [m[0].min(p[0]), m[1].min(p[1]), m[2].min(p[2])]
        });
        let mut b = RecBins {
            cell,
            lo,
            map: HashMap::new(),
        };
        for (i, &p) in positions.iter().enumerate() {
            b.map.entry(b.key(p)).or_default().push(i);
        }
        b
    }
    fn key(&self, p: Vec3) -> [i64; 3] {
        [
            ((p[0] - self.lo[0]) / self.cell).floor() as i64,
            ((p[1] - self.lo[1]) / self.cell).floor() as i64,
            ((p[2] - self.lo[2]) / self.cell).floor() as i64,
        ]
    }
    pub(crate) fn near(&self, p: Vec3, mut f: impl FnMut(usize)) {
        let k = self.key(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = self.map.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        for &i in v {
                            f(i);
                        }
                    }
                }
            }
        }
    }
}

/// Evaluate all-atom Vina energy and 6-DOF rigid-body gradient `[dE/dt (3), torque (3)]`.
fn eval_rigid_6dof(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pre: &Precalc,
    q: Quat,
    t: Vec3,
    grad: &mut [f64; 6],
) -> f64 {
    let rot = quat_to_mat(q);
    let mut e = 0.0;
    let mut force_sum = [0.0; 3];
    let mut torque_sum = [0.0; 3];
    let cut2 = pre.cutoff_sqr;

    for la in &lig.atoms {
        let rel = mat_vec(&rot, sub(la.pos, lig.centroid));
        let lp = add(rel, t);
        let mut d = [0.0; 3];
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let r_vec = sub(lp, ra.pos);
            let r2 = dot(r_vec, r_vec);
            if r2 < cut2 && r2 > 1e-8 {
                let (en, dor) = pre.table(la.xs, ra.xs).eval_deriv(r2);
                e += en;
                d = add(d, scale(r_vec, dor));
            }
        });
        force_sum = add(force_sum, d);
        torque_sum = add(torque_sum, cross(rel, d));
    }
    grad[0..3].copy_from_slice(&force_sum);
    grad[3..6].copy_from_slice(&torque_sum);
    e
}

fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    (0..6).map(|i| a[i] * b[i]).sum()
}

fn positive_anm_modes(prot: &PpiProtein, n_modes: usize, rmsd: f64) -> Vec<Vec<Vec3>> {
    generate_anm_atom_displacements(prot, n_modes, rmsd)
        .chunks(2)
        .filter_map(|pair| pair.first().cloned())
        .collect()
}

fn protein_with_modes(base: &PpiProtein, modes: &[Vec<Vec3>], amplitudes: &[f64]) -> PpiProtein {
    let mut atoms = base.atoms.clone();
    for (atom_i, atom) in atoms.iter_mut().enumerate() {
        for (mode, &amplitude) in modes.iter().zip(amplitudes) {
            atom.pos = add(atom.pos, scale(mode[atom_i], amplitude));
        }
    }
    let mut out = PpiProtein::from_atoms(atoms).expect("ANM displacement preserves protein atoms");
    out.interface_mask = base.interface_mask.clone();
    out
}

fn eval_rigid_forces(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pre: &Precalc,
    q: Quat,
    t: Vec3,
    grad: &mut [f64; 6],
    rec_forces: &mut [Vec3],
    lig_forces: &mut [Vec3],
) -> f64 {
    let rot = quat_to_mat(q);
    let mut e = 0.0;
    let mut force_sum = [0.0; 3];
    let mut torque_sum = [0.0; 3];
    rec_forces.fill([0.0; 3]);
    lig_forces.fill([0.0; 3]);
    for (li, la) in lig.atoms.iter().enumerate() {
        let rel = mat_vec(&rot, sub(la.pos, lig.centroid));
        let lp = add(rel, t);
        let mut d = [0.0; 3];
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let r_vec = sub(lp, ra.pos);
            let r2 = dot(r_vec, r_vec);
            if r2 < pre.cutoff_sqr && r2 > 1e-8 {
                let (en, dor) = pre.table(la.xs, ra.xs).eval_deriv(r2);
                e += en;
                let pair_force = scale(r_vec, dor);
                d = add(d, pair_force);
                rec_forces[ri] = sub(rec_forces[ri], pair_force);
            }
        });
        lig_forces[li] = d;
        force_sum = add(force_sum, d);
        torque_sum = add(torque_sum, cross(rel, d));
    }
    grad[0..3].copy_from_slice(&force_sum);
    grad[3..6].copy_from_slice(&torque_sum);
    e
}

/// Joint 6+K BFGS over rigid-body pose plus receptor and ligand ANM amplitudes.
/// Amplitudes are bounded to [-1, 1], where 1.0 equals the configured ANM RMSD.
pub fn refine_joint_6dof_modes(
    rec: &PpiProtein,
    lig: &PpiProtein,
    pre: &Precalc,
    q0: Quat,
    t0: Vec3,
    rec_modes: &[Vec<Vec3>],
    lig_modes: &[Vec<Vec3>],
    max_steps: usize,
) -> (Quat, Vec3, Vec<f64>, Vec<f64>, f64) {
    let dim = 6 + rec_modes.len() + lig_modes.len();
    if dim == 6 {
        let bins = RecBins::new(rec, 8.0);
        let (q, t, e) = refine_rigid_6dof(rec, &bins, lig, pre, q0, t0, max_steps);
        return (q, t, Vec::new(), Vec::new(), e);
    }
    let mut rec_amp = vec![0.0; rec_modes.len()];
    let mut lig_amp = vec![0.0; lig_modes.len()];
    let mut q = q0;
    let mut t = t0;
    let rot_scale = 1.0 / lig.max_radius.max(5.0);
    let mut h = vec![0.0; dim * dim];
    for i in 0..dim {
        h[i * dim + i] = 1.0;
    }

    let evaluate = |q: Quat, t: Vec3, rec_amp: &[f64], lig_amp: &[f64], g: &mut [f64]| {
        let rec_v = protein_with_modes(rec, rec_modes, rec_amp);
        let lig_v = protein_with_modes(lig, lig_modes, lig_amp);
        let bins = RecBins::new(&rec_v, 8.0);
        let mut rigid_g = [0.0; 6];
        let mut rec_forces = vec![[0.0; 3]; rec_v.atoms.len()];
        let mut lig_forces = vec![[0.0; 3]; lig_v.atoms.len()];
        let e = eval_rigid_forces(
            &rec_v,
            &bins,
            &lig_v,
            pre,
            q,
            t,
            &mut rigid_g,
            &mut rec_forces,
            &mut lig_forces,
        );
        g[..6].copy_from_slice(&rigid_g);
        // Harmonic restraint on receptor mode amplitudes. The interaction energy
        // may favor a highly distorted unbound receptor; penalize that deformation
        // so induced-fit remains local and physically plausible.
        let rec_restraint = rec_amp.iter().map(|&a| 0.35 * a * a).sum::<f64>();
        for (k, &a) in rec_amp.iter().enumerate() {
            g[6 + k] += 0.70 * a;
        }
        let rot = quat_to_mat(q);
        for (k, mode) in rec_modes.iter().enumerate() {
            // Add the interaction gradient to the harmonic restraint gradient. Using `=`
            // here silently discarded the restraint immediately after it was accumulated.
            g[6 + k] += rec_forces
                .iter()
                .zip(mode)
                .map(|(f, v)| dot(*f, *v))
                .sum::<f64>();
        }
        for (k, mode) in lig_modes.iter().enumerate() {
            // The mode is defined in the ligand's local frame; transform its vector to world space.
            g[6 + rec_modes.len() + k] = lig_forces
                .iter()
                .zip(mode)
                .map(|(f, v)| dot(*f, mat_vec(&rot, *v)))
                .sum();
        }
        e + rec_restraint
    };

    let mut g = vec![0.0; dim];
    let mut f0 = evaluate(q, t, &rec_amp, &lig_amp, &mut g);
    let (mut best_q, mut best_t, mut best_rec, mut best_lig, mut best_f) =
        (q, t, rec_amp.clone(), lig_amp.clone(), f0);
    for step in 0..max_steps {
        if g.iter().map(|x| x * x).sum::<f64>().sqrt() < 1e-4 {
            break;
        }
        let mut p = vec![0.0; dim];
        for i in 0..dim {
            p[i] = -(0..dim).map(|j| h[i * dim + j] * g[j]).sum::<f64>();
        }
        let pg: f64 = p.iter().zip(&g).map(|(a, b)| a * b).sum();
        if pg >= 0.0 {
            h.fill(0.0);
            for i in 0..dim {
                h[i * dim + i] = 1.0;
                p[i] = -g[i];
            }
        }
        let ptrans = p[..3].iter().map(|x| x * x).sum::<f64>().sqrt();
        if ptrans > 1.5 {
            for x in &mut p[..3] {
                *x *= 1.5 / ptrans;
            }
        }
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut q_new = q;
        let mut t_new = t;
        let mut rec_new = rec_amp.clone();
        let mut lig_new = lig_amp.clone();
        let mut g_new = vec![0.0; dim];
        let mut f1 = f0;
        for _ in 0..10 {
            t_new = [
                t[0] + alpha * p[0],
                t[1] + alpha * p[1],
                t[2] + alpha * p[2],
            ];
            q_new = quat_increment(
                q,
                [
                    alpha * p[3] * rot_scale,
                    alpha * p[4] * rot_scale,
                    alpha * p[5] * rot_scale,
                ],
            );
            for k in 0..rec_modes.len() {
                rec_new[k] = (rec_amp[k] + alpha * p[6 + k]).clamp(-1.0, 1.0);
            }
            for k in 0..lig_modes.len() {
                lig_new[k] = (lig_amp[k] + alpha * p[6 + rec_modes.len() + k]).clamp(-1.0, 1.0);
            }
            f1 = evaluate(q_new, t_new, &rec_new, &lig_new, &mut g_new);
            if f1 < f0 + 1e-4 * alpha * pg {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        let mut s = vec![0.0; dim];
        s[0] = t_new[0] - t[0];
        s[1] = t_new[1] - t[1];
        s[2] = t_new[2] - t[2];
        for k in 0..3 {
            s[3 + k] = alpha * p[3 + k] * rot_scale;
        }
        for k in 0..rec_modes.len() {
            s[6 + k] = rec_new[k] - rec_amp[k];
        }
        for k in 0..lig_modes.len() {
            s[6 + rec_modes.len() + k] = lig_new[k] - lig_amp[k];
        }
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        if sy > 1e-8 {
            let hy: Vec<f64> = (0..dim)
                .map(|i| (0..dim).map(|j| h[i * dim + j] * y[j]).sum())
                .collect();
            let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
            let rho = 1.0 / sy;
            for i in 0..dim {
                for j in 0..dim {
                    h[i * dim + j] +=
                        (rho * rho * yhy + rho) * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }
        q = q_new;
        t = t_new;
        rec_amp.clone_from(&rec_new);
        lig_amp.clone_from(&lig_new);
        f0 = f1;
        g = g_new;
        if f0 < best_f {
            best_f = f0;
            best_q = q;
            best_t = t;
            best_rec = rec_amp.clone();
            best_lig = lig_amp.clone();
        }
        if step + 1 == max_steps {
            break;
        }
    }
    (best_q, best_t, best_rec, best_lig, best_f)
}

/// 6-DOF BFGS rigid-body minimization (same line-search and inverse-Hessian update as Vina).
pub fn refine_rigid_6dof(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pre: &Precalc,
    q0: Quat,
    t0: Vec3,
    max_steps: usize,
) -> (Quat, Vec3, f64) {
    let mut q = q0;
    let mut t = t0;
    let mut g = [0.0; 6];
    let mut f0 = eval_rigid_6dof(rec, bins, lig, pre, q, t, &mut g);
    let (mut best_q, mut best_t, mut best_f) = (q, t, f0);

    // 6x6 inverse Hessian initialized to identity
    let mut h = [[0.0; 6]; 6];
    for i in 0..6 {
        h[i][i] = 1.0;
    }
    // Scale angular step down by 1/R_lig so translation and rotation are well-conditioned.
    let rot_scale = 1.0 / lig.max_radius.max(5.0);

    for step in 0..max_steps {
        if dot6(&g, &g).sqrt() < 1e-4 {
            break;
        }
        let mut p = [0.0; 6];
        for i in 0..6 {
            p[i] = -(0..6).map(|j| h[i][j] * g[j]).sum::<f64>();
        }
        let pg = dot6(&p, &g);
        if pg >= 0.0 {
            for i in 0..6 {
                for j in 0..6 {
                    h[i][j] = if i == j { 1.0 } else { 0.0 };
                }
                p[i] = -g[i];
            }
        }
        // Cap initial step to <= 1.5 Å translation so refinement stays local to the FFT hit.
        let p_trans = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let mut alpha = if p_trans > 1.5 { 1.5 / p_trans } else { 1.0 };
        let mut g_new = [0.0; 6];
        let mut f1 = f0;
        let (mut q_new, mut t_new) = (q, t);
        let mut accepted = false;
        for _ in 0..10 {
            t_new = [
                t[0] + alpha * p[0],
                t[1] + alpha * p[1],
                t[2] + alpha * p[2],
            ];
            let rv = [
                alpha * p[3] * rot_scale,
                alpha * p[4] * rot_scale,
                alpha * p[5] * rot_scale,
            ];
            q_new = quat_increment(q, rv);
            f1 = eval_rigid_6dof(rec, bins, lig, pre, q_new, t_new, &mut g_new);
            if f1 < f0 + 1e-4 * alpha * dot6(&p, &g) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        let mut y = [0.0; 6];
        let mut s = [0.0; 6];
        for i in 0..6 {
            y[i] = g_new[i] - g[i];
            s[i] = alpha * p[i];
        }
        f0 = f1;
        q = q_new;
        t = t_new;
        g = g_new;
        if f0 < best_f {
            best_f = f0;
            best_q = q;
            best_t = t;
        }
        let sy = dot6(&s, &y);
        if sy > 1e-8 {
            if step == 0 {
                let yy = dot6(&y, &y);
                if yy > 1e-8 {
                    let scale_h = sy / yy;
                    for i in 0..6 {
                        for j in 0..6 {
                            h[i][j] = if i == j { scale_h } else { 0.0 };
                        }
                    }
                }
            }
            let mut hy = [0.0; 6];
            for i in 0..6 {
                hy[i] = (0..6).map(|j| h[i][j] * y[j]).sum();
            }
            let yhy = dot6(&y, &hy);
            let rho = 1.0 / sy;
            for i in 0..6 {
                for j in 0..6 {
                    h[i][j] +=
                        (rho * rho * yhy + rho) * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }
    }
    (best_q, best_t, best_f)
}

/// Refine a pose with low-frequency ligand ANM amplitudes as additional bounded coordinate
/// directions around the rigid 6-DOF optimum. This is a conservative coordinate-descent
/// approximation to a joint 6+K BFGS and preserves covalent geometry.
pub fn refine_and_score_with_lig_anm(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pre: &Precalc,
    q0: Quat,
    t0: Vec3,
    fft_score: f64,
    cluster_size: usize,
    refine_steps: usize,
    calc_sasa: bool,
    lig_anm_modes: usize,
    lig_anm_rmsd: f64,
) -> RefinedPpiPose {
    if lig_anm_modes == 0 || lig_anm_rmsd <= 0.0 {
        return refine_and_score(
            rec,
            bins,
            lig,
            pre,
            q0,
            t0,
            fft_score,
            cluster_size,
            refine_steps,
            calc_sasa,
        );
    }
    let lig_modes = positive_anm_modes(lig, lig_anm_modes, lig_anm_rmsd);
    if lig_modes.is_empty() {
        return refine_and_score(
            rec,
            bins,
            lig,
            pre,
            q0,
            t0,
            fft_score,
            cluster_size,
            refine_steps,
            calc_sasa,
        );
    }
    let (q, translation, _rec_amp, lig_amp, _) =
        refine_joint_6dof_modes(rec, lig, pre, q0, t0, &[], &lig_modes, refine_steps);
    let optimized_lig = protein_with_modes(lig, &lig_modes, &lig_amp);
    refine_and_score(
        rec,
        bins,
        &optimized_lig,
        pre,
        q,
        translation,
        fft_score,
        cluster_size,
        0,
        calc_sasa,
    )
}

/// Refine a docking pose against a bounded receptor ANM ensemble, then score it
/// with the optimized receptor. This is the local induced-fit stage for unbound PPI.
pub fn refine_and_score_with_receptor_modes(
    rec: &PpiProtein,
    lig: &PpiProtein,
    pre: &Precalc,
    q0: Quat,
    t0: Vec3,
    seed_score: f64,
    cluster_size: usize,
    rec_modes: &[Vec<Vec3>],
    refine_steps: usize,
    calc_sasa: bool,
) -> RefinedPpiPose {
    if rec_modes.is_empty() || refine_steps == 0 {
        let bins = RecBins::new(rec, 8.0);
        return refine_and_score(
            rec,
            &bins,
            lig,
            pre,
            q0,
            t0,
            seed_score,
            cluster_size,
            refine_steps,
            calc_sasa,
        );
    }
    let (q, translation, rec_amp, _, _) =
        refine_joint_6dof_modes(rec, lig, pre, q0, t0, rec_modes, &[], refine_steps);
    let optimized_rec = protein_with_modes(rec, rec_modes, &rec_amp);
    let bins = RecBins::new(&optimized_rec, 8.0);
    refine_and_score(
        &optimized_rec,
        &bins,
        lig,
        pre,
        q,
        translation,
        seed_score,
        cluster_size,
        0,
        calc_sasa,
    )
}

/// Compute buried SASA (Å²) via Shrake–Rupley (`crate::engine::analysis::atom_sasa`, probe 1.4 Å).
/// Shifts coordinates into a generous non-wrapping periodic box so `atom_sasa` computes exact
/// vacuum/isolated SASA without periodic images.
fn compute_buried_sasa(rec: &PpiProtein, lig: &PpiProtein, lig_coords: &[Vec3]) -> f64 {
    let mut lo = [f64::MAX; 3];
    let mut hi = [f64::MIN; 3];
    for a in &rec.atoms {
        for k in 0..3 {
            lo[k] = lo[k].min(a.pos[k]);
            hi[k] = hi[k].max(a.pos[k]);
        }
    }
    for &p in lig_coords {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let pad = 20.0;
    let extent = Vec3f::new(
        (hi[0] - lo[0] + 2.0 * pad) as f32,
        (hi[1] - lo[1] + 2.0 * pad) as f32,
        (hi[2] - lo[2] + 2.0 * pad) as f32,
    );
    let shift = |p: Vec3| {
        Vec3f::new(
            (p[0] - lo[0] + pad) as f32,
            (p[1] - lo[1] + pad) as f32,
            (p[2] - lo[2] + pad) as f32,
        )
    };
    let rec_pos: Vec<Vec3f> = rec.atoms.iter().map(|a| shift(a.pos)).collect();
    let rec_rad: Vec<f64> = rec.atoms.iter().map(|a| a.radius).collect();
    let lig_pos: Vec<Vec3f> = lig_coords.iter().map(|&p| shift(p)).collect();
    let lig_rad: Vec<f64> = lig.atoms.iter().map(|a| a.radius).collect();

    let mut both_pos = rec_pos.clone();
    both_pos.extend_from_slice(&lig_pos);
    let mut both_rad = rec_rad.clone();
    both_rad.extend_from_slice(&lig_rad);

    const PROBE: f64 = 1.4;
    const N_SPHERE: usize = 64;
    let s_rec: f64 = atom_sasa(&rec_pos, &rec_rad, extent, PROBE, N_SPHERE)
        .into_iter()
        .sum();
    let s_lig: f64 = atom_sasa(&lig_pos, &lig_rad, extent, PROBE, N_SPHERE)
        .into_iter()
        .sum();
    let s_cplx: f64 = atom_sasa(&both_pos, &both_rad, extent, PROBE, N_SPHERE)
        .into_iter()
        .sum();
    (s_rec + s_lig - s_cplx).max(0.0)
}

/// 6-group Atomic Contact Energy (ACE) matrix (Zhang et al. 1997 / ZRANK2 style, kcal/mol scale):
/// 0: hydrophobic C (`XS_C_H`), 1: polar C (`XS_C_P`), 2: neutral N/O,
/// 3: positive N (`charge > 0.15`), 4: negative O (`charge < -0.15`), 5: S / other.
pub(crate) const ACE_MATRIX: [[f64; 6]; 6] = [
    [-0.18, -0.05, 0.14, 0.22, 0.22, -0.12], // 0: C_H
    [-0.05, -0.02, 0.04, 0.08, 0.08, -0.04], // 1: C_P
    [0.14, 0.04, -0.08, -0.10, -0.10, 0.02], // 2: neutral N/O
    [0.22, 0.08, -0.10, 0.24, -0.26, 0.06],  // 3: pos N+
    [0.22, 0.08, -0.10, -0.26, 0.24, 0.06],  // 4: neg O-
    [-0.12, -0.04, 0.02, 0.06, 0.06, -0.15], // 5: S / other
];

#[inline]
pub(crate) fn ace_group(a: &PpiAtom) -> usize {
    match a.xs {
        XS_C_H => 0,
        XS_C_P => 1,
        XS_N_P | XS_N_D | XS_N_A | XS_N_DA => {
            if a.charge > 0.15 {
                3
            } else {
                2
            }
        }
        XS_O_P | XS_O_D | XS_O_A | XS_O_DA => {
            if a.charge < -0.15 {
                4
            } else {
                2
            }
        }
        XS_S_P => 5,
        _ => 5,
    }
}

/// Refine a single cluster representative (two-stage soft-to-hard BFGS) and compute
/// all interface physical metrics including ZRANK2-style ACE desolvation and split vdW repulsion.
pub fn refine_and_score(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pre: &Precalc,
    q0: Quat,
    t0: Vec3,
    fft_score: f64,
    cluster_size: usize,
    refine_steps: usize,
    calc_sasa: bool,
) -> RefinedPpiPose {
    let (q, translation, vina_inter) = if refine_steps > 0 {
        let soft_steps = refine_steps / 3;
        let hard_steps = refine_steps - soft_steps;
        let (q_mid, t_mid) = if soft_steps > 0 {
            let pre_soft = ppi_precalc_soft();
            let (qs, ts, _) = refine_rigid_6dof(rec, bins, lig, &pre_soft, q0, t0, soft_steps);
            (qs, ts)
        } else {
            (q0, t0)
        };
        if hard_steps > 0 {
            refine_rigid_6dof(rec, bins, lig, pre, q_mid, t_mid, hard_steps)
        } else {
            let mut g = [0.0; 6];
            let e = eval_rigid_6dof(rec, bins, lig, pre, q_mid, t_mid, &mut g);
            (q_mid, t_mid, e)
        }
    } else {
        let mut g = [0.0; 6];
        let e = eval_rigid_6dof(rec, bins, lig, pre, q0, t0, &mut g);
        (q0, t0, e)
    };
    let orig_lig: Vec<Vec3> = lig.atoms.iter().map(|a| a.pos).collect();
    let coords = transform_coords(&orig_lig, lig.centroid, q, translation);

    // Screened Coulomb, ACE desolvation, soft-capped repulsive vdW, contacts (< 4.5 Å), and clashes (< 2.2 Å).
    let mut elec_kcal = 0.0;
    let mut ace_desolv = 0.0;
    let mut vdw_rep = 0.0;
    let mut interface_contacts = 0usize;
    let mut polar_contacts = 0usize;
    let mut clashes = 0usize;
    for (li, &lp) in coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let lq = la.charge;
        let lg = ace_group(la);
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let d2 = dist_sqr(lp, ra.pos);
            if d2 < 2.2 * 2.2 {
                clashes += 1;
            }
            if d2 < 4.5 * 4.5 {
                interface_contacts += 1;
            }
            if d2 < 3.8 * 3.8 {
                let is_hbond = (xs_is_donor(la.xs) && xs_is_acceptor(ra.xs))
                    || (xs_is_acceptor(la.xs) && xs_is_donor(ra.xs));
                let is_salt = lq * ra.charge < -0.04;
                if is_hbond || is_salt {
                    polar_contacts += 1;
                }
            }
            if d2 < 36.0 {
                let r = d2.sqrt();
                let sw = if r <= 4.5 { 1.0 } else { (6.0 - r) / 1.5 };
                let rg = ace_group(ra);
                ace_desolv += sw * ACE_MATRIX[lg][rg];

                let r_soft = 0.85 * (la.radius + ra.radius);
                if r < r_soft {
                    let over = (r_soft - r) / r_soft.max(1.0);
                    vdw_rep += (over * over * 10.0).min(2.5);
                }
            }
            if d2 < 64.0 && lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                let r = d2.sqrt().max(1.5);
                elec_kcal += 332.0 * lq * ra.charge / (r * ad4_diel(r));
            }
        });
    }

    let buried_sasa = if calc_sasa {
        compute_buried_sasa(rec, lig, &coords)
    } else {
        0.0
    };
    let mj_energy = eval_mj_interface(rec, lig, &coords);
    let hotspot_score = eval_hotspot_interface(rec, bins, lig, &coords);

    RefinedPpiPose {
        q,
        translation,
        coords,
        fft_score,
        cluster_size,
        vina_inter,
        elec_kcal,
        mj_energy,
        ace_desolv,
        vdw_rep,
        buried_sasa,
        interface_contacts,
        polar_contacts,
        clashes,
        hotspot_score,
        gbsa_pol: 0.0,
        rank_score: vina_inter,
        interface_reorg_proxy: 0.0,
        is_uniform_fallback: false,
        is_isolated_basin: false,
        provenance_id: usize::MAX,
    }
}

/// Sum `JET2_PC[rec_aa] * JET2_PC[lig_aa]` over unique contacting residue pairs (`< 4.8 Å`).
pub fn eval_hotspot_interface(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    lig_coords: &[Vec3],
) -> f64 {
    let mut pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut score = 0.0;
    let cut2 = 4.8 * 4.8;
    for (li, &lp) in lig_coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let l_pc = JET2_PC[(la.aa_idx as usize).min(20)];
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            if dist_sqr(lp, ra.pos) < cut2 && pairs.insert((ra.residue_idx, la.residue_idx)) {
                let r_pc = JET2_PC[(ra.aa_idx as usize).min(20)];
                score += r_pc * l_pc;
            }
        });
    }
    score
}

/// Count unique contacting residue pairs (`< 4.8 Å`) involving aromatic or proline residues
/// (`Phe=4, Pro=12, Trp=18, Tyr=19`).
pub fn eval_arom_pro_contacts(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    lig_coords: &[Vec3],
) -> usize {
    let mut pairs: HashSet<(usize, usize)> = HashSet::new();
    let cut2 = 4.8 * 4.8;
    for (li, &lp) in lig_coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let l_ap = matches!(la.aa_idx, 4 | 12 | 18 | 19);
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let r_ap = matches!(ra.aa_idx, 4 | 12 | 18 | 19);
            if (l_ap || r_ap) && dist_sqr(lp, ra.pos) < cut2 {
                pairs.insert((ra.residue_idx, la.residue_idx));
            }
        });
    }
    pairs.len()
}

/// All-atom CH–π interaction energy between aromatic ring carbons (`Phe/His/Trp/Tyr`)
/// and partner side-chain aliphatic/proline carbons (`3.2..4.6 Å`, `Pro` weighted 2x).
pub fn eval_ch_pi_interface(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    lig_coords: &[Vec3],
) -> f64 {
    let is_arom = |a: &PpiAtom| {
        matches!(a.aa_idx, 4 | 6 | 18 | 19) && a.backbone == BackboneRole::Other && a.xs == XS_C_H
    };
    let is_aliph = |a: &PpiAtom| a.backbone == BackboneRole::Other && a.xs == XS_C_H;

    let mut e = 0.0;
    for (li, &lp) in lig_coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let l_arom = is_arom(la);
        let l_aliph = is_aliph(la);
        if !l_arom && !l_aliph {
            continue;
        }
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let d2 = dist_sqr(lp, ra.pos);
            if d2 < 3.2 * 3.2 || d2 > 4.6 * 4.6 {
                return;
            }
            let r_arom = is_arom(ra);
            let r_aliph = is_aliph(ra);
            let is_pro = if l_arom && r_aliph {
                ra.aa_idx == 12
            } else if l_aliph && r_arom {
                la.aa_idx == 12
            } else {
                return;
            };
            let d = d2.sqrt();
            let t = (d - 3.85) / 0.75;
            let w = (1.0 - t * t).max(0.0);
            e += if is_pro { -0.14 * w } else { -0.07 * w };
        });
    }
    e.max(-12.0)
}

/// Evaluate surface-chemistry 6-DOF energy & gradient:
/// soft-core vdW/H-bond + analytic screened Coulomb + analytic cubic-Hermite ACE desolvation.
fn eval_surface_chem_6dof(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pre: &Precalc,
    q: Quat,
    t: Vec3,
    regime: PpiRegime,
    grad: &mut [f64; 6],
) -> f64 {
    let rot = quat_to_mat(q);
    let mut e = 0.0;
    let mut force_sum = [0.0; 3];
    let mut torque_sum = [0.0; 3];
    let cut2 = pre.cutoff_sqr.min(64.0);
    let w_vdw = 0.65;
    let w_elec_grad = match regime {
        PpiRegime::ElectrostaticFavored => 0.35,
        _ => 0.22,
    };
    let w_ace = match regime {
        PpiRegime::HydrophobicPatch => 0.45,
        _ => 0.25,
    };

    for la in &lig.atoms {
        let rel = mat_vec(&rot, sub(la.pos, lig.centroid));
        let lp = add(rel, t);
        let lg = ace_group(la);
        let lq = la.charge;
        let mut d = [0.0; 3];
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let r_vec = sub(lp, ra.pos);
            let r2 = dot(r_vec, r_vec);
            if r2 >= 64.0 || r2 <= 1e-8 {
                return;
            }
            let r = r2.sqrt();
            let mut dor_total = 0.0;

            if r2 < cut2 {
                let (en, dor) = pre.table(la.xs, ra.xs).eval_deriv(r2);
                e += w_vdw * en;
                dor_total += w_vdw * dor;
            }

            if lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                let c_q = 332.0 * lq * ra.charge;
                let r_eff = r.max(1.8);
                let u = c_q / (r_eff * ad4_diel(r_eff));
                let du_dr = if r < 1.8 {
                    0.0
                } else {
                    let rp = r + 1e-4;
                    let rm = (r - 1e-4).max(1.8);
                    let up = c_q / (rp * ad4_diel(rp));
                    let um = c_q / (rm * ad4_diel(rm));
                    (up - um) / (rp - rm)
                };
                let (taper, dt_dr) = if r <= 6.5 {
                    (1.0, 0.0)
                } else {
                    let x = (r - 6.5) / 1.5;
                    (
                        1.0 - 3.0 * x * x + 2.0 * x * x * x,
                        (-6.0 * x + 6.0 * x * x) / 1.5,
                    )
                };
                e += w_elec_grad * u * taper;
                dor_total += w_elec_grad * (du_dr * taper + u * dt_dr) / r;
            }

            if r < 6.0 {
                let rg = ace_group(ra);
                let ace_val = ACE_MATRIX[lg][rg];
                let (s, ds_dr) = if r <= 4.0 {
                    (1.0, 0.0)
                } else {
                    let x = (r - 4.0) / 2.0;
                    (
                        1.0 - 3.0 * x * x + 2.0 * x * x * x,
                        (-6.0 * x + 6.0 * x * x) / 2.0,
                    )
                };
                e += w_ace * ace_val * s;
                dor_total += w_ace * ace_val * ds_dr / r;
            }

            d = add(d, scale(r_vec, dor_total));
        });
        force_sum = add(force_sum, d);
        torque_sum = add(torque_sum, cross(rel, d));
    }
    grad[0..3].copy_from_slice(&force_sum);
    grad[3..6].copy_from_slice(&torque_sum);
    e
}

/// 6-DOF BFGS minimization on the surface-chemistry energy funnel.
fn refine_surface_chem_6dof(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pre: &Precalc,
    q0: Quat,
    t0: Vec3,
    regime: PpiRegime,
    max_steps: usize,
) -> (Quat, Vec3, f64) {
    let mut q = q0;
    let mut t = t0;
    let mut g = [0.0; 6];
    let mut f0 = eval_surface_chem_6dof(rec, bins, lig, pre, q, t, regime, &mut g);
    let (mut best_q, mut best_t, mut best_f) = (q, t, f0);

    let mut h = [[0.0; 6]; 6];
    for i in 0..6 {
        h[i][i] = 1.0;
    }
    let rot_scale = 1.0 / lig.max_radius.max(5.0);

    for step in 0..max_steps {
        if dot6(&g, &g).sqrt() < 1e-4 {
            break;
        }
        let mut p = [0.0; 6];
        for i in 0..6 {
            p[i] = -(0..6).map(|j| h[i][j] * g[j]).sum::<f64>();
        }
        if dot6(&p, &g) >= 0.0 {
            for i in 0..6 {
                for j in 0..6 {
                    h[i][j] = if i == j { 1.0 } else { 0.0 };
                }
                p[i] = -g[i];
            }
        }
        let p_trans = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let mut alpha = if p_trans > 1.2 { 1.2 / p_trans } else { 1.0 };
        let mut g_new = [0.0; 6];
        let mut f1 = f0;
        let (mut q_new, mut t_new) = (q, t);
        let mut accepted = false;
        for _ in 0..10 {
            t_new = [
                t[0] + alpha * p[0],
                t[1] + alpha * p[1],
                t[2] + alpha * p[2],
            ];
            let rv = [
                alpha * p[3] * rot_scale,
                alpha * p[4] * rot_scale,
                alpha * p[5] * rot_scale,
            ];
            q_new = quat_increment(q, rv);
            f1 = eval_surface_chem_6dof(rec, bins, lig, pre, q_new, t_new, regime, &mut g_new);
            if f1 < f0 + 1e-4 * alpha * dot6(&p, &g) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        let mut y = [0.0; 6];
        let mut s = [0.0; 6];
        for i in 0..6 {
            y[i] = g_new[i] - g[i];
            s[i] = alpha * p[i];
        }
        f0 = f1;
        q = q_new;
        t = t_new;
        g = g_new;
        if f0 < best_f {
            best_f = f0;
            best_q = q;
            best_t = t;
        }
        let sy = dot6(&s, &y);
        if sy > 1e-8 {
            if step == 0 {
                let yy = dot6(&y, &y);
                if yy > 1e-8 {
                    let scale_h = sy / yy;
                    for i in 0..6 {
                        for j in 0..6 {
                            h[i][j] = if i == j { scale_h } else { 0.0 };
                        }
                    }
                }
            }
            let mut hy = [0.0; 6];
            for i in 0..6 {
                hy[i] = (0..6).map(|j| h[i][j] * y[j]).sum();
            }
            let yhy = dot6(&y, &hy);
            let rho = 1.0 / sy;
            for i in 0..6 {
                for j in 0..6 {
                    h[i][j] +=
                        (rho * rho * yhy + rho) * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }
    }
    (best_q, best_t, best_f)
}

/// Refine a surface-chemistry seed on the physical energy funnel (soft-to-hard vdW +
/// analytic screened Coulomb + analytic ACE) and evaluate all interface metrics.
pub fn refine_and_score_surface_chem(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    q0: Quat,
    t0: Vec3,
    seed_score: f64,
    regime: PpiRegime,
    refine_steps: usize,
    calc_sasa: bool,
) -> RefinedPpiPose {
    let (q, translation) = if refine_steps > 0 {
        let soft_steps = refine_steps / 3;
        let hard_steps = refine_steps - soft_steps;
        let (q_mid, t_mid) = if soft_steps > 0 {
            let pre_soft = ppi_precalc_soft();
            let (qs, ts, _) =
                refine_surface_chem_6dof(rec, bins, lig, &pre_soft, q0, t0, regime, soft_steps);
            (qs, ts)
        } else {
            (q0, t0)
        };
        if hard_steps > 0 {
            let pre_main = Precalc::new_scaled(ScoringKind::Vina, 0.95);
            let (qh, th, _) = refine_surface_chem_6dof(
                rec, bins, lig, &pre_main, q_mid, t_mid, regime, hard_steps,
            );
            (qh, th)
        } else {
            (q_mid, t_mid)
        }
    } else {
        (q0, t0)
    };

    let pre = ppi_precalc();
    let mut g = [0.0; 6];
    let vina_inter = eval_rigid_6dof(rec, bins, lig, &pre, q, translation, &mut g);
    let orig_lig: Vec<Vec3> = lig.atoms.iter().map(|a| a.pos).collect();
    let coords = transform_coords(&orig_lig, lig.centroid, q, translation);

    let mut elec_kcal = 0.0;
    let mut ace_desolv = 0.0;
    let mut vdw_rep = 0.0;
    let mut interface_contacts = 0usize;
    let mut polar_contacts = 0usize;
    let mut clashes = 0usize;
    for (li, &lp) in coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let lq = la.charge;
        let lg = ace_group(la);
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let d2 = dist_sqr(lp, ra.pos);
            if d2 < 2.2 * 2.2 {
                clashes += 1;
            }
            if d2 < 4.5 * 4.5 {
                interface_contacts += 1;
            }
            if d2 < 3.8 * 3.8 {
                let is_hbond = (xs_is_donor(la.xs) && xs_is_acceptor(ra.xs))
                    || (xs_is_acceptor(la.xs) && xs_is_donor(ra.xs));
                let is_salt = lq * ra.charge < -0.04;
                if is_hbond || is_salt {
                    polar_contacts += 1;
                }
            }
            if d2 < 36.0 {
                let r = d2.sqrt();
                let sw = if r <= 4.5 { 1.0 } else { (6.0 - r) / 1.5 };
                let rg = ace_group(ra);
                ace_desolv += sw * ACE_MATRIX[lg][rg];

                let r_soft = 0.85 * (la.radius + ra.radius);
                if r < r_soft {
                    let over = (r_soft - r) / r_soft.max(1.0);
                    vdw_rep += (over * over * 10.0).min(2.5);
                }
            }
            if d2 < 64.0 && lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                let r = d2.sqrt().max(1.5);
                elec_kcal += 332.0 * lq * ra.charge / (r * ad4_diel(r));
            }
        });
    }

    let buried_sasa = if calc_sasa {
        compute_buried_sasa(rec, lig, &coords)
    } else {
        0.0
    };
    let mj_energy = eval_mj_interface(rec, lig, &coords);
    let hotspot_score = eval_hotspot_interface(rec, bins, lig, &coords);

    RefinedPpiPose {
        q,
        translation,
        coords,
        fft_score: seed_score,
        cluster_size: 1,
        vina_inter,
        elec_kcal,
        mj_energy,
        ace_desolv,
        vdw_rep,
        buried_sasa,
        interface_contacts,
        polar_contacts,
        clashes,
        hotspot_score,
        gbsa_pol: 0.0,
        rank_score: vina_inter,
        interface_reorg_proxy: 0.0,
        is_uniform_fallback: false,
        is_isolated_basin: false,
        provenance_id: usize::MAX,
    }
}

/// Surface-chemistry counterpart of [`refine_and_score_with_lig_anm`].
pub fn refine_and_score_surface_chem_with_lig_anm(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    q0: Quat,
    t0: Vec3,
    seed_score: f64,
    regime: PpiRegime,
    refine_steps: usize,
    calc_sasa: bool,
    lig_anm_modes: usize,
    lig_anm_rmsd: f64,
) -> RefinedPpiPose {
    if lig_anm_modes == 0 || lig_anm_rmsd <= 0.0 {
        return refine_and_score_surface_chem(
            rec,
            bins,
            lig,
            q0,
            t0,
            seed_score,
            regime,
            refine_steps,
            calc_sasa,
        );
    }
    let lig_modes = positive_anm_modes(lig, lig_anm_modes, lig_anm_rmsd);
    if lig_modes.is_empty() {
        return refine_and_score_surface_chem(
            rec,
            bins,
            lig,
            q0,
            t0,
            seed_score,
            regime,
            refine_steps,
            calc_sasa,
        );
    }
    // Surface-chemistry refinement uses the same joint mode optimizer against the
    // all-atom Vina funnel, then evaluates the final pose with surface metrics.
    let pre = ppi_precalc();
    let (q, translation, _rec_amp, lig_amp, _) =
        refine_joint_6dof_modes(rec, lig, &pre, q0, t0, &[], &lig_modes, refine_steps);
    let optimized_lig = protein_with_modes(lig, &lig_modes, &lig_amp);
    refine_and_score_surface_chem(
        rec,
        bins,
        &optimized_lig,
        q,
        translation,
        seed_score,
        regime,
        0,
        calc_sasa,
    )
}

/// Convenience helper: compute interface Cα RMSD (LRMSD) between two coordinate sets of the ligand.
pub fn ligand_ca_rmsd(lig: &PpiProtein, coords_a: &[Vec3], coords_b: &[Vec3]) -> f64 {
    if lig.ca_indices.is_empty() {
        let s: f64 = coords_a
            .iter()
            .zip(coords_b)
            .map(|(&a, &b)| dist_sqr(a, b))
            .sum();
        return (s / coords_a.len().max(1) as f64).sqrt();
    }
    let s: f64 = lig
        .ca_indices
        .iter()
        .map(|&i| dist_sqr(coords_a[i], coords_b[i]))
        .sum();
    (s / lig.ca_indices.len() as f64).sqrt()
}

/// Precalc helper for PPI refinement.
pub fn ppi_precalc() -> Precalc {
    Precalc::new(ScoringKind::Vina)
}

/// Soft-core precalc (`vdw_scale = 0.85`) for stage-1 PPI rigid-body relaxation.
pub fn ppi_precalc_soft() -> Precalc {
    Precalc::new_scaled(ScoringKind::Vina, 0.85)
}

/// Damped soft-core steepest-descent relaxation (`vdw_scale = 0.85 -> 1.0`) of both
/// receptor and ligand interface side-chain atoms (`BackboneRole::Other` within `6.0 Å`)
/// with a harmonic tether (`k = 3.0`), then re-evaluates all interface terms.
pub fn relax_interface_sidechains(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pose: &mut RefinedPpiPose,
    steps: usize,
) {
    if steps == 0 || pose.coords.is_empty() {
        return;
    }
    let nr = rec.atoms.len();
    let nl = lig.atoms.len();
    let mut lig_is_movable = vec![false; nl];
    let mut rec_is_movable = vec![false; nr];
    let mut near_lig_all: Vec<usize> = Vec::new();

    for (li, &lp) in pose.coords.iter().enumerate() {
        let mut near8 = false;
        let mut near6 = false;
        bins.near(lp, |ri| {
            let d2 = dist_sqr(lp, rec.atoms[ri].pos);
            if d2 < 64.0 {
                near8 = true;
                if d2 < 36.0 {
                    near6 = true;
                    if rec.atoms[ri].backbone == BackboneRole::Other {
                        rec_is_movable[ri] = true;
                    }
                }
            }
        });
        if near8 {
            near_lig_all.push(li);
        }
        if near6 && lig.atoms[li].backbone == BackboneRole::Other {
            lig_is_movable[li] = true;
        }
    }

    let lig_movable: Vec<usize> = lig_is_movable
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect();
    let rec_movable: Vec<usize> = rec_is_movable
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect();

    if lig_movable.is_empty() && rec_movable.is_empty() {
        return;
    }

    let orig = pose.coords.clone();
    let mut rec_pos: Vec<Vec3> = rec.atoms.iter().map(|a| a.pos).collect();
    let rec_orig = rec_pos.clone();
    let soft_pre = ppi_precalc_soft();
    let hard_pre = ppi_precalc();
    let cut2 = 64.0;
    let k_tether = 3.0;
    let step_size = 0.04;
    let max_disp = 0.18;

    let mut lig_grad = vec![[0.0; 3]; nl];
    let mut rec_grad = vec![[0.0; 3]; nr];

    for step in 0..steps {
        let pre = if step < steps / 2 {
            &soft_pre
        } else {
            &hard_pre
        };
        for &li in &lig_movable {
            lig_grad[li] = [
                k_tether * (pose.coords[li][0] - orig[li][0]),
                k_tether * (pose.coords[li][1] - orig[li][1]),
                k_tether * (pose.coords[li][2] - orig[li][2]),
            ];
        }
        for &ri in &rec_movable {
            rec_grad[ri] = [
                k_tether * (rec_pos[ri][0] - rec_orig[ri][0]),
                k_tether * (rec_pos[ri][1] - rec_orig[ri][1]),
                k_tether * (rec_pos[ri][2] - rec_orig[ri][2]),
            ];
        }

        for &li in &near_lig_all {
            let lp = pose.coords[li];
            let la = &lig.atoms[li];
            let lq = la.charge;
            let lm = lig_is_movable[li];
            bins.near(lp, |ri| {
                let rm = rec_is_movable[ri];
                if !lm && !rm {
                    return;
                }
                let ra = &rec.atoms[ri];
                let r_vec = sub(lp, rec_pos[ri]);
                let r2 = dot(r_vec, r_vec);
                if r2 < cut2 && r2 > 1e-8 {
                    let (_en, dor) = pre.table(la.xs, ra.xs).eval_deriv(r2);
                    let mut dor_total = dor;
                    if lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                        let r = r2.sqrt();
                        let c_q = 332.0 * lq * ra.charge;
                        let r_eff = r.max(1.8);
                        let u = c_q / (r_eff * ad4_diel(r_eff));
                        let du_dr = if r < 1.8 {
                            0.0
                        } else {
                            let rp = r + 1e-4;
                            let rm_d = (r - 1e-4).max(1.8);
                            let up = c_q / (rp * ad4_diel(rp));
                            let um = c_q / (rm_d * ad4_diel(rm_d));
                            (up - um) / (rp - rm_d)
                        };
                        let (taper, dt_dr) = if r <= 6.5 {
                            (1.0, 0.0)
                        } else {
                            let x = (r - 6.5) / 1.5;
                            (
                                1.0 - 3.0 * x * x + 2.0 * x * x * x,
                                (-6.0 * x + 6.0 * x * x) / 1.5,
                            )
                        };
                        dor_total += 0.25 * (du_dr * taper + u * dt_dr) / r;
                    }
                    let f = scale(r_vec, dor_total);
                    if lm {
                        lig_grad[li] = add(lig_grad[li], f);
                    }
                    if rm {
                        rec_grad[ri] = sub(rec_grad[ri], f);
                    }
                }
            });
        }

        for &li in &lig_movable {
            let mut disp = [
                -step_size * lig_grad[li][0],
                -step_size * lig_grad[li][1],
                -step_size * lig_grad[li][2],
            ];
            let d2 = dot(disp, disp);
            if d2 > max_disp * max_disp {
                disp = scale(disp, max_disp / d2.sqrt());
            }
            pose.coords[li] = add(pose.coords[li], disp);
        }
        for &ri in &rec_movable {
            let mut disp = [
                -step_size * rec_grad[ri][0],
                -step_size * rec_grad[ri][1],
                -step_size * rec_grad[ri][2],
            ];
            let d2 = dot(disp, disp);
            if d2 > max_disp * max_disp {
                disp = scale(disp, max_disp / d2.sqrt());
            }
            rec_pos[ri] = add(rec_pos[ri], disp);
        }
    }

    // Re-evaluate all-atom Vina, Coulomb, ACE, vdW repulsion, contacts, polar contacts, clashes.
    let mut vina_inter = 0.0;
    let mut elec_kcal = 0.0;
    let mut ace_desolv = 0.0;
    let mut vdw_rep = 0.0;
    let mut interface_contacts = 0usize;
    let mut polar_contacts = 0usize;
    let mut clashes = 0usize;

    for (li, &lp) in pose.coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let lq = la.charge;
        let lg = ace_group(la);
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let d2 = dist_sqr(lp, rec_pos[ri]);
            if d2 < cut2 && d2 > 1e-8 {
                let (en, _) = hard_pre.table(la.xs, ra.xs).eval_deriv(d2);
                vina_inter += en;
            }
            if d2 < 2.2 * 2.2 {
                clashes += 1;
            }
            if d2 < 4.5 * 4.5 {
                interface_contacts += 1;
            }
            if d2 < 3.8 * 3.8 {
                let is_hbond = (xs_is_donor(la.xs) && xs_is_acceptor(ra.xs))
                    || (xs_is_acceptor(la.xs) && xs_is_donor(ra.xs));
                let is_salt = lq * ra.charge < -0.04;
                if is_hbond || is_salt {
                    polar_contacts += 1;
                }
            }
            if d2 < 36.0 {
                let r = d2.sqrt();
                let sw = if r <= 4.5 { 1.0 } else { (6.0 - r) / 1.5 };
                let rg = ace_group(ra);
                ace_desolv += sw * ACE_MATRIX[lg][rg];

                let r_soft = 0.85 * (la.radius + ra.radius);
                if r < r_soft {
                    let over = (r_soft - r) / r_soft.max(1.0);
                    vdw_rep += (over * over * 10.0).min(2.5);
                }
            }
            if d2 < 64.0 && lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                let r = d2.sqrt().max(1.5);
                elec_kcal += 332.0 * lq * ra.charge / (r * ad4_diel(r));
            }
        });
    }

    pose.vina_inter = vina_inter;
    pose.elec_kcal = elec_kcal;
    pose.ace_desolv = ace_desolv;
    pose.vdw_rep = vdw_rep;
    pose.interface_contacts = interface_contacts;
    pose.polar_contacts = polar_contacts;
    pose.clashes = clashes;
    pose.hotspot_score = eval_hotspot_interface(rec, bins, lig, &pose.coords);
    pose.mj_energy = eval_mj_interface(rec, lig, &pose.coords);
}

/// Semi-flexible interface backbone + side-chain relaxation (HADDOCK `it1`-style):
/// allows both receptor and ligand interface backbone loops (`<= 8 Å`) to adapt under a
/// weak harmonic tether (`k_bb = 2.0`), side-chains under `k_sc = 1.0`, while preserving
/// all initial covalent heavy-atom bonds (`k_bond = 120.0`) under soft-to-hard Vina +
/// screened Coulomb + analytic ACE forces.
pub fn relax_interface_semiflexible(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pose: &mut RefinedPpiPose,
    steps: usize,
) {
    if steps == 0 || pose.coords.is_empty() {
        return;
    }
    let nr = rec.atoms.len();
    let nl = lig.atoms.len();
    let mut lig_res_near = HashSet::new();
    let mut rec_res_near = HashSet::new();
    let mut near_lig_all = Vec::new();

    for (li, &lp) in pose.coords.iter().enumerate() {
        let mut near8 = false;
        bins.near(lp, |ri| {
            let d2 = dist_sqr(lp, rec.atoms[ri].pos);
            if d2 < 64.0 {
                near8 = true;
                lig_res_near.insert(lig.atoms[li].residue_idx);
                rec_res_near.insert(rec.atoms[ri].residue_idx);
            }
        });
        if near8 {
            near_lig_all.push(li);
        }
    }
    if lig_res_near.is_empty() || rec_res_near.is_empty() {
        return;
    }

    let lig_movable: Vec<usize> = (0..nl)
        .filter(|&li| lig_res_near.contains(&lig.atoms[li].residue_idx))
        .collect();
    let rec_movable: Vec<usize> = (0..nr)
        .filter(|&ri| rec_res_near.contains(&rec.atoms[ri].residue_idx))
        .collect();
    let mut lig_is_mov = vec![false; nl];
    let mut rec_is_mov = vec![false; nr];
    for &li in &lig_movable {
        lig_is_mov[li] = true;
    }
    for &ri in &rec_movable {
        rec_is_mov[ri] = true;
    }

    // Build covalent bond & Cα-Cα elastic springs for movable atoms so geometry stays intact.
    let mut lig_bonds: Vec<(usize, usize, f64, f64)> = Vec::new();
    for a_idx in 0..lig_movable.len() {
        let i = lig_movable[a_idx];
        let ri = lig.atoms[i].residue_idx;
        for b_idx in (a_idx + 1)..lig_movable.len() {
            let j = lig_movable[b_idx];
            let rj = lig.atoms[j].residue_idx;
            if ri.abs_diff(rj) > 1 {
                continue;
            }
            let d = dist_sqr(pose.coords[i], pose.coords[j]).sqrt();
            if d < 1.95 {
                lig_bonds.push((i, j, d, 120.0));
            } else if lig.atoms[i].is_ca && lig.atoms[j].is_ca && ri.abs_diff(rj) == 1 && d < 4.5 {
                lig_bonds.push((i, j, d, 40.0));
            }
        }
    }
    let mut rec_bonds: Vec<(usize, usize, f64, f64)> = Vec::new();
    for a_idx in 0..rec_movable.len() {
        let i = rec_movable[a_idx];
        let ri = rec.atoms[i].residue_idx;
        for b_idx in (a_idx + 1)..rec_movable.len() {
            let j = rec_movable[b_idx];
            let rj = rec.atoms[j].residue_idx;
            if ri.abs_diff(rj) > 1 {
                continue;
            }
            let d = dist_sqr(rec.atoms[i].pos, rec.atoms[j].pos).sqrt();
            if d < 1.95 {
                rec_bonds.push((i, j, d, 120.0));
            } else if rec.atoms[i].is_ca && rec.atoms[j].is_ca && ri.abs_diff(rj) == 1 && d < 4.5 {
                rec_bonds.push((i, j, d, 40.0));
            }
        }
    }

    let orig = pose.coords.clone();
    let mut rec_pos: Vec<Vec3> = rec.atoms.iter().map(|a| a.pos).collect();
    let rec_orig = rec_pos.clone();
    let soft_pre = ppi_precalc_soft();
    let hard_pre = ppi_precalc();
    let cut2 = 64.0;
    let step_size = 0.025;
    let max_disp = 0.12;

    let mut lig_grad = vec![[0.0; 3]; nl];
    let mut rec_grad = vec![[0.0; 3]; nr];

    for step in 0..steps {
        let pre = if step < steps / 2 {
            &soft_pre
        } else {
            &hard_pre
        };
        for &li in &lig_movable {
            let k_t = if lig.atoms[li].backbone == BackboneRole::Other {
                1.0
            } else {
                2.0
            };
            lig_grad[li] = [
                k_t * (pose.coords[li][0] - orig[li][0]),
                k_t * (pose.coords[li][1] - orig[li][1]),
                k_t * (pose.coords[li][2] - orig[li][2]),
            ];
        }
        for &ri in &rec_movable {
            let k_t = if rec.atoms[ri].backbone == BackboneRole::Other {
                1.0
            } else {
                2.0
            };
            rec_grad[ri] = [
                k_t * (rec_pos[ri][0] - rec_orig[ri][0]),
                k_t * (rec_pos[ri][1] - rec_orig[ri][1]),
                k_t * (rec_pos[ri][2] - rec_orig[ri][2]),
            ];
        }

        for &(i, j, d0, k_b) in &lig_bonds {
            let v = sub(pose.coords[i], pose.coords[j]);
            let d = dot(v, v).sqrt().max(1e-6);
            let f = scale(v, k_b * (d - d0) / d);
            lig_grad[i] = add(lig_grad[i], f);
            lig_grad[j] = sub(lig_grad[j], f);
        }
        for &(i, j, d0, k_b) in &rec_bonds {
            let v = sub(rec_pos[i], rec_pos[j]);
            let d = dot(v, v).sqrt().max(1e-6);
            let f = scale(v, k_b * (d - d0) / d);
            rec_grad[i] = add(rec_grad[i], f);
            rec_grad[j] = sub(rec_grad[j], f);
        }

        for &li in &near_lig_all {
            let lp = pose.coords[li];
            let la = &lig.atoms[li];
            let lq = la.charge;
            let lg = ace_group(la);
            let lm = lig_is_mov[li];
            bins.near(lp, |ri| {
                let rm = rec_is_mov[ri];
                if !lm && !rm {
                    return;
                }
                let ra = &rec.atoms[ri];
                let r_vec = sub(lp, rec_pos[ri]);
                let r2 = dot(r_vec, r_vec);
                if r2 < cut2 && r2 > 1e-8 {
                    let (_en, dor) = pre.table(la.xs, ra.xs).eval_deriv(r2);
                    let mut dor_total = dor;
                    let r = r2.sqrt();
                    if lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                        let c_q = 332.0 * lq * ra.charge;
                        let r_eff = r.max(1.8);
                        let u = c_q / (r_eff * ad4_diel(r_eff));
                        let du_dr = if r < 1.8 {
                            0.0
                        } else {
                            let rp = r + 1e-4;
                            let rm_d = (r - 1e-4).max(1.8);
                            (c_q / (rp * ad4_diel(rp)) - c_q / (rm_d * ad4_diel(rm_d)))
                                / (rp - rm_d)
                        };
                        let (taper, dt_dr) = if r <= 6.5 {
                            (1.0, 0.0)
                        } else {
                            let x = (r - 6.5) / 1.5;
                            (
                                1.0 - 3.0 * x * x + 2.0 * x * x * x,
                                (-6.0 * x + 6.0 * x * x) / 1.5,
                            )
                        };
                        dor_total += 0.30 * (du_dr * taper + u * dt_dr) / r;
                    }
                    if r < 6.0 {
                        let ace_val = ACE_MATRIX[lg][ace_group(ra)];
                        let ds_dr = if r <= 4.0 {
                            0.0
                        } else {
                            let x = (r - 4.0) / 2.0;
                            (-6.0 * x + 6.0 * x * x) / 2.0
                        };
                        dor_total += 0.25 * ace_val * ds_dr / r;
                    }
                    let f = scale(r_vec, dor_total);
                    if lm {
                        lig_grad[li] = add(lig_grad[li], f);
                    }
                    if rm {
                        rec_grad[ri] = sub(rec_grad[ri], f);
                    }
                }
            });
        }

        for &li in &lig_movable {
            let mut disp = [
                -step_size * lig_grad[li][0],
                -step_size * lig_grad[li][1],
                -step_size * lig_grad[li][2],
            ];
            let d2 = dot(disp, disp);
            if d2 > max_disp * max_disp {
                disp = scale(disp, max_disp / d2.sqrt());
            }
            pose.coords[li] = add(pose.coords[li], disp);
        }
        for &ri in &rec_movable {
            let mut disp = [
                -step_size * rec_grad[ri][0],
                -step_size * rec_grad[ri][1],
                -step_size * rec_grad[ri][2],
            ];
            let d2 = dot(disp, disp);
            if d2 > max_disp * max_disp {
                disp = scale(disp, max_disp / d2.sqrt());
            }
            rec_pos[ri] = add(rec_pos[ri], disp);
        }
    }

    // Relax-then-Redock: 20-step 6-DOF rigid compaction of the newly relaxed interface.
    let rec_bins_rel = RecBins::from_positions(&rec_pos, 8.0);
    compact_coords_6dof(rec, &rec_pos, &rec_bins_rel, lig, &mut pose.coords, 20);

    // Re-evaluate all-atom metrics with compacted relaxed receptor & ligand coordinates.
    let mut vina_inter = 0.0;
    let mut elec_kcal = 0.0;
    let mut ace_desolv = 0.0;
    let mut vdw_rep = 0.0;
    let mut interface_contacts = 0usize;
    let mut polar_contacts = 0usize;
    let mut clashes = 0usize;
    for (li, &lp) in pose.coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let lq = la.charge;
        let lg = ace_group(la);
        rec_bins_rel.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let d2 = dist_sqr(lp, rec_pos[ri]);
            if d2 < cut2 && d2 > 1e-8 {
                let (en, _) = hard_pre.table(la.xs, ra.xs).eval_deriv(d2);
                vina_inter += en;
            }
            if d2 < 2.2 * 2.2 {
                clashes += 1;
            }
            if d2 < 4.5 * 4.5 {
                interface_contacts += 1;
            }
            if d2 < 3.8 * 3.8 {
                let is_hbond = (xs_is_donor(la.xs) && xs_is_acceptor(ra.xs))
                    || (xs_is_acceptor(la.xs) && xs_is_donor(ra.xs));
                let is_salt = lq * ra.charge < -0.04;
                if is_hbond || is_salt {
                    polar_contacts += 1;
                }
            }
            if d2 < 36.0 {
                let r = d2.sqrt();
                let sw = if r <= 4.5 { 1.0 } else { (6.0 - r) / 1.5 };
                ace_desolv += sw * ACE_MATRIX[lg][ace_group(ra)];
                let r_soft = 0.85 * (la.radius + ra.radius);
                if r < r_soft {
                    let over = (r_soft - r) / r_soft.max(1.0);
                    vdw_rep += (over * over * 10.0).min(2.5);
                }
            }
            if d2 < 64.0 && lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                let r = d2.sqrt().max(1.5);
                elec_kcal += 332.0 * lq * ra.charge / (r * ad4_diel(r));
            }
        });
    }
    pose.vina_inter = vina_inter;
    pose.elec_kcal = elec_kcal;
    pose.ace_desolv = ace_desolv;
    pose.vdw_rep = vdw_rep;
    pose.interface_contacts = interface_contacts;
    pose.polar_contacts = polar_contacts;
    pose.clashes = clashes;
    pose.hotspot_score = eval_hotspot_interface(rec, bins, lig, &pose.coords);
    pose.mj_energy = eval_mj_interface(rec, lig, &pose.coords);
}

fn eval_coords_6dof(
    rec: &PpiProtein,
    rec_pos: &[Vec3],
    bins: &RecBins,
    lig: &PpiProtein,
    base_coords: &[Vec3],
    centroid: Vec3,
    pre: &Precalc,
    q: Quat,
    t: Vec3,
    grad: &mut [f64; 6],
) -> f64 {
    let rot = quat_to_mat(q);
    let mut e = 0.0;
    let mut force_sum = [0.0; 3];
    let mut torque_sum = [0.0; 3];
    let cut2 = pre.cutoff_sqr.min(64.0);

    for (li, &bp) in base_coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let rel = mat_vec(&rot, sub(bp, centroid));
        let lp = add(rel, t);
        let lg = ace_group(la);
        let lq = la.charge;
        let mut d = [0.0; 3];
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let r_vec = sub(lp, rec_pos[ri]);
            let r2 = dot(r_vec, r_vec);
            if r2 >= 64.0 || r2 <= 1e-8 {
                return;
            }
            let r = r2.sqrt();
            let mut dor_total = 0.0;
            if r2 < cut2 {
                let (en, dor) = pre.table(la.xs, ra.xs).eval_deriv(r2);
                e += 0.70 * en;
                dor_total += 0.70 * dor;
            }
            if lq.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                let c_q = 332.0 * lq * ra.charge;
                let r_eff = r.max(1.8);
                let u = c_q / (r_eff * ad4_diel(r_eff));
                let du_dr = if r < 1.8 {
                    0.0
                } else {
                    let rp = r + 1e-4;
                    let rm = (r - 1e-4).max(1.8);
                    (c_q / (rp * ad4_diel(rp)) - c_q / (rm * ad4_diel(rm))) / (rp - rm)
                };
                let (taper, dt_dr) = if r <= 6.5 {
                    (1.0, 0.0)
                } else {
                    let x = (r - 6.5) / 1.5;
                    (
                        1.0 - 3.0 * x * x + 2.0 * x * x * x,
                        (-6.0 * x + 6.0 * x * x) / 1.5,
                    )
                };
                e += 0.25 * u * taper;
                dor_total += 0.25 * (du_dr * taper + u * dt_dr) / r;
            }
            if r < 6.0 {
                let ace_val = ACE_MATRIX[lg][ace_group(ra)];
                let (s, ds_dr) = if r <= 4.0 {
                    (1.0, 0.0)
                } else {
                    let x = (r - 4.0) / 2.0;
                    (
                        1.0 - 3.0 * x * x + 2.0 * x * x * x,
                        (-6.0 * x + 6.0 * x * x) / 2.0,
                    )
                };
                e += 0.30 * ace_val * s;
                dor_total += 0.30 * ace_val * ds_dr / r;
            }
            d = add(d, scale(r_vec, dor_total));
        });
        force_sum = add(force_sum, d);
        torque_sum = add(torque_sum, cross(rel, d));
    }
    grad[0..3].copy_from_slice(&force_sum);
    grad[3..6].copy_from_slice(&torque_sum);
    e
}

/// 6-DOF BFGS rigid-body compaction of `lig_coords` against `rec_pos` (Relax-then-Redock).
fn compact_coords_6dof(
    rec: &PpiProtein,
    rec_pos: &[Vec3],
    bins: &RecBins,
    lig: &PpiProtein,
    lig_coords: &mut Vec<Vec3>,
    max_steps: usize,
) -> f64 {
    if lig_coords.is_empty() || max_steps == 0 {
        return 0.0;
    }
    let mut centroid = [0.0; 3];
    for &p in lig_coords.iter() {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
    }
    let nf = lig_coords.len() as f64;
    centroid[0] /= nf;
    centroid[1] /= nf;
    centroid[2] /= nf;

    let base = lig_coords.clone();
    let pre = ppi_precalc();
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut t = centroid;
    let mut g = [0.0; 6];
    let mut f0 = eval_coords_6dof(rec, rec_pos, bins, lig, &base, centroid, &pre, q, t, &mut g);
    let (mut best_q, mut best_t, mut best_f) = (q, t, f0);

    let mut h = [[0.0; 6]; 6];
    for i in 0..6 {
        h[i][i] = 1.0;
    }
    let rot_scale = 1.0 / lig.max_radius.max(5.0);

    for step in 0..max_steps {
        if dot6(&g, &g).sqrt() < 1e-4 {
            break;
        }
        let mut p = [0.0; 6];
        for i in 0..6 {
            p[i] = -(0..6).map(|j| h[i][j] * g[j]).sum::<f64>();
        }
        if dot6(&p, &g) >= 0.0 {
            for i in 0..6 {
                for j in 0..6 {
                    h[i][j] = if i == j { 1.0 } else { 0.0 };
                }
                p[i] = -g[i];
            }
        }
        let p_trans = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let mut alpha = if p_trans > 0.8 { 0.8 / p_trans } else { 1.0 };
        let mut g_new = [0.0; 6];
        let mut f1 = f0;
        let (mut q_new, mut t_new) = (q, t);
        let mut accepted = false;
        for _ in 0..8 {
            t_new = [
                t[0] + alpha * p[0],
                t[1] + alpha * p[1],
                t[2] + alpha * p[2],
            ];
            let rv = [
                alpha * p[3] * rot_scale,
                alpha * p[4] * rot_scale,
                alpha * p[5] * rot_scale,
            ];
            q_new = quat_increment(q, rv);
            f1 = eval_coords_6dof(
                rec, rec_pos, bins, lig, &base, centroid, &pre, q_new, t_new, &mut g_new,
            );
            if f1 < f0 + 1e-4 * alpha * dot6(&p, &g) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        let mut y = [0.0; 6];
        let mut s = [0.0; 6];
        for i in 0..6 {
            y[i] = g_new[i] - g[i];
            s[i] = alpha * p[i];
        }
        f0 = f1;
        q = q_new;
        t = t_new;
        g = g_new;
        if f0 < best_f {
            best_f = f0;
            best_q = q;
            best_t = t;
        }
        let sy = dot6(&s, &y);
        if sy > 1e-8 {
            if step == 0 {
                let yy = dot6(&y, &y);
                if yy > 1e-8 {
                    let scale_h = sy / yy;
                    for i in 0..6 {
                        for j in 0..6 {
                            h[i][j] = if i == j { scale_h } else { 0.0 };
                        }
                    }
                }
            }
            let mut hy = [0.0; 6];
            for i in 0..6 {
                hy[i] = (0..6).map(|j| h[i][j] * y[j]).sum();
            }
            let yhy = dot6(&y, &hy);
            let rho = 1.0 / sy;
            for i in 0..6 {
                for j in 0..6 {
                    h[i][j] +=
                        (rho * rho * yhy + rho) * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }
    }
    *lig_coords = transform_coords(&base, centroid, best_q, best_t);
    best_f
}

/// Evaluate ANM conformational selection around `pose`: test `±` normal-mode conformers with
/// 15-step 6-DOF compaction and adopt the lowest-energy conformer if it beats rigid by >= 1.5 kcal/mol.
pub fn select_best_anm_conformer(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    pose: &mut RefinedPpiPose,
    anm_disps: &[Vec<Vec3>],
) {
    if anm_disps.is_empty() || pose.coords.is_empty() {
        return;
    }
    let rec_pos: Vec<Vec3> = rec.atoms.iter().map(|a| a.pos).collect();
    let pre = ppi_precalc();
    let mut g = [0.0; 6];
    let mut centroid = [0.0; 3];
    for &p in &pose.coords {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
    }
    let nf = pose.coords.len() as f64;
    centroid[0] /= nf;
    centroid[1] /= nf;
    centroid[2] /= nf;
    let base_e = eval_coords_6dof(
        rec,
        &rec_pos,
        bins,
        lig,
        &pose.coords,
        centroid,
        &pre,
        [1.0, 0.0, 0.0, 0.0],
        centroid,
        &mut g,
    );

    let rot = quat_to_mat(pose.q);
    let mut best_e = base_e;
    let mut best_coords: Option<Vec<Vec3>> = None;

    for disp in anm_disps {
        let mut cand: Vec<Vec3> = pose
            .coords
            .iter()
            .zip(disp)
            .map(|(&p, &d)| add(p, mat_vec(&rot, d)))
            .collect();
        let e = compact_coords_6dof(rec, &rec_pos, bins, lig, &mut cand, 15);
        if e + 1.5 < best_e {
            best_e = e;
            best_coords = Some(cand);
        }
    }

    if let Some(new_coords) = best_coords {
        pose.coords = new_coords;
    }
}
