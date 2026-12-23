//! Physics-based Protein Surface Chemistry Analysis & PPI Regime Router:
//! - Per-atom Shrake–Rupley SASA
//! - Dual-scale Circular Variance (Mezei 2003, *J. Mol. Graph. Model.* 21, 463–472;
//!   Laine & Carbone 2015 JET2, *PLOS Comput. Biol.* 11, e1004580)
//! - Screened Coulomb surface electrostatic potential (ESP)
//! - Overlapping 10 Å surface patches & PCA planarity (Jones & Thornton 1997)
//! - ClusPro 2.0 3-regime weight routing (Kozakov et al. 2017, *Nat. Protoc.* 12, 255–278)

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use lin_alg::f32::Vec3 as Vec3f;
use rayon::prelude::*;

use super::super::atom::{xs_is_acceptor, xs_is_donor, xs_is_hydrophobic};
use super::super::math::{
    Quat, Vec3, angle_axis_to_quat, cross, dist_sqr, dot, mat_vec, norm, qmul, qnormalize,
    quat_to_mat, sub,
};
use super::super::scoring::ad4_diel;
use super::grid_fft::{FftGridConfig, FftHit};
use super::pairwise::eval_mj_interface;
use super::protein::{BackboneRole, PpiProtein};
use super::refine::{ACE_MATRIX, RecBins, ace_group, ligand_ca_rmsd};
use super::so3::transform_coords;
use crate::engine::md_core::analysis::atom_sasa;

/// Docking regime selected by the surface-chemistry router.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpiRegime {
    /// Geometric pocket / enzyme-inhibitor complementarity (ClusPro Balanced weights).
    PocketBalanced,
    /// Strong opposite-sign electrostatic patch complementarity (ClusPro Electrostatic-favored).
    ElectrostaticFavored,
    /// Flat / broad hydrophobic patch synergy (ClusPro Hydrophobic-favored).
    HydrophobicPatch,
}

/// Configurable thresholds and weights for PPI surface-chemistry analysis & regime routing.
#[derive(Clone, Debug, PartialEq)]
pub struct PpiRouterConfig {
    pub cv_local_radius: f64,
    pub cv_global_radius: f64,
    pub cv_local_thresh: f64,
    pub cv_global_thresh: f64,
    pub pocket_dominance_thresh: f64,
    pub elec_comp_thresh: f64,
    pub hydro_synergy_thresh: f64,
    pub sasa_weight_balanced: f64,
    pub sasa_weight_elec: f64,
    pub sasa_weight_hydro: f64,
    pub overburial_cap_balanced: f64,
    pub overburial_cap_elec: f64,
    pub overburial_cap_hydro: f64,
    pub elec_fft_scale: f32,
    pub hydro_pairwise_scale: f32,
}

impl Default for PpiRouterConfig {
    fn default() -> Self {
        Self {
            cv_local_radius: 6.0,
            cv_global_radius: 20.0,
            cv_local_thresh: 0.40,
            cv_global_thresh: 0.60,
            pocket_dominance_thresh: 0.06,
            elec_comp_thresh: 30.0,
            hydro_synergy_thresh: 0.35,
            sasa_weight_balanced: 0.0040,
            sasa_weight_elec: 0.0010,
            sasa_weight_hydro: 0.0015,
            overburial_cap_balanced: 2800.0,
            overburial_cap_elec: 2200.0,
            overburial_cap_hydro: 2400.0,
            elec_fft_scale: 1.30,
            hydro_pairwise_scale: 1.35,
        }
    }
}

impl PpiRegime {
    pub fn short_label(&self) -> &'static str {
        match self {
            PpiRegime::PocketBalanced => "Bal",
            PpiRegime::ElectrostaticFavored => "Elec",
            PpiRegime::HydrophobicPatch => "Hyd",
        }
    }

    /// Adapt `FftGridConfig` weights according to ClusPro 2.0 3-regime physics.
    pub fn apply_to_grid(&self, cfg: &FftGridConfig) -> FftGridConfig {
        self.apply_to_grid_with_config(cfg, &PpiRouterConfig::default())
    }

    /// Adapt `FftGridConfig` weights using an explicit [`PpiRouterConfig`].
    pub fn apply_to_grid_with_config(
        &self,
        cfg: &FftGridConfig,
        rcfg: &PpiRouterConfig,
    ) -> FftGridConfig {
        let mut out = cfg.clone();
        match self {
            PpiRegime::PocketBalanced => {}
            PpiRegime::ElectrostaticFavored => {
                out.elec_weight *= rcfg.elec_fft_scale;
                out.hydrophobic_bonus *= 0.85;
            }
            PpiRegime::HydrophobicPatch => {
                out.pairwise_weight *= rcfg.hydro_pairwise_scale;
                out.hydrophobic_bonus = 0.55;
                out.elec_weight *= 0.90;
            }
        }
        out
    }
}

/// Overlapping 10 Å surface patch around a solvent-exposed residue (Jones & Thornton 1997).
#[derive(Clone, Debug)]
pub struct SurfacePatch {
    pub center_res: usize,
    pub center_pos: Vec3,
    pub sasa_area: f64,
    pub mean_esp: f64,
    pub mean_hydropathy: f64,
    pub mean_jet2_pc: f64,
    pub mean_cv_local: f64,
    pub mean_cv_global: f64,
    pub planarity: f64,
    pub normal: Vec3,
    /// 10-D O-ring surface-chemistry fingerprint:
    /// `[core_hydro_arom, core_jet2, core_pos_esp, core_neg_esp, core_hbond,`
    /// ` ring_hydro_arom, ring_jet2, ring_pos_esp, ring_neg_esp, ring_hbond]`.
    pub fingerprint: [f64; 10],
}

/// Global surface chemistry summary of a single protein.
#[derive(Clone, Debug)]
pub struct SurfaceChemProfile {
    pub surface_atom_count: usize,
    pub total_sasa: f64,
    pub max_pos_esp: f64,
    pub min_neg_esp: f64,
    pub max_hydro_patch: f64,
    pub pocket_concavity_frac: f64,
    pub mean_planarity: f64,
    pub patches: Vec<SurfacePatch>,
}

/// Pairwise surface-chemistry routing decision for receptor + ligand.
#[derive(Clone, Debug)]
pub struct PpiRouteDecision {
    pub regime: PpiRegime,
    pub elec_complementarity: f64,
    pub hydro_synergy: f64,
    pub pocket_dominance: f64,
    pub rec_profile: SurfaceChemProfile,
    pub lig_profile: SurfaceChemProfile,
}

/// JET2 physicochemical interface propensity `PC` (Laine & Carbone 2015) for `aa_idx 0..20`.
pub(crate) const JET2_PC: [f64; 21] = [
    0.20, // 0: Ala
    0.40, // 1: Cys
    0.15, // 2: Asp
    0.15, // 3: Glu
    0.80, // 4: Phe
    0.20, // 5: Gly
    0.55, // 6: His
    0.70, // 7: Ile
    0.20, // 8: Lys
    0.65, // 9: Leu
    0.65, // 10: Met
    0.35, // 11: Asn
    0.35, // 12: Pro
    0.30, // 13: Gln
    0.60, // 14: Arg
    0.25, // 15: Ser
    0.30, // 16: Thr
    0.60, // 17: Val
    0.90, // 18: Trp
    0.85, // 19: Tyr
    0.30, // 20: Unknown
];

/// Compute Mezei (2003) Circular Variance `CV_i(r_c) = 1 - || (1/n_i) sum u_ij ||` for atom `i`.
pub fn atom_circular_variance(prot: &PpiProtein, atom_idx: usize, rc: f64) -> f64 {
    let p = prot.atoms[atom_idx].pos;
    let rc2 = rc * rc;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sz = 0.0;
    let mut count = 0usize;
    for (j, a) in prot.atoms.iter().enumerate() {
        if j == atom_idx {
            continue;
        }
        let dx = a.pos[0] - p[0];
        let dy = a.pos[1] - p[1];
        let dz = a.pos[2] - p[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= rc2 && d2 > 1e-10 {
            let inv_d = 1.0 / d2.sqrt();
            sx += dx * inv_d;
            sy += dy * inv_d;
            sz += dz * inv_d;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let nf = count as f64;
    let mag = ((sx / nf).powi(2) + (sy / nf).powi(2) + (sz / nf).powi(2)).sqrt();
    (1.0 - mag).clamp(0.0, 1.0)
}

/// Smallest eigenvalue / trace and outward-oriented surface normal of a 3x3 covariance matrix.
fn planarity_and_normal_from_cov3(mut m: [[f64; 3]; 3], outward_hint: Vec3) -> (f64, Vec3) {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let hnorm = norm(outward_hint);
    let fallback = if hnorm > 1e-9 {
        [
            outward_hint[0] / hnorm,
            outward_hint[1] / hnorm,
            outward_hint[2] / hnorm,
        ]
    } else {
        [0.0, 0.0, 1.0]
    };
    if trace <= 1e-12 {
        return (0.0, fallback);
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = m[0][1].abs();
        if m[0][2].abs() > max_off {
            max_off = m[0][2].abs();
            p = 0;
            q = 2;
        }
        if m[1][2].abs() > max_off {
            max_off = m[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-12 {
            break;
        }
        let app = m[p][p];
        let aqq = m[q][q];
        let apq = m[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        m[p][p] = app - t * apq;
        m[q][q] = aqq + t * apq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;
        let r = 3 - p - q;
        let mrp = m[r][p];
        let mrq = m[r][q];
        m[r][p] = c * mrp - s * mrq;
        m[p][r] = m[r][p];
        m[r][q] = s * mrp + c * mrq;
        m[q][r] = m[r][q];
        for row in 0..3 {
            let vrp = v[row][p];
            let vrq = v[row][q];
            v[row][p] = c * vrp - s * vrq;
            v[row][q] = s * vrp + c * vrq;
        }
    }
    let mut min_k = 0usize;
    if m[1][1] < m[min_k][min_k] {
        min_k = 1;
    }
    if m[2][2] < m[min_k][min_k] {
        min_k = 2;
    }
    let min_eval = m[min_k][min_k].max(0.0);
    let mut n_vec = [v[0][min_k], v[1][min_k], v[2][min_k]];
    let nn = norm(n_vec);
    if nn > 1e-9 {
        n_vec = [n_vec[0] / nn, n_vec[1] / nn, n_vec[2] / nn];
    } else {
        n_vec = fallback;
    }
    if dot(n_vec, outward_hint) < 0.0 {
        n_vec = [-n_vec[0], -n_vec[1], -n_vec[2]];
    }
    ((min_eval / trace).clamp(0.0, 1.0 / 3.0), n_vec)
}

/// Analyze a protein's surface chemistry using default [`PpiRouterConfig`].
pub fn analyze_surface_chemistry(prot: &PpiProtein) -> SurfaceChemProfile {
    analyze_surface_chemistry_with_config(prot, &PpiRouterConfig::default())
}

/// Analyze a protein's surface chemistry (SASA, dual-scale CV, screened ESP, hydropathy,
/// JET2 PC, and 10 Å overlapping surface patches) using `cfg`.
pub fn analyze_surface_chemistry_with_config(
    prot: &PpiProtein,
    cfg: &PpiRouterConfig,
) -> SurfaceChemProfile {
    let n = prot.atoms.len();
    if n == 0 {
        return SurfaceChemProfile {
            surface_atom_count: 0,
            total_sasa: 0.0,
            max_pos_esp: 0.0,
            min_neg_esp: 0.0,
            max_hydro_patch: 0.0,
            pocket_concavity_frac: 0.0,
            mean_planarity: 0.0,
            patches: Vec::new(),
        };
    }

    let pos_f: Vec<Vec3f> = prot
        .atoms
        .iter()
        .map(|a| Vec3f::new(a.pos[0] as f32, a.pos[1] as f32, a.pos[2] as f32))
        .collect();
    let rad_f: Vec<f64> = prot.atoms.iter().map(|a| a.radius).collect();
    let extent = Vec3f::new(1000.0, 1000.0, 1000.0);
    let sasa = atom_sasa(&pos_f, &rad_f, extent, 1.4, 64);

    let mut total_sasa = 0.0;
    let mut surf_indices = Vec::new();
    for (i, &sa) in sasa.iter().enumerate() {
        total_sasa += sa;
        if sa > 0.5 {
            surf_indices.push(i);
        }
    }

    // Precompute cv_local (6 Å), cv_global (12 Å), and screened ESP (14 Å) on surface atoms.
    let mut cv_local = vec![0.0; n];
    let mut cv_global = vec![0.0; n];
    let mut esp = vec![0.0; n];

    let cut_esp2: f64 = 14.0 * 14.0;
    let rc_loc2 = cfg.cv_local_radius * cfg.cv_local_radius;
    let rc_glob2 = cfg.cv_global_radius * cfg.cv_global_radius;
    let max_cut2 = cut_esp2.max(rc_glob2);

    for &i in &surf_indices {
        let pi = prot.atoms[i].pos;
        let (mut lx, mut ly, mut lz, mut lcnt) = (0.0, 0.0, 0.0, 0usize);
        let (mut gx, mut gy, mut gz, mut gcnt) = (0.0, 0.0, 0.0, 0usize);
        let mut phi = 0.0;

        for (j, aj) in prot.atoms.iter().enumerate() {
            if j == i {
                continue;
            }
            let dx = aj.pos[0] - pi[0];
            let dy = aj.pos[1] - pi[1];
            let dz = aj.pos[2] - pi[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= 1e-10 || d2 > max_cut2 {
                continue;
            }
            let d = d2.sqrt();
            if d2 <= cut_esp2 && aj.backbone == BackboneRole::Other && aj.charge.abs() > 1e-4 {
                let r_eff = d.max(2.5);
                phi += 332.0 * aj.charge / (r_eff * ad4_diel(r_eff));
            }
            if d2 <= rc_glob2 {
                let inv_d = 1.0 / d;
                let ux = dx * inv_d;
                let uy = dy * inv_d;
                let uz = dz * inv_d;
                gx += ux;
                gy += uy;
                gz += uz;
                gcnt += 1;
                if d2 <= rc_loc2 {
                    lx += ux;
                    ly += uy;
                    lz += uz;
                    lcnt += 1;
                }
            }
        }
        if lcnt > 0 {
            let nf = lcnt as f64;
            cv_local[i] = (1.0
                - ((lx / nf).powi(2) + (ly / nf).powi(2) + (lz / nf).powi(2)).sqrt())
            .clamp(0.0, 1.0);
        }
        if gcnt > 0 {
            let nf = gcnt as f64;
            cv_global[i] = (1.0
                - ((gx / nf).powi(2) + (gy / nf).powi(2) + (gz / nf).powi(2)).sqrt())
            .clamp(0.0, 1.0);
        }
        esp[i] = phi;
    }

    // Group surface atoms by residue to define patch centers.
    let mut res_surf: HashMap<usize, Vec<usize>> = HashMap::new();
    for &i in &surf_indices {
        res_surf
            .entry(prot.atoms[i].residue_idx)
            .or_default()
            .push(i);
    }
    let mut res_keys: Vec<usize> = res_surf.keys().copied().collect();
    res_keys.sort_unstable();

    let patch_r2 = 10.0 * 10.0;
    let mut patches = Vec::new();
    for r_idx in res_keys {
        let members = &res_surf[&r_idx];
        let mut wsum = 0.0;
        let mut cpos = [0.0; 3];
        for &ai in members {
            let w = sasa[ai];
            wsum += w;
            cpos[0] += w * prot.atoms[ai].pos[0];
            cpos[1] += w * prot.atoms[ai].pos[1];
            cpos[2] += w * prot.atoms[ai].pos[2];
        }
        if wsum <= 1e-6 {
            continue;
        }
        cpos[0] /= wsum;
        cpos[1] /= wsum;
        cpos[2] /= wsum;

        let mut p_atoms = Vec::new();
        for &ai in &surf_indices {
            if dist_sqr(prot.atoms[ai].pos, cpos) <= patch_r2 {
                p_atoms.push(ai);
            }
        }
        if p_atoms.len() < 8 {
            continue;
        }

        let mut p_sasa = 0.0;
        let (mut m_esp, mut m_hyd, mut m_pc, mut m_cvl, mut m_cvg) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut mean_xyz = [0.0; 3];
        let mut core_w = 0.0;
        let mut ring_w = 0.0;
        let mut core_acc = [0.0; 5];
        let mut ring_acc = [0.0; 5];
        for &ai in &p_atoms {
            let w = sasa[ai];
            let aa = (prot.atoms[ai].aa_idx as usize).min(20);
            let hydro_atom = if xs_is_hydrophobic(prot.atoms[ai].xs) {
                1.0
            } else {
                0.0
            };
            let arom_pro = if matches!(aa, 4 | 7 | 9 | 10 | 12 | 17 | 18 | 19) {
                1.0
            } else {
                0.0
            };
            let f0 = 0.5 * hydro_atom + 0.5 * arom_pro;
            let f1 = JET2_PC[aa];
            let f2 = (esp[ai].max(0.0) / 10.0).min(1.5);
            let f3 = ((-esp[ai]).max(0.0) / 10.0).min(1.5);
            let f4 = if xs_is_donor(prot.atoms[ai].xs) || xs_is_acceptor(prot.atoms[ai].xs) {
                1.0
            } else {
                0.0
            };
            if dist_sqr(prot.atoms[ai].pos, cpos) <= 25.0 {
                core_w += w;
                core_acc[0] += w * f0;
                core_acc[1] += w * f1;
                core_acc[2] += w * f2;
                core_acc[3] += w * f3;
                core_acc[4] += w * f4;
            } else {
                ring_w += w;
                ring_acc[0] += w * f0;
                ring_acc[1] += w * f1;
                ring_acc[2] += w * f2;
                ring_acc[3] += w * f3;
                ring_acc[4] += w * f4;
            }
            p_sasa += w;
            m_esp += w * esp[ai];
            m_hyd += w * (0.6 * hydro_atom + 0.4 * JET2_PC[aa]);
            m_pc += w * JET2_PC[aa];
            m_cvl += w * cv_local[ai];
            m_cvg += w * cv_global[ai];
            mean_xyz[0] += prot.atoms[ai].pos[0];
            mean_xyz[1] += prot.atoms[ai].pos[1];
            mean_xyz[2] += prot.atoms[ai].pos[2];
        }
        let core_fp = if core_w > 1e-6 {
            [
                core_acc[0] / core_w,
                core_acc[1] / core_w,
                core_acc[2] / core_w,
                core_acc[3] / core_w,
                core_acc[4] / core_w,
            ]
        } else {
            [0.0; 5]
        };
        let ring_fp = if ring_w > 1e-6 {
            [
                ring_acc[0] / ring_w,
                ring_acc[1] / ring_w,
                ring_acc[2] / ring_w,
                ring_acc[3] / ring_w,
                ring_acc[4] / ring_w,
            ]
        } else {
            core_fp
        };
        let fingerprint = [
            core_fp[0], core_fp[1], core_fp[2], core_fp[3], core_fp[4], ring_fp[0], ring_fp[1],
            ring_fp[2], ring_fp[3], ring_fp[4],
        ];
        let np = p_atoms.len() as f64;
        mean_xyz[0] /= np;
        mean_xyz[1] /= np;
        mean_xyz[2] /= np;
        let mut cov = [[0.0; 3]; 3];
        for &ai in &p_atoms {
            let d = [
                prot.atoms[ai].pos[0] - mean_xyz[0],
                prot.atoms[ai].pos[1] - mean_xyz[1],
                prot.atoms[ai].pos[2] - mean_xyz[2],
            ];
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += d[r] * d[c] / np;
                }
            }
        }

        let outward = sub(cpos, prot.centroid);
        let (planarity, pca_normal) = planarity_and_normal_from_cov3(cov, outward);
        let onorm = norm(outward);
        let normal = if onorm > 1e-9 {
            let blended = [
                0.65 * pca_normal[0] + 0.35 * (outward[0] / onorm),
                0.65 * pca_normal[1] + 0.35 * (outward[1] / onorm),
                0.65 * pca_normal[2] + 0.35 * (outward[2] / onorm),
            ];
            let bn = norm(blended).max(1e-9);
            [blended[0] / bn, blended[1] / bn, blended[2] / bn]
        } else {
            pca_normal
        };
        patches.push(SurfacePatch {
            center_res: r_idx,
            center_pos: cpos,
            sasa_area: p_sasa,
            mean_esp: m_esp / p_sasa,
            mean_hydropathy: m_hyd / p_sasa,
            mean_jet2_pc: m_pc / p_sasa,
            mean_cv_local: m_cvl / p_sasa,
            mean_cv_global: m_cvg / p_sasa,
            planarity,
            normal,
            fingerprint,
        });
    }

    let max_pos_esp = patches.iter().map(|p| p.mean_esp).fold(0.0f64, f64::max);
    let min_neg_esp = patches.iter().map(|p| p.mean_esp).fold(0.0f64, f64::min);
    let max_hydro_patch = patches
        .iter()
        .map(|p| p.mean_hydropathy)
        .fold(0.0f64, f64::max);

    let concave_count = patches
        .iter()
        .filter(|p| {
            p.mean_cv_global >= cfg.cv_global_thresh && p.mean_cv_local >= cfg.cv_local_thresh
        })
        .count();
    let pocket_concavity_frac = if patches.is_empty() {
        0.0
    } else {
        concave_count as f64 / patches.len() as f64
    };
    let mean_planarity = if patches.is_empty() {
        0.0
    } else {
        patches.iter().map(|p| p.planarity).sum::<f64>() / patches.len() as f64
    };

    SurfaceChemProfile {
        surface_atom_count: surf_indices.len(),
        total_sasa,
        max_pos_esp,
        min_neg_esp,
        max_hydro_patch,
        pocket_concavity_frac,
        mean_planarity,
        patches,
    }
}

/// Route a protein–protein pair using default [`PpiRouterConfig`].
pub fn route_ppi_regime(rec: &PpiProtein, lig: &PpiProtein) -> PpiRouteDecision {
    route_ppi_regime_with_config(rec, lig, &PpiRouterConfig::default())
}

/// Route a protein–protein pair into `PocketBalanced`, `ElectrostaticFavored`, or
/// `HydrophobicPatch` using `cfg`.
pub fn route_ppi_regime_with_config(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiRouterConfig,
) -> PpiRouteDecision {
    let rec_profile = analyze_surface_chemistry_with_config(rec, cfg);
    let lig_profile = analyze_surface_chemistry_with_config(lig, cfg);

    let elec_ab = rec_profile.max_pos_esp.max(0.0) * (-lig_profile.min_neg_esp).max(0.0);
    let elec_ba = (-rec_profile.min_neg_esp).max(0.0) * lig_profile.max_pos_esp.max(0.0);
    let elec_complementarity = elec_ab.max(elec_ba);
    let hydro_synergy = rec_profile.max_hydro_patch.max(0.0) * lig_profile.max_hydro_patch.max(0.0);

    // Broad cleft fraction (cv_global >= 0.50) catches active-site grooves (e.g. 1HIA) that
    // strict dual-scale CV misses, while max fingerprint complementarity catches overwhelming
    // surface-electrostatic interfaces (e.g. 1E6E) even when an empty cofactor pocket exists.
    let cleft_dom = |prof: &SurfaceChemProfile| {
        if prof.patches.is_empty() {
            return 0.0;
        }
        let cleft_cnt = prof
            .patches
            .iter()
            .filter(|p| p.mean_cv_global >= 0.50)
            .count();
        0.55 * (cleft_cnt as f64 / prof.patches.len() as f64)
    };
    let pocket_dominance = rec_profile
        .pocket_concavity_frac
        .max(lig_profile.pocket_concavity_frac)
        .max(cleft_dom(&rec_profile))
        .max(cleft_dom(&lig_profile));

    let max_fp = rec_profile
        .patches
        .iter()
        .flat_map(|rp| {
            lig_profile
                .patches
                .iter()
                .map(move |lp| fingerprint_complementarity(rp, lp))
        })
        .fold(0.0f64, f64::max);

    // HydrophobicPatch is intended for broad, flat interfaces. A moderate product of
    // two hydrophobic patch scores is common on ordinary protein surfaces, so require
    // enough overlapping surface patches as a second piece of evidence. This prevents
    // compact unbound cases such as BM5.5 1AK4 from bypassing PocketBalanced.
    let broad_hydrophobic_interface = rec_profile.patches.len() + lig_profile.patches.len() >= 300;
    let regime = if elec_complementarity >= 55.0 || max_fp >= 3.8 {
        PpiRegime::ElectrostaticFavored
    } else if pocket_dominance >= cfg.pocket_dominance_thresh {
        PpiRegime::PocketBalanced
    } else if elec_complementarity >= cfg.elec_comp_thresh {
        PpiRegime::ElectrostaticFavored
    } else if hydro_synergy >= cfg.hydro_synergy_thresh && broad_hydrophobic_interface {
        PpiRegime::HydrophobicPatch
    } else {
        PpiRegime::PocketBalanced
    };

    PpiRouteDecision {
        regime,
        elec_complementarity,
        hydro_synergy,
        pocket_dominance,
        rec_profile,
        lig_profile,
    }
}

fn select_top_patches<'a>(
    patches: &'a [SurfacePatch],
    score_fn: impl Fn(&SurfacePatch) -> f64,
    k: usize,
    min_sep: f64,
) -> Vec<&'a SurfacePatch> {
    let mut ranked: Vec<(f64, &SurfacePatch)> = patches.iter().map(|p| (score_fn(p), p)).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let min_sep2 = min_sep * min_sep;
    let mut out: Vec<&SurfacePatch> = Vec::with_capacity(k);
    for (_, p) in ranked {
        if out
            .iter()
            .all(|q| dist_sqr(p.center_pos, q.center_pos) >= min_sep2)
        {
            out.push(p);
            if out.len() >= k {
                break;
            }
        }
    }
    out
}

fn quat_from_to(from: Vec3, to: Vec3) -> Quat {
    let nf = norm(from);
    let nt = norm(to);
    if nf < 1e-9 || nt < 1e-9 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let a = [from[0] / nf, from[1] / nf, from[2] / nf];
    let b = [to[0] / nt, to[1] / nt, to[2] / nt];
    let d = dot(a, b).clamp(-1.0, 1.0);
    if d > 0.9999 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    if d < -0.9999 {
        let orth = if a[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let axis = cross(a, orth);
        let na = norm(axis).max(1e-9);
        return angle_axis_to_quat([axis[0] / na, axis[1] / na, axis[2] / na], PI);
    }
    let c = cross(a, b);
    qnormalize([1.0 + d, c[0], c[1], c[2]])
}

fn patch_hotspot_score(p: &SurfacePatch) -> f64 {
    0.55 * p.mean_jet2_pc
        + 0.35 * p.mean_hydropathy
        + 0.10 * (1.0 - 3.0 * p.planarity).clamp(0.0, 1.0)
}

fn patch_salience(p: &SurfacePatch) -> f64 {
    patch_hotspot_score(p) + 0.08 * p.mean_esp.abs().min(8.0)
}

/// O-ring concentric surface-chemistry fingerprint complementarity between receptor and ligand patches.
pub fn fingerprint_complementarity(r: &SurfacePatch, l: &SurfacePatch) -> f64 {
    let rf = &r.fingerprint;
    let lf = &l.fingerprint;
    let core = 1.2 * rf[0] * lf[0] + 1.4 * rf[1] * lf[1] + 1.5 * (rf[2] * lf[3] + rf[3] * lf[2])
        - 1.0 * (rf[2] * lf[2] + rf[3] * lf[3])
        + 0.5 * rf[4] * lf[4];
    let ring = 0.7 * rf[5] * lf[5] + 1.6 * (rf[7] * lf[8] + rf[8] * lf[7])
        - 0.9 * (rf[7] * lf[7] + rf[8] * lf[8])
        + 0.4 * rf[9] * lf[9];
    let cross_elec = 0.5 * (rf[2] * lf[8] + rf[3] * lf[7] + rf[7] * lf[3] + rf[8] * lf[2]);
    let plan_match = 0.3 * (1.0 - (r.planarity - l.planarity).abs() * 3.0).clamp(0.0, 1.0);
    core + ring + cross_elec + plan_match
}

fn orthonormal_tangent_frame(n: Vec3) -> (Vec3, Vec3) {
    let nn = norm(n).max(1e-9);
    let u = [n[0] / nn, n[1] / nn, n[2] / nn];
    let ref_v = if u[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1_raw = cross(u, ref_v);
    let n1 = norm(t1_raw).max(1e-9);
    let t1 = [t1_raw[0] / n1, t1_raw[1] / n1, t1_raw[2] / n1];
    let t2_raw = cross(u, t1);
    let n2 = norm(t2_raw).max(1e-9);
    let t2 = [t2_raw[0] / n2, t2_raw[1] / n2, t2_raw[2] / n2];
    (t1, t2)
}

/// Generate Patch-to-Patch surface-chemistry directed docking seeds for flat / non-pocket
/// interfaces (JET2 + Bogan–Thorn hotspot + multi-tilt/spin + physics coarse scoring + micro-slide).
pub fn generate_patch_dock_seeds(
    rec: &PpiProtein,
    lig: &PpiProtein,
    bins: &RecBins,
    route: &PpiRouteDecision,
    max_seeds: usize,
) -> Vec<FftHit> {
    if route.rec_profile.patches.is_empty() || route.lig_profile.patches.is_empty() {
        return Vec::new();
    }

    let rp_all = &route.rec_profile.patches;
    let lp_all = &route.lig_profile.patches;

    let filter_patches = |patches: &[SurfacePatch], prot: &PpiProtein| -> Vec<SurfacePatch> {
        if let Some(ref mask) = prot.interface_mask {
            let active_res: HashSet<usize> = prot
                .atoms
                .iter()
                .zip(mask.iter())
                .filter(|(_, m)| **m)
                .map(|(a, _)| a.residue_idx)
                .collect();
            let filtered: Vec<SurfacePatch> = patches
                .iter()
                .filter(|p| active_res.contains(&p.center_res))
                .cloned()
                .collect();
            if !filtered.is_empty() {
                return filtered;
            }
        }
        patches.to_vec()
    };
    let rp_owned = filter_patches(rp_all, rec);
    let lp_owned = filter_patches(lp_all, lig);
    let rp: &[SurfacePatch] = &rp_owned;
    let lp: &[SurfacePatch] = &lp_owned;

    let mut pairs: Vec<(&SurfacePatch, &SurfacePatch)> = Vec::new();
    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();
    match route.regime {
        PpiRegime::HydrophobicPatch
        | PpiRegime::ElectrostaticFavored
        | PpiRegime::PocketBalanced => {
            let mut rh_map: HashSet<usize> = HashSet::new();
            let mut rh: Vec<&SurfacePatch> = Vec::new();
            for list in [
                select_top_patches(rp, patch_salience, 20, 6.0),
                select_top_patches(rp, |p| p.mean_esp.abs(), 12, 6.0),
                select_top_patches(rp, |p| p.mean_hydropathy, 12, 6.0),
                select_top_patches(rp, |p| p.mean_jet2_pc, 12, 6.0),
            ] {
                for p in list {
                    if rh_map.insert(p.center_res) {
                        rh.push(p);
                    }
                }
            }
            let mut lh_map: HashSet<usize> = HashSet::new();
            let mut lh: Vec<&SurfacePatch> = Vec::new();
            for list in [
                select_top_patches(lp, patch_salience, 15, 6.0),
                select_top_patches(lp, |p| p.mean_esp.abs(), 10, 6.0),
                select_top_patches(lp, |p| p.mean_hydropathy, 10, 6.0),
                select_top_patches(lp, |p| p.mean_jet2_pc, 10, 6.0),
            ] {
                for p in list {
                    if lh_map.insert(p.center_res) {
                        lh.push(p);
                    }
                }
            }
            let mut scored_pairs: Vec<(f64, &SurfacePatch, &SurfacePatch)> =
                Vec::with_capacity(rh.len() * lh.len());
            for r in &rh {
                for l in &lh {
                    if seen_pairs.insert((r.center_res, l.center_res)) {
                        scored_pairs.push((fingerprint_complementarity(r, l), *r, *l));
                    }
                }
            }
            scored_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, r, l) in scored_pairs.into_iter().take(320) {
                pairs.push((r, l));
            }
        }
    }

    let orig_lig: Vec<Vec3> = lig.atoms.iter().map(|a| a.pos).collect();
    let step = if lig.atoms.len() <= 700 { 1 } else { 2 };
    let sample_lig: Vec<usize> = (0..lig.atoms.len()).step_by(step).collect();
    let vdw_skip_cap = if step == 1 { 160.0 } else { 80.0 };
    let regime = route.regime;
    let elec_cap = match regime {
        PpiRegime::ElectrostaticFavored => 60.0,
        _ => 55.0,
    };

    let eval_coarse = |q: Quat, t: Vec3| -> Option<f64> {
        let rot_mat = quat_to_mat(q);
        let mut contacts = 0usize;
        let mut polar = 0usize;
        let mut ace = 0.0;
        let mut elec = 0.0;
        let mut vdw_rep = 0.0;
        let mut hotspot_raw = 0.0;

        for &li in &sample_lig {
            let rel = sub(orig_lig[li], lig.centroid);
            let r_rel = mat_vec(&rot_mat, rel);
            let lp_pos = [r_rel[0] + t[0], r_rel[1] + t[1], r_rel[2] + t[2]];
            let la = &lig.atoms[li];
            let lg = ace_group(la);
            let l_aa = (la.aa_idx as usize).min(20);
            let l_pc = JET2_PC[l_aa];

            bins.near(lp_pos, |ri| {
                let ra = &rec.atoms[ri];
                let d2 = dist_sqr(lp_pos, ra.pos);
                if d2 > 64.0 || d2 < 1e-10 {
                    return;
                }
                let d = d2.sqrt();
                if d >= 2.8 && d <= 4.8 {
                    contacts += 1;
                }
                if d < 3.8 {
                    let is_hbond = (xs_is_donor(la.xs) && xs_is_acceptor(ra.xs))
                        || (xs_is_acceptor(la.xs) && xs_is_donor(ra.xs));
                    if is_hbond || la.charge * ra.charge < -0.04 {
                        polar += 1;
                    }
                }
                if d < 5.0 {
                    let r_pc = JET2_PC[(ra.aa_idx as usize).min(20)];
                    if l_pc >= 0.60 || r_pc >= 0.60 {
                        hotspot_raw += 0.08 * l_pc * r_pc;
                    }
                }
                if d < 6.0 {
                    let sw = if d <= 4.5 { 1.0 } else { (6.0 - d) / 1.5 };
                    let rg = ace_group(ra);
                    ace += sw * ACE_MATRIX[lg][rg];

                    let r_soft = 0.80 * (la.radius + ra.radius);
                    if d < r_soft {
                        let over = (r_soft - d) / r_soft.max(1.0);
                        vdw_rep += (over * over * 10.0).min(2.5);
                    }
                }
                if la.charge.abs() > 1e-4 && ra.charge.abs() > 1e-4 {
                    let r_eff = d.max(1.8);
                    elec += 332.0 * la.charge * ra.charge / (r_eff * ad4_diel(r_eff));
                }
            });
            if vdw_rep > vdw_skip_cap {
                return None;
            }
        }
        if contacts == 0 {
            return None;
        }
        let elec_clamped = elec.clamp(-elec_cap, elec_cap);
        let coarse_energy = match regime {
            PpiRegime::HydrophobicPatch => {
                0.55 * ace + 0.35 * elec_clamped + 0.30 * vdw_rep
                    - 0.04 * (contacts as f64)
                    - 0.35 * (polar as f64)
                    - 0.40 * hotspot_raw
            }
            PpiRegime::ElectrostaticFavored => {
                0.30 * ace + 0.48 * elec_clamped + 0.30 * vdw_rep
                    - 0.04 * (contacts as f64)
                    - 0.45 * (polar as f64)
                    - 0.25 * hotspot_raw
            }
            PpiRegime::PocketBalanced => {
                0.42 * ace + 0.38 * elec_clamped + 0.30 * vdw_rep
                    - 0.04 * (contacts as f64)
                    - 0.35 * (polar as f64)
                    - 0.30 * hotspot_raw
            }
        };
        Some(-coarse_energy)
    };

    const TILT_RAD1: f64 = 0.3141592653589793; // 18 deg
    const TILT_RAD2: f64 = 0.5235987755982988; // 30 deg
    let mut scored: Vec<(Quat, Vec3, f64, Vec3, Vec3, Vec3)> = pairs
        .par_iter()
        .flat_map_iter(|&(r_patch, l_patch)| {
            let n = r_patch.normal;
            let (t1, t2) = orthonormal_tangent_frame(n);
            let neg_ln = [-l_patch.normal[0], -l_patch.normal[1], -l_patch.normal[2]];
            let q_align = quat_from_to(neg_ln, n);
            let l_rel = sub(l_patch.center_pos, lig.centroid);

            let tilt_quats: [(Quat, usize); 9] = [
                ([1.0, 0.0, 0.0, 0.0], 16),
                (angle_axis_to_quat(t1, TILT_RAD1), 10),
                (angle_axis_to_quat(t1, -TILT_RAD1), 10),
                (angle_axis_to_quat(t2, TILT_RAD1), 10),
                (angle_axis_to_quat(t2, -TILT_RAD1), 10),
                (angle_axis_to_quat(t1, TILT_RAD2), 6),
                (angle_axis_to_quat(t1, -TILT_RAD2), 6),
                (angle_axis_to_quat(t2, TILT_RAD2), 6),
                (angle_axis_to_quat(t2, -TILT_RAD2), 6),
            ];

            let mut local_hits = Vec::with_capacity(80);
            for (q_tilt, n_spins) in tilt_quats {
                let q_base = qnormalize(qmul(q_tilt, q_align));
                let spin_axis = mat_vec(&quat_to_mat(q_tilt), n);
                for spin_i in 0..n_spins {
                    let angle = (spin_i as f64) * (2.0 * PI / (n_spins as f64));
                    let q_spin = angle_axis_to_quat(spin_axis, angle);
                    let q = qnormalize(qmul(q_spin, q_base));
                    let rot_l_rel = mat_vec(&quat_to_mat(q), l_rel);

                    let mut best: Option<(Vec3, f64)> = None;
                    for &gap in &[2.8, 4.0, 5.2, 6.4] {
                        let target = [
                            r_patch.center_pos[0] + n[0] * gap,
                            r_patch.center_pos[1] + n[1] * gap,
                            r_patch.center_pos[2] + n[2] * gap,
                        ];
                        let t = sub(target, rot_l_rel);
                        if let Some(sc) = eval_coarse(q, t) {
                            if best.map_or(true, |b| sc > b.1) {
                                best = Some((t, sc));
                            }
                        }
                    }
                    if let Some((best_t, best_sc)) = best {
                        local_hits.push((q, best_t, best_sc, t1, t2, n));
                    }
                }
            }
            local_hits.sort_by(|a, b| b.2.total_cmp(&a.2));
            local_hits.truncate(3);
            local_hits
        })
        .collect();

    scored.sort_by(|a, b| b.2.total_cmp(&a.2));

    // Deduplicate across all patch pairs BEFORE local 6-DOF slide so no single patch pair dominates.
    let mut diverse = Vec::with_capacity(320);
    let mut div_coords: Vec<Vec<Vec3>> = Vec::with_capacity(320);
    for cand in scored {
        let coords = transform_coords(&orig_lig, lig.centroid, cand.0, cand.1);
        if div_coords
            .iter()
            .all(|kc| ligand_ca_rmsd(lig, &coords, kc) >= 4.0)
        {
            div_coords.push(coords);
            diverse.push(cand);
            if diverse.len() >= 320 {
                break;
            }
        }
    }

    // 2-round local 6-DOF slide + spin micro-search + MJ96 rescoring on 250 diverse candidates.
    const SPIN10_RAD: f64 = 10.0 * PI / 180.0;
    let mut slid: Vec<FftHit> = diverse
        .into_par_iter()
        .map(|(q, t, sc, t1, t2, n)| {
            let mut best_q = q;
            let mut best_t = t;
            let mut best_sc = sc;

            // Round 1: ±2.5 Å tangential, ±1.0 Å normal
            let shifts_r1 = [
                [2.5 * t1[0], 2.5 * t1[1], 2.5 * t1[2]],
                [-2.5 * t1[0], -2.5 * t1[1], -2.5 * t1[2]],
                [2.5 * t2[0], 2.5 * t2[1], 2.5 * t2[2]],
                [-2.5 * t2[0], -2.5 * t2[1], -2.5 * t2[2]],
                [1.0 * n[0], 1.0 * n[1], 1.0 * n[2]],
                [-1.0 * n[0], -1.0 * n[1], -1.0 * n[2]],
            ];
            for sh in shifts_r1 {
                let t_try = [t[0] + sh[0], t[1] + sh[1], t[2] + sh[2]];
                if let Some(s_try) = eval_coarse(best_q, t_try) {
                    if s_try > best_sc {
                        best_sc = s_try;
                        best_t = t_try;
                    }
                }
            }

            // Round 2: ±1.2 Å tangential, ±0.5 Å normal, ±10° spin around n
            let base_t = best_t;
            let shifts_r2 = [
                [1.2 * t1[0], 1.2 * t1[1], 1.2 * t1[2]],
                [-1.2 * t1[0], -1.2 * t1[1], -1.2 * t1[2]],
                [1.2 * t2[0], 1.2 * t2[1], 1.2 * t2[2]],
                [-1.2 * t2[0], -1.2 * t2[1], -1.2 * t2[2]],
                [0.5 * n[0], 0.5 * n[1], 0.5 * n[2]],
                [-0.5 * n[0], -0.5 * n[1], -0.5 * n[2]],
            ];
            for sh in shifts_r2 {
                let t_try = [base_t[0] + sh[0], base_t[1] + sh[1], base_t[2] + sh[2]];
                if let Some(s_try) = eval_coarse(best_q, t_try) {
                    if s_try > best_sc {
                        best_sc = s_try;
                        best_t = t_try;
                    }
                }
            }
            let base_q = best_q;
            let base_t2 = best_t;
            for &ang in &[SPIN10_RAD, -SPIN10_RAD] {
                let q_try = qnormalize(qmul(angle_axis_to_quat(n, ang), base_q));
                if let Some(s_try) = eval_coarse(q_try, base_t2) {
                    if s_try > best_sc {
                        best_sc = s_try;
                        best_q = q_try;
                    }
                }
            }

            let coords = transform_coords(&orig_lig, lig.centroid, best_q, best_t);
            let mj = eval_mj_interface(rec, lig, &coords);
            FftHit {
                q: best_q,
                translation: best_t,
                fft_score: best_sc + 0.25 * (-mj),
                is_uniform_fallback: false,
                is_isolated_basin: false,
                provenance_id: usize::MAX,
            }
        })
        .collect();

    slid.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));

    // Deduplicate by Ca LRMSD >= 4.0 A.
    let mut kept_hits: Vec<FftHit> = Vec::with_capacity(max_seeds);
    let mut kept_coords: Vec<Vec<Vec3>> = Vec::with_capacity(max_seeds);
    for hit in slid {
        let coords = transform_coords(&orig_lig, lig.centroid, hit.q, hit.translation);
        if kept_coords
            .iter()
            .all(|kc| ligand_ca_rmsd(lig, &coords, kc) >= 4.0)
        {
            kept_coords.push(coords);
            kept_hits.push(hit);
            if kept_hits.len() >= max_seeds {
                break;
            }
        }
    }
    kept_hits
}

/// Detect an Antibody Fab (`H+L`, 2 chains) CDR paratope region via inter-chain aromatic
/// cluster salience (Brenke et al. 2012, *Bioinformatics*) and return the residue indices
/// within `24 Å` of the paratope center for `with_active_residues` masking.
pub fn detect_antibody_cdr_residues(prot: &PpiProtein) -> Option<Vec<usize>> {
    if prot.chain_count() != 2 || prot.atoms.len() < 1400 {
        return None;
    }
    let max_res = prot.atoms.iter().map(|a| a.residue_idx).max()?;
    let n_res = max_res + 1;
    let mut res_pos = vec![[0.0; 3]; n_res];
    let mut res_cnt = vec![0usize; n_res];
    let mut res_chain = vec![0u16; n_res];
    let mut res_aa = vec![20u8; n_res];
    for a in &prot.atoms {
        let r = a.residue_idx;
        res_pos[r][0] += a.pos[0];
        res_pos[r][1] += a.pos[1];
        res_pos[r][2] += a.pos[2];
        res_cnt[r] += 1;
        res_chain[r] = a.chain_idx;
        res_aa[r] = a.aa_idx;
    }
    let mut c0 = 0usize;
    let mut c1 = 0usize;
    for r in 0..n_res {
        if res_cnt[r] > 0 {
            let nf = res_cnt[r] as f64;
            res_pos[r] = [res_pos[r][0] / nf, res_pos[r][1] / nf, res_pos[r][2] / nf];
            if res_chain[r] == 0 {
                c0 += 1;
            } else if res_chain[r] == 1 {
                c1 += 1;
            }
        }
    }
    if c0 < 185 || c1 < 185 || c0 > 255 || c1 > 255 || (c0 as isize - c1 as isize).abs() > 30 {
        return None;
    }

    // Track per-chain local residue index (0..c0 / 0..c1) so we only search the N-terminal
    // Fv variable domain (first ~120 residues of each chain) and never pick CH1/CL.
    let mut local_idx = vec![0usize; n_res];
    let (mut idx0, mut idx1) = (0usize, 0usize);
    for r in 0..n_res {
        if res_cnt[r] == 0 {
            continue;
        }
        if res_chain[r] == 0 {
            local_idx[r] = idx0;
            idx0 += 1;
        } else if res_chain[r] == 1 {
            local_idx[r] = idx1;
            idx1 += 1;
        }
    }

    // Score each inter-chain Fv-domain residue by local Tyr/Trp/Phe/Ser/Asn density.
    let mut inter_chain = vec![false; n_res];
    for i in 0..n_res {
        if res_cnt[i] == 0 || local_idx[i] >= 120 {
            continue;
        }
        for j in (i + 1)..n_res {
            if res_cnt[j] == 0 || local_idx[j] >= 120 || res_chain[i] == res_chain[j] {
                continue;
            }
            if dist_sqr(res_pos[i], res_pos[j]) < 100.0 {
                inter_chain[i] = true;
                inter_chain[j] = true;
            }
        }
    }

    let mut best_center = None;
    let mut best_score = f64::MIN;
    for i in 0..n_res {
        if !inter_chain[i] {
            continue;
        }
        let mut sc = 0.0;
        for j in 0..n_res {
            if res_cnt[j] == 0 || local_idx[j] >= 120 {
                continue;
            }
            if dist_sqr(res_pos[i], res_pos[j]) <= 144.0 {
                let w = match res_aa[j] {
                    19 | 18 | 4 => 2.5,     // Tyr, Trp, Phe
                    15 | 11 | 5 | 2 => 0.9, // Ser, Asn, Gly, Asp
                    _ => 0.0,
                };
                sc += w + if inter_chain[j] { 0.4 } else { 0.0 };
            }
        }
        if sc > best_score {
            best_score = sc;
            best_center = Some(res_pos[i]);
        }
    }

    let center = best_center?;
    let cdr_res: Vec<usize> = (0..n_res)
        .filter(|&r| {
            res_cnt[r] > 0 && local_idx[r] < 125 && dist_sqr(res_pos[r], center) <= 24.0 * 24.0
        })
        .collect();
    if cdr_res.len() >= 60 {
        Some(cdr_res)
    } else {
        None
    }
}

/// Brenke et al. (2012) ADARS-inspired asymmetric bonus for contacts involving
/// receptor aromatic residues (`Tyr/Trp/Phe`) inside an active interface mask.
pub fn eval_antibody_cdr_asymmetry(rec: &PpiProtein, bins: &RecBins, lig_coords: &[Vec3]) -> f64 {
    let Some(ref mask) = rec.interface_mask else {
        return 0.0;
    };
    let mut hits = 0usize;
    let cut2 = 4.8 * 4.8;
    for &lp in lig_coords {
        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            if mask[ri]
                && matches!(ra.aa_idx, 4 | 18 | 19)
                && ra.backbone == BackboneRole::Other
                && dist_sqr(lp, ra.pos) < cut2
            {
                hits += 1;
            }
        });
    }
    -0.06 * (hits as f64).min(120.0)
}
