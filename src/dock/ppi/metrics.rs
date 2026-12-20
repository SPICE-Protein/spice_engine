//! Standard CAPRI and DockQ quality metrics for protein–protein docking.
//!
//! Reference:
//! - Basu & Wallner, *PLOS ONE* 2016, 11(8), e0161879 (*"DockQ: A Quality Measure for
//!   Protein-Protein Docking Models"*).
//! - Lensink & Wodak (CAPRI criteria):
//!   - `F_nat`: fraction of native residue–residue contacts (heavy-atom distance < 5.0 Å)
//!   - `iRMSD`: backbone Cα RMSD of interface residues (< 10.0 Å of partner in native) after
//!     optimal rigid superposition (Kabsch / Horn quaternion alignment)
//!   - `LRMSD`: ligand Cα RMSD with receptor fixed in the native frame
//!   - `DockQ = (F_nat + 1/(1+(iRMSD/1.5)²) + 1/(1+(LRMSD/8.5)²)) / 3`
//!   - Quality tiers: High (≥ 0.80), Medium (≥ 0.49), Acceptable (≥ 0.23), Incorrect (< 0.23).

use std::collections::HashSet;

use super::super::math::{Vec3, dist_sqr, dot, sub};
use super::protein::PpiProtein;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CapriQuality {
    Incorrect,
    Acceptable,
    Medium,
    High,
}

impl CapriQuality {
    pub fn from_dockq(dq: f64) -> Self {
        if dq >= 0.80 {
            CapriQuality::High
        } else if dq >= 0.49 {
            CapriQuality::Medium
        } else if dq >= 0.23 {
            CapriQuality::Acceptable
        } else {
            CapriQuality::Incorrect
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DockQMetrics {
    pub fnat: f64,
    pub irmsd: f64,
    pub lrmsd: f64,
    pub dockq: f64,
    pub quality: CapriQuality,
}

/// Optimal rigid-body superposition RMSD between two point sets of equal length
/// using Horn's quaternion method (1987) via cyclic Jacobi diagonalization on the 4×4 Davenport matrix.
pub fn superposed_rmsd(a: &[Vec3], b: &[Vec3]) -> f64 {
    let n = a.len();
    if n == 0 || b.len() != n {
        return 0.0;
    }
    let nf = n as f64;
    let mean = |pts: &[Vec3]| -> Vec3 {
        let mut s = [0.0; 3];
        for p in pts {
            s[0] += p[0];
            s[1] += p[1];
            s[2] += p[2];
        }
        [s[0] / nf, s[1] / nf, s[2] / nf]
    };
    let ma = mean(a);
    let mb = mean(b);

    let mut s = [[0.0f64; 3]; 3];
    let mut norm_sq = 0.0;
    for i in 0..n {
        let pa = sub(a[i], ma);
        let pb = sub(b[i], mb);
        norm_sq += dot(pa, pa) + dot(pb, pb);
        for r in 0..3 {
            for c in 0..3 {
                s[r][c] += pa[r] * pb[c];
            }
        }
    }

    let (sxx, sxy, sxz) = (s[0][0], s[0][1], s[0][2]);
    let (syx, syy, syz) = (s[1][0], s[1][1], s[1][2]);
    let (szx, szy, szz) = (s[2][0], s[2][1], s[2][2]);
    let mut m = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];

    for _ in 0..20 {
        let mut max_off = 0.0f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = m[p][q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-14 {
                    continue;
                }
                let tau = (m[q][q] - m[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let app = m[p][p] - t * apq;
                let aqq = m[q][q] + t * apq;
                m[p][p] = app;
                m[q][q] = aqq;
                m[p][q] = 0.0;
                m[q][p] = 0.0;
                for r in 0..4 {
                    if r != p && r != q {
                        let arp = m[r][p];
                        let arq = m[r][q];
                        m[r][p] = c * arp - sn * arq;
                        m[p][r] = m[r][p];
                        m[r][q] = sn * arp + c * arq;
                        m[q][r] = m[r][q];
                    }
                }
            }
        }
        if max_off < 1e-13 {
            break;
        }
    }
    let lam_max = m[0][0].max(m[1][1]).max(m[2][2]).max(m[3][3]);
    let msd = ((norm_sq - 2.0 * lam_max) / nf).max(0.0);
    msd.sqrt()
}

/// Evaluate CAPRI (`F_nat`, `iRMSD`, `LRMSD`) and `DockQ` of a predicted ligand pose against
/// the native complex (`rec` fixed, `lig_native_coords` parallel to `lig.atoms`).
pub fn evaluate_dockq(
    rec: &PpiProtein,
    lig: &PpiProtein,
    lig_native_coords: &[Vec3],
    lig_pred_coords: &[Vec3],
) -> DockQMetrics {
    let mut native_contacts: HashSet<(usize, usize)> = HashSet::new();
    let mut iface_rec_res: HashSet<usize> = HashSet::new();
    let mut iface_lig_res: HashSet<usize> = HashSet::new();
    const C5: f64 = 5.0 * 5.0;
    const C10: f64 = 10.0 * 10.0;
    for ra in &rec.atoms {
        for (li, &lp) in lig_native_coords.iter().enumerate() {
            let d2 = dist_sqr(ra.pos, lp);
            if d2 <= C10 {
                iface_rec_res.insert(ra.residue_idx);
                iface_lig_res.insert(lig.atoms[li].residue_idx);
                if d2 <= C5 {
                    native_contacts.insert((ra.residue_idx, lig.atoms[li].residue_idx));
                }
            }
        }
    }

    let mut pred_contacts: HashSet<(usize, usize)> = HashSet::new();
    for ra in &rec.atoms {
        for (li, &lp) in lig_pred_coords.iter().enumerate() {
            if dist_sqr(ra.pos, lp) <= C5 {
                pred_contacts.insert((ra.residue_idx, lig.atoms[li].residue_idx));
            }
        }
    }
    let fnat = if native_contacts.is_empty() {
        0.0
    } else {
        let hit = native_contacts.intersection(&pred_contacts).count();
        hit as f64 / native_contacts.len() as f64
    };

    let lrmsd = if !lig.ca_indices.is_empty() {
        let s: f64 = lig
            .ca_indices
            .iter()
            .map(|&i| dist_sqr(lig_native_coords[i], lig_pred_coords[i]))
            .sum();
        (s / lig.ca_indices.len() as f64).sqrt()
    } else {
        let s: f64 = lig_native_coords
            .iter()
            .zip(lig_pred_coords)
            .map(|(&a, &b)| dist_sqr(a, b))
            .sum();
        (s / lig_native_coords.len().max(1) as f64).sqrt()
    };

    let mut nat_iface = Vec::new();
    let mut pred_iface = Vec::new();
    for &ri in &rec.ca_indices {
        if iface_rec_res.contains(&rec.atoms[ri].residue_idx) {
            nat_iface.push(rec.atoms[ri].pos);
            pred_iface.push(rec.atoms[ri].pos);
        }
    }
    for &li in &lig.ca_indices {
        if iface_lig_res.contains(&lig.atoms[li].residue_idx) {
            nat_iface.push(lig_native_coords[li]);
            pred_iface.push(lig_pred_coords[li]);
        }
    }
    let irmsd = superposed_rmsd(&nat_iface, &pred_iface);

    let dockq =
        (fnat + 1.0 / (1.0 + (irmsd / 1.5).powi(2)) + 1.0 / (1.0 + (lrmsd / 8.5).powi(2))) / 3.0;
    let quality = CapriQuality::from_dockq(dockq);
    DockQMetrics {
        fnat,
        irmsd,
        lrmsd,
        dockq,
        quality,
    }
}
