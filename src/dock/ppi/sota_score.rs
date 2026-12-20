//! SOTA pure-Rust physical & statistical PPI interface potentials (Option A):
//! 1. **Lazaridis–Karplus (`EEF1` / `LK`)** Gaussian implicit solvation free energy (`lk_desolv`)
//! 2. **Distance-dependent atomic pair potential** (`pair_energy`, ITScore-PP / DFIRE style)
//! 3. **Buried unsatisfied polar penalty** (`unsat_polar`, Rosetta `ref2015` style)
//! 4. **Interface packing density** (`packing_score`, Voronoi-inspired void/occlusion metric)

use std::f64::consts::PI;

use super::super::atom::{
    XS_C_H, XS_C_P, XS_N_A, XS_N_D, XS_N_DA, XS_N_P, XS_O_A, XS_O_D, XS_O_DA, XS_O_P, XS_S_P,
    xs_is_acceptor, xs_is_donor, xs_is_hydrophobic,
};
use super::super::math::{Vec3, dist_sqr};
use super::protein::{PpiAtom, PpiProtein};
use super::refine::RecBins;

/// Coarse chemical class for distance-dependent atomic pair & LK solvation potentials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomChemClass {
    HydrophobicC = 0,
    AromaticC = 1,
    PolarNeutral = 2,
    DonorPos = 3,
    AcceptorNeg = 4,
    DualHBond = 5,
    Sulfur = 6,
}

impl AtomChemClass {
    pub fn from_atom(a: &PpiAtom) -> Self {
        let is_arom = matches!(a.aa_idx, 4 | 6 | 18 | 19)
            && matches!(
                a.atom_name.as_str(),
                "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ" | "CZ2" | "CZ3" | "CH2" | "CE3"
            );
        if is_arom && a.xs == XS_C_H {
            return Self::AromaticC;
        }
        if a.charge > 0.25 || (xs_is_donor(a.xs) && !xs_is_acceptor(a.xs)) {
            return Self::DonorPos;
        }
        if a.charge < -0.25 || (xs_is_acceptor(a.xs) && !xs_is_donor(a.xs)) {
            return Self::AcceptorNeg;
        }
        match a.xs {
            XS_C_H => Self::HydrophobicC,
            XS_N_DA | XS_O_DA => Self::DualHBond,
            XS_N_D | XS_O_D => Self::DonorPos,
            XS_N_A | XS_O_A => Self::AcceptorNeg,
            XS_S_P => Self::Sulfur,
            XS_C_P | XS_N_P | XS_O_P | _ => {
                if xs_is_hydrophobic(a.xs) {
                    Self::HydrophobicC
                } else {
                    Self::PolarNeutral
                }
            }
        }
    }

    /// Lazaridis–Karplus (`EEF1`) parameters: `(dg_free_kcal, lambda_A, vdw_vol_A3)`.
    #[inline]
    fn lk_params(self) -> (f64, f64, f64) {
        match self {
            // Aliphatic carbon: burying is favorable (+dg_free -> negative desolv on burial)
            Self::HydrophobicC => (1.50, 3.5, 22.4),
            // Aromatic carbon: slightly less hydrophobic than aliphatic
            Self::AromaticC => (0.65, 3.5, 18.4),
            // Polar neutral (backbone C, amide C, etc.)
            Self::PolarNeutral => (-1.20, 3.5, 14.7),
            // Charged / strong donor (Lys NZ, Arg NH, backbone N)
            Self::DonorPos => (-5.80, 6.0, 14.0),
            // Charged / strong acceptor (Asp/Glu OD/OE, backbone O)
            Self::AcceptorNeg => (-5.80, 6.0, 12.0),
            // Dual H-bond (Ser/Thr/Tyr OH, His NE2/ND1)
            Self::DualHBond => (-3.60, 3.5, 13.5),
            // Sulfur (Cys/Met)
            Self::Sulfur => (0.40, 3.5, 20.0),
        }
    }
}

/// Output of SOTA pure-Rust interface evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct SotaInterfaceScore {
    /// Lazaridis–Karplus Gaussian desolvation energy (kcal/mol; negative = favorable).
    pub lk_desolv: f64,
    /// Distance-dependent atomic pair potential (ITScore-PP style; negative = favorable).
    pub pair_energy: f64,
    /// Count of deeply buried interface polar/charged atoms lacking an H-bond/salt-bridge partner.
    pub unsat_polar: usize,
    /// Mean local packing density around interface atoms (higher = tighter, fewer voids).
    pub packing_density: f64,
}

#[inline]
fn lk_pair_contrib(dg_free_i: f64, lam_i: f64, r_i: f64, vol_j: f64, r: f64) -> f64 {
    if r >= 6.0 || r < 1.5 {
        return 0.0;
    }
    let norm = 2.0 * PI * PI.sqrt() * lam_i * r * r;
    let x = (r - r_i) / lam_i;
    let g = (-x * x).exp() * vol_j / norm;
    // Note: dg_free < 0 for polar means burying it costs +|dg_free| * g (unfavorable);
    // dg_free > 0 for hydrophobic means burying it gives -dg_free * g (favorable).
    (-dg_free_i * g).clamp(-1.5, 1.5)
}

#[inline]
fn atomic_pair_potential(ca: AtomChemClass, cb: AtomChemClass, qa: f64, qb: f64, r: f64) -> f64 {
    if r >= 6.0 || r < 1.8 {
        return 0.0;
    }
    // Smooth distance-dependent radial envelopes (ITScore-PP / DFIRE inspired):
    // 1. Complementary polar / salt-bridge (peak ~2.8-3.2 Å)
    let is_salt_opp = qa * qb < -0.06;
    let is_hb_comp = matches!(
        (ca, cb),
        (AtomChemClass::DonorPos, AtomChemClass::AcceptorNeg)
            | (AtomChemClass::AcceptorNeg, AtomChemClass::DonorPos)
            | (AtomChemClass::DualHBond, AtomChemClass::DonorPos)
            | (AtomChemClass::DonorPos, AtomChemClass::DualHBond)
            | (AtomChemClass::DualHBond, AtomChemClass::AcceptorNeg)
            | (AtomChemClass::AcceptorNeg, AtomChemClass::DualHBond)
            | (AtomChemClass::DualHBond, AtomChemClass::DualHBond)
    );
    if is_salt_opp || is_hb_comp {
        let well = if is_salt_opp { -1.35 } else { -0.85 };
        if r < 2.4 {
            return 0.6 * (2.4 - r);
        }
        let d = (r - 2.95) / 0.75;
        return well * (-d * d).exp();
    }

    // 2. Like-charge / Donor-Donor / Acceptor-Acceptor repulsion (peak ~3.0-4.2 Å)
    let is_like_polar = matches!(
        (ca, cb),
        (AtomChemClass::DonorPos, AtomChemClass::DonorPos)
            | (AtomChemClass::AcceptorNeg, AtomChemClass::AcceptorNeg)
    );
    if is_like_polar {
        let rep = if qa * qb > 0.06 { 0.85 } else { 0.35 };
        let d = (r - 3.2) / 1.2;
        return rep * (-d * d).exp();
    }

    // 3. Aromatic pi-pi & Cation-pi (peak ~3.8 Å)
    if (ca == AtomChemClass::AromaticC && cb == AtomChemClass::AromaticC)
        || (ca == AtomChemClass::AromaticC && cb == AtomChemClass::DonorPos)
        || (cb == AtomChemClass::AromaticC && ca == AtomChemClass::DonorPos)
    {
        let d = (r - 3.85) / 0.90;
        return -0.50 * (-d * d).exp();
    }

    // 4. Hydrophobic - Hydrophobic packing (peak ~3.9 Å)
    let is_ha = matches!(
        ca,
        AtomChemClass::HydrophobicC | AtomChemClass::AromaticC | AtomChemClass::Sulfur
    );
    let is_hb = matches!(
        cb,
        AtomChemClass::HydrophobicC | AtomChemClass::AromaticC | AtomChemClass::Sulfur
    );
    if is_ha && is_hb {
        if r < 3.1 {
            return 0.4 * (3.1 - r);
        }
        let d = (r - 3.90) / 0.95;
        return -0.32 * (-d * d).exp();
    }

    // 5. Hydrophobic - Charged/Polar mismatch (mild penalty at 2.8-4.5 Å)
    let is_pa = matches!(ca, AtomChemClass::DonorPos | AtomChemClass::AcceptorNeg);
    let is_pb = matches!(cb, AtomChemClass::DonorPos | AtomChemClass::AcceptorNeg);
    if (is_ha && is_pb) || (is_hb && is_pa) {
        let d = (r - 3.4) / 1.0;
        return 0.25 * (-d * d).exp();
    }

    0.0
}

/// Evaluate SOTA pure-Rust interface potentials (LK desolvation, distance-dependent
/// atomic pair potential, buried unsatisfied polar count, and local packing density).
pub fn eval_sota_interface(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    lig_coords: &[Vec3],
) -> SotaInterfaceScore {
    let mut lk_desolv = 0.0;
    let mut pair_energy = 0.0;
    let mut unsat_polar = 0usize;
    let mut packing_sum = 0.0;
    let mut iface_atoms = 0usize;

    for (li, &lp) in lig_coords.iter().enumerate() {
        let la = &lig.atoms[li];
        let lc = AtomChemClass::from_atom(la);
        let (ldg, llam, lvol) = lc.lk_params();
        let is_polar_l = matches!(
            lc,
            AtomChemClass::DonorPos | AtomChemClass::AcceptorNeg | AtomChemClass::DualHBond
        );

        let mut nb_45 = 0usize;
        let mut has_hb_l = false;

        bins.near(lp, |ri| {
            let ra = &rec.atoms[ri];
            let d2 = dist_sqr(lp, ra.pos);
            if d2 >= 36.0 || d2 < 1e-10 {
                return;
            }
            let r = d2.sqrt();
            let rc = AtomChemClass::from_atom(ra);
            let (rdg, rlam, rvol) = rc.lk_params();

            lk_desolv += lk_pair_contrib(ldg, llam, la.radius, rvol, r);
            lk_desolv += lk_pair_contrib(rdg, rlam, ra.radius, lvol, r);
            pair_energy += atomic_pair_potential(lc, rc, la.charge, ra.charge, r);

            if r < 4.5 {
                nb_45 += 1;
            }
            if is_polar_l && r < 3.6 {
                let is_hb = (xs_is_donor(la.xs) && xs_is_acceptor(ra.xs))
                    || (xs_is_acceptor(la.xs) && xs_is_donor(ra.xs));
                if is_hb || la.charge * ra.charge < -0.04 {
                    has_hb_l = true;
                }
            }
        });

        if nb_45 > 0 {
            iface_atoms += 1;
            packing_sum += (nb_45 as f64).min(10.0) / 10.0;
            if is_polar_l && nb_45 >= 5 && !has_hb_l {
                unsat_polar += 1;
            }
        }
    }

    let packing_density = if iface_atoms > 0 {
        packing_sum / (iface_atoms as f64)
    } else {
        0.0
    };

    SotaInterfaceScore {
        lk_desolv,
        pair_energy,
        unsat_polar,
        packing_density,
    }
}
