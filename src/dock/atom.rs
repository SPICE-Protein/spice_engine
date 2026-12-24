//! AutoDock / X-Score atom typing (port of `atom_constants.h`, `atom_type.h`,
//! and `model::assign_types`). Hydrated-docking `W` atoms are not ported.

/// Per-AD-type constants: (name, radius, vdW depth, h-bond depth, h-bond radius,
/// solvation, volume, covalent radius). Index == AD type id.
pub struct AdKind {
    pub name: &'static str,
    pub radius: f64,
    pub depth: f64,
    pub hb_depth: f64,
    pub hb_radius: f64,
    pub solvation: f64,
    pub volume: f64,
    pub covalent: f64,
}

const fn k(
    name: &'static str,
    radius: f64,
    depth: f64,
    hb_depth: f64,
    hb_radius: f64,
    solvation: f64,
    volume: f64,
    covalent: f64,
) -> AdKind {
    AdKind {
        name,
        radius,
        depth,
        hb_depth,
        hb_radius,
        solvation,
        volume,
        covalent,
    }
}

pub const AD_KINDS: [AdKind; 30] = [
    k("C", 2.0, 0.15, 0.0, 0.0, -0.00143, 33.5103, 0.77),
    k("A", 2.0, 0.15, 0.0, 0.0, -0.00052, 33.5103, 0.77),
    k("N", 1.75, 0.16, 0.0, 0.0, -0.00162, 22.4493, 0.75),
    k("O", 1.6, 0.2, 0.0, 0.0, -0.00251, 17.1573, 0.73),
    k("P", 2.1, 0.2, 0.0, 0.0, -0.0011, 38.7924, 1.06),
    k("S", 2.0, 0.2, 0.0, 0.0, -0.00214, 33.5103, 1.02),
    k("H", 1.0, 0.02, 0.0, 0.0, 0.00051, 0.0, 0.37),
    k("F", 1.545, 0.08, 0.0, 0.0, -0.0011, 15.448, 0.71),
    k("I", 2.36, 0.55, 0.0, 0.0, -0.0011, 55.0585, 1.33),
    k("NA", 1.75, 0.16, -5.0, 1.9, -0.00162, 22.4493, 0.75),
    k("OA", 1.6, 0.2, -5.0, 1.9, -0.00251, 17.1573, 0.73),
    k("SA", 2.0, 0.2, -1.0, 2.5, -0.00214, 33.5103, 1.02),
    k("HD", 1.0, 0.02, 1.0, 0.0, 0.00051, 0.0, 0.37),
    k("Mg", 0.65, 0.875, 0.0, 0.0, -0.0011, 1.56, 1.30),
    k("Mn", 0.65, 0.875, 0.0, 0.0, -0.0011, 2.14, 1.39),
    k("Zn", 0.74, 0.55, 0.0, 0.0, -0.0011, 1.70, 1.31),
    k("Ca", 0.99, 0.55, 0.0, 0.0, -0.0011, 2.77, 1.74),
    k("Fe", 0.65, 0.01, 0.0, 0.0, -0.0011, 1.84, 1.25),
    k("Cl", 2.045, 0.276, 0.0, 0.0, -0.0011, 35.8235, 0.99),
    k("Br", 2.165, 0.389, 0.0, 0.0, -0.0011, 42.5661, 1.14),
    k("Si", 2.3, 0.2, 0.0, 0.0, -0.00143, 50.965, 1.11),
    k("At", 2.4, 0.55, 0.0, 0.0, -0.0011, 57.9058, 1.44),
    k("G0", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.77),
    k("G1", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.77),
    k("G2", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.77),
    k("G3", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.77),
    k("CG0", 2.0, 0.15, 0.0, 0.0, -0.00143, 33.5103, 0.77),
    k("CG1", 2.0, 0.15, 0.0, 0.0, -0.00143, 33.5103, 0.77),
    k("CG2", 2.0, 0.15, 0.0, 0.0, -0.00143, 33.5103, 0.77),
    k("CG3", 2.0, 0.15, 0.0, 0.0, -0.00143, 33.5103, 0.77),
];

pub const AD_C: u8 = 0;
pub const AD_A: u8 = 1;
pub const AD_N: u8 = 2;
pub const AD_O: u8 = 3;
pub const AD_P: u8 = 4;
pub const AD_S: u8 = 5;
pub const AD_H: u8 = 6;
pub const AD_F: u8 = 7;
pub const AD_I: u8 = 8;
pub const AD_NA: u8 = 9;
pub const AD_OA: u8 = 10;
pub const AD_SA: u8 = 11;
pub const AD_HD: u8 = 12;
pub const AD_MG: u8 = 13;
pub const AD_MN: u8 = 14;
pub const AD_ZN: u8 = 15;
pub const AD_CA: u8 = 16;
pub const AD_FE: u8 = 17;
pub const AD_CL: u8 = 18;
pub const AD_BR: u8 = 19;
pub const AD_SI: u8 = 20;
pub const AD_AT: u8 = 21;
pub const AD_G0: u8 = 22;
pub const AD_G3: u8 = 25;
pub const AD_CG0: u8 = 26;
pub const AD_CG3: u8 = 29;
/// Number of AD types (maps are indexed by AD type id; `AD_SIZE` / `AD_SIZE+1` are e / d maps).
pub const AD_SIZE: usize = 30;
/// Metals missing from the AD4 table ("Cu", "Na", ...): carry XS `Met_D` only.
pub const AD_NONE: u8 = 255;

const NON_AD_METALS: [&str; 9] = ["Cu", "Fe", "Na", "K", "Hg", "Co", "U", "Cd", "Ni"];
const METAL_COVALENT: f64 = 1.75;

pub fn ad_is_glue_dummy(ad: u8) -> bool {
    (AD_G0..=AD_G3).contains(&ad)
}
pub fn ad_is_glue_carbon(ad: u8) -> bool {
    (AD_CG0..=AD_CG3).contains(&ad)
}
pub fn ad_kind(ad: u8) -> Option<&'static AdKind> {
    AD_KINDS.get(ad as usize)
}

/// Returns `(ad_type, is_non_ad_metal)` for a PDBQT atom-type column.
pub fn parse_ad_type(name: &str) -> Option<(u8, bool)> {
    if let Some(i) = AD_KINDS.iter().position(|k| k.name == name) {
        return Some((i as u8, false));
    }
    if NON_AD_METALS.contains(&name) {
        return Some((AD_NONE, true));
    }
    None
}

// X-Score types (glue variants appended exactly in Vina's order).
pub const XS_C_H: u8 = 0;
pub const XS_C_P: u8 = 1;
pub const XS_N_P: u8 = 2;
pub const XS_N_D: u8 = 3;
pub const XS_N_A: u8 = 4;
pub const XS_N_DA: u8 = 5;
pub const XS_O_P: u8 = 6;
pub const XS_O_D: u8 = 7;
pub const XS_O_A: u8 = 8;
pub const XS_O_DA: u8 = 9;
pub const XS_S_P: u8 = 10;
pub const XS_P_P: u8 = 11;
pub const XS_F_H: u8 = 12;
pub const XS_CL_H: u8 = 13;
pub const XS_BR_H: u8 = 14;
pub const XS_I_H: u8 = 15;
pub const XS_SI: u8 = 16;
pub const XS_AT: u8 = 17;
pub const XS_MET_D: u8 = 18;
/// Base (map-able) XS types: grids and receptor tables use these.
pub const XS_COUNT: usize = 19;
/// XS types including macrocycle glue variants (Vina's `XS_TYPE_SIZE` minus `W`).
pub const XS_ALL: usize = 31;
pub const XS_NONE: u8 = 255;

/// XS id of `C_H_CGn` / `C_P_CGn` / `Gn` for glue group `n` (0..=3).
pub fn xs_c_h_cg(n: u8) -> u8 {
    19 + 3 * n
}
pub fn xs_c_p_cg(n: u8) -> u8 {
    20 + 3 * n
}
pub fn xs_g(n: u8) -> u8 {
    21 + 3 * n
}
pub fn xs_is_glue_dummy(t: u8) -> bool {
    (t as usize) >= 19 && (t as usize) < XS_ALL && (t - 19) % 3 == 2
}
pub fn xs_is_glue_carbon(t: u8) -> bool {
    (t as usize) >= 19 && (t as usize) < XS_ALL && (t - 19) % 3 != 2
}

/// Map a glue carbon to its plain carbon type, for grid lookups. `None` for glue dummies.
pub fn xs_grid_type(t: u8) -> Option<u8> {
    if xs_is_glue_dummy(t) {
        None
    } else if xs_is_glue_carbon(t) {
        Some(if (t - 19) % 3 == 0 { XS_C_H } else { XS_C_P })
    } else if (t as usize) < XS_COUNT {
        Some(t)
    } else {
        None
    }
}

const XS_RADII: [f64; XS_ALL] = [
    1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7, 1.7, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2, 2.3, 1.2,
    1.9, 1.9, 0.0, 1.9, 1.9, 0.0, 1.9, 1.9, 0.0, 1.9, 1.9, 0.0,
];
const XS_VINARDO_RADII: [f64; XS_ALL] = [
    2.0, 2.0, 1.7, 1.7, 1.7, 1.7, 1.6, 1.6, 1.6, 1.6, 2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 2.2, 2.3, 1.2,
    2.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 0.0,
];

pub fn xs_radius(t: u8) -> f64 {
    XS_RADII[t as usize]
}
pub fn xs_vinardo_radius(t: u8) -> f64 {
    XS_VINARDO_RADII[t as usize]
}
pub fn xs_is_hydrophobic(t: u8) -> bool {
    matches!(t, XS_C_H | XS_F_H | XS_CL_H | XS_BR_H | XS_I_H)
}
pub fn xs_is_acceptor(t: u8) -> bool {
    matches!(t, XS_N_A | XS_N_DA | XS_O_A | XS_O_DA)
}
pub fn xs_is_donor(t: u8) -> bool {
    matches!(t, XS_N_D | XS_N_DA | XS_O_D | XS_O_DA | XS_MET_D)
}
pub fn xs_h_bond_possible(a: u8, b: u8) -> bool {
    (xs_is_donor(a) && xs_is_acceptor(b)) || (xs_is_donor(b) && xs_is_acceptor(a))
}
/// `is_glued`: a glue dummy `Gn` paired with a glue carbon `C_*_CGn` of the same group.
pub fn xs_is_glued(a: u8, b: u8) -> bool {
    let (d, c) = if xs_is_glue_dummy(a) { (a, b) } else { (b, a) };
    xs_is_glue_dummy(d) && xs_is_glue_carbon(c) && (d - 19) / 3 == (c - 19) / 3
}

/// A parsed atom with everything the scorer needs.
#[derive(Clone, Debug)]
pub struct Atom {
    pub ad: u8,
    pub xs: u8,
    pub charge: f64,
    pub coords: [f64; 3],
    pub non_ad_metal: bool,
}

impl Atom {
    pub fn is_hydrogen(&self) -> bool {
        self.ad == AD_H || self.ad == AD_HD
    }
    /// `ad_is_heteroatom`: everything but C/A/H/HD (glue types included, as in Vina).
    pub fn is_heteroatom(&self) -> bool {
        if self.non_ad_metal {
            return true;
        }
        !matches!(self.ad, AD_A | AD_C | AD_H | AD_HD)
    }
    pub fn covalent_radius(&self) -> f64 {
        match ad_kind(self.ad) {
            Some(k) => k.covalent,
            None => METAL_COVALENT,
        }
    }
    pub fn optimal_bond_length(&self, o: &Atom) -> f64 {
        self.covalent_radius() + o.covalent_radius()
    }
}

pub fn max_covalent_radius() -> f64 {
    AD_KINDS
        .iter()
        .map(|k| k.covalent)
        .fold(METAL_COVALENT, f64::max)
}

/// Bond graph built by `model::assign_bonds`: two atoms are bonded when closer than
/// 1.1 × (sum of covalent radii) and `allow(i, j)` is true. Cell-listed so receptors stay O(N).
pub fn assign_bonds_filtered(
    atoms: &[Atom],
    allow: impl Fn(usize, usize) -> bool,
) -> Vec<Vec<usize>> {
    let mut bonds = vec![Vec::new(); atoms.len()];
    if atoms.is_empty() {
        return bonds;
    }
    const F: f64 = 1.1;
    let cell = F * 2.0 * max_covalent_radius();
    let lo = atoms.iter().fold([f64::MAX; 3], |m, a| {
        [
            m[0].min(a.coords[0]),
            m[1].min(a.coords[1]),
            m[2].min(a.coords[2]),
        ]
    });
    let key = |p: [f64; 3]| {
        [
            ((p[0] - lo[0]) / cell) as i64,
            ((p[1] - lo[1]) / cell) as i64,
            ((p[2] - lo[2]) / cell) as i64,
        ]
    };
    let mut map: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
    for (i, a) in atoms.iter().enumerate() {
        map.entry(key(a.coords)).or_default().push(i);
    }
    for (i, a) in atoms.iter().enumerate() {
        let kk = key(a.coords);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(v) = map.get(&[kk[0] + dx, kk[1] + dy, kk[2] + dz]) else {
                        continue;
                    };
                    for &j in v {
                        if j <= i || !allow(i, j) {
                            continue;
                        }
                        let l = F * a.optimal_bond_length(&atoms[j]);
                        if super::math::dist_sqr(a.coords, atoms[j].coords) < l * l {
                            bonds[i].push(j);
                            bonds[j].push(i);
                        }
                    }
                }
            }
        }
    }
    bonds
}

/// Unfiltered covalent bond perception (all pairs within 1.1 × sum of covalent radii).
pub fn assign_bonds(atoms: &[Atom]) -> Vec<Vec<usize>> {
    assign_bonds_filtered(atoms, |_, _| true)
}

/// `model::assign_types` for atoms `range` of `atoms`, using neighbours from the whole list.
pub fn assign_xs_types_range(
    atoms: &mut [Atom],
    bonds: &[Vec<usize>],
    range: std::ops::Range<usize>,
) {
    let hd: Vec<bool> = atoms.iter().map(|a| a.ad == AD_HD).collect();
    let hetero: Vec<bool> = atoms.iter().map(|a| a.is_heteroatom()).collect();
    for i in range {
        let bonded_to_hd = bonds[i].iter().any(|&j| hd[j]);
        let bonded_to_hetero = bonds[i].iter().any(|&j| hetero[j]);
        let a = &mut atoms[i];
        let acceptor = a.ad == AD_OA || a.ad == AD_NA;
        let donor = a.non_ad_metal || bonded_to_hd;
        let pick = |da, ac, dn, p| {
            if acceptor && donor {
                da
            } else if acceptor {
                ac
            } else if donor {
                dn
            } else {
                p
            }
        };
        a.xs = if a.non_ad_metal {
            XS_MET_D
        } else if ad_is_glue_carbon(a.ad) {
            let n = a.ad - AD_CG0;
            if bonded_to_hetero {
                xs_c_p_cg(n)
            } else {
                xs_c_h_cg(n)
            }
        } else if ad_is_glue_dummy(a.ad) {
            xs_g(a.ad - AD_G0)
        } else {
            match a.ad {
                AD_C | AD_A => {
                    if bonded_to_hetero {
                        XS_C_P
                    } else {
                        XS_C_H
                    }
                }
                AD_N | AD_NA => pick(XS_N_DA, XS_N_A, XS_N_D, XS_N_P),
                AD_O | AD_OA => pick(XS_O_DA, XS_O_A, XS_O_D, XS_O_P),
                AD_S | AD_SA => XS_S_P,
                AD_P => XS_P_P,
                AD_F => XS_F_H,
                AD_CL => XS_CL_H,
                AD_BR => XS_BR_H,
                AD_I => XS_I_H,
                AD_SI => XS_SI,
                AD_AT => XS_AT,
                AD_MG | AD_MN | AD_ZN | AD_CA | AD_FE => XS_MET_D,
                _ => XS_NONE, // H, HD
            }
        };
    }
}

pub fn assign_xs_types(atoms: &mut [Atom], bonds: &[Vec<usize>]) {
    let n = atoms.len();
    assign_xs_types_range(atoms, bonds, 0..n);
}
