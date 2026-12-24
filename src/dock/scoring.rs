//! Scoring functions and pair-energy lookup tables (ports of `potentials.h`,
//! `scoring_function.h`, `precalculate.h`, `curl.h`, `conf_independent.cpp`).
//! Vina, Vinardo and AutoDock 4.2 are supported, including macrocycle glue.

use super::atom::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoringKind {
    Vina,
    Vinardo,
    /// AutoDock 4.2 force field (`ad4_*` potentials, per-atom charges).
    Ad42,
}

impl ScoringKind {
    pub fn cutoff(self) -> f64 {
        match self {
            ScoringKind::Ad42 => 20.48,
            _ => 8.0,
        }
    }
    pub fn max_cutoff(self) -> f64 {
        match self {
            ScoringKind::Ad42 => 20.48,
            _ => 20.0,
        }
    }
}

/// Everything a pair potential may depend on.
#[derive(Clone, Copy, Debug)]
pub struct AtomKey {
    pub ad: u8,
    pub xs: u8,
    pub charge: f64,
}

// AD4 weights (Vina CLI defaults).
pub const AD4_W_VDW: f64 = 0.1662;
pub const AD4_W_HB: f64 = 0.1209;
pub const AD4_W_ELEC: f64 = 0.1406;
pub const AD4_W_DSOLV: f64 = 0.1322;
pub const AD4_W_ROT: f64 = 0.2983;
pub const GLUE_WEIGHT: f64 = 50.0;
const GLUE_CUTOFF: f64 = 20.0;
const AD4_QSOL: f64 = 0.01097;
const AD4_SIGMA: f64 = 3.6;

fn slope_step(x_bad: f64, x_good: f64, x: f64) -> f64 {
    if x_bad < x_good {
        if x <= x_bad {
            return 0.0;
        }
        if x >= x_good {
            return 1.0;
        }
    } else {
        if x >= x_bad {
            return 0.0;
        }
        if x <= x_good {
            return 1.0;
        }
    }
    (x - x_bad) / (x_good - x_bad)
}

fn optimal_distance(t1: u8, t2: u8, vinardo: bool) -> f64 {
    if xs_is_glue_dummy(t1) || xs_is_glue_dummy(t2) {
        return 0.0;
    }
    if vinardo {
        xs_vinardo_radius(t1) + xs_vinardo_radius(t2)
    } else {
        xs_radius(t1) + xs_radius(t2)
    }
}

fn smoothen(r: f64, rij: f64, smoothing: f64) -> f64 {
    let s = smoothing * 0.5;
    if r > rij + s {
        r - s
    } else if r < rij - s {
        r + s
    } else {
        rij
    }
}

pub fn pair_vdw_scaled(a: &AtomKey, b: &AtomKey, r: f64, vdw_scale: f64) -> f64 {
    let (Some(ka), Some(kb)) = (ad_kind(a.ad), ad_kind(b.ad)) else {
        return 0.0;
    };
    if ka.hb_depth * kb.hb_depth < 0.0 {
        return 0.0; // hydrogen-bonding pair, handled by ad4_hb
    }
    let rij = (ka.radius + kb.radius) * vdw_scale;
    let depth = (ka.depth * kb.depth).sqrt();
    let r = smoothen(r, rij, 0.5);
    let c12 = rij.powi(12) * depth;
    let c6 = rij.powi(6) * depth * 2.0;
    let (r6, r12) = (r.powi(6), r.powi(12));
    if r12 > 1e-6 && r6 > 1e-6 {
        (c12 / r12 - c6 / r6).min(100000.0)
    } else {
        100000.0
    }
}

pub fn pair_vdw(a: &AtomKey, b: &AtomKey, r: f64) -> f64 {
    pair_vdw_scaled(a, b, r, 1.0)
}

pub fn pair_hb(a: &AtomKey, b: &AtomKey, r: f64) -> f64 {
    let (Some(ka), Some(kb)) = (ad_kind(a.ad), ad_kind(b.ad)) else {
        return 0.0;
    };
    let depth = ka.hb_depth * kb.hb_depth;
    if depth >= 0.0 {
        return 0.0;
    }
    let rij = ka.hb_radius + kb.hb_radius;
    let r = smoothen(r, rij, 0.5);
    let c12 = rij.powi(12) * -depth * 10.0 / 2.0;
    let c10 = rij.powi(10) * -depth * 12.0 / 2.0;
    let (r10, r12) = (r.powi(10), r.powi(12));
    if r12 > 1e-6 && r10 > 1e-6 {
        (c12 / r12 - c10 / r10).min(100000.0)
    } else {
        100000.0
    }
}

/// Distance-dependent dielectric of Mehler & Solmajer, as in `ad4_electrostatic`.
pub fn ad4_diel(r: f64) -> f64 {
    let b = 78.4 + 8.5525;
    let lb = -b * 0.003627;
    -8.5525 + b / (1.0 + 7.7839 * (lb * r).exp())
}

pub fn ad4_elec(q1: f64, q2: f64, r: f64) -> f64 {
    let q1q2 = q1 * q2 * 332.0;
    let diel = ad4_diel(r);
    if r < 1e-6 {
        q1q2 * 100.0 / diel
    } else {
        q1q2 * 100.0f64.min(1.0 / (r * diel))
    }
}

/// Unit-charge electrostatic pair term (probe charge 1, receptor charge 1).
pub fn ad4_elec_unit(r: f64) -> f64 {
    ad4_elec(1.0, 1.0, r)
}

pub fn ad4_solv_gauss(r: f64) -> f64 {
    (-0.5 * (r / AD4_SIGMA).powi(2)).exp()
}

fn ad4_solv(a: &AtomKey, b: &AtomKey, r: f64) -> f64 {
    let (Some(ka), Some(kb)) = (ad_kind(a.ad), ad_kind(b.ad)) else {
        return 0.0;
    };
    ((ka.solvation + AD4_QSOL * a.charge.abs()) * kb.volume
        + (kb.solvation + AD4_QSOL * b.charge.abs()) * ka.volume)
        * ad4_solv_gauss(r)
}

/// Weighted pair energy at distance `r` with vdW-radius scaling (`vdw_scale = 1.0` for
/// standard hard-core docking; `0.5`–`0.7` for soft-core docking per Sherman et al. 2006).
pub fn pair_energy_scaled(
    kind: ScoringKind,
    a: &AtomKey,
    b: &AtomKey,
    r: f64,
    vdw_scale: f64,
) -> f64 {
    let glue = if xs_is_glued(a.xs, b.xs) && r < GLUE_CUTOFF {
        GLUE_WEIGHT * r
    } else {
        0.0
    };
    if r >= kind.cutoff() {
        return glue;
    }
    glue + match kind {
        ScoringKind::Vina => {
            let (t1, t2) = (a.xs, b.xs);
            let d = r - optimal_distance(t1, t2, false) * vdw_scale;
            let gauss1 = (-(d / 0.5).powi(2)).exp();
            let gauss2 = (-((d - 3.0) / 2.0).powi(2)).exp();
            let rep = if d < 0.0 { d * d } else { 0.0 };
            let hydrophobic = if xs_is_hydrophobic(t1) && xs_is_hydrophobic(t2) {
                slope_step(1.5, 0.5, d)
            } else {
                0.0
            };
            let hbond = if xs_h_bond_possible(t1, t2) {
                slope_step(0.0, -0.7, d)
            } else {
                0.0
            };
            -0.035579 * gauss1 - 0.005156 * gauss2 + 0.840245 * rep
                - 0.035069 * hydrophobic
                - 0.587439 * hbond
        }
        ScoringKind::Vinardo => {
            let (t1, t2) = (a.xs, b.xs);
            let d = r - optimal_distance(t1, t2, true) * vdw_scale;
            let gauss = (-(d / 0.8).powi(2)).exp();
            let rep = if d < 0.0 { d * d } else { 0.0 };
            let hydrophobic = if xs_is_hydrophobic(t1) && xs_is_hydrophobic(t2) {
                slope_step(2.5, 0.0, d)
            } else {
                0.0
            };
            let hbond = if xs_h_bond_possible(t1, t2) {
                slope_step(0.0, -0.6, d)
            } else {
                0.0
            };
            -0.045 * gauss + 0.8 * rep - 0.035 * hydrophobic - 0.6 * hbond
        }
        ScoringKind::Ad42 => {
            AD4_W_VDW * pair_vdw_scaled(a, b, r, vdw_scale)
                + AD4_W_HB * pair_hb(a, b, r)
                + AD4_W_ELEC * ad4_elec(a.charge, b.charge, r)
                + AD4_W_DSOLV * ad4_solv(a, b, r)
        }
    }
}

/// Weighted pair energy at distance `r` (`ScoringFunction::eval`), glue term included.
pub fn pair_energy(kind: ScoringKind, a: &AtomKey, b: &AtomKey, r: f64) -> f64 {
    pair_energy_scaled(kind, a, b, r, 1.0)
}

/// Vina's `num_tors_div`: e / (1 + w_rot·num_tors). (Stored weight 5·w/0.1−1 is read back as 0.1·(x+1)=5·w.)
pub fn conf_independent(e: f64, num_tors: f64) -> f64 {
    const WEIGHT_ROT: f64 = 0.05846;
    let y = 1.0 + WEIGHT_ROT * num_tors;
    if e.abs() < 1e-6 { 0.0 } else { e / y }
}

/// AD4's `ad4_tors_add`: constant torsional entropy term.
pub fn ad4_torsion_term(torsdof: f64) -> f64 {
    AD4_W_ROT * torsdof
}

/// `curl`: soften positive energies above `v`; returns the derivative scale factor.
#[inline]
pub fn curl(e: &mut f64, v: f64) -> f64 {
    if *e > 0.0 && v < 1e300 {
        let tmp = if v < 1e-6 { 0.0 } else { v / (v + *e) };
        *e *= tmp;
        tmp * tmp
    } else {
        1.0
    }
}

/// Tabulated pair potential indexed by r² (`precalculate_element`, factor 32).
pub struct PairTable {
    fast: Vec<f64>,
    smooth: Vec<(f64, f64)>,
    factor: f64,
}

impl PairTable {
    pub fn build(f: &dyn Fn(f64) -> f64, cutoff_sqr: f64) -> Self {
        let factor = 32.0;
        let n = (factor * cutoff_sqr) as usize + 3;
        let rs: Vec<f64> = (0..n).map(|i| (i as f64 / factor).sqrt()).collect();
        let mut smooth: Vec<(f64, f64)> = rs.iter().map(|&r| (f(r).min(f64::MAX), 0.0)).collect();
        let mut fast = vec![0.0; n];
        for i in 0..n {
            let dor = if i == 0 || i == n - 1 {
                0.0
            } else {
                let delta = rs[i + 1] - rs[i - 1];
                (smooth[i + 1].0 - smooth[i - 1].0) / (delta * rs[i])
            };
            let f2 = if i + 1 >= n { 0.0 } else { smooth[i + 1].0 };
            fast[i] = (f2 + smooth[i].0) / 2.0;
            smooth[i].1 = dor;
        }
        PairTable {
            fast,
            smooth,
            factor,
        }
    }
    #[inline]
    pub fn eval_fast(&self, r2: f64) -> f64 {
        self.fast[(self.factor * r2) as usize]
    }
    #[inline]
    pub fn eval_deriv(&self, r2: f64) -> (f64, f64) {
        let x = self.factor * r2;
        let i1 = x as usize;
        let rem = x - i1 as f64;
        let (e1, d1) = self.smooth[i1];
        let (e2, d2) = self.smooth[i1 + 1];
        (e1 + rem * (e2 - e1), d1 + rem * (d2 - d1))
    }
}

/// Receptor-side XS tables (base types only) for Vina/Vinardo grids and exact refinement.
pub struct Precalc {
    pub cutoff_sqr: f64,
    tables: Vec<PairTable>,
}

impl Precalc {
    pub fn new(kind: ScoringKind) -> Self {
        Self::new_scaled(kind, 1.0)
    }

    /// Build receptor-side XS tables with vdW-radius scaling (`vdw_scale < 1.0` for soft docking).
    pub fn new_scaled(kind: ScoringKind, vdw_scale: f64) -> Self {
        assert!(
            kind != ScoringKind::Ad42,
            "AD4.2 receptor maps are built from `Ad4Maps`"
        );
        let cutoff_sqr = kind.cutoff().powi(2);
        let mut tables = Vec::with_capacity(XS_COUNT * (XS_COUNT + 1) / 2);
        for t1 in 0..XS_COUNT {
            for t2 in t1..XS_COUNT {
                let (a, b) = (
                    AtomKey {
                        ad: AD_NONE,
                        xs: t1 as u8,
                        charge: 0.0,
                    },
                    AtomKey {
                        ad: AD_NONE,
                        xs: t2 as u8,
                        charge: 0.0,
                    },
                );
                tables.push(PairTable::build(
                    &|r| pair_energy_scaled(kind, &a, &b, r, vdw_scale),
                    cutoff_sqr,
                ));
            }
        }
        Precalc { cutoff_sqr, tables }
    }

    #[inline]
    pub fn pair_index(&self, a: u8, b: u8) -> usize {
        let (i, j) = if a <= b {
            (a as usize, b as usize)
        } else {
            (b as usize, a as usize)
        };
        let row = if i == 0 {
            0
        } else {
            i * XS_COUNT - i * (i - 1) / 2
        };
        row + (j - i)
    }

    /// Table for two *base* XS types (callers map glue carbons through `xs_grid_type`).
    #[inline]
    pub fn table(&self, a: u8, b: u8) -> &PairTable {
        &self.tables[self.pair_index(a, b)]
    }
}

/// One atom-pair energy evaluator: tabulated for Vina-family, direct for AD4 (charge-dependent).
pub enum Kernel {
    Table(usize),
    Direct(ScoringKind, AtomKey, AtomKey),
}

/// Pair kernels for a concrete model (`precalculate_byatom`).
pub struct ModelPre {
    pub kind: ScoringKind,
    pub cutoff_sqr: f64,
    pub max_cutoff_sqr: f64,
    tables: Vec<PairTable>,
    cache: std::collections::HashMap<(u8, u8, bool), usize>,
}

impl ModelPre {
    pub fn new(kind: ScoringKind) -> Self {
        ModelPre {
            kind,
            cutoff_sqr: kind.cutoff().powi(2),
            max_cutoff_sqr: kind.max_cutoff().powi(2),
            tables: Vec::new(),
            cache: Default::default(),
        }
    }

    pub fn kernel(&mut self, a: AtomKey, b: AtomKey) -> Kernel {
        if self.kind == ScoringKind::Ad42 {
            return Kernel::Direct(self.kind, a, b);
        }
        let glued = xs_is_glued(a.xs, b.xs);
        let key = (a.xs.min(b.xs), a.xs.max(b.xs), glued);
        if let Some(&i) = self.cache.get(&key) {
            return Kernel::Table(i);
        }
        let cut = if glued {
            self.max_cutoff_sqr
        } else {
            self.cutoff_sqr
        };
        let kind = self.kind;
        let t = PairTable::build(&|r| pair_energy(kind, &a, &b, r), cut);
        self.tables.push(t);
        self.cache.insert(key, self.tables.len() - 1);
        Kernel::Table(self.tables.len() - 1)
    }

    #[inline]
    pub fn eval_fast(&self, k: &Kernel, r2: f64) -> f64 {
        match k {
            Kernel::Table(i) => self.tables[*i].eval_fast(r2),
            Kernel::Direct(kind, a, b) => pair_energy(*kind, a, b, r2.sqrt()),
        }
    }

    /// (energy, dE/dr / r).
    #[inline]
    pub fn eval_deriv(&self, k: &Kernel, r2: f64) -> (f64, f64) {
        match k {
            Kernel::Table(i) => self.tables[*i].eval_deriv(r2),
            Kernel::Direct(kind, a, b) => {
                let r = r2.sqrt().max(1e-6);
                let h = 1e-4;
                let e = pair_energy(*kind, a, b, r);
                let d = (pair_energy(*kind, a, b, r + h)
                    - pair_energy(*kind, a, b, (r - h).max(0.0)))
                    / (r + h - (r - h).max(0.0));
                (e, d / r)
            }
        }
    }
}
