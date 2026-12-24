//! Receptor-side scoring: precomputed affinity grids for Vina/Vinardo (`cache.cpp`) and
//! AutoDock 4.2 (`ad4cache.cpp`, maps computed here instead of read from AutoGrid files),
//! `grid.cpp` interpolation, and the exact pairwise evaluator used for final refinement
//! (`non_cache.cpp`).

use rayon::prelude::*;

use super::atom::*;
use super::math::*;
use super::pdbqt::Receptor;
use super::scoring::*;

/// Receptor interaction evaluator over *movable* atoms.
pub trait Inter: Sync {
    /// `grad[i]` is dE/dx_i (zero for atoms that do not interact with the receptor).
    fn eval_deriv(&self, keys: &[AtomKey], coords: &[Vec3], v: f64, grad: &mut [Vec3]) -> f64;
    fn eval(&self, keys: &[AtomKey], coords: &[Vec3], v: f64) -> f64;
}

/// Search box with grid sampling (`grid_dims`).
#[derive(Clone, Debug)]
pub struct GridDims {
    pub begin: Vec3,
    pub end: Vec3,
    pub n_voxels: [usize; 3],
}

impl GridDims {
    pub fn new(center: Vec3, size: Vec3, granularity: f64) -> Self {
        let mut begin = [0.0; 3];
        let mut end = [0.0; 3];
        let mut n_voxels = [0usize; 3];
        for k in 0..3 {
            n_voxels[k] = (size[k] / granularity).ceil().max(1.0) as usize;
            let span = granularity * n_voxels[k] as f64;
            begin[k] = center[k] - span / 2.0;
            end[k] = begin[k] + span;
        }
        GridDims {
            begin,
            end,
            n_voxels,
        }
    }
    pub fn corner1(&self) -> Vec3 {
        self.begin
    }
    pub fn corner2(&self) -> Vec3 {
        self.end
    }
    pub fn within(&self, keys: &[AtomKey], coords: &[Vec3], margin: f64) -> bool {
        coords.iter().zip(keys).all(|(c, k)| {
            matches!(k.ad, AD_H | AD_HD)
                || (0..3).all(|d| c[d] >= self.begin[d] - margin && c[d] <= self.end[d] + margin)
        })
    }
}

#[derive(Clone, Copy)]
struct RecAtom {
    p: Vec3,
    xs: u8,
    ad: u8,
    q: f64,
}

/// Spatial hash of receptor atoms.
#[derive(Clone)]
struct AtomBins {
    cell: f64,
    reach: i64,
    lo: Vec3,
    map: std::collections::HashMap<[i64; 3], Vec<RecAtom>>,
}

impl AtomBins {
    /// `ad4`: keep every atom with a valid AD type (hydrogens included); otherwise only
    /// atoms carrying a base XS type.
    fn new(rec: &Receptor, cell: f64, reach: i64, ad4: bool) -> Self {
        let pts: Vec<RecAtom> = rec
            .atoms
            .iter()
            .filter(|a| {
                if ad4 {
                    ad_kind(a.ad).is_some() && !ad_is_glue_dummy(a.ad)
                } else {
                    (a.xs as usize) < XS_COUNT
                }
            })
            .map(|a| RecAtom {
                p: a.coords,
                xs: a.xs,
                ad: a.ad,
                q: a.charge,
            })
            .collect();
        let lo = pts.iter().fold([f64::MAX; 3], |m, a| {
            [m[0].min(a.p[0]), m[1].min(a.p[1]), m[2].min(a.p[2])]
        });
        let mut b = AtomBins {
            cell,
            reach,
            lo,
            map: Default::default(),
        };
        for a in pts {
            b.map.entry(b.key(a.p)).or_default().push(a);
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
    fn near(&self, p: Vec3, mut f: impl FnMut(&RecAtom)) {
        let k = self.key(p);
        let r = self.reach;
        for dx in -r..=r {
            for dy in -r..=r {
                for dz in -r..=r {
                    if let Some(v) = self.map.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        v.iter().for_each(&mut f);
                    }
                }
            }
        }
    }
}

/// One affinity map.
struct Grid {
    init: Vec3,
    factor: Vec3,
    factor_inv: Vec3,
    dim: [usize; 3],
    data: Vec<f64>,
}

impl Grid {
    #[inline]
    fn at(&self, x: usize, y: usize, z: usize) -> f64 {
        self.data[(x * self.dim[1] + y) * self.dim[2] + z]
    }

    /// `grid::evaluate_aux`: trilinear interpolation with a linear out-of-box penalty.
    fn evaluate(&self, loc: Vec3, slope: f64, v: f64, deriv: Option<&mut Vec3>) -> f64 {
        let mut s = [0.0; 3];
        let mut miss = [0.0; 3];
        let mut region = [0i32; 3];
        let mut a = [0usize; 3];
        for i in 0..3 {
            s[i] = (loc[i] - self.init[i]) * self.factor[i];
            let max = (self.dim[i] - 1) as f64;
            if s[i] < 0.0 {
                miss[i] = -s[i];
                region[i] = -1;
                a[i] = 0;
                s[i] = 0.0;
            } else if s[i] >= max {
                miss[i] = s[i] - max;
                region[i] = 1;
                a[i] = self.dim[i] - 2;
                s[i] = 1.0;
            } else {
                a[i] = s[i] as usize;
                s[i] -= a[i] as f64;
            }
        }
        let penalty = slope
            * (miss[0] * self.factor_inv[0]
                + miss[1] * self.factor_inv[1]
                + miss[2] * self.factor_inv[2]);
        let (x0, y0, z0) = (a[0], a[1], a[2]);
        let (x1, y1, z1) = (x0 + 1, y0 + 1, z0 + 1);
        let f000 = self.at(x0, y0, z0);
        let f100 = self.at(x1, y0, z0);
        let f010 = self.at(x0, y1, z0);
        let f110 = self.at(x1, y1, z0);
        let f001 = self.at(x0, y0, z1);
        let f101 = self.at(x1, y0, z1);
        let f011 = self.at(x0, y1, z1);
        let f111 = self.at(x1, y1, z1);
        let (x, y, z) = (s[0], s[1], s[2]);
        let (mx, my, mz) = (1.0 - x, 1.0 - y, 1.0 - z);
        let mut f = f000 * mx * my * mz
            + f100 * x * my * mz
            + f010 * mx * y * mz
            + f110 * x * y * mz
            + f001 * mx * my * z
            + f101 * x * my * z
            + f011 * mx * y * z
            + f111 * x * y * z;
        if let Some(d) = deriv {
            let xg = -f000 * my * mz + f100 * my * mz - f010 * y * mz + f110 * y * mz
                - f001 * my * z
                + f101 * my * z
                - f011 * y * z
                + f111 * y * z;
            let yg = -f000 * mx * mz - f100 * x * mz + f010 * mx * mz + f110 * x * mz
                - f001 * mx * z
                - f101 * x * z
                + f011 * mx * z
                + f111 * x * z;
            let zg = -f000 * mx * my - f100 * x * my - f010 * mx * y - f110 * x * y
                + f001 * mx * my
                + f101 * x * my
                + f011 * mx * y
                + f111 * x * y;
            let t2 = curl(&mut f, v);
            let g = [xg * t2, yg * t2, zg * t2];
            for i in 0..3 {
                let ge = if region[i] == 0 { g[i] } else { 0.0 };
                d[i] = self.factor[i] * ge + slope * region[i] as f64;
            }
        } else {
            curl(&mut f, v);
        }
        f + penalty
    }
}

struct Layout {
    dim: [usize; 3],
    factor: Vec3,
    factor_inv: Vec3,
    begin: Vec3,
}

impl Layout {
    fn new(dims: &GridDims) -> Self {
        let mut dim = [0usize; 3];
        let mut factor = [0.0; 3];
        let mut factor_inv = [0.0; 3];
        for k in 0..3 {
            dim[k] = dims.n_voxels[k] + 1;
            let range = dims.end[k] - dims.begin[k];
            factor[k] = (dim[k] - 1) as f64 / range;
            factor_inv[k] = 1.0 / factor[k];
        }
        Layout {
            dim,
            factor,
            factor_inv,
            begin: dims.begin,
        }
    }
    fn probe(&self, x: usize, y: usize, z: usize) -> Vec3 {
        [
            self.begin[0] + x as f64 * self.factor_inv[0],
            self.begin[1] + y as f64 * self.factor_inv[1],
            self.begin[2] + z as f64 * self.factor_inv[2],
        ]
    }
    fn assemble(&self, slabs: &[Vec<f64>], j: usize, n_maps: usize) -> Grid {
        let plane = self.dim[1] * self.dim[2];
        let mut data = vec![0.0; self.dim[0] * plane];
        for (x, slab) in slabs.iter().enumerate() {
            let _ = n_maps;
            data[x * plane..(x + 1) * plane].copy_from_slice(&slab[j * plane..(j + 1) * plane]);
        }
        Grid {
            init: self.begin,
            factor: self.factor,
            factor_inv: self.factor_inv,
            dim: self.dim,
            data,
        }
    }
}

/// Precomputed Vina/Vinardo affinity grids, one per base XS probe type (`cache`).
pub struct GridMaps {
    grids: Vec<Option<Grid>>,
    slope: f64,
}

impl GridMaps {
    /// Build maps for the XS types in `keys` (glue carbons map to plain carbons).
    pub fn build(rec: &Receptor, dims: &GridDims, precalc: &Precalc, keys: &[AtomKey]) -> Self {
        let bins = AtomBins::new(rec, precalc.cutoff_sqr.sqrt(), 1, false);
        let lay = Layout::new(dims);
        let mut wanted: Vec<u8> = keys.iter().filter_map(|k| xs_grid_type(k.xs)).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let n_t = wanted.len();
        let plane = lay.dim[1] * lay.dim[2];
        let slabs: Vec<Vec<f64>> = (0..lay.dim[0])
            .into_par_iter()
            .map(|x| {
                let mut out = vec![0.0; plane * n_t];
                for y in 0..lay.dim[1] {
                    for z in 0..lay.dim[2] {
                        let probe = lay.probe(x, y, z);
                        bins.near(probe, |a| {
                            let r2 = dist_sqr(a.p, probe);
                            if r2 <= precalc.cutoff_sqr {
                                for (j, &t2) in wanted.iter().enumerate() {
                                    out[j * plane + y * lay.dim[2] + z] +=
                                        precalc.table(a.xs, t2).eval_fast(r2);
                                }
                            }
                        });
                    }
                }
                out
            })
            .collect();
        let mut grids: Vec<Option<Grid>> = (0..XS_COUNT).map(|_| None).collect();
        for (j, &t) in wanted.iter().enumerate() {
            grids[t as usize] = Some(lay.assemble(&slabs, j, n_t));
        }
        GridMaps { grids, slope: 1e6 }
    }

    fn grid(&self, k: &AtomKey) -> Option<&Grid> {
        let t = xs_grid_type(k.xs)?;
        Some(
            self.grids[t as usize]
                .as_ref()
                .expect("grid for ligand atom type was not built"),
        )
    }
}

impl Inter for GridMaps {
    fn eval_deriv(&self, keys: &[AtomKey], coords: &[Vec3], v: f64, grad: &mut [Vec3]) -> f64 {
        let mut e = 0.0;
        for i in 0..keys.len() {
            grad[i] = [0.0; 3];
            if let Some(g) = self.grid(&keys[i]) {
                e += g.evaluate(coords[i], self.slope, v, Some(&mut grad[i]));
            }
        }
        e
    }
    fn eval(&self, keys: &[AtomKey], coords: &[Vec3], v: f64) -> f64 {
        let mut e = 0.0;
        for i in 0..keys.len() {
            if let Some(g) = self.grid(&keys[i]) {
                e += g.evaluate(coords[i], self.slope, v, None);
            }
        }
        e
    }
}

/// AutoDock 4.2 maps: one vdW+H-bond+desolvation map per probe AD type, plus the
/// electrostatic (per unit charge) and charge-dependent desolvation (per |charge|) maps.
pub struct Ad4Maps {
    types: Vec<Option<Grid>>,
    elec: Grid,
    dsolv: Grid,
    slope: f64,
}

fn ad4_map_type(ad: u8) -> Option<u8> {
    if ad_is_glue_dummy(ad) || ad == AD_NONE || ad_kind(ad).is_none() {
        None
    } else if ad_is_glue_carbon(ad) {
        Some(AD_C)
    } else {
        Some(ad)
    }
}

impl Ad4Maps {
    pub fn build(rec: &Receptor, dims: &GridDims, keys: &[AtomKey]) -> Self {
        Self::build_scaled(rec, dims, keys, 1.0)
    }

    pub fn build_scaled(rec: &Receptor, dims: &GridDims, keys: &[AtomKey], vdw_scale: f64) -> Self {
        let kind = ScoringKind::Ad42;
        let cutoff = kind.cutoff();
        let cutoff_sqr = cutoff * cutoff;
        let bins = AtomBins::new(rec, 6.4, 4, true);
        let lay = Layout::new(dims);
        let mut wanted: Vec<u8> = keys.iter().filter_map(|k| ad4_map_type(k.ad)).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let n_t = wanted.len();
        // charge-independent pair tables for (probe type, receptor AD type)
        let rec_types: Vec<u8> = {
            let mut v: Vec<u8> = rec
                .atoms
                .iter()
                .map(|a| a.ad)
                .filter(|&a| ad_kind(a).is_some())
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let table_idx = |t: u8, r: u8| -> usize {
            let ti = wanted.iter().position(|&x| x == t).unwrap();
            let ri = rec_types.iter().position(|&x| x == r).unwrap();
            ti * rec_types.len() + ri
        };
        let mut tables: Vec<PairTable> = Vec::new();
        for &t in &wanted {
            for &r in &rec_types {
                let (a, b) = (
                    AtomKey {
                        ad: t,
                        xs: XS_NONE,
                        charge: 0.0,
                    },
                    AtomKey {
                        ad: r,
                        xs: XS_NONE,
                        charge: 0.0,
                    },
                );
                let kt = ad_kind(t).unwrap();
                let kr = ad_kind(r).unwrap();
                tables.push(PairTable::build(
                    &|d| {
                        AD4_W_VDW * pair_vdw_scaled(&a, &b, d, vdw_scale)
                            + AD4_W_HB * pair_hb(&a, &b, d)
                            + AD4_W_DSOLV
                                * (kt.solvation * kr.volume + kr.solvation * kt.volume)
                                * ad4_solv_gauss(d)
                    },
                    cutoff_sqr,
                ));
            }
        }
        let gauss = PairTable::build(&|d| ad4_solv_gauss(d), cutoff_sqr);
        let elec = PairTable::build(&|d| AD4_W_ELEC * ad4_elec_unit(d), cutoff_sqr);
        const QSOL: f64 = 0.01097;
        let plane = lay.dim[1] * lay.dim[2];
        let n_maps = n_t + 2;
        let slabs: Vec<Vec<f64>> = (0..lay.dim[0])
            .into_par_iter()
            .map(|x| {
                let mut out = vec![0.0; plane * n_maps];
                for y in 0..lay.dim[1] {
                    for z in 0..lay.dim[2] {
                        let probe = lay.probe(x, y, z);
                        let mut acc_q = 0.0; // Σ |q_r| G(r)
                        let mut acc_e = 0.0; // Σ q_r E(r)
                        let mut acc_d = 0.0; // Σ V_r G(r)
                        let o = y * lay.dim[2] + z;
                        bins.near(probe, |a| {
                            let r2 = dist_sqr(a.p, probe);
                            if r2 <= cutoff_sqr {
                                for (j, &t) in wanted.iter().enumerate() {
                                    out[j * plane + o] += tables[table_idx(t, a.ad)].eval_fast(r2);
                                }
                                let g = gauss.eval_fast(r2);
                                acc_q += a.q.abs() * g;
                                acc_e += a.q * elec.eval_fast(r2);
                                acc_d += ad_kind(a.ad).map_or(0.0, |k| k.volume) * g;
                            }
                        });
                        for (j, &t) in wanted.iter().enumerate() {
                            let vt = ad_kind(t).unwrap().volume;
                            out[j * plane + o] += AD4_W_DSOLV * QSOL * vt * acc_q;
                        }
                        out[n_t * plane + o] = acc_e;
                        out[(n_t + 1) * plane + o] = AD4_W_DSOLV * QSOL * acc_d;
                    }
                }
                out
            })
            .collect();
        let mut types: Vec<Option<Grid>> = (0..AD_SIZE).map(|_| None).collect();
        for (j, &t) in wanted.iter().enumerate() {
            types[t as usize] = Some(lay.assemble(&slabs, j, n_maps));
        }
        Ad4Maps {
            types,
            elec: lay.assemble(&slabs, n_t, n_maps),
            dsolv: lay.assemble(&slabs, n_t + 1, n_maps),
            slope: 1e6,
        }
    }
}

impl Inter for Ad4Maps {
    fn eval_deriv(&self, keys: &[AtomKey], coords: &[Vec3], v: f64, grad: &mut [Vec3]) -> f64 {
        let mut e = 0.0;
        for i in 0..keys.len() {
            grad[i] = [0.0; 3];
            let Some(t) = ad4_map_type(keys[i].ad) else {
                continue;
            };
            let g = self.types[t as usize]
                .as_ref()
                .expect("AD4 map for ligand atom type was not built");
            let mut d = [0.0; 3];
            e += g.evaluate(coords[i], self.slope, v, Some(&mut d));
            grad[i] = d;
            let q = keys[i].charge;
            e += self.elec.evaluate(coords[i], self.slope, v, Some(&mut d)) * q;
            grad[i] = add(grad[i], scale(d, q));
            e += self.dsolv.evaluate(coords[i], self.slope, v, Some(&mut d)) * q.abs();
            grad[i] = add(grad[i], scale(d, q.abs()));
        }
        e
    }
    fn eval(&self, keys: &[AtomKey], coords: &[Vec3], v: f64) -> f64 {
        let mut e = 0.0;
        for i in 0..keys.len() {
            let Some(t) = ad4_map_type(keys[i].ad) else {
                continue;
            };
            let g = self.types[t as usize]
                .as_ref()
                .expect("AD4 map for ligand atom type was not built");
            let q = keys[i].charge;
            e += g.evaluate(coords[i], self.slope, v, None)
                + self.elec.evaluate(coords[i], self.slope, v, None) * q
                + self.dsolv.evaluate(coords[i], self.slope, v, None) * q.abs();
        }
        e
    }
}

/// Exact receptor pair sum with a box-clamping penalty (`non_cache`), used to refine poses.
pub struct DirectInter<'a> {
    bins: AtomBins,
    precalc: &'a Precalc,
    dims: GridDims,
    pub slope: f64,
}

impl<'a> DirectInter<'a> {
    pub fn new(rec: &Receptor, dims: GridDims, precalc: &'a Precalc, slope: f64) -> Self {
        DirectInter {
            bins: AtomBins::new(rec, precalc.cutoff_sqr.sqrt(), 1, false),
            precalc,
            dims,
            slope,
        }
    }
    pub fn with_slope(&self, slope: f64) -> DirectInter<'a> {
        DirectInter {
            bins: self.bins.clone(),
            precalc: self.precalc,
            dims: self.dims.clone(),
            slope,
        }
    }
    pub fn within(&self, keys: &[AtomKey], coords: &[Vec3]) -> bool {
        self.dims.within(keys, coords, 0.0)
    }

    fn clamp(&self, c: Vec3) -> (Vec3, Vec3, f64) {
        let mut adj = c;
        let mut oob_d = [0.0; 3];
        let mut pen = 0.0;
        for k in 0..3 {
            if c[k] < self.dims.begin[k] {
                adj[k] = self.dims.begin[k];
                oob_d[k] = -1.0;
                pen += (c[k] - self.dims.begin[k]).abs();
            } else if c[k] > self.dims.end[k] {
                adj[k] = self.dims.end[k];
                oob_d[k] = 1.0;
                pen += (c[k] - self.dims.end[k]).abs();
            }
        }
        (adj, oob_d, pen * self.slope)
    }
}

impl Inter for DirectInter<'_> {
    fn eval_deriv(&self, keys: &[AtomKey], coords: &[Vec3], v: f64, grad: &mut [Vec3]) -> f64 {
        let mut e = 0.0;
        for i in 0..keys.len() {
            grad[i] = [0.0; 3];
            let Some(t1) = xs_grid_type(keys[i].xs) else {
                continue;
            };
            let (adj, oob_d, pen) = self.clamp(coords[i]);
            let mut this_e = 0.0;
            let mut d = [0.0; 3];
            self.bins.near(adj, |a| {
                let r_ba = sub(adj, a.p);
                let r2 = dot(r_ba, r_ba);
                if r2 < self.precalc.cutoff_sqr {
                    let (en, dor) = self.precalc.table(t1, a.xs).eval_deriv(r2);
                    this_e += en;
                    d = add(d, scale(r_ba, dor));
                }
            });
            let t2 = curl(&mut this_e, v);
            grad[i] = add(scale(d, t2), scale(oob_d, self.slope));
            e += this_e + pen;
        }
        e
    }
    fn eval(&self, keys: &[AtomKey], coords: &[Vec3], v: f64) -> f64 {
        let mut e = 0.0;
        for i in 0..keys.len() {
            let Some(t1) = xs_grid_type(keys[i].xs) else {
                continue;
            };
            let (adj, _, pen) = self.clamp(coords[i]);
            let mut this_e = 0.0;
            self.bins.near(adj, |a| {
                let r2 = dist_sqr(adj, a.p);
                if r2 < self.precalc.cutoff_sqr {
                    this_e += self.precalc.table(t1, a.xs).eval_fast(r2);
                }
            });
            curl(&mut this_e, v);
            e += this_e + pen;
        }
        e
    }
}
