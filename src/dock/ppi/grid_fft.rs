//! 3D FFT global rigid-body search for protein–protein docking.
//!
//! Literature basis:
//! - Katchalski-Katzir et al., *PNAS* 1992, 89, 2195–2199 (3D FFT surface/core correlation).
//! - Chen & Weng, *Proteins* 2003, 51, 397–408 (PSC + electrostatics + desolvation).
//! - Ohue et al., *Bioinformatics* 2014, 30, 3281–3283 (rPSC).
//! - Kozakov et al., *Proteins* 2006, 65, 392–406 (PIPER pairwise eigenmode channels).
//!
//! Uses `RealFft3d` (R2C along Z, half-spectrum `n × n × (n/2+1)` along Y and X) and accumulates
//! all active channels (`shape`, `elec`, `mj0`, `mj1`) in Fourier space so each rotation requires
//! only ONE inverse 3D C2R FFT.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::super::atom::xs_is_hydrophobic;
use super::super::math::{Quat, Vec3, mat_vec, quat_to_mat, sub};
use super::pairwise::PairwiseEigen;
use super::protein::PpiProtein;
use super::so3::local_so3_neighbors;

/// One global FFT docking hit.
#[derive(Clone, Debug)]
pub struct FftHit {
    pub q: Quat,
    /// World-space position of the ligand centroid (Å).
    pub translation: Vec3,
    pub fft_score: f64,
    /// Whether this hit came from the uniform SO(3) fallback pool.
    pub is_uniform_fallback: bool,
    pub is_isolated_basin: bool,
    pub provenance_id: usize,
}

#[derive(Clone, Debug)]
pub struct FftGridConfig {
    /// Grid spacing in Å (standard: `1.2` Å, Katchalski-Katzir / ZDOCK / MEGADOCK).
    pub spacing: f64,
    /// Maximum grid dimension `n` (`0` = uncapped; default `96` so >4000-atom complexes widen
    /// spacing slightly instead of allocating >128³ grids).
    pub max_grid_n: usize,
    /// Interior clash penalty on receptor core voxels (standard: `-9.0`).
    pub core_penalty: f32,
    /// Surface layer thickness beyond vdW radius in Å (standard: `1.8` Å).
    pub surface_layer: f64,
    /// Weight on electrostatic complementarity channel.
    pub elec_weight: f32,
    /// Extra surface weight on hydrophobic contacts (lightweight ACE-like desolvation bonus).
    pub hydrophobic_bonus: f32,
    /// Number of uniformly spaced SO(3) orientations added to the coarse-to-fine pool.
    /// Zero preserves score-gated orientation selection.
    pub uniform_rotation_fallback: usize,
    /// Raw translation ranks retained for a subset of uniform fallback orientations.
    pub uniform_translation_fallback_ranks: Vec<usize>,
    /// Weight on the PIPER-style MJ96 2-eigenmode pairwise statistical potential channels.
    /// Set to `0.0` to run rPSC+electrostatics only.
    pub pairwise_weight: f32,
    /// Number of top translations retained per rotation (default `1`).
    pub top_per_rotation: usize,
    /// Number of secondary non-overlapping translation peaks per zoomed seed rotation
    /// placed into a split pool (`cluster_size = 1`, bypassing ClusPro clustering; default `1`).
    pub secondary_peaks: usize,
    /// Keep translation peaks from distinct spatial blocks when top_per_rotation > 1.
    pub translation_diversity: bool,
    /// Maximum total hits kept after merging all rotations (default `2000`).
    pub max_hits: usize,
}

impl Default for FftGridConfig {
    fn default() -> Self {
        FftGridConfig {
            spacing: 1.2,
            max_grid_n: 128,
            core_penalty: -9.0,
            surface_layer: 1.8,
            elec_weight: 0.5,
            hydrophobic_bonus: 0.35,
            uniform_rotation_fallback: 0,
            uniform_translation_fallback_ranks: Vec::new(),
            pairwise_weight: 1.5,
            top_per_rotation: 1,
            secondary_peaks: 1,
            max_hits: 2000,
            translation_diversity: false,
        }
    }
}

/// Smallest even 2-3-5 smooth integer `>= min_n` (optimal for `realfft` + `rustfft`).
pub fn smooth_grid_size(min_n: usize) -> usize {
    let mut n = min_n.max(16);
    if n % 2 == 1 {
        n += 1;
    }
    loop {
        let mut m = n;
        for p in [2, 3, 5] {
            while m % p == 0 {
                m /= p;
            }
        }
        if m == 1 {
            return n;
        }
        n += 2;
    }
}

/// Reusable 3D complex FFT plan of size `n × n × n` (row-major `[x][y][z]`).
pub struct Fft3d {
    pub n: usize,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
}

struct FftScratch {
    line: Vec<Complex<f32>>,
    fft_buf: Vec<Complex<f32>>,
}

impl Fft3d {
    pub fn new(n: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);
        Fft3d { n, fwd, inv }
    }

    fn make_scratch(&self) -> FftScratch {
        let s = self
            .fwd
            .get_inplace_scratch_len()
            .max(self.inv.get_inplace_scratch_len());
        FftScratch {
            line: vec![Complex::new(0.0, 0.0); self.n],
            fft_buf: vec![Complex::new(0.0, 0.0); s],
        }
    }

    fn run_axis(&self, data: &mut [Complex<f32>], scratch: &mut FftScratch, forward: bool) {
        let n = self.n;
        let nn = n * n;
        let plan = if forward { &self.fwd } else { &self.inv };
        for xy in 0..nn {
            let off = xy * n;
            plan.process_with_scratch(&mut data[off..off + n], &mut scratch.fft_buf);
        }
        for x in 0..n {
            let x_off = x * nn;
            for z in 0..n {
                for y in 0..n {
                    scratch.line[y] = data[x_off + y * n + z];
                }
                plan.process_with_scratch(&mut scratch.line, &mut scratch.fft_buf);
                for y in 0..n {
                    data[x_off + y * n + z] = scratch.line[y];
                }
            }
        }
        for yz in 0..nn {
            for x in 0..n {
                scratch.line[x] = data[x * nn + yz];
            }
            plan.process_with_scratch(&mut scratch.line, &mut scratch.fft_buf);
            for x in 0..n {
                data[x * nn + yz] = scratch.line[x];
            }
        }
    }

    pub fn forward(&self, data: &mut [Complex<f32>]) {
        let mut sc = self.make_scratch();
        self.run_axis(data, &mut sc, true);
    }
}

/// Reusable 3D real-to-complex / complex-to-real FFT plan (`n × n × n` real -> `n × n × (n/2+1)` complex).
pub struct RealFft3d {
    pub n: usize,
    pub nz: usize,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    c2c_fwd: Arc<dyn Fft<f32>>,
    c2c_inv: Arc<dyn Fft<f32>>,
}

pub struct RealFftScratch {
    line: Vec<Complex<f32>>,
    r2c_buf: Vec<Complex<f32>>,
    c2r_buf: Vec<Complex<f32>>,
    c2c_buf: Vec<Complex<f32>>,
}

impl RealFft3d {
    pub fn new(n: usize) -> Self {
        assert!(n % 2 == 0, "RealFft3d requires even grid dimension n");
        let mut rplanner = RealFftPlanner::<f32>::new();
        let r2c = rplanner.plan_fft_forward(n);
        let c2r = rplanner.plan_fft_inverse(n);
        let mut cplanner = FftPlanner::<f32>::new();
        let c2c_fwd = cplanner.plan_fft_forward(n);
        let c2c_inv = cplanner.plan_fft_inverse(n);
        RealFft3d {
            n,
            nz: n / 2 + 1,
            r2c,
            c2r,
            c2c_fwd,
            c2c_inv,
        }
    }

    pub fn spec_len(&self) -> usize {
        self.n * self.n * self.nz
    }

    pub fn make_scratch(&self) -> RealFftScratch {
        RealFftScratch {
            line: vec![Complex::new(0.0, 0.0); self.n],
            r2c_buf: vec![Complex::new(0.0, 0.0); self.r2c.get_scratch_len()],
            c2r_buf: vec![Complex::new(0.0, 0.0); self.c2r.get_scratch_len()],
            c2c_buf: vec![
                Complex::new(0.0, 0.0);
                self.c2c_fwd
                    .get_inplace_scratch_len()
                    .max(self.c2c_inv.get_inplace_scratch_len())
            ],
        }
    }

    pub fn forward_real(
        &self,
        input_real: &mut [f32],
        out_spec: &mut [Complex<f32>],
        sc: &mut RealFftScratch,
    ) {
        let n = self.n;
        let nz = self.nz;
        let nn = n * n;
        for xy in 0..nn {
            self.r2c
                .process_with_scratch(
                    &mut input_real[xy * n..(xy + 1) * n],
                    &mut out_spec[xy * nz..(xy + 1) * nz],
                    &mut sc.r2c_buf,
                )
                .unwrap();
        }
        // Y-axis over nz columns
        let x_stride = n * nz;
        for x in 0..n {
            let x_off = x * x_stride;
            for z in 0..nz {
                for y in 0..n {
                    sc.line[y] = out_spec[x_off + y * nz + z];
                }
                self.c2c_fwd
                    .process_with_scratch(&mut sc.line, &mut sc.c2c_buf);
                for y in 0..n {
                    out_spec[x_off + y * nz + z] = sc.line[y];
                }
            }
        }
        // X-axis over n*nz columns
        for yz in 0..x_stride {
            for x in 0..n {
                sc.line[x] = out_spec[x * x_stride + yz];
            }
            self.c2c_fwd
                .process_with_scratch(&mut sc.line, &mut sc.c2c_buf);
            for x in 0..n {
                out_spec[x * x_stride + yz] = sc.line[x];
            }
        }
    }

    pub fn inverse_real(
        &self,
        spec: &mut [Complex<f32>],
        out_real: &mut [f32],
        sc: &mut RealFftScratch,
    ) {
        let n = self.n;
        let nz = self.nz;
        let nn = n * n;
        let x_stride = n * nz;
        // Inverse X
        for yz in 0..x_stride {
            for x in 0..n {
                sc.line[x] = spec[x * x_stride + yz];
            }
            self.c2c_inv
                .process_with_scratch(&mut sc.line, &mut sc.c2c_buf);
            for x in 0..n {
                spec[x * x_stride + yz] = sc.line[x];
            }
        }
        // Inverse Y
        for x in 0..n {
            let x_off = x * x_stride;
            for z in 0..nz {
                for y in 0..n {
                    sc.line[y] = spec[x_off + y * nz + z];
                }
                self.c2c_inv
                    .process_with_scratch(&mut sc.line, &mut sc.c2c_buf);
                for y in 0..n {
                    spec[x_off + y * nz + z] = sc.line[y];
                }
            }
        }
        // Enforce real DC (z=0) and Nyquist (z=nz-1) for realfft C2R safety, then C2R along Z.
        for xy in 0..nn {
            let off = xy * nz;
            spec[off].im = 0.0;
            spec[off + nz - 1].im = 0.0;
            self.c2r
                .process_with_scratch(
                    &mut spec[off..off + nz],
                    &mut out_real[xy * n..(xy + 1) * n],
                    &mut sc.c2r_buf,
                )
                .unwrap();
        }
    }
}

fn residue_inv_counts(p: &PpiProtein) -> HashMap<usize, f32> {
    let mut cnt: HashMap<usize, usize> = HashMap::new();
    for a in &p.atoms {
        *cnt.entry(a.residue_idx).or_default() += 1;
    }
    cnt.into_iter()
        .map(|(r, c)| (r, 1.0 / (c.max(1) as f32)))
        .collect()
}

struct ReceptorSpectra {
    n: usize,
    h: f64,
    fft: RealFft3d,
    r_shape_hat: Vec<Complex<f32>>,
    r_elec_hat: Option<Vec<Complex<f32>>>,
    r_mj0_hat: Option<Vec<Complex<f32>>>,
    r_mj1_hat: Option<Vec<Complex<f32>>>,
    eig: PairwiseEigen,
}

fn build_receptor_spectra(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &FftGridConfig,
) -> ReceptorSpectra {
    let min_span = 2.0 * (rec.max_radius + lig.max_radius) + 6.0;
    let raw_n = (min_span / cfg.spacing).ceil() as usize;
    let (n, h) = if cfg.max_grid_n > 0 && raw_n > cfg.max_grid_n {
        let n = smooth_grid_size(cfg.max_grid_n);
        (n, (min_span / (n as f64)).max(cfg.spacing))
    } else {
        (smooth_grid_size(raw_n), cfg.spacing)
    };

    let n3 = n * n * n;
    let half = (n / 2) as f64;
    let mut is_deep_core = vec![false; n3];
    let mut is_shallow_core = vec![false; n3];
    let mut r_shape = vec![0.0f32; n3];
    let use_elec = cfg.elec_weight.abs() > 1e-6;
    let use_pair = cfg.pairwise_weight.abs() > 1e-6;
    let mut r_elec = if use_elec {
        vec![0.0f32; n3]
    } else {
        Vec::new()
    };
    let mut r_mj0 = if use_pair {
        vec![0.0f32; n3]
    } else {
        Vec::new()
    };
    let mut r_mj1 = if use_pair {
        vec![0.0f32; n3]
    } else {
        Vec::new()
    };

    let mask = rec.interface_mask.as_deref();
    let idx = |x: usize, y: usize, z: usize| (x * n + y) * n + z;

    // 1. Two-shell soft core & surface layer (PIPER-style unbound tolerance + long side-chain stripping)
    for (ai, a) in rec.atoms.iter().enumerate() {
        let gx = (a.pos[0] - rec.centroid[0]) / h + half;
        let gy = (a.pos[1] - rec.centroid[1]) / h + half;
        let gz = (a.pos[2] - rec.centroid[2]) / h + half;
        // Distal atoms of flexible long side-chains (Asp/Glu/Lys/Met/Gln/Arg) only enter shallow core.
        let is_flex_tip = matches!(a.aa_idx, 3 | 8 | 10 | 13 | 14)
            && matches!(a.backbone, super::protein::BackboneRole::Other)
            && !matches!(a.atom_name.as_str(), "CG" | "CG1" | "CG2");
        let r_deep = if is_flex_tip {
            0.0
        } else {
            (a.radius - 0.85).max(0.9)
        };
        let r_shallow = (a.radius - 0.35).max(1.2);
        let r_surf = a.radius + cfg.surface_layer;
        let r_deep2 = r_deep * r_deep;
        let r_shallow2 = r_shallow * r_shallow;
        let r_surf2 = r_surf * r_surf;
        let span = (r_surf / h).ceil() as isize;
        let active = mask.map_or(true, |m| m[ai]);
        let surf_w = if !active {
            0.0
        } else if xs_is_hydrophobic(a.xs) {
            1.0 + cfg.hydrophobic_bonus
        } else if a.charge.abs() >= 0.35 {
            1.25
        } else {
            1.0
        };

        let x0 = (gx.floor() as isize - span).max(0) as usize;
        let x1 = (gx.ceil() as isize + span).min(n as isize - 1) as usize;
        let y0 = (gy.floor() as isize - span).max(0) as usize;
        let y1 = (gy.ceil() as isize + span).min(n as isize - 1) as usize;
        let z0 = (gz.floor() as isize - span).max(0) as usize;
        let z1 = (gz.ceil() as isize + span).min(n as isize - 1) as usize;

        for x in x0..=x1 {
            let dx = (x as f64 - gx) * h;
            let dx2 = dx * dx;
            if dx2 > r_surf2 {
                continue;
            }
            for y in y0..=y1 {
                let dy = (y as f64 - gy) * h;
                let dxy2 = dx2 + dy * dy;
                if dxy2 > r_surf2 {
                    continue;
                }
                for z in z0..=z1 {
                    let dz = (z as f64 - gz) * h;
                    let d2 = dxy2 + dz * dz;
                    if d2 <= r_deep2 {
                        is_deep_core[idx(x, y, z)] = true;
                    } else if d2 <= r_shallow2 {
                        is_shallow_core[idx(x, y, z)] = true;
                    } else if d2 <= r_surf2 && surf_w > 0.0 {
                        let k = idx(x, y, z);
                        r_shape[k] = (r_shape[k] + surf_w).min(3.2);
                    }
                }
            }
        }
    }
    let shallow_pen = (cfg.core_penalty * 0.25).clamp(-3.0, -1.0);
    let deep_pen = (cfg.core_penalty * 1.35).min(-10.0);
    for k in 0..n3 {
        if is_deep_core[k] {
            r_shape[k] = deep_pen;
        } else if is_shallow_core[k] {
            r_shape[k] = shallow_pen;
        }
    }

    // 2. Screened Coulomb potential φ_rec(x)
    if use_elec {
        let cut = 10.0;
        let cut2 = cut * cut;
        let span = (cut / h).ceil() as isize;
        for a in &rec.atoms {
            if a.charge.abs() < 1e-4 {
                continue;
            }
            let gx = (a.pos[0] - rec.centroid[0]) / h + half;
            let gy = (a.pos[1] - rec.centroid[1]) / h + half;
            let gz = (a.pos[2] - rec.centroid[2]) / h + half;
            let x0 = (gx.floor() as isize - span).max(0) as usize;
            let x1 = (gx.ceil() as isize + span).min(n as isize - 1) as usize;
            let y0 = (gy.floor() as isize - span).max(0) as usize;
            let y1 = (gy.ceil() as isize + span).min(n as isize - 1) as usize;
            let z0 = (gz.floor() as isize - span).max(0) as usize;
            let z1 = (gz.ceil() as isize + span).min(n as isize - 1) as usize;
            let q = a.charge;
            for x in x0..=x1 {
                let dx = (x as f64 - gx) * h;
                let dx2 = dx * dx;
                if dx2 > cut2 {
                    continue;
                }
                for y in y0..=y1 {
                    let dy = (y as f64 - gy) * h;
                    let dxy2 = dx2 + dy * dy;
                    if dxy2 > cut2 {
                        continue;
                    }
                    for z in z0..=z1 {
                        let k = idx(x, y, z);
                        if is_deep_core[k] || is_shallow_core[k] {
                            continue;
                        }
                        let dz = (z as f64 - gz) * h;
                        let d2 = dxy2 + dz * dz;
                        if d2 <= cut2 {
                            let r = d2.sqrt().max(2.0);
                            r_elec[k] += (q * 15.0 / (r * r)) as f32;
                        }
                    }
                }
            }
        }
        for k in 0..n3 {
            r_elec[k] = -cfg.elec_weight * r_elec[k].clamp(-10.0, 10.0);
        }
    }

    // 3. PIPER MJ96 eigenmodes 0 & 1
    let eig = PairwiseEigen::mj96();
    if use_pair {
        let inv_cnt = residue_inv_counts(rec);
        for (ai, a) in rec.atoms.iter().enumerate() {
            if a.aa_idx >= 20 || !mask.map_or(true, |m| m[ai]) {
                continue;
            }
            let inv_n = inv_cnt.get(&a.residue_idx).copied().unwrap_or(1.0);
            let u0 = eig.vecs[0][a.aa_idx as usize] as f32 * inv_n;
            let u1 = eig.vecs[1][a.aa_idx as usize] as f32 * inv_n;
            let gx = (a.pos[0] - rec.centroid[0]) / h + half;
            let gy = (a.pos[1] - rec.centroid[1]) / h + half;
            let gz = (a.pos[2] - rec.centroid[2]) / h + half;
            let r_reach = a.radius + 2.2;
            let r2 = r_reach * r_reach;
            let span = (r_reach / h).ceil() as isize;
            let x0 = (gx.floor() as isize - span).max(0) as usize;
            let x1 = (gx.ceil() as isize + span).min(n as isize - 1) as usize;
            let y0 = (gy.floor() as isize - span).max(0) as usize;
            let y1 = (gy.ceil() as isize + span).min(n as isize - 1) as usize;
            let z0 = (gz.floor() as isize - span).max(0) as usize;
            let z1 = (gz.ceil() as isize + span).min(n as isize - 1) as usize;
            for x in x0..=x1 {
                let dx = (x as f64 - gx) * h;
                let dx2 = dx * dx;
                if dx2 > r2 {
                    continue;
                }
                for y in y0..=y1 {
                    let dy = (y as f64 - gy) * h;
                    let dxy2 = dx2 + dy * dy;
                    if dxy2 > r2 {
                        continue;
                    }
                    for z in z0..=z1 {
                        let k = idx(x, y, z);
                        if is_deep_core[k] || is_shallow_core[k] {
                            continue;
                        }
                        let dz = (z as f64 - gz) * h;
                        if dxy2 + dz * dz <= r2 {
                            r_mj0[k] += u0;
                            r_mj1[k] += u1;
                        }
                    }
                }
            }
        }
        for k in 0..n3 {
            r_mj0[k] = r_mj0[k].clamp(-2.0, 2.0);
            r_mj1[k] = r_mj1[k].clamp(-2.0, 2.0);
        }
    }

    let fft = RealFft3d::new(n);
    let mut sc = fft.make_scratch();
    let sl = fft.spec_len();
    let mut r_shape_hat = vec![Complex::new(0.0, 0.0); sl];
    fft.forward_real(&mut r_shape, &mut r_shape_hat, &mut sc);

    let r_elec_hat = if use_elec {
        let mut s = vec![Complex::new(0.0, 0.0); sl];
        fft.forward_real(&mut r_elec, &mut s, &mut sc);
        Some(s)
    } else {
        None
    };
    let (r_mj0_hat, r_mj1_hat) = if use_pair {
        let mut s0 = vec![Complex::new(0.0, 0.0); sl];
        let mut s1 = vec![Complex::new(0.0, 0.0); sl];
        fft.forward_real(&mut r_mj0, &mut s0, &mut sc);
        fft.forward_real(&mut r_mj1, &mut s1, &mut sc);
        (Some(s0), Some(s1))
    } else {
        (None, None)
    };

    ReceptorSpectra {
        n,
        h,
        fft,
        r_shape_hat,
        r_elec_hat,
        r_mj0_hat,
        r_mj1_hat,
        eig,
    }
}

fn eval_rotations(
    rec_centroid: Vec3,
    spec: &ReceptorSpectra,
    lig: &PpiProtein,
    rotations: &[Quat],
    cfg: &FftGridConfig,
    lig_inv_cnt: &[f32],
) -> Vec<FftHit> {
    let mut hits = eval_rotations_raw(
        rec_centroid,
        spec,
        lig,
        rotations,
        cfg,
        lig_inv_cnt,
        cfg.top_per_rotation.max(1),
        None,
    );
    hits.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));
    hits.truncate(cfg.max_hits.max(1));
    hits
}

/// Evaluate `rotations` keeping exactly 1 best translation per rotation in input order.
fn eval_rotations_per_rot(
    rec_centroid: Vec3,
    spec: &ReceptorSpectra,
    lig: &PpiProtein,
    rotations: &[Quat],
    cfg: &FftGridConfig,
    lig_inv_cnt: &[f32],
) -> Vec<FftHit> {
    eval_rotations_raw(
        rec_centroid,
        spec,
        lig,
        rotations,
        cfg,
        lig_inv_cnt,
        1,
        None,
    )
}

fn eval_rotations_raw(
    rec_centroid: Vec3,
    spec: &ReceptorSpectra,
    lig: &PpiProtein,
    rotations: &[Quat],
    cfg: &FftGridConfig,
    lig_inv_cnt: &[f32],
    top_k: usize,
    observe_grid: Option<&(dyn Fn(&[f32]) + Sync)>,
) -> Vec<FftHit> {
    let n = spec.n;
    let n3 = n * n * n;
    let sl = spec.fft.spec_len();
    let inv_n3 = 1.0 / (n3 as f64);
    let half = (n / 2) as f64;
    let h = spec.h;
    let ni = n as isize;
    let wrap = |v: isize| v.rem_euclid(ni) as usize;
    let use_elec = spec.r_elec_hat.is_some();
    let use_pair = spec.r_mj0_hat.is_some();
    let pw = cfg.pairwise_weight;
    let mask = lig.interface_mask.as_deref();

    struct Buf {
        real: Vec<f32>,
        l_hat: Vec<Complex<f32>>,
        acc_hat: Vec<Complex<f32>>,
        elec_real: Vec<f32>,
        mj0_real: Vec<f32>,
        mj1_real: Vec<f32>,
        sc: RealFftScratch,
    }

    let hits: Vec<FftHit> = rotations
        .par_iter()
        .map_init(
            || Buf {
                real: vec![0.0; n3],
                l_hat: vec![Complex::new(0.0, 0.0); sl],
                acc_hat: vec![Complex::new(0.0, 0.0); sl],
                elec_real: if use_elec { vec![0.0; n3] } else { Vec::new() },
                mj0_real: if use_pair { vec![0.0; n3] } else { Vec::new() },
                mj1_real: if use_pair { vec![0.0; n3] } else { Vec::new() },
                sc: spec.fft.make_scratch(),
            },
            |b, &q| {
                b.real.fill(0.0);
                if use_elec {
                    b.elec_real.fill(0.0);
                }
                if use_pair {
                    b.mj0_real.fill(0.0);
                    b.mj1_real.fill(0.0);
                }
                let rot = quat_to_mat(q);

                for (ai, a) in lig.atoms.iter().enumerate() {
                    let p = mat_vec(&rot, sub(a.pos, lig.centroid));
                    let kx = wrap((p[0] / h).round() as isize);
                    let ky = wrap((p[1] / h).round() as isize);
                    let kz = wrap((p[2] / h).round() as isize);
                    let k = (kx * n + ky) * n + kz;
                    let active = mask.map_or(true, |m| m[ai]);
                    let w = if !active {
                        0.5f32
                    } else if xs_is_hydrophobic(a.xs) {
                        1.0 + 0.5 * cfg.hydrophobic_bonus
                    } else {
                        1.0
                    };
                    b.real[k] = (b.real[k] + w).min(2.0);
                    if use_elec && a.charge.abs() > 1e-4 {
                        b.elec_real[k] += a.charge as f32;
                    }
                    if use_pair && a.aa_idx < 20 && active {
                        let inv_n = lig_inv_cnt[ai];
                        b.mj0_real[k] += (spec.eig.lambda[0] * spec.eig.vecs[0][a.aa_idx as usize])
                            as f32
                            * inv_n;
                        b.mj1_real[k] += (spec.eig.lambda[1] * spec.eig.vecs[1][a.aa_idx as usize])
                            as f32
                            * inv_n;
                    }
                }

                // Channel 1a: shape
                spec.fft.forward_real(&mut b.real, &mut b.l_hat, &mut b.sc);
                for (acc, (&r, &l)) in b
                    .acc_hat
                    .iter_mut()
                    .zip(spec.r_shape_hat.iter().zip(&b.l_hat))
                {
                    *acc = r * l.conj();
                }
                // Channel 1b: electrostatics
                if let Some(ref re_hat) = spec.r_elec_hat {
                    spec.fft
                        .forward_real(&mut b.elec_real, &mut b.l_hat, &mut b.sc);
                    for (acc, (&r, &l)) in b.acc_hat.iter_mut().zip(re_hat.iter().zip(&b.l_hat)) {
                        *acc += r * l.conj();
                    }
                }
                // Channel 2a & 2b: MJ96 eigenmodes 0 & 1
                if let (Some(rm0), Some(rm1)) = (&spec.r_mj0_hat, &spec.r_mj1_hat) {
                    spec.fft
                        .forward_real(&mut b.mj0_real, &mut b.l_hat, &mut b.sc);
                    for (acc, (&r, &l)) in b.acc_hat.iter_mut().zip(rm0.iter().zip(&b.l_hat)) {
                        *acc += pw * (r * l.conj());
                    }
                    spec.fft
                        .forward_real(&mut b.mj1_real, &mut b.l_hat, &mut b.sc);
                    for (acc, (&r, &l)) in b.acc_hat.iter_mut().zip(rm1.iter().zip(&b.l_hat)) {
                        *acc += pw * (r * l.conj());
                    }
                }

                // ONE single inverse 3D C2R FFT for the summed spectrum!
                spec.fft
                    .inverse_real(&mut b.acc_hat, &mut b.real, &mut b.sc);

                if let Some(observe) = observe_grid {
                    observe(&b.real);
                }
                let best: Vec<(f32, usize)> = if top_k == 1 {
                    let mut best_s = f32::NEG_INFINITY;
                    let mut best_k = 0usize;
                    for (k, &s) in b.real.iter().enumerate() {
                        if s > best_s {
                            best_s = s;
                            best_k = k;
                        }
                    }
                    vec![(best_s, best_k)]
                } else {
                    // Collect top candidate voxels and greedily keep peaks >= 4 grid cells apart.
                    let cand_cap = top_k.saturating_mul(16).min(b.real.len());
                    let mut cands: Vec<(f32, usize)> = if cfg.translation_diversity {
                        let blocks = 4usize;
                        let block = (n / blocks).max(1);
                        let mut block_best =
                            std::collections::HashMap::<usize, (f32, usize)>::new();
                        for (k, &s) in b.real.iter().enumerate() {
                            let x = k / (n * n);
                            let rem = k % (n * n);
                            let y = rem / n;
                            let z = rem % n;
                            let key =
                                (x / block) * blocks * blocks + (y / block) * blocks + (z / block);
                            if block_best.get(&key).is_none_or(|&(old, _)| s > old) {
                                block_best.insert(key, (s, k));
                            }
                        }
                        let mut blocks: Vec<_> = block_best.into_values().collect();
                        blocks.sort_by(|a, b| b.0.total_cmp(&a.0));
                        blocks
                    } else {
                        Vec::new()
                    };
                    let mut thresh = f32::NEG_INFINITY;
                    for (k, &s) in b.real.iter().enumerate() {
                        if s > thresh {
                            cands.push((s, k));
                            if cands.len() > cand_cap {
                                cands.sort_by(|x, y| y.0.total_cmp(&x.0));
                                cands.truncate(cand_cap);
                                thresh = cands[cand_cap - 1].0;
                            }
                        }
                    }
                    // Keep block winners as a hard quota. The previous implementation
                    // inserted them before the global list, then the global truncation
                    // silently discarded the lower scoring blocks.
                    if cfg.translation_diversity {
                        let mut block_winners = std::collections::HashSet::new();
                        let block = (n / 4).max(1);
                        for &(_, k) in &cands {
                            let x = k / (n * n);
                            let rem = k % (n * n);
                            let y = rem / n;
                            let z = rem % n;
                            block_winners.insert((x / block) * 16 + (y / block) * 4 + z / block);
                        }
                        let mut extras: Vec<_> = b
                            .real
                            .iter()
                            .enumerate()
                            .filter_map(|(k, &s)| {
                                let x = k / (n * n);
                                let rem = k % (n * n);
                                let y = rem / n;
                                let z = rem % n;
                                let key = (x / block) * 16 + (y / block) * 4 + z / block;
                                (!block_winners.contains(&key)).then_some((s, k))
                            })
                            .collect();
                        extras.sort_by(|a, b| b.0.total_cmp(&a.0));
                        cands.extend(extras.into_iter().take(top_k.saturating_mul(4)));
                    }
                    cands.sort_by(|x, y| y.0.total_cmp(&x.0));
                    let wrap_dist = |a: usize, b_coord: usize| -> usize {
                        let d = a.abs_diff(b_coord);
                        d.min(n - d)
                    };
                    let mut picked: Vec<(f32, usize)> = Vec::with_capacity(top_k);
                    let mut picked_xyz: Vec<(usize, usize, usize)> = Vec::with_capacity(top_k);
                    for (s, k) in cands {
                        let tx = k / (n * n);
                        let rem = k % (n * n);
                        let ty = rem / n;
                        let tz = rem % n;
                        let far = picked_xyz.iter().all(|&(px, py, pz)| {
                            wrap_dist(tx, px)
                                .max(wrap_dist(ty, py))
                                .max(wrap_dist(tz, pz))
                                >= 4
                        });
                        if far {
                            picked.push((s, k));
                            picked_xyz.push((tx, ty, tz));
                            if picked.len() >= top_k {
                                break;
                            }
                        }
                    }
                    picked
                };
                best.into_iter()
                    .map(|(s, k)| {
                        let tx = k / (n * n);
                        let rem = k % (n * n);
                        let ty = rem / n;
                        let tz = rem % n;
                        let translation = [
                            rec_centroid[0] + (tx as f64 - half) * h,
                            rec_centroid[1] + (ty as f64 - half) * h,
                            rec_centroid[2] + (tz as f64 - half) * h,
                        ];
                        FftHit {
                            q,
                            translation,
                            fft_score: (s as f64) * inv_n3,
                            is_uniform_fallback: false,
                            is_isolated_basin: false,
                            provenance_id: usize::MAX,
                        }
                    })
                    .collect::<Vec<_>>()
            },
        )
        .flatten()
        .collect();

    hits
}

/// Diagnostic replay for a single orientation. Calls the observer once, before
/// candidate truncation or peak suppression. Scores are unnormalized inverse FFT
/// values; divide by n³ to compare with FftHit scores.
pub fn inspect_translation_grid(
    rec: &PpiProtein,
    lig: &PpiProtein,
    q: Quat,
    cfg: &FftGridConfig,
    observer: impl Fn(&[f32], usize, f64) + Sync,
) {
    let spec = build_receptor_spectra(rec, lig, cfg);
    let weights = if spec.r_mj0_hat.is_some() {
        let counts = residue_inv_counts(lig);
        lig.atoms
            .iter()
            .map(|a| counts.get(&a.residue_idx).copied().unwrap_or(1.0))
            .collect()
    } else {
        Vec::new()
    };
    let callback = |values: &[f32]| observer(values, spec.n, spec.h);
    eval_rotations_raw(
        rec.centroid,
        &spec,
        lig,
        &[q],
        cfg,
        &weights,
        1,
        Some(&callback),
    );
}

/// Global 3D FFT search over `rotations` in parallel (`rayon`), returning top hits sorted
/// descending by FFT complementarity score.
pub fn fft_global_search(
    rec: &PpiProtein,
    lig: &PpiProtein,
    rotations: &[Quat],
    cfg: &FftGridConfig,
) -> Vec<FftHit> {
    fft_search_with_zoom(rec, lig, rotations, cfg, 0, 0.0)
}

/// Global 3D FFT search followed by optional hierarchical local SO(3) zoom around the top
/// `zoom_top_k` distinct rotations (`±zoom_angle_deg`), reusing the precomputed receptor spectra.
pub fn fft_search_with_zoom(
    rec: &PpiProtein,
    lig: &PpiProtein,
    rotations: &[Quat],
    cfg: &FftGridConfig,
    zoom_top_k: usize,
    zoom_angle_deg: f64,
) -> Vec<FftHit> {
    fft_search_with_zoom_split(rec, lig, rotations, cfg, zoom_top_k, zoom_angle_deg).0
}

/// Same as [`fft_search_with_zoom`], but also returns split-pool secondary translation peaks
/// (`secondary_hits`) from the top `zoom_top_k` rotations so they can be refined with
/// `cluster_size = 1` without inflating ClusPro cluster sizes.
pub fn fft_search_with_zoom_split(
    rec: &PpiProtein,
    lig: &PpiProtein,
    rotations: &[Quat],
    cfg: &FftGridConfig,
    zoom_top_k: usize,
    zoom_angle_deg: f64,
) -> (Vec<FftHit>, Vec<FftHit>) {
    let lig_inv_cnt_fn = || -> Vec<f32> {
        let map = residue_inv_counts(lig);
        lig.atoms
            .iter()
            .map(|a| map.get(&a.residue_idx).copied().unwrap_or(1.0))
            .collect()
    };

    // Two-stage multi-resolution FFT: for large SO(3) sweeps (>= 8000) with local zoom enabled,
    // scan a fast 2.0 Å / 64³ coarse grid (~3600 uniform rotations) to select the top 200
    // distinct orientations, then refine those + local neighbors on the full 1.2 Å / 128³ grid.
    let fine_rots: Vec<Quat>;
    let mut uniform_fallback_rots: Vec<Quat> = Vec::new();
    let active_rots: &[Quat] = if rotations.len() >= 8_000 && zoom_top_k > 0 {
        let mut coarse_cfg = cfg.clone();
        coarse_cfg.spacing = cfg.spacing.max(2.0);
        coarse_cfg.max_grid_n = if cfg.max_grid_n == 0 {
            64
        } else {
            cfg.max_grid_n.min(64)
        };
        coarse_cfg.surface_layer = cfg.surface_layer.max(2.2);
        let step = (rotations.len() / 3600).max(1);
        let coarse_rots: Vec<Quat> = rotations.iter().step_by(step).copied().collect();
        let coarse_spec = build_receptor_spectra(rec, lig, &coarse_cfg);
        let coarse_inv = if coarse_spec.r_mj0_hat.is_some() {
            lig_inv_cnt_fn()
        } else {
            Vec::new()
        };
        let mut coarse_hits = eval_rotations(
            rec.centroid,
            &coarse_spec,
            lig,
            &coarse_rots,
            &coarse_cfg,
            &coarse_inv,
        );
        // Also sample 2 low-frequency ANM conformers (±1.5 Å) on the fast coarse grid
        // so backbone-flexible Bal complexes can enter Stage-2 fine refinement.
        let pre_anm = super::anm::generate_anm_atom_displacements(lig, 1, 1.5);
        for disp in pre_anm.iter().take(2) {
            let mut anm_atoms = lig.atoms.clone();
            for (a, d) in anm_atoms.iter_mut().zip(disp.iter()) {
                a.pos[0] += d[0];
                a.pos[1] += d[1];
                a.pos[2] += d[2];
            }
            if let Ok(lig_anm) = PpiProtein::from_atoms(anm_atoms) {
                let mut anm_hits = eval_rotations(
                    rec.centroid,
                    &coarse_spec,
                    &lig_anm,
                    &coarse_rots,
                    &coarse_cfg,
                    &coarse_inv,
                );
                anm_hits.truncate(200);
                coarse_hits.extend(anm_hits);
            }
        }
        coarse_hits.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));
        let mut seen_q: HashSet<[i64; 4]> = HashSet::new();
        let mut top_rots = Vec::with_capacity(450);
        for h in coarse_hits {
            let k = [
                (h.q[0] * 1e4) as i64,
                (h.q[1] * 1e4) as i64,
                (h.q[2] * 1e4) as i64,
                (h.q[3] * 1e4) as i64,
            ];
            if seen_q.insert(k) {
                top_rots.push(h.q);
                if top_rots.len() >= 450 {
                    break;
                }
            }
        }
        // Leave the score-selected orientations intact. When the hit budget has
        // room, also sample across SO(3) without the coarse-grid score gate.
        // Thin interfaces that score poorly on the coarse grid can then reach
        // the fine FFT. Bound extra fine-grid work to one additional seed batch.
        let capacity = cfg.max_hits / cfg.top_per_rotation.max(1);
        let extra = capacity.saturating_sub(top_rots.len()).min(top_rots.len());
        for i in 0..extra {
            let q = rotations[(i * rotations.len() + rotations.len() / 2) / extra];
            let key = q.map(|x| (x * 1e4) as i64);
            if seen_q.insert(key) {
                top_rots.push(q);
            }
        }
        if cfg.uniform_rotation_fallback > 0 {
            let want = cfg.uniform_rotation_fallback.min(rotations.len());
            for i in 0..want {
                let q = rotations[(i * rotations.len() + want / 2) / want];
                let key = q.map(|x| (x * 1e4) as i64);
                if seen_q.insert(key) {
                    top_rots.push(q);
                    uniform_fallback_rots.push(q);
                }
            }
        }
        fine_rots = top_rots;
        &fine_rots
    } else {
        rotations
    };

    let spec = build_receptor_spectra(rec, lig, cfg);
    let lig_inv_cnt: Vec<f32> = if spec.r_mj0_hat.is_some() {
        lig_inv_cnt_fn()
    } else {
        Vec::new()
    };

    let mut hits = eval_rotations(rec.centroid, &spec, lig, active_rots, cfg, &lig_inv_cnt);
    let mut secondary_hits = Vec::new();
    let eff_zoom_k = if rotations.len() >= 8_000 && zoom_top_k > 0 {
        zoom_top_k.min(150)
    } else {
        zoom_top_k
    };

    if eff_zoom_k > 0 && zoom_angle_deg > 0.1 {
        let delta_rad = zoom_angle_deg.to_radians();
        let mut seen_q: HashSet<[i64; 4]> = HashSet::new();
        let qkey = |q: Quat| {
            [
                (q[0] * 1e4) as i64,
                (q[1] * 1e4) as i64,
                (q[2] * 1e4) as i64,
                (q[3] * 1e4) as i64,
            ]
        };
        let mut seed_indices = Vec::new();
        let mut seed_rots = Vec::new();
        let mut zoom_rots = Vec::new();
        for (idx, h) in hits.iter().enumerate() {
            if seen_q.insert(qkey(h.q)) {
                seed_indices.push(idx);
                seed_rots.push(h.q);
                zoom_rots.extend(local_so3_neighbors(h.q, delta_rad));
                if seed_indices.len() >= eff_zoom_k {
                    break;
                }
            }
        }
        if !zoom_rots.is_empty() {
            let zoom_hits =
                eval_rotations_per_rot(rec.centroid, &spec, lig, &zoom_rots, cfg, &lig_inv_cnt);
            for (s_i, &hit_idx) in seed_indices.iter().enumerate() {
                let chunk = &zoom_hits[s_i * 26..(s_i + 1) * 26];
                if let Some(best_z) = chunk
                    .iter()
                    .max_by(|a, b| a.fft_score.total_cmp(&b.fft_score))
                {
                    if best_z.fft_score > hits[hit_idx].fft_score {
                        hits[hit_idx] = best_z.clone();
                        seed_rots[s_i] = best_z.q;
                    }
                }
            }
            hits.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));
        }
        // Uniform fallback orientations are deliberately admitted to local zoom even when
        // their coarse score was weak; otherwise the fallback only changes fine-grid ranking
        // and never gets the angular correction needed to recover the native basin.
        if !uniform_fallback_rots.is_empty() {
            let mut fallback_neighbors = Vec::with_capacity(uniform_fallback_rots.len() * 26);
            for q in &uniform_fallback_rots {
                fallback_neighbors.extend(local_so3_neighbors(*q, delta_rad));
            }
            let fallback_hits = eval_rotations_per_rot(
                rec.centroid,
                &spec,
                lig,
                &fallback_neighbors,
                cfg,
                &lig_inv_cnt,
            );
            for chunk in fallback_hits.chunks(26) {
                if let Some(best) = chunk
                    .iter()
                    .max_by(|a, b| a.fft_score.total_cmp(&b.fft_score))
                {
                    let mut fallback_hit = best.clone();
                    fallback_hit.is_uniform_fallback = true;
                    hits.push(fallback_hit);
                }
            }
            if !cfg.uniform_translation_fallback_ranks.is_empty() {
                let mut raw_cfg = cfg.clone();
                raw_cfg.translation_diversity = false;
                let subset: Vec<Quat> = uniform_fallback_rots.iter().step_by(4).copied().collect();
                let max_rank = cfg
                    .uniform_translation_fallback_ranks
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0);
                let raw_hits = eval_rotations_raw(
                    rec.centroid,
                    &spec,
                    lig,
                    &subset,
                    &raw_cfg,
                    &lig_inv_cnt,
                    max_rank,
                    None,
                );
                let wanted: HashSet<usize> = cfg
                    .uniform_translation_fallback_ranks
                    .iter()
                    .copied()
                    .collect();
                let mut groups: HashMap<[i64; 4], Vec<FftHit>> = HashMap::new();
                for hit in raw_hits {
                    groups.entry(qkey(hit.q)).or_default().push(hit);
                }
                for mut group in groups.into_values() {
                    group.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));
                    for (rank, hit) in group.into_iter().enumerate() {
                        if wanted.contains(&(rank + 1)) {
                            let mut fallback_hit = hit;
                            fallback_hit.is_uniform_fallback = true;
                            hits.push(fallback_hit);
                        }
                    }
                }
            }
            hits.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));
        }
        if cfg.secondary_peaks > 0 && !seed_rots.is_empty() {
            let k_per = cfg.secondary_peaks.saturating_add(1);
            let multi = eval_rotations_raw(
                rec.centroid,
                &spec,
                lig,
                &seed_rots,
                cfg,
                &lig_inv_cnt,
                k_per,
                None,
            );
            // Peak suppression can return fewer than k_per hits. Group by seed rotation
            // rather than chunk length so the primary of the next rotation never leaks in.
            // Keep only the non-primary translation peaks from each rotation: the old
            // quaternion-only deduplication retained the primary and discarded the actual
            // secondary peaks because all peaks from one rotation share the same q.
            let mut by_seed: HashMap<[i64; 4], Vec<FftHit>> = HashMap::new();
            for hit in multi {
                by_seed.entry(qkey(hit.q)).or_default().push(hit);
            }
            for mut group in by_seed.into_values() {
                group.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));
                secondary_hits.extend(group.into_iter().skip(1));
            }
            secondary_hits.sort_by(|a, b| b.fft_score.total_cmp(&a.fft_score));
            secondary_hits.truncate(30);
        }
    }
    (hits, secondary_hits)
}
