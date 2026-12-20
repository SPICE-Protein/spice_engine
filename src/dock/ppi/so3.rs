//! Uniform low-discrepancy SO(3) rotation sampling via Super-Fibonacci spirals.
//!
//! Reference:
//! - Marc Alexa, *CVPR* 2022, *"Super-Fibonacci Spirals: Fast, Low-Discrepancy Sampling of SO(3)"*.
//!
//! Presets correspond to standard FFT-docking angular resolutions:
//! - `SO3_COARSE = 3_600` (~15° angular spacing)
//! - `SO3_MEDIUM = 10_000` (~10° angular spacing)
//! - `SO3_FINE   = 54_000` (~6° angular spacing)

use std::f64::consts::PI;

use super::super::math::{Quat, Vec3, add, mat_vec, qnormalize, quat_increment, quat_to_mat, sub};

pub const SO3_COARSE: usize = 3_600;
pub const SO3_MEDIUM: usize = 10_000;
pub const SO3_FINE: usize = 54_000;

/// Compute adaptive SO(3) sample count from ligand radius so outer-surface arc displacement
/// stays near ~3.5 Å (`Δθ ≈ (3π² / N)^(1/3)`), clamped to `[SO3_MEDIUM, max_n]`.
pub fn dynamic_so3_count(lig_max_radius: f64, max_n: usize) -> usize {
    let r = lig_max_radius.max(10.0);
    let target_arc = 3.5;
    let n_ideal = (3.0 * PI * PI * (r / target_arc).powi(3)).round() as usize;
    n_ideal.clamp(SO3_MEDIUM, max_n.max(SO3_MEDIUM))
}

/// Generate `n` deterministic, uniform, low-discrepancy unit quaternions on SO(3)
/// using Alexa's (2022) Super-Fibonacci spiral.
pub fn sample_so3(n: usize) -> Vec<Quat> {
    let n = n.max(1);
    const PHI: f64 = std::f64::consts::SQRT_2;
    const PSI: f64 = 1.533751168755204288118041;
    let nf = n as f64;
    (0..n)
        .map(|i| {
            let s = i as f64 + 0.5;
            let t = s / nf;
            let d = 2.0 * PI * s;
            let r = t.sqrt();
            let big_r = (1.0 - t).max(0.0).sqrt();
            let alpha = d / PHI;
            let beta = d / PSI;
            qnormalize([
                r * alpha.sin(),
                r * alpha.cos(),
                big_r * beta.sin(),
                big_r * beta.cos(),
            ])
        })
        .collect()
}

/// Generate the 26 non-zero neighbors on a 3×3×3 local rotation grid `{-delta_rad, 0, +delta_rad}³`
/// around `q` via `quat_increment` (hierarchical local SO(3) zoom).
pub fn local_so3_neighbors(q: Quat, delta_rad: f64) -> Vec<Quat> {
    let mut out = Vec::with_capacity(26);
    for ix in -1..=1 {
        for iy in -1..=1 {
            for iz in -1..=1 {
                if ix == 0 && iy == 0 && iz == 0 {
                    continue;
                }
                let rot = [
                    ix as f64 * delta_rad,
                    iy as f64 * delta_rad,
                    iz as f64 * delta_rad,
                ];
                out.push(quat_increment(q, rot));
            }
        }
    }
    out
}

/// Apply rigid-body transform `x' = R(q) * (x - origin) + translation`.
pub fn transform_coords(coords: &[Vec3], origin: Vec3, q: Quat, translation: Vec3) -> Vec<Vec3> {
    let rot = quat_to_mat(q);
    coords
        .iter()
        .map(|&p| add(mat_vec(&rot, sub(p, origin)), translation))
        .collect()
}
