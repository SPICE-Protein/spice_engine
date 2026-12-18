//! Small vector / quaternion toolkit (port of Vina's `quaternion.cpp` + `common.h` helpers).
//!
//! Vina normalises with `quaternion_normalize_approx`; we use the exact
//! normalisation, which is equivalent up to rounding.

use rand::{Rng, RngExt};

pub type Vec3 = [f64; 3];
/// Quaternion as (w, x, y, z).
pub type Quat = [f64; 4];

pub const QT_IDENTITY: Quat = [1.0, 0.0, 0.0, 0.0];
pub const EPS: f64 = 1e-6;
pub const PI: f64 = std::f64::consts::PI;

#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub fn dist_sqr(a: Vec3, b: Vec3) -> f64 {
    let d = sub(a, b);
    dot(d, d)
}

/// Wrap an angle into [-π, π].
pub fn normalized_angle(mut x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    if x > PI {
        let n = ((x - PI) / two_pi).ceil();
        x -= two_pi * n;
    } else if x < -PI {
        let n = ((-x - PI) / two_pi).ceil();
        x += two_pi * n;
    }
    x
}

pub fn qmul(a: Quat, b: Quat) -> Quat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

pub fn qnormalize(q: Quat) -> Quat {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-12 {
        QT_IDENTITY
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

/// `angle_to_quaternion(axis, angle)`; `axis` must be a unit vector.
pub fn angle_axis_to_quat(axis: Vec3, angle: f64) -> Quat {
    let angle = normalized_angle(angle);
    let (s, c) = (angle / 2.0).sin_cos();
    [c, s * axis[0], s * axis[1], s * axis[2]]
}

/// `angle_to_quaternion(rotation)`: rotation vector (axis * angle) → quaternion.
pub fn rotvec_to_quat(r: Vec3) -> Quat {
    let angle = norm(r);
    if angle > EPS {
        angle_axis_to_quat(scale(r, 1.0 / angle), angle)
    } else {
        QT_IDENTITY
    }
}

/// `quaternion_increment`: q ← normalize(exp(rotation) · q).
pub fn quat_increment(q: Quat, rotation: Vec3) -> Quat {
    qnormalize(qmul(rotvec_to_quat(rotation), q))
}

/// Row-major rotation matrix of a unit quaternion (`quaternion_to_r3`).
pub fn quat_to_mat(q: Quat) -> [[f64; 3]; 3] {
    let [a, b, c, d] = q;
    let (aa, ab, ac, ad) = (a * a, a * b, a * c, a * d);
    let (bb, bc, bd) = (b * b, b * c, b * d);
    let (cc, cd, dd) = (c * c, c * d, d * d);
    [
        [aa + bb - cc - dd, 2.0 * (-ad + bc), 2.0 * (ac + bd)],
        [2.0 * (ad + bc), aa - bb + cc - dd, 2.0 * (-ab + cd)],
        [2.0 * (-ac + bd), 2.0 * (ab + cd), aa - bb - cc + dd],
    ]
}

#[inline]
pub fn mat_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

// ---- random helpers (random.cpp) ----------------------------------------

pub fn random_fl<R: Rng>(a: f64, b: f64, rng: &mut R) -> f64 {
    rng.random_range(a..=b)
}

pub fn random_normal<R: Rng>(rng: &mut R) -> f64 {
    use rand_distr::{Distribution, StandardNormal};
    StandardNormal.sample(rng)
}

pub fn random_inside_sphere<R: Rng>(rng: &mut R) -> Vec3 {
    loop {
        let v = [
            random_fl(-1.0, 1.0, rng),
            random_fl(-1.0, 1.0, rng),
            random_fl(-1.0, 1.0, rng),
        ];
        if dot(v, v) < 1.0 {
            return v;
        }
    }
}

pub fn random_in_box<R: Rng>(c1: Vec3, c2: Vec3, rng: &mut R) -> Vec3 {
    [
        random_fl(c1[0], c2[0], rng),
        random_fl(c1[1], c2[1], rng),
        random_fl(c1[2], c2[2], rng),
    ]
}

pub fn random_orientation<R: Rng>(rng: &mut R) -> Quat {
    loop {
        let q = [
            random_normal(rng),
            random_normal(rng),
            random_normal(rng),
            random_normal(rng),
        ];
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if n > EPS {
            return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
        }
    }
}
