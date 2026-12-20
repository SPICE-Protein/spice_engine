//! Local + global search: BFGS (`bfgs.h`), mutation (`mutate.cpp`), Monte-Carlo with
//! local minimisation (`monte_carlo.cpp`), and the pose container (`coords.cpp`).

use rand::{Rng, RngExt};

use super::inter::Inter;
use super::ligand::{Conf, Ligand, PairSet, State};
use super::math::*;

/// Per-term curl caps: [intra, inter, unused].
pub type Caps = [f64; 3];
pub const AUTHENTIC_V: Caps = [1000.0; 3];

#[derive(Clone, Debug)]
pub struct Output {
    pub conf: Conf,
    pub e: f64,
    /// Heavy-atom coordinates (for RMSD clustering).
    pub coords: Vec<Vec3>,
}

/// Objective: energy and gradient of a conformation (`quasi_newton_aux`).
pub struct Objective<'a> {
    pub lig: &'a Ligand,
    pub pairs: &'a PairSet,
    pub inter: &'a dyn Inter,
    pub caps: Caps,
    pub st: &'a mut State,
    scratch: Vec<Vec3>,
}

impl<'a> Objective<'a> {
    pub fn new(
        lig: &'a Ligand,
        pairs: &'a PairSet,
        inter: &'a dyn Inter,
        caps: Caps,
        st: &'a mut State,
    ) -> Self {
        let n = lig.num_atoms();
        Objective { lig, pairs, inter, caps, st, scratch: vec![[0.0; 3]; n] }
    }

    /// `model::eval_deriv`.
    pub fn eval(&mut self, c: &Conf, g: &mut [f64]) -> f64 {
        let n = self.lig.num_atoms();
        self.lig.set(c, self.st);
        let mut e = self.inter.eval_deriv(&self.lig.keys[..n], &self.st.coords[..n], self.caps[1], &mut self.scratch);
        self.st.grad.iter_mut().for_each(|x| *x = [0.0; 3]);
        self.st.grad[..n].copy_from_slice(&self.scratch);
        e += self.pairs.eval_deriv(self.lig, self.st, self.caps);
        self.lig.derivative(self.st, g);
        e
    }
}

fn dotn(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Port of `bfgs()`; `h` is the full symmetric inverse-Hessian estimate.
pub fn bfgs(obj: &mut Objective, x: &mut Conf, g: &mut Vec<f64>, max_steps: usize, evalcount: &mut usize) -> f64 {
    let n = g.len();
    let mut h = vec![0.0; n * n];
    let set_diag = |h: &mut Vec<f64>, v: f64| {
        h.iter_mut().for_each(|e| *e = 0.0);
        for i in 0..n {
            h[i * n + i] = v;
        }
    };
    set_diag(&mut h, 1.0);

    let mut g_new = g.clone();
    let mut x_new = x.clone();
    let mut f0 = obj.eval(x, g);
    *evalcount += 1;
    let f_orig = f0;
    let g_orig = g.clone();
    let x_orig = x.clone();
    let mut p = g.clone();

    for step in 0..max_steps {
        // p = -H g
        for i in 0..n {
            p[i] = -dotn(&h[i * n..(i + 1) * n], g);
        }
        // line search
        let c0 = 1e-4;
        let mut alpha = 1.0;
        let pg = dotn(&p, g);
        let mut f1 = 0.0;
        for _ in 0..10 {
            x_new.clone_from(x);
            x_new.increment(&p, alpha);
            f1 = obj.eval(&x_new, &mut g_new);
            *evalcount += 1;
            if f1 - f0 < c0 * alpha * pg {
                break;
            }
            alpha *= 0.5;
        }
        let y: Vec<f64> = g_new.iter().zip(g.iter()).map(|(a, b)| a - b).collect();
        f0 = f1;
        x.clone_from(&x_new);
        if !(dotn(g, g).sqrt() >= 1e-5) {
            break;
        }
        g.clone_from(&g_new);
        if step == 0 {
            let yy = dotn(&y, &y);
            if yy.abs() > EPS {
                set_diag(&mut h, alpha * dotn(&y, &p) / yy);
            }
        }
        // bfgs_update
        let yp = dotn(&y, &p);
        if alpha * yp >= EPS {
            let minus_hy: Vec<f64> = (0..n).map(|i| -dotn(&h[i * n..(i + 1) * n], &y)).collect();
            let yhy = -dotn(&y, &minus_hy);
            let r = 1.0 / (alpha * yp);
            for i in 0..n {
                for j in i..n {
                    let d = alpha * r * (minus_hy[i] * p[j] + minus_hy[j] * p[i])
                        + alpha * alpha * (r * r * yhy + r) * p[i] * p[j];
                    h[i * n + j] += d;
                    if i != j {
                        h[j * n + i] += d;
                    }
                }
            }
        }
    }
    if !(f0 <= f_orig) {
        f0 = f_orig;
        *x = x_orig;
        *g = g_orig;
    }
    f0
}

/// `quasi_newton`: minimise from `out.conf`, writing energy and final model state.
pub fn quasi_newton(obj: &mut Objective, out: &mut Output, max_steps: usize, evalcount: &mut usize) {
    let mut g = vec![0.0; out.conf.num_floats()];
    let e = bfgs(obj, &mut out.conf, &mut g, max_steps, evalcount);
    obj.lig.set(&out.conf, obj.st);
    out.e = e;
}

/// `mutate_conf`: perturb exactly one of {position, orientation, one torsion}.
pub fn mutate_conf<R: Rng>(c: &mut Conf, gyration_radius: f64, amplitude: f64, rng: &mut R) {
    let n = 2 + c.tors.len();
    let which = rng.random_range(0..n);
    match which {
        0 => {
            let d = random_inside_sphere(rng);
            for k in 0..3 {
                c.pos[k] += amplitude * d[k];
            }
        }
        1 => {
            if gyration_radius > EPS {
                let r = scale(random_inside_sphere(rng), amplitude / gyration_radius);
                c.q = quat_increment(c.q, r);
            }
        }
        k => c.tors[k - 2] = random_fl(-PI, PI, rng),
    }
}

pub fn rmsd_upper_bound(a: &[Vec3], b: &[Vec3]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    (a.iter().zip(b).map(|(x, y)| dist_sqr(*x, *y)).sum::<f64>() / a.len() as f64).sqrt()
}

/// `add_to_output_container`: keep ≤ `max_size` distinct (RMSD ≥ `min_rmsd`) poses, sorted by energy.
pub fn add_to_output(out: &mut Vec<Output>, t: Output, min_rmsd: f64, max_size: usize) {
    let closest = out
        .iter()
        .enumerate()
        .map(|(i, o)| (i, rmsd_upper_bound(&t.coords, &o.coords)))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    match closest {
        Some((i, r)) if r < min_rmsd => {
            if t.e < out[i].e {
                out[i] = t;
            }
        }
        _ => {
            if out.len() < max_size {
                out.push(t);
            } else if let Some(last) = out.last_mut() {
                if t.e < last.e {
                    *last = t;
                }
            }
        }
    }
    out.sort_by(|a, b| a.e.total_cmp(&b.e));
}

#[derive(Clone, Debug)]
pub struct McParams {
    pub global_steps: usize,
    pub local_steps: usize,
    pub temperature: f64,
    pub hunt_cap: Caps,
    pub min_rmsd: f64,
    pub num_saved: usize,
    pub amplitude: f64,
    pub max_evals: usize,
}

fn metropolis_accept<R: Rng>(old_f: f64, new_f: f64, temperature: f64, rng: &mut R) -> bool {
    if new_f < old_f {
        return true;
    }
    rng.random_range(0.0..1.0) < ((old_f - new_f) / temperature).exp()
}

/// One Monte-Carlo run (`monte_carlo::operator()`).
pub fn monte_carlo<R: Rng>(
    lig: &Ligand,
    pairs: &PairSet,
    inter: &dyn Inter,
    c1: Vec3,
    c2: Vec3,
    prm: &McParams,
    rng: &mut R,
) -> Vec<Output> {
    monte_carlo_with_samples(lig, pairs, inter, c1, c2, prm, rng).0
}

/// Monte-Carlo run plus every accepted/local-minimized candidate sampled along the way.
/// The second vector is only used for explicit offline sample export.
pub fn monte_carlo_with_samples<R: Rng>(
    lig: &Ligand,
    pairs: &PairSet,
    inter: &dyn Inter,
    c1: Vec3,
    c2: Vec3,
    prm: &McParams,
    rng: &mut R,
) -> (Vec<Output>, Vec<Output>) {
    let mut st = lig.new_state();
    let mut out: Vec<Output> = Vec::new();
    let mut samples: Vec<Output> = Vec::new();
    let mut evalcount = 0usize;
    let mut tmp = Output { conf: lig.initial_conf(), e: 0.0, coords: Vec::new() };
    tmp.conf.randomize(c1, c2, rng);
    let mut best_e = f64::MAX;
    for step in 0..prm.global_steps {
        if prm.max_evals > 0 && evalcount > prm.max_evals {
            break;
        }
        let mut cand = tmp.clone();
        lig.set(&cand.conf, &mut st);
        let gr = lig.gyration_radius(&st);
        mutate_conf(&mut cand.conf, gr, prm.amplitude, rng);
        {
            let mut obj = Objective::new(lig, pairs, inter, prm.hunt_cap, &mut st);
            quasi_newton(&mut obj, &mut cand, prm.local_steps, &mut evalcount);
        }
        if step == 0 || metropolis_accept(tmp.e, cand.e, prm.temperature, rng) {
            tmp = cand;
            if tmp.e < best_e || out.len() < prm.num_saved {
                {
                    let mut obj = Objective::new(lig, pairs, inter, AUTHENTIC_V, &mut st);
                    quasi_newton(&mut obj, &mut tmp, prm.local_steps, &mut evalcount);
                }
                tmp.coords = lig.heavy_coords(&st);
                samples.push(tmp.clone());
                add_to_output(&mut out, tmp.clone(), prm.min_rmsd, prm.num_saved);
                if tmp.e < best_e {
                    best_e = tmp.e;
                }
            }
        }
    }
    (out, samples)
}
