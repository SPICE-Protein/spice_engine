//! Local + global search: BFGS (`bfgs.h`), mutation (`mutate.cpp`), Monte-Carlo with
//! local minimisation (`monte_carlo.cpp`), and the pose container (`coords.cpp`).

use rand::{Rng, RngExt};
use std::time::{Duration, Instant};

use super::inter::Inter;
use super::ligand::{Conf, Ligand, PairSet, State};
use super::math::*;

/// Per-term curl caps: [intra, inter, unused].
pub type Caps = [f64; 3];
pub const AUTHENTIC_V: Caps = [1000.0; 3];

#[derive(Clone, Debug, Default)]
pub struct SearchStats {
    pub global_steps: usize,
    pub accepted_steps: usize,
    pub local_calls: usize,
    pub objective_evals: usize,
    pub local_time: Duration,
    pub objective_set: Duration,
    pub objective_receptor: Duration,
    pub objective_pairs: Duration,
    pub objective_derivative: Duration,
}

#[derive(Clone, Debug)]
pub struct Output {
    pub conf: Conf,
    pub e: f64,
    /// Heavy-atom coordinates (for RMSD clustering).
    pub coords: Vec<Vec3>,
}

/// Objective: energy and gradient of a conformation (`quasi_newton_aux`).
pub struct ObjectiveTiming {
    pub set: Duration,
    pub receptor: Duration,
    pub pairs: Duration,
    pub derivative: Duration,
}

pub struct Objective<'a> {
    pub lig: &'a Ligand,
    pub pairs: &'a PairSet,
    pub inter: &'a dyn Inter,
    pub caps: Caps,
    pub st: &'a mut State,
    scratch: Vec<Vec3>,
    force_scratch: Vec<Vec3>,
    torque_scratch: Vec<Vec3>,
    pub timing: ObjectiveTiming,
    pub timing_enabled: bool,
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
        Objective {
            lig,
            pairs,
            inter,
            caps,
            st,
            scratch: vec![[0.0; 3]; n],
            force_scratch: vec![[0.0; 3]; lig.num_frames()],
            torque_scratch: vec![[0.0; 3]; lig.num_frames()],
            timing: ObjectiveTiming {
                set: Duration::ZERO,
                receptor: Duration::ZERO,
                pairs: Duration::ZERO,
                derivative: Duration::ZERO,
            },
            timing_enabled: false,
        }
    }

    /// `model::eval_deriv`.
    pub fn set_caps(&mut self, caps: Caps) {
        self.caps = caps;
    }
    pub fn enable_timing(&mut self) {
        self.timing_enabled = true;
    }

    pub fn eval(&mut self, c: &Conf, g: &mut [f64]) -> f64 {
        let n = self.lig.num_atoms();
        let start = self.timing_enabled.then(Instant::now);
        self.lig.set(c, self.st);
        if let Some(start) = start {
            self.timing.set += start.elapsed();
        }
        let start = self.timing_enabled.then(Instant::now);
        let mut e = self.inter.eval_deriv(
            &self.lig.keys[..n],
            &self.st.coords[..n],
            self.caps[1],
            &mut self.scratch,
        );
        if let Some(start) = start {
            self.timing.receptor += start.elapsed();
        }
        let start = self.timing_enabled.then(Instant::now);
        self.st.grad.iter_mut().for_each(|x| *x = [0.0; 3]);
        self.st.grad[..n].copy_from_slice(&self.scratch);
        e += self.pairs.eval_deriv(self.lig, self.st, self.caps);
        if let Some(start) = start {
            self.timing.pairs += start.elapsed();
        }
        let start = self.timing_enabled.then(Instant::now);
        self.lig.derivative_into(
            self.st,
            g,
            &mut self.force_scratch,
            &mut self.torque_scratch,
        );
        if let Some(start) = start {
            self.timing.derivative += start.elapsed();
        }
        e
    }
}

fn dotn(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Reusable BFGS scratch owned by one Monte Carlo worker.
pub struct BfgsWorkspace {
    h: Vec<f64>,
    g_new: Vec<f64>,
    x_new: Conf,
    y: Vec<f64>,
    minus_hy: Vec<f64>,
    g_orig: Vec<f64>,
    x_orig: Conf,
    p: Vec<f64>,
    g: Vec<f64>,
}
impl BfgsWorkspace {
    pub fn new(conf: &Conf) -> Self {
        let n = conf.num_floats();
        Self {
            h: vec![0.0; n * n],
            g_new: vec![0.0; n],
            x_new: conf.clone(),
            y: vec![0.0; n],
            minus_hy: vec![0.0; n],
            g_orig: vec![0.0; n],
            x_orig: conf.clone(),
            p: vec![0.0; n],
            g: vec![0.0; n],
        }
    }
}

/// Port of `bfgs()`; `h` is the full symmetric inverse-Hessian estimate.
pub fn bfgs(
    obj: &mut Objective,
    x: &mut Conf,
    g: &mut Vec<f64>,
    max_steps: usize,
    evalcount: &mut usize,
) -> f64 {
    let mut ws = BfgsWorkspace::new(x);
    bfgs_with_workspace(obj, x, g, max_steps, evalcount, &mut ws)
}

pub fn bfgs_with_workspace(
    obj: &mut Objective,
    x: &mut Conf,
    g: &mut Vec<f64>,
    max_steps: usize,
    evalcount: &mut usize,
    ws: &mut BfgsWorkspace,
) -> f64 {
    let n = g.len();
    let h = &mut ws.h;
    let set_diag = |h: &mut Vec<f64>, v: f64| {
        h.iter_mut().for_each(|e| *e = 0.0);
        for i in 0..n {
            h[i * n + i] = v;
        }
    };
    set_diag(h, 1.0);

    let g_new = &mut ws.g_new;
    let x_new = &mut ws.x_new;
    let y = &mut ws.y;
    let minus_hy = &mut ws.minus_hy;
    let mut f0 = obj.eval(x, g);
    *evalcount += 1;
    let f_orig = f0;
    ws.g_orig.clone_from(g);
    ws.x_orig.clone_from(x);
    let g_orig = &ws.g_orig;
    let x_orig = &ws.x_orig;
    let p = &mut ws.p;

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
            f1 = obj.eval(&x_new, &mut *g_new);
            *evalcount += 1;
            if f1 - f0 < c0 * alpha * pg {
                break;
            }
            alpha *= 0.5;
        }
        for i in 0..n {
            y[i] = g_new[i] - g[i];
        }
        f0 = f1;
        x.clone_from(&x_new);
        if !(dotn(g, g).sqrt() >= 1e-5) {
            break;
        }
        g.clone_from(&g_new);
        if step == 0 {
            let yy = dotn(&y, &y);
            if yy.abs() > EPS {
                set_diag(h, alpha * dotn(&y, &p) / yy);
            }
        }
        // bfgs_update
        let yp = dotn(&y, &p);
        if alpha * yp >= EPS {
            for i in 0..n {
                minus_hy[i] = -dotn(&h[i * n..(i + 1) * n], &y);
            }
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
        x.clone_from(&x_orig);
        g.clone_from(&g_orig);
    }
    f0
}

/// `quasi_newton`: minimise from `out.conf`, writing energy and final model state.
pub fn quasi_newton(
    obj: &mut Objective,
    out: &mut Output,
    max_steps: usize,
    evalcount: &mut usize,
) {
    let mut ws = BfgsWorkspace::new(&out.conf);
    quasi_newton_with_workspace(obj, out, max_steps, evalcount, &mut ws);
}

pub fn quasi_newton_with_workspace(
    obj: &mut Objective,
    out: &mut Output,
    max_steps: usize,
    evalcount: &mut usize,
    ws: &mut BfgsWorkspace,
) {
    let mut g = std::mem::take(&mut ws.g);
    let e = bfgs_with_workspace(obj, &mut out.conf, &mut g, max_steps, evalcount, ws);
    ws.g = g;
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
    pub profile_timing: bool,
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
    let result = monte_carlo_with_stats(lig, pairs, inter, c1, c2, prm, rng);
    (result.0, result.1)
}

pub fn monte_carlo_with_stats<R: Rng>(
    lig: &Ligand,
    pairs: &PairSet,
    inter: &dyn Inter,
    c1: Vec3,
    c2: Vec3,
    prm: &McParams,
    rng: &mut R,
) -> (Vec<Output>, Vec<Output>, SearchStats) {
    let mut st = lig.new_state();
    let mut out: Vec<Output> = Vec::new();
    let mut samples: Vec<Output> = Vec::new();
    let mut evalcount = 0usize;
    let mut stats = SearchStats {
        global_steps: prm.global_steps,
        ..Default::default()
    };
    let mut bfgs_ws = BfgsWorkspace::new(&lig.initial_conf());
    let mut tmp = Output {
        conf: lig.initial_conf(),
        e: 0.0,
        coords: Vec::new(),
    };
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
            let start = std::time::Instant::now();
            let mut obj = Objective::new(lig, pairs, inter, prm.hunt_cap, &mut st);
            if prm.profile_timing {
                obj.enable_timing();
            }
            quasi_newton_with_workspace(
                &mut obj,
                &mut cand,
                prm.local_steps,
                &mut evalcount,
                &mut bfgs_ws,
            );
            stats.local_calls += 1;
            stats.local_time += start.elapsed();
            stats.objective_set += obj.timing.set;
            stats.objective_receptor += obj.timing.receptor;
            stats.objective_pairs += obj.timing.pairs;
            stats.objective_derivative += obj.timing.derivative;
        }
        if step == 0 || metropolis_accept(tmp.e, cand.e, prm.temperature, rng) {
            stats.accepted_steps += 1;
            tmp = cand;
            if tmp.e < best_e || out.len() < prm.num_saved {
                {
                    let start = std::time::Instant::now();
                    let mut obj = Objective::new(lig, pairs, inter, AUTHENTIC_V, &mut st);
                    if prm.profile_timing {
                        obj.enable_timing();
                    }
                    quasi_newton_with_workspace(
                        &mut obj,
                        &mut tmp,
                        prm.local_steps,
                        &mut evalcount,
                        &mut bfgs_ws,
                    );
                    stats.local_calls += 1;
                    stats.local_time += start.elapsed();
                    stats.objective_set += obj.timing.set;
                    stats.objective_receptor += obj.timing.receptor;
                    stats.objective_pairs += obj.timing.pairs;
                    stats.objective_derivative += obj.timing.derivative;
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
    stats.objective_evals = evalcount;
    (out, samples, stats)
}
