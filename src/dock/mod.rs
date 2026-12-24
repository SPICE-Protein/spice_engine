//! Protein–small-molecule docking: a Rust port of AutoDock Vina (Apache-2.0,
//! The Scripps Research Institute, O. Trott & A. J. Olson).
//!
//! Ported from `src/lib/{potentials,precalculate,cache,ad4cache,grid,non_cache,tree,conf,
//! model,bfgs,quasi_newton,mutate,monte_carlo,coords,parse_pdbqt}` of AutoDock-Vina.
//! Supported: rigid receptor + optional flexible side chains, one flexible ligand
//! (macrocycles via glue atoms), Vina / Vinardo / AutoDock 4.2 scoring, PDBQT input or
//! ligands built straight from engine (GAFF2) atoms via [`gaff`].
//! Not ported: hydrated docking (`W` atoms), multiple ligands, AutoGrid `.map` file input.
//!
//! ```no_run
//! # use spice_engine::dock::*;
//! let rec = Receptor::from_pdbqt(&std::fs::read_to_string("rec.pdbqt").unwrap()).unwrap();
//! let lig = Ligand::from_pdbqt(&std::fs::read_to_string("lig.pdbqt").unwrap()).unwrap();
//! let mut cfg = DockConfig::new([0.0; 3], [20.0; 3]);
//! cfg.exhaustiveness = 8;
//! let poses = dock(&rec, &lig, &cfg);
//! println!("{:.2} kcal/mol", poses[0].affinity);
//! ```

pub mod atom;
pub mod export;
pub mod flex_engine;
pub mod gaff;
#[cfg(feature = "inference")]
pub mod gnina;
pub mod ifd;
pub mod inter;
pub mod ligand;
pub mod lua_score;
pub mod math;
pub mod pdbqt;
pub mod ppi;
#[cfg(feature = "python")]
pub mod py_bindings;
pub mod scoring;
pub mod search;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;

pub use export::{
    mol_dock_chimerax_script, mol_dock_to_mmcif, ppi_dock_chimerax_script, ppi_dock_to_mmcif,
    write_mol_dock_bundle, write_ppi_dock_bundle,
};
pub use flex_engine::{
    AutoFlexConfig, EnsembleMember, EnsemblePose, EnsembleResult, auto_flex_from_engine,
    box_from_pocket, dock_ensemble, sample_receptor_ensemble,
};
#[cfg(feature = "inference")]
pub use gnina::{GninaScore, GninaScorer, rescore_poses, rescore_poses_consensus};
pub use ifd::{IfdConfig, IfdPose, dock_induced_fit};
pub use inter::{Ad4Maps, DirectInter, GridDims, GridMaps, Inter};
pub use ligand::{Conf, Ligand, PairSet};
pub use lua_score::{
    PmiContactMetrics, PmiScoreContext, PmiScoreFeatures,
    apply_lua_rescoring as apply_pmi_lua_rescoring,
};
pub use pdbqt::{ParseError, Receptor};
pub use scoring::{Precalc, ScoringKind};

use math::Vec3;
use search::*;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct DockConfig {
    pub center: Vec3,
    pub size: Vec3,
    /// Grid spacing in Å (Vina default 0.375).
    pub granularity: f64,
    pub scoring: ScoringKind,
    /// Number of independent Monte-Carlo runs (Vina default 8).
    pub exhaustiveness: usize,
    pub num_poses: usize,
    pub min_rmsd: f64,
    pub seed: u64,
    /// Skip the final exact-pair refinement against the receptor (always skipped for AD4.2).
    pub no_refine: bool,
    /// Receptor–ligand vdW radius scaling factor (`1.0` = standard hard-core; `0.5`–`0.7` =
    /// soft-core docking per Sherman et al. 2006 / Ferrari et al. 2004).
    pub vdw_scale: f64,
    /// Optional external Lua scoring script (`function score(p, ctx)`) loaded when built with
    /// `--features lua-scoring`; replaces the final ranking score of every pose.
    pub custom_score_lua: Option<std::path::PathBuf>,
    /// Pocket volume (Å³) forwarded verbatim to `ctx.pocket_volume` in Lua scoring.
    /// Set by callers that run pocket detection before docking; `0.0` if unknown.
    pub pocket_volume: f64,
    /// Pocket druggability score [0–1] forwarded to `ctx.pocket_druggability`.
    /// Set by callers that run pocket detection; `0.0` if unknown.
    pub pocket_druggability: f64,
    /// Dump all poses with features to this path (JSONL) for offline rescoring.
    pub dump_features: Option<std::path::PathBuf>,
}

impl DockConfig {
    pub fn new(center: Vec3, size: Vec3) -> Self {
        DockConfig {
            center,
            size,
            granularity: 0.375,
            scoring: ScoringKind::Vina,
            exhaustiveness: 8,
            num_poses: 9,
            min_rmsd: 1.0,
            seed: 0,
            no_refine: false,
            vdw_scale: 1.0,
            custom_score_lua: None,
            pocket_volume: 0.0,
            pocket_druggability: 0.0,
            dump_features: None,
        }
    }

    /// Adaptive exhaustiveness: scale search budget for high-flexibility ligands.
    pub fn adaptive_exhaustiveness(&self, lig: &Ligand) -> usize {
        let t = lig.num_torsions();
        if t >= 12 {
            self.exhaustiveness.max(24)
        } else if t >= 8 {
            self.exhaustiveness.max(16)
        } else {
            self.exhaustiveness
        }
    }
}

#[derive(Clone, Debug)]
pub struct Pose {
    pub conf: Conf,
    /// Ligand atom coordinates (input atom order), Å.
    pub coords: Vec<Vec3>,
    /// Flexible-residue movable atoms (input order), Å. Empty without flexible residues.
    pub flex_coords: Vec<Vec3>,
    /// Estimated binding free energy, kcal/mol.
    pub affinity: f64,
    pub inter: f64,
    pub intra: f64,
}

/// Returns `true` if `coords` has finite coordinates and no PoseBusters internal
/// (`< 0.70 * (r_i + r_j)`) or protein–ligand (`< 0.75 * (r_lig + r_rec)`, metal `< 1.6 Å`) clash.
pub fn is_pb_clash_free(rec: &Receptor, lig: &Ligand, coords: &[Vec3]) -> bool {
    use atom::{AD_CA, AD_FE, AD_MG, AD_MN, AD_NONE, AD_ZN, xs_radius};
    if coords[..lig.n_ligand]
        .iter()
        .any(|p| p.iter().any(|x| !x.is_finite()))
    {
        return false;
    }
    for &(a, b, min_d) in &lig.pb_intra_pairs {
        if math::dist_sqr(coords[a], coords[b]) < min_d * min_d {
            return false;
        }
    }
    for (li, la) in lig.atoms[..lig.n_ligand].iter().enumerate() {
        if la.is_hydrogen() || atom::ad_is_glue_dummy(la.ad) {
            continue;
        }
        let r_lig = xs_radius(la.xs);
        let lp = coords[li];
        for ra in &rec.atoms {
            if ra.is_hydrogen() {
                continue;
            }
            let is_metal = matches!(ra.ad, AD_ZN | AD_MG | AD_FE | AD_MN | AD_CA | AD_NONE);
            let min_d = if is_metal {
                1.6
            } else {
                0.75 * (r_lig + xs_radius(ra.xs))
            };
            if math::dist_sqr(lp, ra.coords) < min_d * min_d {
                return false;
            }
        }
    }
    true
}

/// Smooth quadratic clash-relief objective for poses that fail [`is_pb_clash_free`].
/// Minimizes `E_vina + w_pb * sum_clashes 0.5 * (d_min - d)^2` in conformation space
/// so covalent geometry stays exact while torsions/pose relax out of steric clashes.
fn relax_pb_clash(
    rec: &Receptor,
    lig: &Ligand,
    pairs: &PairSet,
    direct: &DirectInter,
    conf: &mut Conf,
    st: &mut ligand::State,
) {
    use atom::{AD_CA, AD_FE, AD_MG, AD_MN, AD_NONE, AD_ZN, xs_radius};
    const W_PB: f64 = 120.0;
    const MARGIN: f64 = 0.025;
    const MAX_STEPS: usize = 35;

    let n_mov = lig.num_atoms();
    let nl = lig.n_ligand;
    let mut rec_heavy: Vec<(Vec3, f64, bool)> = Vec::new();
    for ra in &rec.atoms {
        if !ra.is_hydrogen() {
            let is_metal = matches!(ra.ad, AD_ZN | AD_MG | AD_FE | AD_MN | AD_CA | AD_NONE);
            rec_heavy.push((ra.coords, xs_radius(ra.xs), is_metal));
        }
    }

    let mut scratch = vec![[0.0; 3]; n_mov];
    let mut eval_obj = |c: &Conf, g: &mut [f64], st: &mut ligand::State| -> f64 {
        lig.set(c, st);
        let mut e = direct.eval_deriv(
            &lig.keys[..n_mov],
            &st.coords[..n_mov],
            AUTHENTIC_V[1],
            &mut scratch,
        );
        st.grad.iter_mut().for_each(|x| *x = [0.0; 3]);
        st.grad[..n_mov].copy_from_slice(&scratch);
        e += pairs.eval_deriv(lig, st, AUTHENTIC_V);

        // Internal >= 1-4 heavy-atom clash barrier
        for &(a, b, min_d) in &lig.pb_intra_pairs {
            let thr = min_d + MARGIN;
            let r = math::sub(st.coords[b], st.coords[a]);
            let d2 = math::dot(r, r);
            if d2 < thr * thr && d2 > 1e-12 {
                let d = d2.sqrt();
                let diff = thr - d;
                e += 0.5 * W_PB * diff * diff;
                let f_mag = W_PB * diff / d;
                let force = math::scale(r, f_mag);
                st.grad[a] = math::sub(st.grad[a], force);
                st.grad[b] = math::add(st.grad[b], force);
            }
        }

        // Protein–ligand heavy-atom clash barrier
        for (li, la) in lig.atoms[..nl].iter().enumerate() {
            if la.is_hydrogen() || atom::ad_is_glue_dummy(la.ad) {
                continue;
            }
            let r_lig = xs_radius(la.xs);
            let lp = st.coords[li];
            for &(rp, r_rec, is_metal) in &rec_heavy {
                let thr = if is_metal {
                    1.6 + MARGIN
                } else {
                    0.75 * (r_lig + r_rec) + MARGIN
                };
                let r = math::sub(lp, rp);
                let d2 = math::dot(r, r);
                if d2 < thr * thr && d2 > 1e-12 {
                    let d = d2.sqrt();
                    let diff = thr - d;
                    e += 0.5 * W_PB * diff * diff;
                    let f_mag = W_PB * diff / d;
                    st.grad[li] = math::sub(st.grad[li], math::scale(r, f_mag));
                }
            }
        }

        lig.derivative(st, g);
        e
    };

    let nf = conf.num_floats();
    let mut g = vec![0.0; nf];
    let mut g_new = vec![0.0; nf];
    let mut f0 = eval_obj(conf, &mut g, st);
    let mut p = vec![0.0; nf];
    for _ in 0..MAX_STEPS {
        let gnorm2: f64 = g.iter().map(|x| x * x).sum();
        if gnorm2 < 1e-6 {
            break;
        }
        let inv = 1.0 / gnorm2.sqrt().max(1.0);
        for i in 0..nf {
            p[i] = -g[i] * inv;
        }
        let pg: f64 = p.iter().zip(&g).map(|(a, b)| a * b).sum();
        let mut alpha = 0.25;
        let mut accepted = false;
        for _ in 0..10 {
            let mut cand = conf.clone();
            cand.increment(&p, alpha);
            let f1 = eval_obj(&cand, &mut g_new, st);
            if f1 < f0 + 1e-4 * alpha * pg {
                *conf = cand;
                f0 = f1;
                g.copy_from_slice(&g_new);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        lig.set(conf, st);
        if is_pb_clash_free(rec, lig, &st.coords) {
            break;
        }
    }
}

/// Detailed timing and workload counters for one ligand docking run.
#[derive(Clone, Debug, Default)]
pub struct DockProfilerReport {
    pub total: Duration,
    pub setup: Duration,
    pub grid_build: Duration,
    pub search: Duration,
    pub merge: Duration,
    pub refine: Duration,
    pub final_scoring: Duration,
    pub receptor_atoms: usize,
    pub ligand_atoms: usize,
    pub ligand_dof: usize,
    pub exhaustiveness: usize,
    pub grid_points: usize,
    pub raw_outputs: usize,
    pub merged_outputs: usize,
    pub refined_outputs: usize,
    pub returned_poses: usize,
    pub global_steps: usize,
    pub accepted_steps: usize,
    pub local_calls: usize,
    pub objective_evals: usize,
    pub local_search_ms: f64,
    pub objective_set_ms: f64,
    pub objective_receptor_ms: f64,
    pub objective_pairs_ms: f64,
    pub objective_derivative_ms: f64,
}

impl DockProfilerReport {
    pub fn total_ms(&self) -> f64 {
        self.total.as_secs_f64() * 1000.0
    }
    pub fn to_lines(&self) -> Vec<String> {
        vec![
            format!("dock_total_ms={:.3}", self.total_ms()),
            format!("dock_setup_ms={:.3}", self.setup.as_secs_f64() * 1000.0),
            format!("dock_grid_ms={:.3}", self.grid_build.as_secs_f64() * 1000.0),
            format!("dock_search_ms={:.3}", self.search.as_secs_f64() * 1000.0),
            format!("dock_merge_ms={:.3}", self.merge.as_secs_f64() * 1000.0),
            format!("dock_refine_ms={:.3}", self.refine.as_secs_f64() * 1000.0),
            format!(
                "dock_final_scoring_ms={:.3}",
                self.final_scoring.as_secs_f64() * 1000.0
            ),
            format!("dock_receptor_atoms={}", self.receptor_atoms),
            format!("dock_ligand_atoms={}", self.ligand_atoms),
            format!("dock_ligand_dof={}", self.ligand_dof),
            format!("dock_grid_points={}", self.grid_points),
            format!("dock_raw_outputs={}", self.raw_outputs),
            format!("dock_merged_outputs={}", self.merged_outputs),
            format!("dock_returned_poses={}", self.returned_poses),
            format!("dock_global_steps={}", self.global_steps),
            format!("dock_accepted_steps={}", self.accepted_steps),
            format!("dock_local_calls={}", self.local_calls),
            format!("dock_objective_evals={}", self.objective_evals),
            format!("dock_local_search_ms={:.3}", self.local_search_ms),
            format!("dock_objective_set_ms={:.3}", self.objective_set_ms),
            format!(
                "dock_objective_receptor_ms={:.3}",
                self.objective_receptor_ms
            ),
            format!("dock_objective_pairs_ms={:.3}", self.objective_pairs_ms),
            format!(
                "dock_objective_derivative_ms={:.3}",
                self.objective_derivative_ms
            ),
        ]
    }
}

/// Run a docking search and return poses sorted best-first.
pub fn dock(rec: &Receptor, lig: &Ligand, cfg: &DockConfig) -> Vec<Pose> {
    dock_with_profiler(rec, lig, cfg, None)
}

/// Run docking and collect phase timings from the production path.
pub fn dock_profiled(
    rec: &Receptor,
    lig: &Ligand,
    cfg: &DockConfig,
) -> (Vec<Pose>, DockProfilerReport) {
    let mut report = DockProfilerReport::default();
    let poses = dock_with_profiler(rec, lig, cfg, Some(&mut report));
    (poses, report)
}

fn dock_with_profiler(
    rec: &Receptor,
    lig: &Ligand,
    cfg: &DockConfig,
    mut report: Option<&mut DockProfilerReport>,
) -> Vec<Pose> {
    let total_start = Instant::now();
    if let Some(r) = report.as_deref_mut() {
        r.receptor_atoms = rec.atoms.len();
        r.ligand_atoms = lig.num_atoms();
        r.ligand_dof = lig.dof();
        r.exhaustiveness = cfg.exhaustiveness;
    }
    let setup_start = Instant::now();
    let kind = cfg.scoring;
    let dims = GridDims::new(cfg.center, cfg.size, cfg.granularity);
    let n_mov = lig.num_atoms();
    let mov_keys = &lig.keys[..n_mov];
    let pairs = PairSet::new(lig, kind);
    let setup_time = setup_start.elapsed();

    let precalc = (kind != ScoringKind::Ad42).then(|| Precalc::new_scaled(kind, cfg.vdw_scale));
    let grid_start = Instant::now();
    let grids: Box<dyn Inter> = match &precalc {
        Some(p) => Box::new(GridMaps::build(rec, &dims, p, mov_keys)),
        None => Box::new(Ad4Maps::build_scaled(rec, &dims, mov_keys, cfg.vdw_scale)),
    };
    let grid_time = grid_start.elapsed();
    // Vina's heuristic search budget (`Vina::global_search`).
    let heuristic = n_mov + 10 * lig.dof();
    let prm = McParams {
        global_steps: 70 * 3 * (50 + heuristic) / 2,
        local_steps: (25 + n_mov) / 3,
        temperature: 1.2,
        hunt_cap: [10.0; 3],
        min_rmsd: cfg.min_rmsd,
        num_saved: cfg.num_poses,
        amplitude: 2.0,
        max_evals: 0,
        profile_timing: report.is_some(),
    };

    let collect_samples = cfg.dump_features.is_some();
    let search_start = Instant::now();
    let runs: Vec<(Vec<Output>, Vec<Output>, SearchStats)> = (0..cfg.exhaustiveness.max(1))
        .into_par_iter()
        .map(|task| {
            let mut rng =
                StdRng::seed_from_u64(cfg.seed.wrapping_mul(0x9E37_79B9).wrapping_add(task as u64));
            let (out, samples, stats) = monte_carlo_with_stats(
                lig,
                &pairs,
                grids.as_ref(),
                dims.corner1(),
                dims.corner2(),
                &prm,
                &mut rng,
            );
            (
                out,
                if collect_samples { samples } else { Vec::new() },
                stats,
            )
        })
        .collect();
    let search_time = search_start.elapsed();

    let merge_start = Instant::now();
    let raw_outputs = runs.iter().map(|(o, _, _)| o.len()).sum();
    let search_stats: Vec<SearchStats> = runs.iter().map(|(_, _, s)| s.clone()).collect();
    let mut merged: Vec<Output> = Vec::new();
    let mut sampled: Vec<Output> = Vec::new();
    for (out, samples, _) in runs {
        for o in out {
            add_to_output(&mut merged, o, cfg.min_rmsd, cfg.num_poses);
        }
        sampled.extend(samples);
    }

    let merge_time = merge_start.elapsed();
    if let Some(r) = report.as_deref_mut() {
        r.setup = setup_time;
        r.grid_build = grid_time;
        r.search = search_time;
        r.merge = merge_time;
        r.raw_outputs = raw_outputs;
        r.merged_outputs = merged.len();
        r.global_steps = search_stats.iter().map(|s| s.global_steps).sum();
        r.accepted_steps = search_stats.iter().map(|s| s.accepted_steps).sum();
        r.local_calls = search_stats.iter().map(|s| s.local_calls).sum();
        r.objective_evals = search_stats.iter().map(|s| s.objective_evals).sum();
        r.local_search_ms = search_stats
            .iter()
            .map(|s| s.local_time.as_secs_f64() * 1000.0)
            .sum();
        r.objective_set_ms = search_stats
            .iter()
            .map(|s| s.objective_set.as_secs_f64() * 1000.0)
            .sum();
        r.objective_receptor_ms = search_stats
            .iter()
            .map(|s| s.objective_receptor.as_secs_f64() * 1000.0)
            .sum();
        r.objective_pairs_ms = search_stats
            .iter()
            .map(|s| s.objective_pairs.as_secs_f64() * 1000.0)
            .sum();
        r.objective_derivative_ms = search_stats
            .iter()
            .map(|s| s.objective_derivative.as_secs_f64() * 1000.0)
            .sum();
    }

    // Refine against the exact receptor with an escalating out-of-box slope (Vina family only).
    let refine_start = Instant::now();
    let mut st = lig.new_state();
    let direct = precalc
        .as_ref()
        .map(|p| DirectInter::new(rec, dims.clone(), p, 1e6));
    let refine = !cfg.no_refine && direct.is_some();
    if refine {
        let direct = direct.as_ref().unwrap();
        let mut evals = 0usize;
        for o in merged.iter_mut() {
            for p in 0..5 {
                let d = direct.with_slope(100.0 * 10f64.powi(2 * p));
                {
                    let mut obj = Objective::new(lig, &pairs, &d, AUTHENTIC_V, &mut st);
                    quasi_newton(&mut obj, o, prm.local_steps, &mut evals);
                }
                if d.within(&lig.keys[..n_mov], &st.coords[..n_mov]) {
                    break;
                }
            }
            if !is_pb_clash_free(rec, lig, &st.coords) {
                relax_pb_clash(rec, lig, &pairs, direct, &mut o.conf, &mut st);
            }
        }
    }
    let refine_time = refine_start.elapsed();
    let final_inter: &dyn Inter = if refine {
        direct.as_ref().unwrap()
    } else {
        grids.as_ref()
    };

    struct Scored {
        conf: Conf,
        inter: f64,
        intra: f64,
        coords: Vec<Vec3>,
    }
    let final_start = Instant::now();
    let nl = lig.n_ligand;
    let mut scored: Vec<Scored> = merged
        .iter()
        .map(|o| {
            lig.set(&o.conf, &mut st);
            let v = AUTHENTIC_V;
            let all = final_inter.eval(&lig.keys[..n_mov], &st.coords[..n_mov], v[1]);
            let flex = final_inter.eval(&lig.keys[nl..n_mov], &st.coords[nl..n_mov], v[1]);
            let inter = (all - flex) + pairs.eval_inter(lig, &st, v[2]);
            let intra = flex + pairs.eval_other(lig, &st, v[2]) + pairs.eval_lig(lig, &st, v[0]);
            Scored {
                conf: o.conf.clone(),
                inter,
                intra,
                coords: st.coords[..n_mov].to_vec(),
            }
        })
        .collect();
    match kind {
        ScoringKind::Ad42 => scored.sort_by(|a, b| a.inter.total_cmp(&b.inter)),
        _ => scored.sort_by(|a, b| (a.inter + a.intra).total_cmp(&(b.inter + b.intra))),
    }
    // Vina takes the intramolecular reference from the best pose.
    let intra_best = scored.first().map(|p| p.intra).unwrap_or(0.0);
    let poses: Vec<Pose> = scored
        .into_iter()
        .map(|s| {
            let affinity = match kind {
                ScoringKind::Ad42 => s.inter + scoring::ad4_torsion_term(lig.torsdof as f64),
                _ => scoring::conf_independent(
                    s.inter + s.intra - intra_best,
                    lig.num_tors_conf_indep,
                ),
            };
            Pose {
                conf: s.conf,
                flex_coords: s.coords[nl..].to_vec(),
                coords: s.coords[..nl].to_vec(),
                affinity,
                inter: s.inter,
                intra: s.intra,
            }
        })
        .collect::<Vec<_>>();

    // --- Optional Lua custom rescoring + full-sample feature dump ---
    let want_lua = cfg.custom_score_lua.is_some();
    let want_dump = cfg.dump_features.is_some();
    if want_lua || want_dump {
        use atom::{xs_is_acceptor, xs_is_donor};
        use lua_score::{
            PmiScoreContext, PmiScoreFeatures, apply_lua_rescoring, eval_pmi_contacts,
            write_pmi_feature_dump, write_pmi_sample_dump,
        };

        // Ligand-level static features (same across all poses)
        let mut num_heavy_atoms = 0usize;
        let mut num_h_bond_donors = 0usize;
        let mut num_h_bond_acceptors = 0usize;
        for a in &lig.atoms[..nl] {
            if !a.is_hydrogen() {
                num_heavy_atoms += 1;
                if xs_is_donor(a.xs) {
                    num_h_bond_donors += 1;
                }
                if xs_is_acceptor(a.xs) {
                    num_h_bond_acceptors += 1;
                }
            }
        }

        let ctx = PmiScoreContext {
            rec_n: rec.atoms.iter().filter(|a| !a.is_hydrogen()).count(),
            lig_n: num_heavy_atoms,
            pocket_volume: cfg.pocket_volume,
            pocket_druggability: cfg.pocket_druggability,
            scoring: kind.short_name(),
            center: cfg.center,
            size: cfg.size,
            granularity: cfg.granularity,
            exhaustiveness: cfg.exhaustiveness,
            num_poses: cfg.num_poses,
            min_rmsd: cfg.min_rmsd,
            seed: cfg.seed,
            no_refine: cfg.no_refine,
            vdw_scale: cfg.vdw_scale,
        };

        let items: Vec<(PmiScoreFeatures, Pose)> = poses
            .clone()
            .into_iter()
            .map(|pose| {
                let cm = eval_pmi_contacts(rec, &lig.atoms[..nl], &pose.coords);
                let feat = PmiScoreFeatures {
                    vina_inter: pose.inter,
                    vina_intra: pose.intra,
                    affinity: pose.affinity,
                    inter: pose.inter,
                    intra: pose.intra,
                    num_ligand_atoms: lig.n_ligand,
                    num_rotatable_bonds: lig.num_torsions(),
                    torsdof: lig.torsdof as f64,
                    num_heavy_atoms,
                    num_h_bond_donors,
                    num_h_bond_acceptors,
                    hydrophobic_contacts: cm.hydrophobic_contacts,
                    polar_contacts: cm.polar_contacts,
                    clashes: cm.clashes,
                    min_contact_dist: cm.min_contact_dist,
                    vdw_rep_total: cm.vdw_rep_total,
                };
                (feat, pose)
            })
            .collect();

        if let Some(ref dump_path) = cfg.dump_features {
            if let Err(e) = write_pmi_feature_dump(dump_path, &ctx, &items) {
                panic!(
                    "failed to write PMI feature dump {}: {e}",
                    dump_path.display()
                );
            }
            let sample_path =
                std::path::PathBuf::from(format!("{}.samples.jsonl", dump_path.display()));
            let sample_items: Vec<(f64, Vec<Vec3>)> = sampled
                .iter()
                .map(|sample| (sample.e, sample.coords.clone()))
                .collect();
            if let Err(e) = write_pmi_sample_dump(&sample_path, &ctx, &sample_items) {
                panic!(
                    "failed to write PMI sample dump {}: {e}",
                    sample_path.display()
                );
            }
        }

        if let Some(ref lua_path) = cfg.custom_score_lua {
            match apply_lua_rescoring(lua_path, &ctx, &items) {
                Ok(scores) => {
                    let mut ranked: Vec<(f64, Pose)> = scores
                        .into_iter()
                        .zip(items.into_iter().map(|(_, p)| p))
                        .collect();
                    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
                    return ranked.into_iter().map(|(_, p)| p).collect();
                }
                Err(e) => panic!("Lua scoring error: {e}"),
            }
        }
    }

    if let Some(r) = report.as_deref_mut() {
        r.refine = refine_time;
        r.final_scoring = final_start.elapsed();
        r.refined_outputs = merged.len();
        r.returned_poses = poses.len();
        r.total = total_start.elapsed();
        r.grid_points = dims.n_voxels.iter().product();
    }
    poses
}
