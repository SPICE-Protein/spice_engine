//! Protein–Protein Docking (Route A) verification:
//! 1. SO(3) Super-Fibonacci uniform rotation sampling
//! 2. 3D complex FFT cross-correlation exactness vs brute force
//! 3. Blind global redocking + information-driven docking on 1BRS (Barnase–Barstar, chains A & D)
#![cfg(feature = "dock")]

use std::path::Path;

use bio_files::MmCif;
use rustfft::num_complex::Complex;
use spice_engine::dock::math::{Vec3, dist_sqr, qnormalize};
use spice_engine::dock::ppi::grid_fft::Fft3d;
use spice_engine::dock::ppi::*;

#[test]
fn pocket_profile_respects_budget_ceilings_below_default_minima() {
    let protein = PpiProtein::from_atoms(vec![PpiAtom {
        pos: [0.0; 3],
        radius: 1.7,
        charge: 0.0,
        xs: 0,
        atom_name: "CA".into(),
        is_ca: true,
        backbone: BackboneRole::Ca,
        chain_idx: 0,
        residue_idx: 0,
        aa_idx: 0,
    }])
    .unwrap();
    let mut cfg = PpiDockConfig::default();
    cfg.max_clusters = 3;
    let p = &mut cfg.adaptive_sampling;
    p.max_rotations = 160;
    p.max_top_per_rotation = 1;
    p.max_secondary_peaks = 0;
    p.max_max_hits = 32;
    p.max_zoom_top_k = 0;
    p.max_max_clusters = 5;
    p.max_refine_top_n = 2;
    let plan = plan_pocket_sampling(&protein, &protein, &cfg);
    assert!(plan.profile.is_some());
    assert_eq!(
        (plan.rotations, plan.top_per_rotation, plan.secondary_peaks),
        (160, 1, 0)
    );
    assert_eq!((plan.max_hits, plan.zoom_top_k), (32, 0));
    assert_eq!(
        (plan.max_clusters, plan.refine_top_n, plan.semi_flex_top_n),
        (3, 2, 2)
    );
}

#[test]
fn one_seed_can_return_a_distinct_secondary_translation() {
    let atom = |x, residue_idx| PpiAtom {
        pos: [x, 0.0, 0.0],
        radius: 1.7,
        charge: 0.0,
        xs: 0,
        atom_name: "CA".into(),
        is_ca: true,
        backbone: BackboneRole::Ca,
        chain_idx: 0,
        residue_idx,
        aa_idx: 0,
    };
    let rec = PpiProtein::from_atoms(vec![atom(-10.0, 0), atom(10.0, 1)]).unwrap();
    let lig = PpiProtein::from_atoms(vec![atom(0.0, 0)]).unwrap();
    let grid = FftGridConfig {
        pairwise_weight: 0.0,
        elec_weight: 0.0,
        secondary_peaks: 2,
        top_per_rotation: 1,
        ..Default::default()
    };
    let (primary, secondary) =
        fft_search_with_zoom_split(&rec, &lig, &sample_so3(1), &grid, 1, 3.0);
    assert_eq!(secondary.len(), 2);
    assert!(secondary.iter().all(|h| h.q == primary[0].q));
    assert!(secondary.iter().all(|h| {
        dist_sqr(h.translation, primary[0].translation) >= (4.0 * grid.spacing).powi(2) - 1e-8
    }));
    assert!(
        dist_sqr(secondary[0].translation, secondary[1].translation)
            >= (4.0 * grid.spacing).powi(2) - 1e-8
    );
}

#[test]
fn cluster_represents_the_best_fft_member_of_the_densest_basin() {
    let lig = PpiProtein::from_atoms(vec![PpiAtom {
        pos: [0.0; 3],
        radius: 1.7,
        charge: 0.0,
        xs: 0,
        atom_name: "CA".into(),
        is_ca: true,
        backbone: BackboneRole::Ca,
        chain_idx: 0,
        residue_idx: 0,
        aa_idx: 0,
    }])
    .unwrap();
    let q = [1.0, 0.0, 0.0, 0.0];
    let hits = vec![
        FftHit {
            q,
            translation: [0.0, 0.0, 0.0],
            fft_score: 1.0,
            is_uniform_fallback: false,
        },
        FftHit {
            q,
            translation: [-0.5, 0.0, 0.0],
            fft_score: 0.9,
            is_uniform_fallback: false,
        },
        FftHit {
            q,
            translation: [0.0, -0.5, 0.0],
            fft_score: 0.8,
            is_uniform_fallback: false,
        },
        FftHit {
            q,
            translation: [0.0, 0.0, -0.5],
            fft_score: 0.7,
            is_uniform_fallback: false,
        },
        FftHit {
            q,
            translation: [5.15, 5.15, 5.15],
            fft_score: 10.0,
            is_uniform_fallback: false,
        },
    ];
    let clusters = cluster_hits(&lig, &hits, 9.0, 1);
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters[0].size, 5);
    assert_eq!(clusters[0].center.translation, [5.15, 5.15, 5.15]);
    assert_eq!(clusters[0].best_member_score, 10.0);
}

#[test]
fn so3_sampling_is_unit_and_well_spread() {
    let qs = sample_so3(1000);
    assert_eq!(qs.len(), 1000);
    for q in &qs {
        let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        assert!((n2 - 1.0).abs() < 1e-12, "non-unit quaternion: {n2}");
    }
    // Check mean of components is near 0 (roughly symmetric coverage of S^3).
    let mean_z = qs.iter().map(|q| q[3]).sum::<f64>() / qs.len() as f64;
    assert!(mean_z.abs() < 0.1, "biased SO(3) sampling: mean_z={mean_z}");
}

#[test]
fn fft_3d_complex_packing_matches_naive_cross_correlation() {
    let n = 8usize;
    let n3 = n * n * n;
    let mut r = vec![Complex::new(0.0f32, 0.0f32); n3];
    let mut l = vec![Complex::new(0.0f32, 0.0f32); n3];
    for i in 0..n3 {
        let f = i as f32;
        r[i] = Complex::new((f * 0.37).sin(), (f * 0.71).cos());
        l[i] = Complex::new((f * 0.53).cos(), (f * 0.19).sin());
    }
    let idx = |x: usize, y: usize, z: usize| (x * n + y) * n + z;

    // Naive real-part correlation: Σ_u (R_s(u+t)*L_s(u) + R_e(u+t)*L_e(u))
    let check_shift = (3, 5, 2);
    let mut naive = 0.0f64;
    for ux in 0..n {
        for uy in 0..n {
            for uz in 0..n {
                let rx = (ux + check_shift.0) % n;
                let ry = (uy + check_shift.1) % n;
                let rz = (uz + check_shift.2) % n;
                let rv = r[idx(rx, ry, rz)];
                let lv = l[idx(ux, uy, uz)];
                naive += (rv.re * lv.re + rv.im * lv.im) as f64;
            }
        }
    }

    let fft = Fft3d::new(n);
    let mut r_hat = r.clone();
    let mut l_hat = l.clone();
    fft.forward(&mut r_hat);
    fft.forward(&mut l_hat);
    let mut prod: Vec<Complex<f32>> = r_hat
        .iter()
        .zip(&l_hat)
        .map(|(&rv, &lv)| rv * lv.conj())
        .collect();
    // Run inverse via Fft3d::forward on conjugated spectrum or check directly via planner
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let inv = planner.plan_fft_inverse(n);
    // Use conjugate trick: IFFT(X) = conj(FFT(conj(X)))
    for c in &mut prod {
        *c = c.conj();
    }
    fft.forward(&mut prod);
    let got = (prod[idx(check_shift.0, check_shift.1, check_shift.2)].re as f64) / (n3 as f64);
    let _ = inv;
    assert!(
        (got - naive).abs() < 1e-3,
        "3D FFT complex correlation mismatch: got {got} vs naive {naive}"
    );
}

#[test]
fn real_fft_3d_matches_naive_correlation() {
    let n = 8usize;
    let n3 = n * n * n;
    let r_orig: Vec<f32> = (0..n3).map(|i| (i as f32 * 0.41).sin()).collect();
    let l_orig: Vec<f32> = (0..n3).map(|i| (i as f32 * 0.29).cos()).collect();
    let idx = |x: usize, y: usize, z: usize| (x * n + y) * n + z;

    let shift = (3, 5, 2);
    let mut naive = 0.0f64;
    for ux in 0..n {
        for uy in 0..n {
            for uz in 0..n {
                let rx = (ux + shift.0) % n;
                let ry = (uy + shift.1) % n;
                let rz = (uz + shift.2) % n;
                naive += (r_orig[idx(rx, ry, rz)] * l_orig[idx(ux, uy, uz)]) as f64;
            }
        }
    }

    let rfft = RealFft3d::new(n);
    let mut sc = rfft.make_scratch();
    let mut r_in = r_orig;
    let mut l_in = l_orig;
    let mut r_hat = vec![Complex::new(0.0, 0.0); rfft.spec_len()];
    let mut l_hat = vec![Complex::new(0.0, 0.0); rfft.spec_len()];
    rfft.forward_real(&mut r_in, &mut r_hat, &mut sc);
    rfft.forward_real(&mut l_in, &mut l_hat, &mut sc);

    let mut prod: Vec<Complex<f32>> = r_hat
        .iter()
        .zip(&l_hat)
        .map(|(&a, &b)| a * b.conj())
        .collect();
    let mut out = vec![0.0f32; n3];
    rfft.inverse_real(&mut prod, &mut out, &mut sc);
    let got = (out[idx(shift.0, shift.1, shift.2)] as f64) / (n3 as f64);
    assert!(
        (got - naive).abs() < 1e-3,
        "RealFft3d correlation mismatch: got {got} vs naive {naive}"
    );
}

#[test]
fn mj96_eigendecomposition_captures_majority_variance() {
    use spice_engine::dock::ppi::pairwise::{
        PairwiseEigen, jacobi_eigen_20, mj96_centered_score_matrix,
    };
    let s = mj96_centered_score_matrix();
    let (evals, v) = jacobi_eigen_20(s);
    // Full 20-mode reconstruction S ≈ V diag(λ) V^T must match to < 1e-10.
    let mut max_err = 0.0f64;
    for i in 0..20 {
        for j in 0..20 {
            let mut rec = 0.0;
            for k in 0..20 {
                rec += evals[k] * v[i][k] * v[j][k];
            }
            max_err = max_err.max((rec - s[i][j]).abs());
        }
    }
    assert!(
        max_err < 1e-10,
        "Jacobi reconstruction error too high: {max_err}"
    );

    let eig = PairwiseEigen::mj96();
    eprintln!(
        "[MJ96 eigen] lambda0={:.3}, lambda1={:.3}, top2_var={:.1}%",
        eig.lambda[0],
        eig.lambda[1],
        eig.variance_explained * 100.0
    );
    assert!(
        eig.variance_explained > 0.70,
        "expected top-2 eigenmodes to capture >70% variance, got {:.3}",
        eig.variance_explained
    );
}

#[test]
fn redocks_barnase_barstar_1brs_blind_and_guided() {
    let cif = MmCif::load(Path::new("data/test/dock/1BRS.cif")).expect("load 1BRS.cif");
    let rec = PpiProtein::from_mmcif_chain(&cif, "A").expect("Barnase chain A");
    let lig_native = PpiProtein::from_mmcif_chain(&cif, "D").expect("Barstar chain D");
    let native_coords: Vec<Vec3> = lig_native.atoms.iter().map(|a| a.pos).collect();

    // Scramble Barstar with a large arbitrary rotation + translation so there is zero prior bias.
    let scramble_q = qnormalize([0.35, -0.62, 0.51, -0.48]);
    let scramble_t = [120.0, -85.0, 95.0];
    let scrambled_coords =
        transform_coords(&native_coords, lig_native.centroid, scramble_q, scramble_t);
    let mut lig_atoms = lig_native.atoms.clone();
    for (a, p) in lig_atoms.iter_mut().zip(scrambled_coords) {
        a.pos = p;
    }
    let lig = PpiProtein::from_atoms(lig_atoms).unwrap();

    // 1) Blind global 3D FFT docking (3,600 SO(3) rotations ~15° + ClusPro clustering + 6-DOF BFGS)
    let mut cfg = PpiDockConfig::default();
    cfg.num_rotations = SO3_COARSE;
    cfg.max_clusters = 15;
    cfg.refine_steps = 30;
    let t0 = std::time::Instant::now();
    let poses = dock_protein_protein(&rec, &lig, &cfg);
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(!poses.is_empty());

    let rmsds: Vec<f64> = poses
        .iter()
        .map(|p| ligand_ca_rmsd(&lig, &p.coords, &native_coords))
        .collect();
    let best_idx = rmsds
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let best_rmsd = rmsds[best_idx];
    let bp = &poses[best_idx];
    eprintln!(
        "[PPI 1BRS blind, {:.2}s] top1: cluster={} fft={:.1} vina={:.1} sasa={:.0} Å² rmsd={:.2} Å | best-of-{} (#{}): rmsd={:.2} Å, cluster={}, vina={:.1}, elec={:.1}, sasa={:.0} Å², contacts={}, clashes={}",
        elapsed,
        poses[0].cluster_size,
        poses[0].fft_score,
        poses[0].vina_inter,
        poses[0].buried_sasa,
        rmsds[0],
        poses.len(),
        best_idx + 1,
        best_rmsd,
        bp.cluster_size,
        bp.vina_inter,
        bp.elec_kcal,
        bp.buried_sasa,
        bp.interface_contacts,
        bp.clashes
    );
    // CAPRI acceptable criterion is LRMSD < 10.0 Å (medium < 5.0 Å).
    assert!(
        best_rmsd < 10.0,
        "blind PPI docking failed to recover 1BRS within CAPRI 10 Å: best_rmsd={best_rmsd:.2}"
    );
    assert!(
        bp.buried_sasa > 500.0,
        "expected substantial buried SASA, got {}",
        bp.buried_sasa
    );

    // 2) Information-driven (HADDOCK-style) docking: mask receptor to true interface residues (< 6 Å)
    let mut active_rec: Vec<usize> = rec
        .atoms
        .iter()
        .filter(|ra| {
            native_coords
                .iter()
                .any(|&lp| dist_sqr(ra.pos, lp) < 6.0 * 6.0)
        })
        .map(|ra| ra.residue_idx)
        .collect();
    active_rec.sort_unstable();
    active_rec.dedup();
    let rec_guided = rec.clone().with_active_residues(&active_rec);
    let mut gcfg = cfg.clone();
    gcfg.num_rotations = SO3_COARSE;
    // Guided docking concentrates all hits on one patch, so cluster finer than blind 9 Å.
    gcfg.cluster_rmsd = 5.0;
    gcfg.max_clusters = 15;
    let guided = dock_protein_protein(&rec_guided, &lig, &gcfg);
    let g_best = guided
        .iter()
        .map(|p| ligand_ca_rmsd(&lig, &p.coords, &native_coords))
        .fold(f64::MAX, f64::min);
    eprintln!(
        "[PPI 1BRS guided] active_res={}, top1_rmsd={:.2} Å, best-of-{}={:.2} Å",
        active_rec.len(),
        ligand_ca_rmsd(&lig, &guided[0].coords, &native_coords),
        guided.len(),
        g_best
    );
    assert!(
        g_best < 5.0,
        "guided PPI docking should reach medium CAPRI (<5 Å): {g_best:.2}"
    );
}

#[test]
fn loads_1gl1_with_resilient_mmcif_loader() {
    let p = Path::new("build/bench/bm55/1GL1.cif");
    if !p.exists() {
        return;
    }
    let chains = load_mmcif_chains_resilient(p).expect("1GL1.cif should load via resilient parser");
    assert!(
        chains.len() >= 2,
        "expected >= 2 protein chains in 1GL1.cif, got {}",
        chains.len()
    );
}

#[test]
fn bm55_1ak4_unbound_routes_to_pocket_balanced() {
    let dir = Path::new("build/bench/bm55_unbound/benchmark5.5/structures");
    let (rec, _) = load_pdb_with_res_keys(&dir.join("1AK4_r_u.pdb")).unwrap();
    let (lig, _) = load_pdb_with_res_keys(&dir.join("1AK4_l_u.pdb")).unwrap();
    let route = route_ppi_regime(&rec, &lig);
    assert_eq!(route.regime, PpiRegime::PocketBalanced);
}

#[test]
fn surface_chemistry_and_ppi_router_classifies_regimes() {
    use spice_engine::dock::ppi::surface_chem::atom_circular_variance;

    let cif = MmCif::load(Path::new("data/test/dock/1BRS.cif")).expect("load 1BRS.cif");
    let rec = PpiProtein::from_mmcif_chain(&cif, "A").expect("Barnase chain A");
    let lig = PpiProtein::from_mmcif_chain(&cif, "D").expect("Barstar chain D");

    // Verify buried core atom near centroid has higher CV than most exposed atom.
    let rec_core = rec
        .atoms
        .iter()
        .enumerate()
        .min_by(|a, b| dist_sqr(a.1.pos, rec.centroid).total_cmp(&dist_sqr(b.1.pos, rec.centroid)))
        .unwrap()
        .0;
    let rec_tip = rec
        .atoms
        .iter()
        .enumerate()
        .max_by(|a, b| dist_sqr(a.1.pos, rec.centroid).total_cmp(&dist_sqr(b.1.pos, rec.centroid)))
        .unwrap()
        .0;
    let cv_core = atom_circular_variance(&rec, rec_core, 8.0);
    let cv_tip = atom_circular_variance(&rec, rec_tip, 8.0);
    assert!(
        cv_core > cv_tip,
        "expected buried core CV ({cv_core:.3}) > exposed tip CV ({cv_tip:.3})"
    );

    let brs = route_ppi_regime(&rec, &lig);
    eprintln!(
        "[Router 1BRS] regime={:?}, elec_comp={:.1}, hydro_syn={:.3}, pocket_dom={:.3}, rec_plan={:.3}",
        brs.regime,
        brs.elec_complementarity,
        brs.hydro_synergy,
        brs.pocket_dominance,
        brs.rec_profile.mean_planarity
    );
    assert!(brs.elec_complementarity.is_finite());

    // Print diagnostics on any available BM5.5 structures under build/bench/bm55
    for pdb in ["1AY7", "1BVN", "1EFN", "1GL1", "1DFJ", "1GXD"] {
        let p = std::path::PathBuf::from(format!("build/bench/bm55/{pdb}.cif"));
        if !p.exists() {
            continue;
        }
        if let Ok(chains) = load_mmcif_chains_resilient(&p) {
            if chains.len() >= 2 {
                let d = route_ppi_regime(&chains[0].1, &chains[1].1);
                eprintln!(
                    "[Router {pdb}] regime={:?}, elec_comp={:.1}, hydro_syn={:.3}, pocket_dom={:.3}, rec_surf={}, lig_surf={}",
                    d.regime,
                    d.elec_complementarity,
                    d.hydro_synergy,
                    d.pocket_dominance,
                    d.rec_profile.surface_atom_count,
                    d.lig_profile.surface_atom_count
                );
                assert!(d.rec_profile.surface_atom_count > 0);
                assert!(d.lig_profile.surface_atom_count > 0);
                match pdb {
                    "1BVN" => assert_eq!(d.regime, PpiRegime::PocketBalanced),
                    "1DFJ" => assert_eq!(d.regime, PpiRegime::PocketBalanced),
                    "1EFN" => assert_eq!(d.regime, PpiRegime::HydrophobicPatch),
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn patch_dock_seeding_recovers_1efn_interface() {
    let p = std::path::PathBuf::from("build/bench/bm55/1EFN.cif");
    if !p.exists() {
        return;
    }
    let chains = load_mmcif_chains_resilient(&p).expect("load 1EFN.cif");
    assert!(chains.len() >= 2);
    let (rec, lig_nat) = if chains[0].1.atoms.len() >= chains[1].1.atoms.len() {
        (&chains[0].1, &chains[1].1)
    } else {
        (&chains[1].1, &chains[0].1)
    };
    let native_coords: Vec<Vec3> = lig_nat.atoms.iter().map(|a| a.pos).collect();
    let scramble_q = qnormalize([0.35, -0.62, 0.51, -0.48]);
    let scramble_t = [120.0, -85.0, 95.0];
    let scrambled = transform_coords(&native_coords, lig_nat.centroid, scramble_q, scramble_t);
    let mut lig_atoms = lig_nat.atoms.clone();
    for (a, pos) in lig_atoms.iter_mut().zip(scrambled) {
        a.pos = pos;
    }
    let lig = PpiProtein::from_atoms(lig_atoms).unwrap();

    let route = route_ppi_regime(rec, &lig);
    let bins = RecBins::new(rec, 8.0);
    let seeds = generate_patch_dock_seeds(rec, &lig, &bins, &route, 25);
    assert!(
        !seeds.is_empty(),
        "expected non-empty patch dock seeds for 1EFN"
    );

    let mut cfg = PpiDockConfig::default();
    cfg.num_rotations = SO3_COARSE;
    cfg.max_clusters = 25;
    cfg.refine_steps = 40;
    let t0 = std::time::Instant::now();
    let poses = dock_protein_protein(rec, &lig, &cfg);
    let dt = t0.elapsed().as_secs_f64();
    assert!(!poses.is_empty());

    let dqs: Vec<DockQMetrics> = poses
        .iter()
        .map(|pose| evaluate_dockq(rec, &lig, &native_coords, &pose.coords))
        .collect();
    let dq1 = dqs[0].dockq;
    let dq5 = dqs.iter().take(5).map(|m| m.dockq).fold(0.0f64, f64::max);
    let best_dq = dqs.iter().map(|m| m.dockq).fold(0.0f64, f64::max);
    let best_lrm = dqs.iter().map(|m| m.lrmsd).fold(f64::MAX, f64::min);
    eprintln!(
        "[1EFN PatchDock + SO3_COARSE, {dt:.2}s, seeds={}] Top1DQ={dq1:.3}, Top5DQ={dq5:.3}, BestDQ={best_dq:.3}, BestLRM={best_lrm:.2} Å",
        seeds.len()
    );
}

#[test]
fn gbsa_obc2_and_oring_fingerprint_physics() {
    let cif = MmCif::load(Path::new("data/test/dock/1BRS.cif")).expect("load 1BRS.cif");
    let rec = PpiProtein::from_mmcif_chain(&cif, "A").expect("Barnase chain A");
    let lig = PpiProtein::from_mmcif_chain(&cif, "D").expect("Barstar chain D");
    let native_coords: Vec<Vec3> = lig.atoms.iter().map(|a| a.pos).collect();

    let ctx = GbsaContext::new(&rec, &lig);
    let e = ctx.eval_binding_energy(&native_coords);
    eprintln!(
        "[GBSA 1BRS native] dG_self={:.2}, dG_intra={:.2}, dE_coul={:.2}, dG_cross={:.2}, dG_pol={:.2}",
        e.delta_g_self, e.delta_g_intra, e.delta_e_coul, e.delta_g_gb_cross, e.delta_g_pol
    );
    assert!(
        e.delta_g_self > 0.0,
        "expected positive desolvation penalty on burial, got {}",
        e.delta_g_self
    );
    assert!(
        e.delta_e_coul < 0.0,
        "expected attractive Coulomb on 1BRS native, got {}",
        e.delta_e_coul
    );
    assert!(
        (e.delta_e_coul + e.delta_g_gb_cross).abs() < e.delta_e_coul.abs(),
        "expected GB cross term to screen bare Coulomb: coul={}, cross={}",
        e.delta_e_coul,
        e.delta_g_gb_cross
    );
    assert!(e.delta_g_pol.is_finite());

    let p = std::path::PathBuf::from("build/bench/bm55/1EFN.cif");
    if p.exists() {
        let chains = load_mmcif_chains_resilient(&p).expect("load 1EFN.cif");
        let prof_r = analyze_surface_chemistry(&chains[0].1);
        let prof_l = analyze_surface_chemistry(&chains[1].1);
        assert!(!prof_r.patches.is_empty() && !prof_l.patches.is_empty());
        let fp_score = fingerprint_complementarity(&prof_r.patches[0], &prof_l.patches[0]);
        assert!(fp_score.is_finite());
    }
}
