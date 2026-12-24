use std::f64::consts::PI;
use std::path::Path;

use bio_files::MmCif;
use lin_alg::f32::Vec3;
use spice_engine::engine::md_core::ComputationDevice;
use spice_engine::engine::md_core::SimBox;
use spice_engine::engine::md_core::alchemical::{
    AlchemicalLegConfig, BoreschAnchors, BoreschRestraint, KB_KCAL_MOL_K, LambdaWindow,
    V0_ANGSTROM3, combine_abfe_cycle, free_energy_bar, free_energy_fep_backward,
    free_energy_fep_forward, free_energy_mbar_kcal, free_energy_ti, run_decoupling_leg,
    run_restraint_leg, statistical_inefficiency,
};
use spice_engine::env::EnvParams;
use spice_engine::forcefield::parameters::FfParamSet;
use spice_engine::{BuildOptions, build_system};

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

#[test]
fn harmonic_oscillator_fep_bar_mbar_ti_exact() {
    let temp_k = 298.15;
    let kbt = KB_KCAL_MOL_K * temp_k;
    let ks = [1.0, 2.0, 4.0];
    let n_per_state = 4000usize;
    let mut rng = Lcg(0x1234_5678_9abc_def0);

    let mut samples: Vec<Vec<f64>> = Vec::new();
    for &k in &ks {
        let sigma = (kbt / k).sqrt();
        let xs: Vec<f64> = (0..n_per_state)
            .map(|_| sigma * rng.next_normal())
            .collect();
        samples.push(xs);
    }

    // 1. Pairwise FEP & BAR between state 0 (k=1) and state 1 (k=2).
    let exact_01 = 0.5 * kbt * (ks[1] / ks[0]).ln();
    let wf_01: Vec<f64> = samples[0]
        .iter()
        .map(|&x| 0.5 * (ks[1] - ks[0]) * x * x)
        .collect();
    let wr_10: Vec<f64> = samples[1]
        .iter()
        .map(|&x| 0.5 * (ks[0] - ks[1]) * x * x)
        .collect();

    let fep_fwd = free_energy_fep_forward(&wf_01, temp_k).unwrap();
    let fep_bwd = free_energy_fep_backward(&wr_10, temp_k).unwrap();
    let bar = free_energy_bar(&wf_01, &wr_10, temp_k).unwrap();

    assert!(
        (fep_fwd.free_energy - exact_01).abs() < 0.025,
        "FEP fwd {} vs exact {}",
        fep_fwd.free_energy,
        exact_01
    );
    assert!(
        (fep_bwd.free_energy - exact_01).abs() < 0.025,
        "FEP bwd {} vs exact {}",
        fep_bwd.free_energy,
        exact_01
    );
    assert!(
        (bar.free_energy - exact_01).abs() < 0.015,
        "BAR {} vs exact {}",
        bar.free_energy,
        exact_01
    );
    assert!(bar.converged);

    // 2. K=2 MBAR must match BAR to < 1e-6 for both free energy and standard error.
    let mut e2 = vec![Vec::with_capacity(2 * n_per_state); 2];
    for &x in samples[0].iter().chain(samples[1].iter()) {
        e2[0].push(0.5 * ks[0] * x * x);
        e2[1].push(0.5 * ks[1] * x * x);
    }
    let mbar2 = free_energy_mbar_kcal(&e2, &[n_per_state, n_per_state], temp_k).unwrap();
    assert!(mbar2.converged);
    assert!(
        (mbar2.delta_f - bar.free_energy).abs() < 1e-6,
        "MBAR(K=2) {} vs BAR {}",
        mbar2.delta_f,
        bar.free_energy
    );
    assert!(
        (mbar2.delta_f_err - bar.standard_error).abs() < 1e-6,
        "MBAR(K=2) err {} vs BAR err {}",
        mbar2.delta_f_err,
        bar.standard_error
    );

    // 3. K=3 MBAR across states 0, 1, 2 + overlap matrix row-stochastic check.
    let exact_02 = 0.5 * kbt * (ks[2] / ks[0]).ln();
    let mut e3 = vec![Vec::with_capacity(3 * n_per_state); 3];
    for &x in samples[0]
        .iter()
        .chain(samples[1].iter())
        .chain(samples[2].iter())
    {
        for (s_idx, &k) in ks.iter().enumerate() {
            e3[s_idx].push(0.5 * k * x * x);
        }
    }
    let mbar3 = free_energy_mbar_kcal(&e3, &[n_per_state; 3], temp_k).unwrap();
    assert!(mbar3.converged);
    assert!(
        (mbar3.delta_f - exact_02).abs() < 0.02,
        "MBAR(K=3) {} vs exact {}",
        mbar3.delta_f,
        exact_02
    );
    assert!(mbar3.min_adjacent_overlap > 0.3);
    for row in &mbar3.overlap_matrix {
        let s: f64 = row.iter().sum();
        assert!((s - 1.0).abs() < 1e-8, "overlap row sum {s} != 1.0");
    }

    // 4. TI check using dH/dk = 0.5 * x^2 integrated from k=1 to k=4 via 5 windows.
    let ti_windows: Vec<LambdaWindow> = (0..=4)
        .map(|i| {
            let lam = i as f64 / 4.0;
            let k = 1.0 + 3.0 * lam;
            let mean_dh_dl = 3.0 * 0.5 * (kbt / k);
            LambdaWindow {
                lambda: lam,
                mean_dh_dl,
                sem_dh_dl: 0.0,
            }
        })
        .collect();
    let ti_val = free_energy_ti(&ti_windows).unwrap();
    assert!(
        (ti_val - exact_02).abs() < 0.03,
        "TI {ti_val} vs exact {exact_02}"
    );
}

#[test]
fn chodera_ar1_statistical_inefficiency_matches_theory() {
    let rho = 0.7f64;
    let exact_g = (1.0 + rho) / (1.0 - rho);
    let mut rng = Lcg(0xdead_beef_cafe_babe);
    let n = 20_000usize;
    let mut x = Vec::with_capacity(n);
    let mut cur = rng.next_normal();
    let noise_scale = (1.0 - rho * rho).sqrt();
    for _ in 0..n {
        cur = rho * cur + noise_scale * rng.next_normal();
        x.push(cur);
    }
    let g = statistical_inefficiency(&x);
    let rel_err = (g - exact_g).abs() / exact_g;
    assert!(
        rel_err < 0.15,
        "Chodera statistical inefficiency g={g:.3} vs exact={exact_g:.3} (rel_err={rel_err:.3})"
    );
}

#[test]
fn boresch_forces_match_finite_difference_and_eq32() {
    let cell = SimBox::new(Vec3::new_zero(), Vec3::new(100.0, 100.0, 100.0));
    let anchors = BoreschAnchors {
        r1: 0,
        r2: 1,
        r3: 2,
        l1: 3,
        l2: 4,
        l3: 5,
    };

    // Equilibrium positions (well-conditioned non-collinear angles)
    let eq_pos = vec![
        Vec3::new(0.0, 0.0, 0.0),  // r1
        Vec3::new(0.0, 1.5, 0.2),  // r2
        Vec3::new(-1.3, 1.8, 0.9), // r3
        Vec3::new(5.0, 0.4, 0.2),  // l1
        Vec3::new(5.2, 0.6, 1.7),  // l2
        Vec3::new(6.5, 1.4, 2.0),  // l3
    ];
    let rest = BoreschRestraint::from_positions(anchors, &eq_pos, &cell, 10.0, 10.0).unwrap();

    // Verify analytical Eq. 32 against direct hand calculation.
    let temp_k = 298.15;
    let kbt = KB_KCAL_MOL_K * temp_k;
    let pre = (8.0 * PI * PI * V0_ANGSTROM3)
        / (rest.r0 * rest.r0 * rest.theta_a0.sin() * rest.theta_b0.sin());
    let k_prod =
        rest.k_r * rest.k_theta_a * rest.k_theta_b * rest.k_phi_a * rest.k_phi_b * rest.k_phi_c;
    let expected_dg = -kbt * (pre * k_prod.sqrt() / (2.0 * PI * kbt).powi(3)).ln();
    let got_dg = rest.analytical_correction_off(temp_k).unwrap();
    assert!((got_dg - expected_dg).abs() < 1e-10);

    // Perturbed geometry (including near-pi dihedral wrap) for finite-difference gradient check.
    let pos = vec![
        Vec3::new(0.15, -0.2, 0.1),
        Vec3::new(-1.4, 0.35, -0.15),
        Vec3::new(-2.6, 1.1, 0.5),
        Vec3::new(5.3, 0.7, -0.1),
        Vec3::new(6.4, 1.9, 0.7),
        Vec3::new(7.2, 0.9, 2.1),
    ];
    let (e0, forces) = rest.energy_and_forces(&pos, &cell);
    assert!(e0 > 0.0);

    let h = 2e-3_f32;
    let mut max_err = 0.0_f64;
    for &(atom_idx, f_analytic) in &forces {
        for axis in 0..3 {
            let mut p_plus = pos.clone();
            let mut p_minus = pos.clone();
            match axis {
                0 => {
                    p_plus[atom_idx].x += h;
                    p_minus[atom_idx].x -= h;
                }
                1 => {
                    p_plus[atom_idx].y += h;
                    p_minus[atom_idx].y -= h;
                }
                _ => {
                    p_plus[atom_idx].z += h;
                    p_minus[atom_idx].z -= h;
                }
            }
            let (ep, _) = rest.energy_and_forces(&p_plus, &cell);
            let (em, _) = rest.energy_and_forces(&p_minus, &cell);
            let f_fd = -(ep - em) / (2.0 * h as f64);
            let fa = match axis {
                0 => f_analytic.x as f64,
                1 => f_analytic.y as f64,
                _ => f_analytic.z as f64,
            };
            max_err = max_err.max((fa - f_fd).abs());
        }
    }
    assert!(
        max_err < 1e-2,
        "Boresch analytic force vs FD max error {max_err} too high"
    );
}

#[test]
fn end_to_end_mdstate_decoupling_and_restraint_smoke() {
    let dev = ComputationDevice::Cpu;
    let params = FfParamSet::new_amber().expect("load Amber parameters");
    let protein = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("load 2LYZ");
    let opts = BuildOptions {
        env: EnvParams::new(7.0, 298.15, 0.0, 0.15),
        equil: None,
        ..Default::default()
    };
    let mut engine = build_system(&dev, &params, protein, &opts).expect("build engine");

    let cfg = AlchemicalLegConfig {
        lambdas: vec![0.0, 0.5, 1.0],
        equil_steps: 2,
        prod_steps: 4,
        sample_interval: 2,
        dt_ps: 0.001,
        temp_k: 298.15,
    };

    let dec =
        run_decoupling_leg(&mut engine.state, &engine.dev, 0, &cfg).expect("decoupling leg smoke");
    assert!(dec.ti.free_energy.is_finite());
    assert!(dec.bar_total.is_finite());
    assert!(dec.mbar.delta_f.is_finite());
    assert!(dec.mbar.min_adjacent_overlap.is_finite());

    // Build a Boresch restraint using 6 protein heavy atoms and run a short restraint leg.
    let anchors = BoreschAnchors {
        r1: 0,
        r2: 1,
        r3: 2,
        l1: 10,
        l2: 11,
        l3: 12,
    };
    let pos: Vec<Vec3> = engine.state.atoms.iter().map(|a| a.posit).collect();
    if let Ok(rest) = BoreschRestraint::from_positions(anchors, &pos, &engine.state.cell, 5.0, 5.0)
    {
        let rleg = run_restraint_leg(&mut engine.state, &engine.dev, 0, &rest, &cfg)
            .expect("restraint leg smoke");
        let off = rest.analytical_correction_off(298.15).unwrap();
        let abfe = combine_abfe_cycle(&dec, &dec, &rleg, off);
        assert!(abfe.dg_bind_mbar.is_finite());
        assert!(abfe.dg_bind_ti.is_finite());
        assert!(abfe.dg_bind_bar.is_finite());
    }
}
