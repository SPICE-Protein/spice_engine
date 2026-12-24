//! Detailed MD step benchmark.
//!
//! Run with:
//!   cargo test --release --test benchmark_md -- --nocapture
//!
//! This intentionally separates build/solvent initialization from production
//! steps. It reports per-step wall time and the engine's accumulated internal
//! phase counters.

use std::path::Path;
use std::time::Instant;

use bio_files::MmCif;
use spice_engine::engine::md_core::ComputationDevice;
use spice_engine::engine::md_core::params::FfParamSet;
use spice_engine::{BuildOptions, MdProfilerArgs, build_system, run_md_profiler_engine};

/// Detailed production-step profile. The implementation lives in
/// `spice_engine::profiler::md` and is also available as the `profiler md`
/// command in the TUI / REPL / `.secs` / headless CLI:
/// `spice-engine --headless --cmd 'open data/test/2LYZ.cif; profiler md'`.
#[test]
fn benchmark_production_steps_detailed() {
    let dev = ComputationDevice::Cpu;
    let params = FfParamSet::new_amber().expect("load Amber parameters");
    let protein = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("load 2LYZ");

    let build_start = Instant::now();
    let mut opts = BuildOptions::default();
    // Measurement-only override for skin A/B at production step counts.
    if let Ok(s) = std::env::var("BENCH_NEIGHBOR_SKIN") {
        opts.neighbor_skin = s.parse().expect("BENCH_NEIGHBOR_SKIN must be a float");
    }
    let mut engine = build_system(&dev, &params, protein, &opts).expect("build engine");
    let build_ms = build_start.elapsed().as_secs_f64() * 1_000.0;

    // 10 warm-up (excluded) + 100 measured steps, re-seeding velocities at
    // 310 K between the two, exactly as the original benchmark did.
    let args = MdProfilerArgs {
        steps: 100,
        warmup: 10,
        temp_k: 310.0,
        no_sweep: true,
        ..Default::default()
    };
    let mut report = run_md_profiler_engine(&mut engine, &args);
    report.build_ms = build_ms;
    assert!(
        report.crashed.is_none(),
        "profiler crashed: {:?}",
        report.crashed
    );
    assert_eq!(report.steps, 100);
    for line in report.to_lines() {
        println!("{line}");
    }
    assert_eq!(report.virial_nonfinite_steps, 0);
}

/// Neighbor skin trade-off sweep. Run with:
/// `cargo test --release --test benchmark_md benchmark_neighbor_skin_sweep -- --ignored --nocapture`
#[test]
#[ignore = "expensive solvated neighbor skin sweep"]
fn benchmark_neighbor_skin_sweep() {
    let dev = ComputationDevice::Cpu;
    let params = FfParamSet::new_amber().expect("load Amber parameters");
    let protein = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("load 2LYZ");
    for skin in [1.0_f32, 2.0, 3.0, 4.0] {
        let mut opts = BuildOptions::default();
        opts.neighbor_skin = skin;
        let mut engine = build_system(&dev, &params, protein.clone(), &opts)
            .unwrap_or_else(|e| panic!("build failed for skin={skin}: {e}"));
        for _ in 0..3 {
            assert!(!engine.step(None).crashed);
        }
        engine.state.computation_time = Default::default();
        let start = Instant::now();
        for _ in 0..20 {
            assert!(!engine.step(None).crashed);
        }
        let wall_ms = start.elapsed().as_secs_f64() * 1_000.0 / 20.0;
        let phase = engine
            .state
            .computation_time
            .time_per_step(20)
            .expect("phase timing");
        println!(
            "skin_A={skin:.2} wall_mean_ms={wall_ms:.3} neighbor_all_us={} rebuild_us={} rebuild_count={}",
            phase.neighbor_all,
            phase.neighbor_rebuild,
            engine.state.computation_time.neighbor_rebuild_count
        );
    }
}

/// Regression guard for reciprocal-space cache policy. SPME_RATIO is intentionally
/// one in dynamics; this confirms every measured step has fresh PME forces and
/// finite energy/virial instead of silently consuming stale cached forces.
/// Run with: `cargo test --release --test benchmark_md benchmark_pme_cache_regression -- --ignored --nocapture`
/// Compare the optimized CPU nonbonded dispatcher with the scalar reference
/// on identical coordinates. The environment switch is process-global, so this
/// test is intentionally ignored and should be run with one test thread.
/// Run with: `cargo test --release --test benchmark_md nonbonded_reference_vs_optimized -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "expensive reference-vs-optimized force comparison"]
fn nonbonded_reference_vs_optimized() {
    let dev = ComputationDevice::Cpu;
    let params = FfParamSet::new_amber().expect("load Amber parameters");
    let protein = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("load 2LYZ");
    let engine =
        build_system(&dev, &params, protein, &BuildOptions::default()).expect("build engine");

    // SIMD, scalar (including both water batch tails) and water-SIMD streams
    // must partition the pair list exactly once. This is `setup_pairs`'
    // debug_assert, re-checked in release on a real solvated system: it catches
    // dropped or double-counted water pairs when setup and dispatch disagree.
    assert_eq!(
        engine.state.nb_pair_count(),
        engine.state.simd_pair_count()
            + engine.state.scalar_pair_count()
            + engine.state.water_simd_pair_count()
            + engine.state.water_water_simd_pair_count(),
        "nonbonded pair streams must partition cpu_pairs"
    );

    let mut reference = engine.state.clone();
    for a in &mut reference.atoms {
        a.force = lin_alg::f32::Vec3::new_zero();
    }
    for w in &mut reference.water {
        w.o.force = lin_alg::f32::Vec3::new_zero();
        w.m.force = lin_alg::f32::Vec3::new_zero();
        w.h0.force = lin_alg::f32::Vec3::new_zero();
        w.h1.force = lin_alg::f32::Vec3::new_zero();
    }
    reference.potential_energy = 0.0;
    reference.potential_energy_nonbonded = 0.0;
    unsafe { std::env::set_var("SPICE_NONBONDED_REFERENCE", "1") };
    let reference_start = Instant::now();
    reference.apply_nonbonded_forces(&dev);
    let reference_us = reference_start.elapsed().as_micros();
    let reference_forces: Vec<_> = reference.atoms.iter().map(|a| a.force).collect();
    let reference_water: Vec<_> = reference
        .water
        .iter()
        .map(|w| [w.o.force, w.m.force, w.h0.force, w.h1.force])
        .collect();
    let reference_energy = reference.potential_energy_nonbonded;
    let reference_virial = reference.virial_components().1;
    let reference_pressure = f64::NAN;

    let mut optimized = engine.state;
    for a in &mut optimized.atoms {
        a.force = lin_alg::f32::Vec3::new_zero();
    }
    for w in &mut optimized.water {
        w.o.force = lin_alg::f32::Vec3::new_zero();
        w.m.force = lin_alg::f32::Vec3::new_zero();
        w.h0.force = lin_alg::f32::Vec3::new_zero();
        w.h1.force = lin_alg::f32::Vec3::new_zero();
    }
    optimized.potential_energy = 0.0;
    optimized.potential_energy_nonbonded = 0.0;
    unsafe { std::env::remove_var("SPICE_NONBONDED_REFERENCE") };
    let optimized_start = Instant::now();
    optimized.apply_nonbonded_forces(&dev);
    let optimized_us = optimized_start.elapsed().as_micros();
    let optimized_forces: Vec<_> = optimized.atoms.iter().map(|a| a.force).collect();
    let optimized_water: Vec<_> = optimized
        .water
        .iter()
        .map(|w| [w.o.force, w.m.force, w.h0.force, w.h1.force])
        .collect();

    assert_eq!(reference_forces.len(), optimized_forces.len());
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut worst_abs: Option<(String, f32, f32)> = None;
    let mut worst_rel: Option<(String, f32, f32)> = None;
    let mut record = |what: String, x: f32, y: f32| {
        let diff = (x - y).abs();
        if diff > max_abs {
            max_abs = diff;
            worst_abs = Some((what.clone(), x, y));
        }
        let r = diff / x.abs().max(y.abs()).max(1.0);
        if r > max_rel {
            max_rel = r;
            worst_rel = Some((what, x, y));
        }
    };
    for (i, (a, b)) in reference_forces.iter().zip(&optimized_forces).enumerate() {
        for (j, (x, y)) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)].iter().enumerate() {
            record(format!("solute_atom_{i}_axis_{j}"), *x, *y);
        }
    }
    for (i, (wa, wb)) in reference_water.iter().zip(&optimized_water).enumerate() {
        for (site, (a, b)) in wa.iter().zip(wb).enumerate() {
            for (j, (x, y)) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)].iter().enumerate() {
                record(format!("water_mol_{i}_site_{site}_axis_{j}"), *x, *y);
            }
        }
    }
    let optimized_energy = optimized.potential_energy_nonbonded;
    let optimized_virial = optimized.virial_components().1;

    // Same-process stability of the SIMD fold merges: evaluating the identical
    // state twice must reproduce every force bit-for-bit. This catches any
    // accumulation that depends on container iteration order (the old sparse
    // water-force HashMap merge was such a hazard).
    let mut rerun = optimized.clone();
    for a in &mut rerun.atoms {
        a.force = lin_alg::f32::Vec3::new_zero();
    }
    for w in &mut rerun.water {
        w.o.force = lin_alg::f32::Vec3::new_zero();
        w.m.force = lin_alg::f32::Vec3::new_zero();
        w.h0.force = lin_alg::f32::Vec3::new_zero();
        w.h1.force = lin_alg::f32::Vec3::new_zero();
    }
    rerun.potential_energy_nonbonded = 0.0;
    rerun.apply_nonbonded_forces(&dev);
    for (i, (a, b)) in rerun.atoms.iter().zip(&optimized_forces).enumerate() {
        assert_eq!(
            a.force, *b,
            "solute force not bitwise-reproducible at atom {i}"
        );
    }
    for (i, (w, sites)) in rerun.water.iter().zip(&optimized_water).enumerate() {
        assert_eq!(
            [w.o.force, w.m.force, w.h0.force, w.h1.force],
            *sites,
            "water force not bitwise-reproducible at mol {i}"
        );
    }
    assert_eq!(
        rerun.potential_energy_nonbonded, optimized_energy,
        "nonbonded energy not bitwise-reproducible"
    );

    let energy_abs = (reference_energy - optimized_energy).abs();
    let virial_abs = (reference_virial - optimized_virial).abs();
    let optimized_pressure = f64::NAN;
    let pressure_abs = (reference_pressure - optimized_pressure).abs();
    let worst_desc = worst_abs
        .as_ref()
        .map(|(w, r, s)| format!("{w}: ref={r:.6} simd={s:.6}"))
        .unwrap_or_else(|| "none".into());
    let worst_rel_desc = worst_rel
        .as_ref()
        .map(|(w, r, s)| format!("rel{w}: ref={r:.6} simd={s:.6}"))
        .unwrap_or_else(|| "none".into());
    println!(
        "reference_vs_optimized reference_us={reference_us} optimized_us={optimized_us} max_force_abs={max_abs:.6e} max_force_rel={max_rel:.6e} worst_abs={worst_desc} worst_rel={worst_rel_desc} energy_abs={energy_abs:.6e} virial_abs={virial_abs:.6e} pressure_abs={pressure_abs:.6e} reference_energy={reference_energy:.6e} optimized_energy={optimized_energy:.6e}"
    );

    // Tolerances reflect that the compact water SIMD path computes LJ/Coulomb
    // with vectorized `wide` transcendentals (its own exp/sqrt), so per-pair
    // values differ from the scalar reference by a few f32 ulps that accumulate
    // independently across ~5923 waters. Energy agrees to ~3e-5 relative, which
    // rules out any dropped/double-counted interaction (that is O(50%)); the
    // guards below therefore target the classes of bug that actually matter —
    // sign flips, missing pairs, and non-finite forces — all of which produce
    // O(magnitude) error, far past these floors.

    // Every optimized force must be finite; the scalar reference always is.
    for (i, b) in optimized_forces.iter().enumerate() {
        assert!(
            b.x.is_finite() && b.y.is_finite() && b.z.is_finite(),
            "non-finite solute force at atom {i}: {b:?}"
        );
    }
    for (i, wa) in optimized_water.iter().enumerate() {
        for site in wa {
            assert!(
                site.x.is_finite() && site.y.is_finite() && site.z.is_finite(),
                "non-finite water force at mol {i}: {site:?}"
            );
        }
    }

    // Absolute force floor: a real sign/omission error moves a bond-stretched
    // water oxygen force by O(1–40), orders of magnitude past this.
    assert!(
        max_abs < 0.05,
        "force mismatch: abs={max_abs} rel={max_rel} worst_abs={worst_desc} worst_rel={worst_rel_desc}"
    );
    // Energy and virial compared relative to their own magnitudes.
    let energy_rel = energy_abs / reference_energy.abs().max(1.0);
    let virial_rel = virial_abs / reference_virial.abs().max(1.0);
    assert!(
        energy_rel < 1.0e-3,
        "energy rel mismatch: {energy_rel} (abs {energy_abs})"
    );
    assert!(
        virial_rel < 1.0e-2,
        "virial rel mismatch: {virial_rel} (abs {virial_abs})"
    );
    if reference_pressure.is_finite() && optimized_pressure.is_finite() {
        assert!(pressure_abs < 1.0e-3, "pressure mismatch: {pressure_abs}");
    }
}

#[test]
#[ignore = "expensive solvated PME cache regression"]
fn benchmark_pme_cache_regression() {
    let dev = ComputationDevice::Cpu;
    let params = FfParamSet::new_amber().expect("load Amber parameters");
    let protein = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("load 2LYZ");
    let mut engine =
        build_system(&dev, &params, protein, &BuildOptions::default()).expect("build engine");
    for _ in 0..3 {
        assert!(!engine.step(None).crashed);
    }
    engine.state.computation_time = Default::default();
    for _ in 0..10 {
        let result = engine.step(None);
        assert!(!result.crashed);
        assert!(result.u_t_kcal.is_finite());
        assert!(engine.state.virial_components().2.is_finite());
        assert!(engine.state.last_step_used_pme());
    }
    let rebuilds = engine.state.computation_time.neighbor_rebuild_count;
    assert!(rebuilds <= 10, "unexpected rebuild count: {rebuilds}");
    println!(
        "pme_cache_policy=refresh_every_step pme_steps=10 ewald_us={} long_virial={:.6} rebuilds={rebuilds}",
        engine.state.computation_time.ewald_long_range_sum,
        engine.state.virial_components().2
    );
}

/// Explicit reciprocal-space tuning sweep. Run with:
/// `cargo test --release --test benchmark_md benchmark_pme_parameter_sweep -- --ignored --nocapture`
#[test]
#[ignore = "expensive solvated PME parameter sweep"]
fn benchmark_pme_parameter_sweep() {
    let dev = ComputationDevice::Cpu;
    let params = FfParamSet::new_amber().expect("load Amber parameters");
    let protein = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("load 2LYZ");
    let cases = [(1.25_f32, 0.22_f32), (1.00, 0.26), (0.80, 0.30)];
    println!("=== PME parameter sweep (mesh_spacing_A, alpha_A^-1) ===");
    for (mesh_spacing, alpha) in cases {
        let mut opts = BuildOptions::default();
        opts.spme_mesh_spacing = mesh_spacing;
        opts.spme_alpha = alpha;
        let mut engine = build_system(&dev, &params, protein.clone(), &opts).unwrap_or_else(|e| {
            panic!("build failed for spacing={mesh_spacing}, alpha={alpha}: {e}")
        });
        for _ in 0..3 {
            let result = engine.step(None);
            assert!(
                !result.crashed,
                "warm-up crashed for spacing={mesh_spacing}, alpha={alpha}"
            );
        }
        engine.state.computation_time = Default::default();
        let mut wall = Vec::with_capacity(10);
        let mut energy_sum = 0.0;
        let mut long_virial_sum = 0.0;
        let mut pme_steps = 0usize;
        for _ in 0..10 {
            let start = Instant::now();
            let result = engine.step(None);
            assert!(
                !result.crashed,
                "production crashed for spacing={mesh_spacing}, alpha={alpha}"
            );
            wall.push(start.elapsed().as_secs_f64() * 1_000.0);
            energy_sum += result.u_t_kcal;
            long_virial_sum += engine.state.virial_components().2;
            if engine.state.step_kind().contains("pme") {
                pme_steps += 1;
            }
        }
        let mean_ms = wall.iter().sum::<f64>() / wall.len() as f64;
        let phase = engine
            .state
            .computation_time
            .time_per_step(10)
            .expect("phase timing");
        let e_mean = energy_sum / 10.0;
        let v_mean = long_virial_sum / 10.0;
        assert!(e_mean.is_finite() && v_mean.is_finite());
        println!(
            "spacing_A={mesh_spacing:.2} alpha_A^-1={alpha:.3} mean_ms={mean_ms:.3} ewald_mean_us={} energy_mean_kcal={e_mean:.3} long_virial_mean={v_mean:.3} pme_steps={pme_steps} rebuilds={}",
            phase.ewald_long_range, engine.state.neighbor_rebuild_count,
        );
    }
}
