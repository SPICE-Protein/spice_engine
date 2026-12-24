//! Protein–Protein Docking Benchmark (BM5.5 subset, blind global 3D FFT + ClusPro + 6-DOF BFGS)
//! evaluated with standard CAPRI (`F_nat`, `iRMSD`, `LRMSD`) and `DockQ` metrics.
#![cfg(feature = "dock")]

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use spice_engine::dock::math::{Vec3, dist_sqr, qnormalize};
use spice_engine::dock::ppi::*;

fn main() {
    let mut filters: Vec<String> = Vec::new();
    let mut mode = PpiDockMode::Auto;
    let mut mode_str = "auto".to_string();
    let mut route_only = false;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut ai = 0;
    while ai < args.len() {
        if args[ai] == "--mode" && ai + 1 < args.len() {
            mode_str = args[ai + 1].to_ascii_lowercase();
            mode = match mode_str.as_str() {
                "auto" => PpiDockMode::Auto,
                "fft" => PpiDockMode::ForcePocketFft,
                "surface" => PpiDockMode::ForceSurfaceChem,
                other => panic!("unknown --mode {other}"),
            };
            ai += 2;
        } else if args[ai] == "--route-only" {
            route_only = true;
            ai += 1;
        } else {
            filters.push(args[ai].to_ascii_uppercase());
            ai += 1;
        }
    }
    let dir = PathBuf::from("build/bench/bm55");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("missing build/bench/bm55")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cif"))
        .collect();
    files.sort();

    let mut cfg = PpiDockConfig::default();
    cfg.mode = mode;

    let mut csv_file = std::env::var("BENCH_CSV_OUT").ok().map(|p| {
        let mut f = std::fs::File::create(&p).expect("create BENCH_CSV_OUT");
        writeln!(
            f,
            "pdb,regime,rec_n,lig_n,top1_dq,top5_dq,top10_dq,best50_dq,top1_fnat,top1_irmsd,top1_lrmsd,best10_lrmsd,best_rank,best_fnat,best_irmsd,best_lrmsd,top1_sasa,time_s"
        )
        .expect("write CSV header");
        f.flush().expect("flush CSV header");
        f
    });

    let scramble_q = qnormalize([0.35, -0.62, 0.51, -0.48]);
    let scramble_t = [120.0, -85.0, 95.0];

    println!(
        "=== BM5.5 Protein-Protein Blind Docking Benchmark (mode={}, SO3={}, max_grid_n={}, top_per_rot={}, clusters={}, refine={}) ===",
        mode_str,
        cfg.num_rotations,
        cfg.grid.max_grid_n,
        cfg.grid.top_per_rotation,
        cfg.max_clusters,
        cfg.refine_steps
    );
    println!(
        "{:<6} {:>6} {:>7} {:>7} {:>8} {:>8} {:>8} {:>8} {:>6} {:>6} {:>8} {:>8} {:>7}",
        "PDB",
        "Regime",
        "RecN",
        "LigN",
        "Top1DQ",
        "Top5DQ",
        "Top10DQ",
        "Best50",
        "BestRk",
        "AccRk",
        "BestLRM",
        "SASA",
        "Time(s)"
    );

    let mut total = 0usize;
    let mut top1_acc = 0usize;
    let mut top5_acc = 0usize;
    let mut top10_acc = 0usize;
    let mut best50_acc = 0usize;
    let mut top1_med = 0usize;
    let mut top5_med = 0usize;
    let mut top10_med = 0usize;
    let mut sum_time = 0.0f64;

    for path in files {
        let pdb = path.file_stem().unwrap().to_string_lossy().to_string();
        if !filters.is_empty() && !filters.iter().any(|f| f == &pdb.to_ascii_uppercase()) {
            continue;
        }
        let Ok(chains) = load_mmcif_chains_resilient(&path) else {
            eprintln!("skip {pdb}: failed to load MmCif");
            continue;
        };
        if chains.len() < 2 {
            eprintln!("skip {pdb}: fewer than 2 protein chains");
            continue;
        }

        // Pick the interacting chain pair with the most heavy-atom contacts (< 5.0 Å).
        let mut best_pair = None;
        let mut best_contacts = 0usize;
        for i in 0..chains.len() {
            for j in (i + 1)..chains.len() {
                let mut cnt = 0usize;
                for a in chains[i].1.atoms.iter().step_by(2) {
                    for b in chains[j].1.atoms.iter().step_by(2) {
                        if dist_sqr(a.pos, b.pos) < 25.0 {
                            cnt += 1;
                        }
                    }
                }
                if cnt > best_contacts {
                    best_contacts = cnt;
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else {
            eprintln!("skip {pdb}: no interacting chain pair");
            continue;
        };
        let (rec, lig_native) = if chains[i].1.atoms.len() >= chains[j].1.atoms.len() {
            (&chains[i].1, &chains[j].1)
        } else {
            (&chains[j].1, &chains[i].1)
        };

        let native_coords: Vec<Vec3> = lig_native.atoms.iter().map(|a| a.pos).collect();
        let scrambled =
            transform_coords(&native_coords, lig_native.centroid, scramble_q, scramble_t);
        let mut lig_atoms = lig_native.atoms.clone();
        for (a, p) in lig_atoms.iter_mut().zip(scrambled) {
            a.pos = p;
        }
        let lig = PpiProtein::from_atoms(lig_atoms).unwrap();

        let route = route_ppi_regime(rec, &lig);
        if route_only {
            let max_fp = route
                .rec_profile
                .patches
                .iter()
                .flat_map(|rp| {
                    route
                        .lig_profile
                        .patches
                        .iter()
                        .map(move |lp| fingerprint_complementarity(rp, lp))
                })
                .fold(0.0f64, f64::max);
            let cleft_frac = route
                .rec_profile
                .patches
                .iter()
                .filter(|p| p.mean_cv_global >= 0.50)
                .count() as f64
                / route.rec_profile.patches.len().max(1) as f64;
            let lig_protr = route
                .lig_profile
                .patches
                .iter()
                .filter(|p| p.mean_cv_local <= 0.26)
                .count() as f64
                / route.lig_profile.patches.len().max(1) as f64;
            println!(
                "{:<6} {:>6} {:>5} {:>5} pdom={:.3} cleft={:.3} lprotr={:.3} elec={:>5.1} hyd={:.3} max_fp={:.2}",
                pdb,
                route.regime.short_label(),
                rec.atoms.len(),
                lig.atoms.len(),
                route.pocket_dominance,
                cleft_frac,
                lig_protr,
                route.elec_complementarity,
                route.hydro_synergy,
                max_fp
            );
            continue;
        }
        let t0 = Instant::now();
        let poses = dock_protein_protein(rec, &lig, &cfg);
        let dt = t0.elapsed().as_secs_f64();

        let metrics: Vec<DockQMetrics> = poses
            .iter()
            .map(|p| evaluate_dockq(rec, &lig, &native_coords, &p.coords))
            .collect();

        let dq1 = metrics.first().map_or(0.0, |m| m.dockq);
        let dq5 = metrics
            .iter()
            .take(5)
            .map(|m| m.dockq)
            .fold(0.0f64, f64::max);
        let dq10 = metrics
            .iter()
            .take(10)
            .map(|m| m.dockq)
            .fold(0.0f64, f64::max);
        let best_lrmsd = metrics
            .iter()
            .take(10)
            .map(|m| m.lrmsd)
            .fold(f64::MAX, f64::min);
        let sasa1 = poses.first().map_or(0.0, |p| p.buried_sasa);

        total += 1;
        sum_time += dt;
        if dq1 >= 0.23 {
            top1_acc += 1;
        }
        if dq5 >= 0.23 {
            top5_acc += 1;
        }
        if dq10 >= 0.23 {
            top10_acc += 1;
        }
        let best50 = metrics.iter().map(|m| m.dockq).fold(0.0f64, f64::max);
        let best_rk = metrics
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.dockq.total_cmp(&b.1.dockq))
            .map_or(0, |(idx, _)| idx + 1);
        let acc_rk = metrics
            .iter()
            .position(|m| m.dockq >= 0.23)
            .map_or_else(|| "-".to_string(), |idx| (idx + 1).to_string());
        if dq1 >= 0.49 {
            top1_med += 1;
        }
        if dq5 >= 0.49 {
            top5_med += 1;
        }
        if dq10 >= 0.49 {
            top10_med += 1;
        }
        if best50 >= 0.23 {
            best50_acc += 1;
        }

        println!(
            "{:<6} {:>6} {:>7} {:>7} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>6} {:>6} {:>8.2} {:>8.0} {:>7.2}",
            pdb,
            route.regime.short_label(),
            rec.atoms.len(),
            lig.atoms.len(),
            dq1,
            dq5,
            dq10,
            best50,
            best_rk,
            acc_rk,
            best_lrmsd,
            sasa1,
            dt
        );
        if let Some(ref mut f) = csv_file {
            let (t1_fnat, t1_irmsd, t1_lrmsd) = metrics
                .first()
                .map_or((0.0, 999.0, 999.0), |m| (m.fnat, m.irmsd, m.lrmsd));
            let (b_rank, b_fnat, b_irmsd, b_lrmsd) = metrics
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.dockq.total_cmp(&b.1.dockq))
                .map_or((0, 0.0, 999.0, 999.0), |(i, m)| {
                    (i, m.fnat, m.irmsd, m.lrmsd)
                });
            writeln!(
                f,
                "{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3},{:.3},{},{:.4},{:.3},{:.3},{:.1},{:.2}",
                pdb,
                route.regime.short_label(),
                rec.atoms.len(),
                lig.atoms.len(),
                dq1,
                dq5,
                dq10,
                best50,
                t1_fnat,
                t1_irmsd,
                t1_lrmsd,
                best_lrmsd,
                b_rank,
                b_fnat,
                b_irmsd,
                b_lrmsd,
                sasa1,
                dt
            )
            .expect("write CSV row");
            f.flush().expect("flush CSV row");
        }
        if !filters.is_empty() {
            if let Some(m1) = metrics.first() {
                println!(
                    "  [top1] DockQ={:.3} fnat={:.3} iRMSD={:.2} L-RMSD={:.2} SASA={:.0}",
                    m1.dockq, m1.fnat, m1.irmsd, m1.lrmsd, sasa1
                );
            }
            if let Some((best_idx, mb)) = metrics
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.dockq.total_cmp(&b.1.dockq))
            {
                let bsasa = poses.get(best_idx).map_or(0.0, |p| p.buried_sasa);
                println!(
                    "  [best@#{best_idx}] DockQ={:.3} fnat={:.3} iRMSD={:.2} L-RMSD={:.2} SASA={:.0}",
                    mb.dockq, mb.fnat, mb.irmsd, mb.lrmsd, bsasa
                );
            }
        }
    }

    if total > 0 {
        let pct = |k: usize| 100.0 * (k as f64) / (total as f64);
        println!("--- Summary ({total} complexes) ---");
        println!(
            "Acceptable (DockQ >= 0.23): Top-1 {top1_acc}/{total} ({:.1}%), Top-5 {top5_acc}/{total} ({:.1}%), Top-10 {top10_acc}/{total} ({:.1}%), Top-50 {best50_acc}/{total} ({:.1}%)",
            pct(top1_acc),
            pct(top5_acc),
            pct(top10_acc),
            pct(best50_acc)
        );
        println!(
            "Medium     (DockQ >= 0.49): Top-1 {top1_med}/{total} ({:.1}%), Top-5 {top5_med}/{total} ({:.1}%), Top-10 {top10_med}/{total} ({:.1}%)",
            pct(top1_med),
            pct(top5_med),
            pct(top10_med)
        );
        println!("Mean wall time: {:.2} s/complex", sum_time / (total as f64));
    }
}
