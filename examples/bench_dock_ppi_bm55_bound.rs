//! BM5.5 Bound–Bound protein–protein docking benchmark.
#![cfg(feature = "dock")]

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use spice_engine::dock::math::qnormalize;
use spice_engine::dock::ppi::transform_coords;
use spice_engine::dock::ppi::*;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = PathBuf::from("build/bench/bm55_unbound/benchmark5.5/structures");
    let mut csv = std::env::var("BENCH_CSV_OUT").ok();
    let mut rotations = SO3_FINE;
    let mut limit = None;
    let mut filters = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--csv" if i + 1 < args.len() => {
                csv = Some(args[i + 1].clone());
                i += 2;
            }
            "--so3" if i + 1 < args.len() => {
                rotations = args[i + 1].parse().expect("invalid --so3");
                i += 2;
            }
            "--limit" if i + 1 < args.len() => {
                limit = Some(args[i + 1].parse().expect("invalid --limit"));
                i += 2;
            }
            arg if !arg.starts_with('-') => {
                filters.push(arg.to_ascii_uppercase());
                i += 1;
            }
            arg => panic!("unknown argument {arg}"),
        }
    }

    let mut pdbs: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("missing {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            e.file_name()
                .to_str()
                .and_then(|n| n.strip_suffix("_r_b.pdb"))
                .map(str::to_owned)
        })
        .collect();
    pdbs.sort();
    if !filters.is_empty() {
        pdbs.retain(|p| filters.iter().any(|f| f == &p.to_ascii_uppercase()));
    }
    if let Some(n) = limit {
        pdbs.truncate(n);
    }

    let mut cfg = PpiDockConfig::default();
    cfg.num_rotations = rotations;
    cfg.rec_anm_modes = 0;
    cfg.max_conformers = 0;
    let mut out = csv.map(|p| {
        let mut f = std::fs::File::create(p).expect("create CSV");
        writeln!(f, "pdb,regime,rec_n,lig_n,top1_dq,top5_dq,top10_dq,best50_dq,best_rank,acceptable_rank,top1_fnat,top1_irmsd,top1_lrmsd,best10_lrmsd,time_s").unwrap();
        f
    });

    println!(
        "=== BM5.5 Bound-Bound PPI benchmark (n={}, SO3={}) ===",
        pdbs.len(),
        rotations
    );
    println!(
        "{:<6} {:>6} {:>7} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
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
        "Time(s)"
    );

    for pdb in pdbs {
        let rb = dir.join(format!("{pdb}_r_b.pdb"));
        let lb = dir.join(format!("{pdb}_l_b.pdb"));
        let Ok((rec, _)) = load_pdb_with_res_keys(&rb) else {
            eprintln!("skip {pdb}: receptor parse");
            continue;
        };
        let Ok((lig_nat, _)) = load_pdb_with_res_keys(&lb) else {
            eprintln!("skip {pdb}: ligand parse");
            continue;
        };
        if rec.atoms.is_empty() || lig_nat.atoms.is_empty() {
            continue;
        }
        let native_coords: Vec<_> = lig_nat.atoms.iter().map(|a| a.pos).collect();
        let q = qnormalize([0.35, -0.62, 0.51, -0.48]);
        let t = [120.0, -85.0, 95.0];
        let scrambled = transform_coords(&native_coords, lig_nat.centroid, q, t);
        let mut atoms = lig_nat.atoms.clone();
        for (a, p) in atoms.iter_mut().zip(scrambled) {
            a.pos = p;
        }
        let lig = PpiProtein::from_atoms(atoms).unwrap();
        let route = route_ppi_regime(&rec, &lig);
        let t0 = Instant::now();
        let poses = dock_protein_protein(&rec, &lig, &cfg);
        let dt = t0.elapsed().as_secs_f64();
        let metrics: Vec<_> = poses
            .iter()
            .map(|p| evaluate_dockq(&rec, &lig, &native_coords, &p.coords))
            .collect();
        let top1 = metrics.first().map_or(0.0, |m| m.dockq);
        let top5 = metrics.iter().take(5).map(|m| m.dockq).fold(0.0, f64::max);
        let top10 = metrics.iter().take(10).map(|m| m.dockq).fold(0.0, f64::max);
        let best50 = metrics.iter().take(50).map(|m| m.dockq).fold(0.0, f64::max);
        let best_rank = metrics
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.dockq.total_cmp(&b.1.dockq))
            .map_or(0, |(i, _)| i + 1);
        let acc_rank = metrics
            .iter()
            .position(|m| m.dockq >= 0.23)
            .map_or_else(|| "-".into(), |i| (i + 1).to_string());
        let best10_lrmsd = metrics
            .iter()
            .take(10)
            .map(|m| m.lrmsd)
            .fold(f64::INFINITY, f64::min);
        println!(
            "{:<6} {:>6} {:>7} {:>7} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8} {:>8} {:>8.2}",
            pdb,
            route.regime.short_label(),
            rec.atoms.len(),
            lig.atoms.len(),
            top1,
            top5,
            top10,
            best50,
            best_rank,
            acc_rank,
            dt
        );
        if let Some(ref mut f) = out {
            let m = metrics.first();
            writeln!(
                f,
                "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{},{},{:.6},{:.6},{:.6},{:.6},{:.3}",
                pdb,
                route.regime.short_label(),
                rec.atoms.len(),
                lig.atoms.len(),
                top1,
                top5,
                top10,
                best50,
                best_rank,
                acc_rank.parse::<usize>().unwrap_or(0),
                m.map_or(0.0, |x| x.fnat),
                m.map_or(999.0, |x| x.irmsd),
                m.map_or(999.0, |x| x.lrmsd),
                best10_lrmsd,
                dt
            )
            .unwrap();
            f.flush().unwrap();
        }
    }
}
