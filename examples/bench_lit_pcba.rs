//! LIT-PCBA Virtual Screening Benchmark:
//! Evaluates ROC-AUC, Enrichment Factor (EF1%, EF5%), and BEDROC(alpha=80.5)
//! across prepared 3D LIT-PCBA targets (`receptor.mol2`, `ref_ligand.mol2`,
//! `actives/*.sdf`, `inactives/*.sdf`).
#![cfg(feature = "dock")]

use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use bio_files::Sdf;
use bio_files::mol2::Mol2;
use na_seq::Element;
use rayon::prelude::*;
use spice_engine::dock::gaff::ligand_from_generic;
use spice_engine::dock::*;

/// Sort `(score, is_active)` descending by score (higher = better) and return sorted labels.
fn sort_labels(items: &[(f64, bool)]) -> Vec<bool> {
    let mut v = items.to_vec();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    v.into_iter().map(|x| x.1).collect()
}

fn roc_auc(items: &[(f64, bool)]) -> f64 {
    let labels = sort_labels(items);
    let n_pos = labels.iter().filter(|&&b| b).count() as f64;
    let n_neg = labels.iter().filter(|&&b| !b).count() as f64;
    if n_pos == 0.0 || n_neg == 0.0 {
        return 0.5;
    }
    let mut tp = 0.0;
    let mut auc = 0.0;
    for active in labels {
        if active {
            tp += 1.0;
        } else {
            auc += tp;
        }
    }
    auc / (n_pos * n_neg)
}

fn enrichment_factor(items: &[(f64, bool)], frac: f64) -> f64 {
    let labels = sort_labels(items);
    let n_tot = labels.len();
    let n_pos = labels.iter().filter(|&&b| b).count();
    if n_tot == 0 || n_pos == 0 {
        return 0.0;
    }
    let top_n = ((n_tot as f64) * frac).ceil().max(1.0) as usize;
    let hits_top = labels.iter().take(top_n).filter(|&&b| b).count() as f64;
    (hits_top / top_n as f64) / (n_pos as f64 / n_tot as f64)
}

/// Truchon & Bayly (2007) exact BEDROC formula.
fn bedroc(items: &[(f64, bool)], alpha: f64) -> f64 {
    let labels = sort_labels(items);
    let n = labels.len() as f64;
    let n_pos = labels.iter().filter(|&&b| b).count() as f64;
    if n == 0.0 || n_pos == 0.0 || n_pos >= n {
        return 0.0;
    }
    let ra = n_pos / n;
    let sum_exp: f64 = labels
        .iter()
        .enumerate()
        .filter(|&(_, &b)| b)
        .map(|(i, _)| (-alpha * ((i + 1) as f64) / n).exp())
        .sum();
    let rie = (sum_exp / n_pos) * ((1.0 - (-alpha).exp()) / (ra * ((alpha / n).exp() - 1.0)));
    let rie_min = (1.0 - (alpha * ra).exp()) / (ra * (1.0 - alpha.exp()));
    let rie_max = (1.0 - (-alpha * ra).exp()) / (ra * (1.0 - (-alpha).exp()));
    ((rie - rie_min) / (rie_max - rie_min)).clamp(0.0, 1.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir = PathBuf::from("build/bench/lit_pcba_3d");
    let mut exhaustiveness = 4usize;
    let mut use_gnina = false;
    let mut csv_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--exhaustiveness" if i + 1 < args.len() => {
                exhaustiveness = args[i + 1].parse().unwrap_or(4);
                i += 2;
            }
            "--csv" if i + 1 < args.len() => {
                csv_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--gnina" => {
                use_gnina = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let mut csv_file = csv_path.as_ref().map(|p| {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut f = std::fs::File::create(p).expect("create LIT-PCBA CSV");
        writeln!(
            f,
            "target,actives,inactives,vina_auc,vina_ef1,vina_ef5,vina_bedroc805,gnina_auc,gnina_ef1,gnina_ef5,gnina_bedroc805,time_s"
        )
        .unwrap();
        f
    });

    let mut targets: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("missing {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    targets.sort();

    println!(
        "=== LIT-PCBA Virtual Screening Benchmark (dir={}, exh={}, gnina={use_gnina}) ===",
        dir.display(),
        exhaustiveness
    );
    println!(
        "{:<10} {:>4} {:>5} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "Target", "Act", "Inact", "V-AUC", "V-EF1", "V-EF5", "V-BED", "G-AUC", "G-EF1", "Time(s)"
    );

    let mut n_targets = 0usize;
    let (mut sum_v_auc, mut sum_v_ef1, mut sum_v_ef5, mut sum_v_bed) = (0.0, 0.0, 0.0, 0.0);
    let (mut sum_g_auc, mut sum_g_ef1, mut sum_g_ef5, mut sum_g_bed) = (0.0, 0.0, 0.0, 0.0);

    for tdir in targets {
        let target = tdir.file_name().unwrap().to_string_lossy().to_string();
        let rec_path = tdir.join("receptor.mol2");
        let ref_path = tdir.join("ref_ligand.mol2");
        let Ok(rec_mol2) = Mol2::load(&rec_path) else {
            continue;
        };
        let Ok(rec) = Receptor::from_mol2(&rec_mol2) else {
            continue;
        };
        let Ok(ref_mol2) = Mol2::load(&ref_path) else {
            continue;
        };
        let ref_heavy: Vec<[f64; 3]> = ref_mol2
            .atoms
            .iter()
            .filter(|a| a.element != Element::Hydrogen)
            .map(|a| [a.posit.x, a.posit.y, a.posit.z])
            .collect();
        if ref_heavy.is_empty() {
            continue;
        }
        let nh = ref_heavy.len() as f64;
        let center = [
            ref_heavy.iter().map(|p| p[0]).sum::<f64>() / nh,
            ref_heavy.iter().map(|p| p[1]).sum::<f64>() / nh,
            ref_heavy.iter().map(|p| p[2]).sum::<f64>() / nh,
        ];

        let mut mols: Vec<(PathBuf, bool)> = Vec::new();
        for (sub, is_act) in [("actives", true), ("inactives", false)] {
            if let Ok(rd) = std::fs::read_dir(tdir.join(sub)) {
                let mut paths: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("sdf"))
                    .collect();
                paths.sort();
                for p in paths {
                    mols.push((p, is_act));
                }
            }
        }
        if mols.is_empty() {
            continue;
        }

        let t0 = Instant::now();
        let results: Vec<(f64, f64, bool)> = mols
            .par_iter()
            .filter_map(|(path, is_act)| {
                let sdf = Sdf::load(path).ok()?;
                let lig = ligand_from_generic(&sdf.atoms, &sdf.bonds).ok()?;
                let mut cfg = DockConfig::new(center, [22.0, 22.0, 22.0]);
                cfg.exhaustiveness = exhaustiveness;
                cfg.num_poses = 5;
                cfg.seed = 0;
                let poses = dock(&rec, &lig, &cfg);
                let top = poses.first()?;
                let vina_score = -top.affinity;
                let g_score = if use_gnina {
                    if let Ok(rescored) = rescore_poses(&rec, &lig, &poses) {
                        rescored
                            .iter()
                            .map(|(_, gs)| gs.cnn_vs as f64)
                            .fold(f64::NEG_INFINITY, f64::max)
                    } else {
                        vina_score
                    }
                } else {
                    vina_score
                };
                Some((vina_score, g_score, *is_act))
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();

        let n_act = results.iter().filter(|r| r.2).count();
        let n_inact = results.len() - n_act;
        if n_act == 0 || n_inact == 0 {
            continue;
        }

        let v_items: Vec<(f64, bool)> = results.iter().map(|r| (r.0, r.2)).collect();
        let g_items: Vec<(f64, bool)> = results.iter().map(|r| (r.1, r.2)).collect();

        let v_auc = roc_auc(&v_items);
        let v_ef1 = enrichment_factor(&v_items, 0.01);
        let v_ef5 = enrichment_factor(&v_items, 0.05);
        let v_bed = bedroc(&v_items, 80.5);

        let g_auc = roc_auc(&g_items);
        let g_ef1 = enrichment_factor(&g_items, 0.01);
        let g_ef5 = enrichment_factor(&g_items, 0.05);
        let g_bed = bedroc(&g_items, 80.5);

        n_targets += 1;
        sum_v_auc += v_auc;
        sum_v_ef1 += v_ef1;
        sum_v_ef5 += v_ef5;
        sum_v_bed += v_bed;
        sum_g_auc += g_auc;
        sum_g_ef1 += g_ef1;
        sum_g_ef5 += g_ef5;
        sum_g_bed += g_bed;

        println!(
            "{:<10} {:>4} {:>5} {:>7.3} {:>7.2} {:>7.2} {:>7.3} {:>7.3} {:>7.2} {:>7.1}",
            target, n_act, n_inact, v_auc, v_ef1, v_ef5, v_bed, g_auc, g_ef1, dt
        );
        if let Some(ref mut f) = csv_file {
            let _ = writeln!(
                f,
                "{target},{n_act},{n_inact},{v_auc:.4},{v_ef1:.4},{v_ef5:.4},{v_bed:.4},{g_auc:.4},{g_ef1:.4},{g_ef5:.4},{g_bed:.4},{dt:.2}"
            );
            let _ = f.flush();
        }
    }

    if n_targets > 0 {
        let nt = n_targets as f64;
        println!("--- LIT-PCBA Summary (targets={n_targets}) ---");
        println!(
            "Vina Mean        : AUC={:.3}, EF1%={:.2}, EF5%={:.2}, BEDROC(80.5)={:.3}",
            sum_v_auc / nt,
            sum_v_ef1 / nt,
            sum_v_ef5 / nt,
            sum_v_bed / nt
        );
        if use_gnina {
            println!(
                "GNINA CNN-VS Mean: AUC={:.3}, EF1%={:.2}, EF5%={:.2}, BEDROC(80.5)={:.3}",
                sum_g_auc / nt,
                sum_g_ef1 / nt,
                sum_g_ef5 / nt,
                sum_g_bed / nt
            );
        }
    }
}
