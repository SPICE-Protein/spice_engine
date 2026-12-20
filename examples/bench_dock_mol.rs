//! Small-Molecule Docking Benchmark on the Astex Diverse Set (85 complexes, Zenodo 8278563).
//! Reports both raw heavy-atom RMSD and graph-automorphism symmetry-corrected RMSD.
#![cfg(feature = "dock")]

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use bio_files::Sdf;
use spice_engine::dock::gaff::ligand_from_generic;
use spice_engine::dock::math::{Vec3, dist_sqr};
use spice_engine::dock::*;

fn heavy_rmsd(lig: &Ligand, a: &[Vec3], b: &[Vec3]) -> f64 {
    let idxs: Vec<usize> = (0..lig.n_ligand)
        .filter(|&i| !lig.atoms[i].is_hydrogen())
        .collect();
    if idxs.is_empty() {
        return 0.0;
    }
    let s: f64 = idxs.iter().map(|&i| dist_sqr(a[i], b[i])).sum();
    (s / idxs.len() as f64).sqrt()
}

/// Enumerate up to `cap` heavy-atom graph automorphisms of the SDF molecular graph,
/// grouped by (element, heavy_degree, sorted neighbor elements).
fn heavy_automorphisms(sdf: &Sdf, cap: usize) -> Vec<Vec<usize>> {
    let mut sn_to_idx = HashMap::new();
    let mut heavy_idx = Vec::new();
    let mut full_to_heavy = vec![usize::MAX; sdf.atoms.len()];
    for (i, a) in sdf.atoms.iter().enumerate() {
        sn_to_idx.insert(a.serial_number, i);
        if a.element != na_seq::Element::Hydrogen {
            full_to_heavy[i] = heavy_idx.len();
            heavy_idx.push(i);
        }
    }
    let nh = heavy_idx.len();
    if nh == 0 {
        return vec![vec![]];
    }
    let mut adj = vec![Vec::new(); nh];
    for b in &sdf.bonds {
        let (Some(&u), Some(&v)) = (sn_to_idx.get(&b.atom_0_sn), sn_to_idx.get(&b.atom_1_sn))
        else {
            continue;
        };
        let (hu, hv) = (full_to_heavy[u], full_to_heavy[v]);
        if hu != usize::MAX && hv != usize::MAX && hu != hv {
            adj[hu].push(hv);
            adj[hv].push(hu);
        }
    }
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
    }

    // Node invariant: (element, degree, sorted neighbor elements)
    let elem = |h: usize| sdf.atoms[heavy_idx[h]].element.to_letter();
    let inv: Vec<(String, usize, Vec<String>)> = (0..nh)
        .map(|h| {
            let mut nbs: Vec<String> = adj[h].iter().map(|&v| elem(v)).collect();
            nbs.sort();
            (elem(h), adj[h].len(), nbs)
        })
        .collect();

    // Order variables by smallest candidate bucket first (fast backtracking)
    let mut order: Vec<usize> = (0..nh).collect();
    let cands: Vec<Vec<usize>> = (0..nh)
        .map(|u| (0..nh).filter(|&v| inv[u] == inv[v]).collect())
        .collect();
    order.sort_by_key(|&u| cands[u].len());

    let mut perm = vec![usize::MAX; nh];
    let mut used = vec![false; nh];
    let mut out = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        depth: usize,
        order: &[usize],
        cands: &[Vec<usize>],
        adj: &[Vec<usize>],
        perm: &mut [usize],
        used: &mut [bool],
        out: &mut Vec<Vec<usize>>,
        cap: usize,
    ) {
        if out.len() >= cap {
            return;
        }
        if depth == order.len() {
            out.push(perm.to_vec());
            return;
        }
        let u = order[depth];
        for &v in &cands[u] {
            if used[v] {
                continue;
            }
            // Check adjacency consistency against already-assigned neighbors
            let ok = adj[u].iter().all(|&nu| {
                let pnu = perm[nu];
                pnu == usize::MAX || adj[v].binary_search(&pnu).is_ok()
            });
            if !ok {
                continue;
            }
            perm[u] = v;
            used[v] = true;
            dfs(depth + 1, order, cands, adj, perm, used, out, cap);
            used[v] = false;
            perm[u] = usize::MAX;
            if out.len() >= cap {
                return;
            }
        }
    }

    dfs(0, &order, &cands, &adj, &mut perm, &mut used, &mut out, cap);
    if out.is_empty() {
        out.push((0..nh).collect());
    }
    out
}

fn sym_heavy_rmsd(heavy_ids: &[usize], autos: &[Vec<usize>], a: &[Vec3], b: &[Vec3]) -> f64 {
    if heavy_ids.is_empty() {
        return 0.0;
    }
    let nh = heavy_ids.len() as f64;
    let mut best_msd = f64::MAX;
    for p in autos {
        let mut s = 0.0;
        for (i, &hi) in heavy_ids.iter().enumerate() {
            let hj = heavy_ids[p[i]];
            s += dist_sqr(a[hi], b[hj]);
        }
        if s < best_msd {
            best_msd = s;
        }
    }
    (best_msd / nh).sqrt()
}

fn main() {
    let use_gnina = std::env::args().any(|a| a == "--gnina");
    let args = std::env::args().collect::<Vec<_>>();
    let mut score_lua: Option<std::path::PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--score-lua" && i + 1 < args.len() {
            score_lua = Some(std::path::PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }
    let base = PathBuf::from("build/bench/pb_data/astex_diverse_set");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&base)
        .expect("missing build/bench/pb_data/astex_diverse_set")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();

    let lua_label = score_lua
        .as_ref()
        .map(|p| format!(", lua={}", p.display()))
        .unwrap_or_default();
    println!(
        "=== Astex Diverse Set Benchmark (cofactors kept, sym-corrected RMSD, box=22³, ex=8/16, gnina={use_gnina}{lua_label}) ==="
    );
    if use_gnina {
        println!(
            "{:<12} {:>4} {:>4} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
            "Complex",
            "Hvy",
            "Tors",
            "Sym1",
            "Gnn1",
            "Cons1",
            "Sym5",
            "Sym9",
            "CNNp",
            "Dock(s)",
            "Gnn(s)"
        );
    } else {
        println!(
            "{:<12} {:>4} {:>4} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
            "Complex", "Hvy", "Tors", "Raw1", "Sym1", "Sym5", "Sym9", "Aff1", "Time(s)"
        );
    }

    let mut evaluated = 0usize;
    let mut skipped = 0usize;
    let (mut raw1_ok, mut sym1_ok, mut gnn1_ok, mut cons1_ok, mut sym5_ok, mut sym9_ok) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut sym1_rmsds = Vec::new();
    let mut gnn1_rmsds = Vec::new();
    let mut cons1_rmsds = Vec::new();
    let mut sum_time = 0.0f64;
    let mut sum_gnn_time = 0.0f64;

    for dir in dirs {
        let id = dir.file_name().unwrap().to_string_lossy().to_string();
        let pdb_path = dir.join(format!("{id}_protein.pdb"));
        let sdf_path = dir.join(format!("{id}_ligand.sdf"));

        let Ok(rec_txt) = std::fs::read_to_string(&pdb_path) else {
            skipped += 1;
            continue;
        };
        let Ok(rec) = Receptor::from_pdb(&rec_txt) else {
            skipped += 1;
            continue;
        };
        let Ok(sdf) = Sdf::load(&sdf_path) else {
            skipped += 1;
            continue;
        };
        let Ok(lig) = ligand_from_generic(&sdf.atoms, &sdf.bonds) else {
            skipped += 1;
            continue;
        };

        let ref_coords: Vec<Vec3> = lig.atoms.iter().map(|a| a.coords).collect();
        let heavy_ids: Vec<usize> = (0..lig.n_ligand)
            .filter(|&i| !lig.atoms[i].is_hydrogen())
            .collect();
        let nh = heavy_ids.len().max(1) as f64;
        let center = [
            heavy_ids.iter().map(|&i| ref_coords[i][0]).sum::<f64>() / nh,
            heavy_ids.iter().map(|&i| ref_coords[i][1]).sum::<f64>() / nh,
            heavy_ids.iter().map(|&i| ref_coords[i][2]).sum::<f64>() / nh,
        ];
        let autos = heavy_automorphisms(&sdf, 1024);

        let mut cfg = DockConfig::new(center, [22.0, 22.0, 22.0]);
        cfg.exhaustiveness = cfg.adaptive_exhaustiveness(&lig);
        cfg.num_poses = 9;
        cfg.seed = 0;
        cfg.custom_score_lua = score_lua.clone();

        let t0 = Instant::now();
        let poses = dock(&rec, &lig, &cfg);
        let dt = t0.elapsed().as_secs_f64();
        if poses.is_empty() {
            skipped += 1;
            continue;
        }

        let raw1 = heavy_rmsd(&lig, &poses[0].coords, &ref_coords);
        let s1 = sym_heavy_rmsd(&heavy_ids, &autos, &poses[0].coords, &ref_coords);
        let s5 = poses
            .iter()
            .take(5)
            .map(|p| sym_heavy_rmsd(&heavy_ids, &autos, &p.coords, &ref_coords))
            .fold(f64::MAX, f64::min);
        let s9 = poses
            .iter()
            .take(9)
            .map(|p| sym_heavy_rmsd(&heavy_ids, &autos, &p.coords, &ref_coords))
            .fold(f64::MAX, f64::min);

        evaluated += 1;
        sum_time += dt;
        sym1_rmsds.push(s1);
        if raw1 < 2.0 {
            raw1_ok += 1;
        }
        if s1 < 2.0 {
            sym1_ok += 1;
        }
        if s5 < 2.0 {
            sym5_ok += 1;
        }
        if s9 < 2.0 {
            sym9_ok += 1;
        }

        if use_gnina {
            let tg = Instant::now();
            let cons_rescored =
                rescore_poses_consensus(&rec, &lig, &poses).expect("gnina consensus");
            let dt_g = tg.elapsed().as_secs_f64();
            let (cons_idx, cons_g, _cons_score) = cons_rescored[0];
            let (gnn_idx, gnn_g, _) = *cons_rescored
                .iter()
                .max_by(|a, b| a.1.cnn_score.total_cmp(&b.1.cnn_score))
                .unwrap();
            let g1 = sym_heavy_rmsd(&heavy_ids, &autos, &poses[gnn_idx].coords, &ref_coords);
            let c1 = sym_heavy_rmsd(&heavy_ids, &autos, &poses[cons_idx].coords, &ref_coords);
            sum_gnn_time += dt_g;
            gnn1_rmsds.push(g1);
            cons1_rmsds.push(c1);
            if g1 < 2.0 {
                gnn1_ok += 1;
            }
            if c1 < 2.0 {
                cons1_ok += 1;
            }
            println!(
                "{:<12} {:>4} {:>4} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.3} {:>7.2} {:>7.2}",
                id,
                heavy_ids.len(),
                lig.num_torsions(),
                s1,
                g1,
                c1,
                s5,
                s9,
                gnn_g.cnn_score.max(cons_g.cnn_score),
                dt,
                dt_g
            );
        } else {
            println!(
                "{:<12} {:>4} {:>4} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2}",
                id,
                heavy_ids.len(),
                lig.num_torsions(),
                raw1,
                s1,
                s5,
                s9,
                poses[0].affinity,
                dt
            );
        }
    }

    if evaluated > 0 {
        sym1_rmsds.sort_by(|a, b| a.total_cmp(b));
        let median_s1 = sym1_rmsds[sym1_rmsds.len() / 2];
        let pct = |k: usize| 100.0 * (k as f64) / (evaluated as f64);
        println!("--- Summary (evaluated={evaluated}, skipped={skipped}) ---");
        println!(
            "Raw Top-1 RMSD < 2.0 Å : {raw1_ok}/{evaluated} ({:.1}%)",
            pct(raw1_ok)
        );
        println!(
            "Sym Top-1 RMSD < 2.0 Å : {sym1_ok}/{evaluated} ({:.1}%)",
            pct(sym1_ok)
        );
        if use_gnina {
            gnn1_rmsds.sort_by(|a, b| a.total_cmp(b));
            cons1_rmsds.sort_by(|a, b| a.total_cmp(b));
            let median_g1 = gnn1_rmsds[gnn1_rmsds.len() / 2];
            let median_c1 = cons1_rmsds[cons1_rmsds.len() / 2];
            println!(
                "GNINA Top-1 RMSD < 2.0 Å    : {gnn1_ok}/{evaluated} ({:.1}%)",
                pct(gnn1_ok)
            );
            println!(
                "Consensus Top-1 RMSD < 2.0 Å: {cons1_ok}/{evaluated} ({:.1}%)",
                pct(cons1_ok)
            );
            println!("Median GNINA Top-1 RMSD     : {median_g1:.2} Å");
            println!("Median Consensus Top-1 RMSD : {median_c1:.2} Å");
            println!(
                "Mean GNINA rescore time     : {:.2} s/complex",
                sum_gnn_time / (evaluated as f64)
            );
        }
        println!(
            "Sym Top-5 RMSD < 2.0 Å : {sym5_ok}/{evaluated} ({:.1}%)",
            pct(sym5_ok)
        );
        println!(
            "Sym Top-9 RMSD < 2.0 Å : {sym9_ok}/{evaluated} ({:.1}%)",
            pct(sym9_ok)
        );
        println!("Median Sym Top-1 RMSD  : {median_s1:.2} Å");
        println!(
            "Mean wall time         : {:.2} s/complex",
            sum_time / (evaluated as f64)
        );
    }
}
