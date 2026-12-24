//! Cross-Docking Benchmark on multi-conformation targets (e.g. LIT-PCBA holo crystal pairs):
//! Docks ligand `j` into non-cognate receptor conformation `i != j` of the same protein target
//! and evaluates symmetry-corrected heavy-atom RMSD (< 2.0 Å).
#![cfg(feature = "dock")]

use std::collections::HashMap;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use bio_files::mol2::Mol2;
use bio_files::{AtomGeneric, BondGeneric};
use na_seq::Element;
use spice_engine::dock::gaff::ligand_from_generic;
use spice_engine::dock::math::{Vec3, dist_sqr};
use spice_engine::dock::*;

fn heavy_automorphisms(
    atoms: &[AtomGeneric],
    bonds: &[BondGeneric],
    cap: usize,
) -> Vec<Vec<usize>> {
    let n = atoms.len();
    let mut sn_to_idx = HashMap::new();
    let mut heavy: Vec<usize> = Vec::new();
    let mut heavy_pos = vec![usize::MAX; n];
    for (i, a) in atoms.iter().enumerate() {
        sn_to_idx.insert(a.serial_number, i);
        if a.element != Element::Hydrogen {
            heavy_pos[i] = heavy.len();
            heavy.push(i);
        }
    }
    let nh = heavy.len();
    let mut adj = vec![Vec::<usize>::new(); nh];
    for b in bonds {
        let (Some(&i0), Some(&i1)) = (sn_to_idx.get(&b.atom_0_sn), sn_to_idx.get(&b.atom_1_sn))
        else {
            continue;
        };
        let u = heavy_pos[i0];
        let v = heavy_pos[i1];
        if u < nh && v < nh && u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    let mut sig = Vec::with_capacity(nh);
    for u in 0..nh {
        let el = atoms[heavy[u]].element.to_letter();
        let mut nbr_els: Vec<String> = adj[u]
            .iter()
            .map(|&v| atoms[heavy[v]].element.to_letter())
            .collect();
        nbr_els.sort();
        sig.push((el, adj[u].len(), nbr_els));
    }
    let mut by_sig: HashMap<_, Vec<usize>> = HashMap::new();
    for (u, s) in sig.iter().enumerate() {
        by_sig.entry(s.clone()).or_default().push(u);
    }
    let mut order: Vec<usize> = (0..nh).collect();
    order.sort_by_key(|&u| by_sig[&sig[u]].len());
    let mut map = vec![usize::MAX; nh];
    let mut used = vec![false; nh];
    let mut out = Vec::new();
    fn dfs(
        step: usize,
        order: &[usize],
        sig: &[(String, usize, Vec<String>)],
        by_sig: &HashMap<(String, usize, Vec<String>), Vec<usize>>,
        adj: &[Vec<usize>],
        map: &mut [usize],
        used: &mut [bool],
        out: &mut Vec<Vec<usize>>,
        cap: usize,
    ) {
        if out.len() >= cap {
            return;
        }
        if step == order.len() {
            out.push(map.to_vec());
            return;
        }
        let u = order[step];
        for &v in &by_sig[&sig[u]] {
            if used[v] {
                continue;
            }
            let ok = adj[u]
                .iter()
                .all(|&un| map[un] == usize::MAX || adj[v].contains(&map[un]));
            if !ok {
                continue;
            }
            map[u] = v;
            used[v] = true;
            dfs(step + 1, order, sig, by_sig, adj, map, used, out, cap);
            used[v] = false;
            map[u] = usize::MAX;
            if out.len() >= cap {
                return;
            }
        }
    }
    dfs(
        0, &order, &sig, &by_sig, &adj, &mut map, &mut used, &mut out, cap,
    );
    if out.is_empty() {
        out.push((0..nh).collect());
    }
    out
}

fn sym_heavy_rmsd(
    heavy_ids: &[usize],
    autos: &[Vec<usize>],
    pose: &[Vec3],
    ref_coords: &[Vec3],
) -> f64 {
    let nh = heavy_ids.len().max(1);
    let mut best_ms = f64::MAX;
    for perm in autos {
        if perm.len() != heavy_ids.len() {
            continue;
        }
        let mut s = 0.0;
        for (i, &j) in perm.iter().enumerate() {
            s += dist_sqr(pose[heavy_ids[i]], ref_coords[heavy_ids[j]]);
        }
        if s < best_ms {
            best_ms = s;
        }
    }
    (best_ms / nh as f64).sqrt()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir = PathBuf::from("build/bench/lit_pcba");
    let mut max_pairs_per_target = 10usize;
    let mut vdw_scale = 1.0f64;
    let mut use_gnina = false;
    let mut csv_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--max-pairs-per-target" if i + 1 < args.len() => {
                max_pairs_per_target = args[i + 1].parse().unwrap_or(10);
                i += 2;
            }
            "--vdw-scale" if i + 1 < args.len() => {
                vdw_scale = args[i + 1].parse().unwrap_or(1.0);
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
        let mut f = std::fs::File::create(p).expect("create Cross-Docking CSV");
        writeln!(
            f,
            "target,receptor,ligand,vina_sym1_rmsd,gnina_top1_rmsd,cons_top1_rmsd,sym5_rmsd,sym9_rmsd,time_s"
        )
        .unwrap();
        f
    });

    let mut target_dirs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("missing {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    target_dirs.sort();

    println!(
        "=== Cross-Docking Benchmark (dir={}, max_pairs/target={}, vdw_scale={:.2}, gnina={use_gnina}) ===",
        dir.display(),
        max_pairs_per_target,
        vdw_scale
    );
    println!(
        "{:<10} {:<16} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "Target", "Rec<-Lig", "Sym1", "Gnn1", "Cons1", "Sym5", "Sym9", "Time(s)"
    );

    let mut total = 0usize;
    let (mut sym1_ok, mut gnn1_ok, mut cons1_ok, mut sym5_ok, mut sym9_ok) = (0, 0, 0, 0, 0);
    let mut sum_time = 0.0f64;

    for tdir in target_dirs {
        let target = tdir.file_name().unwrap().to_string_lossy().to_string();
        let mut templates: Vec<(String, PathBuf, PathBuf)> = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&tdir) {
            for ent in entries.flatten() {
                let p = ent.path();
                let name = ent.file_name().to_string_lossy().to_string();
                if let Some(pdb) = name.strip_suffix("_protein.mol2") {
                    let lig_p = tdir.join(format!("{pdb}_ligand.mol2"));
                    if lig_p.exists() {
                        templates.push((pdb.to_string(), p, lig_p));
                    }
                }
            }
        }
        templates.sort_by(|a, b| a.0.cmp(&b.0));
        if templates.len() < 2 {
            continue;
        }

        let mut pairs = Vec::new();
        for (ri, r) in templates.iter().enumerate() {
            for (li, l) in templates.iter().enumerate() {
                if ri != li {
                    pairs.push((r, l));
                }
            }
        }
        let stride = (pairs.len() / max_pairs_per_target.max(1)).max(1);
        let selected: Vec<_> = pairs
            .into_iter()
            .step_by(stride)
            .take(max_pairs_per_target)
            .collect();

        for ((rec_id, rec_path, _), (lig_id, _, lig_path)) in selected {
            let Ok(rec_mol2) = Mol2::load(rec_path) else {
                continue;
            };
            let Ok(rec) = Receptor::from_mol2(&rec_mol2) else {
                continue;
            };
            let Ok(lig_mol2) = Mol2::load(lig_path) else {
                continue;
            };
            let Ok(lig) = ligand_from_generic(&lig_mol2.atoms, &lig_mol2.bonds) else {
                continue;
            };

            let ref_coords: Vec<Vec3> = lig.atoms.iter().map(|a| a.coords).collect();
            let heavy_ids: Vec<usize> = (0..lig.n_ligand)
                .filter(|&k| !lig.atoms[k].is_hydrogen())
                .collect();
            if heavy_ids.is_empty() {
                continue;
            }
            let nh = heavy_ids.len() as f64;
            let center = [
                heavy_ids.iter().map(|&k| ref_coords[k][0]).sum::<f64>() / nh,
                heavy_ids.iter().map(|&k| ref_coords[k][1]).sum::<f64>() / nh,
                heavy_ids.iter().map(|&k| ref_coords[k][2]).sum::<f64>() / nh,
            ];
            let autos = heavy_automorphisms(&lig_mol2.atoms, &lig_mol2.bonds, 512);

            let mut cfg = DockConfig::new(center, [22.0, 22.0, 22.0]);
            cfg.exhaustiveness = cfg.adaptive_exhaustiveness(&lig);
            cfg.vdw_scale = vdw_scale;
            cfg.num_poses = 9;
            cfg.seed = 0;

            let t0 = Instant::now();
            let poses = dock(&rec, &lig, &cfg);
            let mut dt = t0.elapsed().as_secs_f64();
            if poses.is_empty() {
                continue;
            }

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

            let (mut g1, mut c1) = (s1, s1);
            if use_gnina {
                let tg = Instant::now();
                let cons = rescore_poses_consensus(&rec, &lig, &poses).expect("gnina consensus");
                dt += tg.elapsed().as_secs_f64();
                let cons_idx = cons[0].0;
                let gnn_idx = cons
                    .iter()
                    .max_by(|a, b| a.1.cnn_score.total_cmp(&b.1.cnn_score))
                    .unwrap()
                    .0;
                g1 = sym_heavy_rmsd(&heavy_ids, &autos, &poses[gnn_idx].coords, &ref_coords);
                c1 = sym_heavy_rmsd(&heavy_ids, &autos, &poses[cons_idx].coords, &ref_coords);
            }

            total += 1;
            sum_time += dt;
            if s1 < 2.0 {
                sym1_ok += 1;
            }
            if g1 < 2.0 {
                gnn1_ok += 1;
            }
            if c1 < 2.0 {
                cons1_ok += 1;
            }
            if s5 < 2.0 {
                sym5_ok += 1;
            }
            if s9 < 2.0 {
                sym9_ok += 1;
            }

            println!(
                "{:<10} {:<16} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2}",
                target,
                format!("{rec_id}<-{lig_id}"),
                s1,
                g1,
                c1,
                s5,
                s9,
                dt
            );
            if let Some(ref mut f) = csv_file {
                let _ = writeln!(
                    f,
                    "{target},{rec_id},{lig_id},{s1:.4},{g1:.4},{c1:.4},{s5:.4},{s9:.4},{dt:.4}"
                );
                let _ = f.flush();
            }
        }
    }

    if total > 0 {
        let pct = |k: usize| 100.0 * (k as f64) / (total as f64);
        println!("--- Cross-Docking Summary (pairs={total}) ---");
        println!(
            "Vina Sym Top-1 < 2.0 Å      : {sym1_ok}/{total} ({:.1}%)",
            pct(sym1_ok)
        );
        if use_gnina {
            println!(
                "GNINA Top-1 < 2.0 Å         : {gnn1_ok}/{total} ({:.1}%)",
                pct(gnn1_ok)
            );
            println!(
                "Consensus Top-1 < 2.0 Å     : {cons1_ok}/{total} ({:.1}%)",
                pct(cons1_ok)
            );
        }
        println!(
            "Sym Top-5 < 2.0 Å           : {sym5_ok}/{total} ({:.1}%)",
            pct(sym5_ok)
        );
        println!(
            "Sym Top-9 < 2.0 Å           : {sym9_ok}/{total} ({:.1}%)",
            pct(sym9_ok)
        );
        println!(
            "Mean time / pair            : {:.2} s",
            sum_time / total as f64
        );
    }
}
