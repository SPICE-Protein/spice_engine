//! PoseBusters v2 Benchmark (428 / 308 complexes, Zenodo 8278563):
//! Evaluates symmetry-corrected heavy-atom RMSD (< 2.0 Å) AND PoseBusters physical
//! validity (finite coords, covalent bond-length preservation, no internal steric clash,
//! no protein-ligand steric clash).
#![cfg(feature = "dock")]

use std::collections::{HashMap, VecDeque};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use bio_files::{AtomGeneric, BondGeneric, Sdf};
use na_seq::Element;
use spice_engine::dock::atom::{AD_CA, AD_FE, AD_MG, AD_MN, AD_NONE, AD_ZN, xs_radius};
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

struct PbChecker {
    /// `(lig_idx_a, lig_idx_b, ref_bond_len)` for heavy-atom covalent bonds.
    bonds: Vec<(usize, usize, f64)>,
    /// `(lig_idx_a, lig_idx_b)` for heavy-atom pairs with graph distance >= 3.
    nonbonded_pairs: Vec<(usize, usize)>,
}

#[derive(Default, Clone, Copy)]
struct PbReport {
    nonfinite: bool,
    bond_fail: bool,
    intra_clash: bool,
    inter_clash: bool,
}

impl PbReport {
    fn is_valid(&self) -> bool {
        !self.nonfinite && !self.bond_fail && !self.intra_clash && !self.inter_clash
    }
    fn reason(&self) -> &'static str {
        if self.is_valid() {
            "yes"
        } else if self.nonfinite {
            "NO:nan"
        } else if self.bond_fail {
            "NO:bond"
        } else if self.intra_clash {
            "NO:intra"
        } else {
            "NO:clash"
        }
    }
}

impl PbChecker {
    fn new(lig: &Ligand, sdf: &Sdf) -> Self {
        let lig_heavy: Vec<usize> = (0..lig.n_ligand)
            .filter(|&i| !lig.atoms[i].is_hydrogen())
            .collect();

        // Map SDF atom serial_number -> Ligand heavy atom index via initial coordinates.
        let mut sdf_sn_to_lig: HashMap<u32, usize> = HashMap::new();
        for sa in &sdf.atoms {
            if sa.element == Element::Hydrogen {
                continue;
            }
            let sp = [sa.posit.x, sa.posit.y, sa.posit.z];
            let mut best = None;
            let mut best_d2 = 1e-4;
            for &li in &lig_heavy {
                let d2 = dist_sqr(sp, lig.atoms[li].coords);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some(li);
                }
            }
            if let Some(li) = best {
                sdf_sn_to_lig.insert(sa.serial_number, li);
            }
        }

        let mut bonds = Vec::new();
        let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for b in &sdf.bonds {
            if let (Some(&la), Some(&lb)) = (
                sdf_sn_to_lig.get(&b.atom_0_sn),
                sdf_sn_to_lig.get(&b.atom_1_sn),
            ) {
                if la != lb {
                    let r0 = dist_sqr(lig.atoms[la].coords, lig.atoms[lb].coords).sqrt();
                    if la < lb {
                        bonds.push((la, lb, r0));
                    } else {
                        bonds.push((lb, la, r0));
                    }
                    adj.entry(la).or_default().push(lb);
                    adj.entry(lb).or_default().push(la);
                }
            }
        }

        // BFS shortest path from each heavy atom to find pairs with graph distance >= 3.
        let mut nonbonded_pairs = Vec::new();
        for (i, &u) in lig_heavy.iter().enumerate() {
            let mut dist_map: HashMap<usize, usize> = HashMap::new();
            let mut q = VecDeque::new();
            dist_map.insert(u, 0);
            q.push_back(u);
            while let Some(cur) = q.pop_front() {
                let d = dist_map[&cur];
                if d >= 3 {
                    continue;
                }
                if let Some(nbrs) = adj.get(&cur) {
                    for &nxt in nbrs {
                        if !dist_map.contains_key(&nxt) {
                            dist_map.insert(nxt, d + 1);
                            q.push_back(nxt);
                        }
                    }
                }
            }
            for &v in &lig_heavy[(i + 1)..] {
                if dist_map.get(&v).copied().unwrap_or(usize::MAX) >= 3 {
                    nonbonded_pairs.push((u, v));
                }
            }
        }

        Self {
            bonds,
            nonbonded_pairs,
        }
    }

    fn check(&self, rec: &Receptor, lig: &Ligand, coords: &[Vec3]) -> PbReport {
        let mut rep = PbReport::default();
        // 1. Finite coordinates
        if coords.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
            rep.nonfinite = true;
            return rep;
        }
        // 2. Covalent bond lengths preserved within ±0.25 Å
        for &(a, b, r0) in &self.bonds {
            let r = dist_sqr(coords[a], coords[b]).sqrt();
            if (r - r0).abs() > 0.25 {
                rep.bond_fail = true;
                break;
            }
        }
        // 3. No internal non-bonded heavy-atom clash (< 0.70 * (r_i + r_j))
        for &(a, b) in &self.nonbonded_pairs {
            let ra = xs_radius(lig.atoms[a].xs);
            let rb = xs_radius(lig.atoms[b].xs);
            let min_d = 0.70 * (ra + rb);
            if dist_sqr(coords[a], coords[b]) < min_d * min_d {
                rep.intra_clash = true;
                break;
            }
        }
        // 4. No protein–ligand heavy-atom steric clash (< 0.75 * (r_lig + r_rec), metal >= 1.6 Å)
        'outer: for (li, la) in lig.atoms[..lig.n_ligand].iter().enumerate() {
            if la.is_hydrogen() {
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
                if dist_sqr(lp, ra.coords) < min_d * min_d {
                    rep.inter_clash = true;
                    break 'outer;
                }
            }
        }
        rep
    }

    fn is_valid(&self, rec: &Receptor, lig: &Ligand, coords: &[Vec3]) -> bool {
        self.check(rec, lig, coords).is_valid()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir = PathBuf::from("build/bench/posebusters_benchmark_set");
    let mut limit: Option<usize> = None;
    let mut ids_filter: Option<std::collections::HashSet<String>> = None;
    let mut use_gnina = false;
    let mut csv_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--limit" if i + 1 < args.len() => {
                limit = args[i + 1].parse().ok();
                i += 2;
            }
            "--ids" if i + 1 < args.len() => {
                let txt =
                    std::fs::read_to_string(&args[i + 1]).unwrap_or_else(|_| args[i + 1].clone());
                let set: std::collections::HashSet<String> = txt
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .collect();
                ids_filter = Some(set);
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
        let mut f = std::fs::File::create(p).expect("create PoseBusters CSV");
        writeln!(
            f,
            "complex,heavy_atoms,torsions,vina_sym1_rmsd,gnina_top1_rmsd,cons_top1_rmsd,pb_valid,sym5_rmsd,sym9_rmsd,dock_s,gnina_s"
        )
        .unwrap();
        f
    });

    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("missing {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .filter(|p| {
            ids_filter
                .as_ref()
                .map(|set| {
                    p.file_name()
                        .is_some_and(|n| set.contains(&*n.to_string_lossy()))
                })
                .unwrap_or(true)
        })
        .collect();
    dirs.sort();
    if let Some(lim) = limit {
        dirs.truncate(lim);
    }

    println!(
        "=== PoseBusters v2 Benchmark (dir={}, gnina={use_gnina}, adaptive_exh=8/16/24/32) ===",
        dir.display()
    );
    if use_gnina {
        println!(
            "{:<14} {:>4} {:>4} {:>7} {:>7} {:>7} {:>6} {:>7} {:>7} {:>7}",
            "Complex", "Hvy", "Tors", "Sym1", "Gnn1", "Cons1", "PB-OK", "Sym5", "Sym9", "Time(s)"
        );
    } else {
        println!(
            "{:<14} {:>4} {:>4} {:>7} {:>6} {:>7} {:>7} {:>7}",
            "Complex", "Hvy", "Tors", "Sym1", "PB-OK", "Sym5", "Sym9", "Time(s)"
        );
    }

    let mut evaluated = 0usize;
    let mut skipped = 0usize;
    let (mut sym1_ok, mut gnn1_ok, mut cons1_ok, mut cons1_pb_ok, mut sym1_pb_ok) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut sym5_ok, mut sym9_ok) = (0usize, 0usize);
    let mut rmsds = Vec::new();
    let mut sum_dock_t = 0.0f64;
    let mut sum_gnn_t = 0.0f64;

    for d in dirs {
        let id = d.file_name().unwrap().to_string_lossy().to_string();
        let pdb_path = d.join(format!("{id}_protein.pdb"));
        let sdf_path = d.join(format!("{id}_ligand.sdf"));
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
            .filter(|&k| !lig.atoms[k].is_hydrogen())
            .collect();
        if heavy_ids.is_empty() {
            skipped += 1;
            continue;
        }
        let nh = heavy_ids.len() as f64;
        let center = [
            heavy_ids.iter().map(|&k| ref_coords[k][0]).sum::<f64>() / nh,
            heavy_ids.iter().map(|&k| ref_coords[k][1]).sum::<f64>() / nh,
            heavy_ids.iter().map(|&k| ref_coords[k][2]).sum::<f64>() / nh,
        ];
        let autos = heavy_automorphisms(&sdf.atoms, &sdf.bonds, 512);
        let pb = PbChecker::new(&lig, &sdf);

        let mut min_c = [f64::MAX; 3];
        let mut max_c = [f64::MIN; 3];
        for &k in &heavy_ids {
            for d in 0..3 {
                min_c[d] = min_c[d].min(ref_coords[k][d]);
                max_c[d] = max_c[d].max(ref_coords[k][d]);
            }
        }
        let lig_span = (0..3).map(|d| max_c[d] - min_c[d]).fold(0.0f64, f64::max);
        let box_side = (lig_span + 6.0).max(22.0).min(32.0);
        let mut cfg = DockConfig::new(center, [box_side, box_side, box_side]);
        cfg.exhaustiveness = cfg.adaptive_exhaustiveness(&lig);
        cfg.num_poses = 9;
        cfg.seed = 0;

        let t0 = Instant::now();
        let poses = dock(&rec, &lig, &cfg);
        let dt = t0.elapsed().as_secs_f64();
        if poses.is_empty() {
            skipped += 1;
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

        evaluated += 1;
        sum_dock_t += dt;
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
            let cons = rescore_poses_consensus(&rec, &lig, &poses).expect("gnina consensus");
            let dt_g = tg.elapsed().as_secs_f64();
            sum_gnn_t += dt_g;

            let cons_idx = cons[0].0;
            let gnn_idx = cons
                .iter()
                .max_by(|a, b| a.1.cnn_score.total_cmp(&b.1.cnn_score))
                .unwrap()
                .0;
            let g1 = sym_heavy_rmsd(&heavy_ids, &autos, &poses[gnn_idx].coords, &ref_coords);
            let c1 = sym_heavy_rmsd(&heavy_ids, &autos, &poses[cons_idx].coords, &ref_coords);
            let pb_rep = pb.check(&rec, &lig, &poses[cons_idx].coords);
            let pb_ok = pb_rep.is_valid();
            rmsds.push(c1);
            if g1 < 2.0 {
                gnn1_ok += 1;
            }
            if c1 < 2.0 {
                cons1_ok += 1;
                if pb_ok {
                    cons1_pb_ok += 1;
                }
            }
            println!(
                "{:<14} {:>4} {:>4} {:>7.2} {:>7.2} {:>7.2} {:>8} {:>7.2} {:>7.2} {:>7.2}",
                id,
                heavy_ids.len(),
                lig.num_torsions(),
                s1,
                g1,
                c1,
                pb_rep.reason(),
                s5,
                s9,
                dt + dt_g
            );
            if let Some(ref mut f) = csv_file {
                let _ = writeln!(
                    f,
                    "{id},{},{},{s1:.4},{g1:.4},{c1:.4},{},{s5:.4},{s9:.4},{dt:.4},{dt_g:.4}",
                    heavy_ids.len(),
                    lig.num_torsions(),
                    pb_ok
                );
                let _ = f.flush();
            }
        } else {
            let pb_ok = pb.is_valid(&rec, &lig, &poses[0].coords);
            rmsds.push(s1);
            if s1 < 2.0 && pb_ok {
                sym1_pb_ok += 1;
            }
            println!(
                "{:<14} {:>4} {:>4} {:>7.2} {:>6} {:>7.2} {:>7.2} {:>7.2}",
                id,
                heavy_ids.len(),
                lig.num_torsions(),
                s1,
                if pb_ok { "yes" } else { "NO" },
                s5,
                s9,
                dt
            );
            if let Some(ref mut f) = csv_file {
                let _ = writeln!(
                    f,
                    "{id},{},{},{s1:.4},,,{},{s5:.4},{s9:.4},{dt:.4},0.0000",
                    heavy_ids.len(),
                    lig.num_torsions(),
                    pb_ok
                );
                let _ = f.flush();
            }
        }
    }

    if evaluated > 0 {
        rmsds.sort_by(|a, b| a.total_cmp(b));
        let med = rmsds[rmsds.len() / 2];
        let pct = |k: usize| 100.0 * (k as f64) / (evaluated as f64);
        println!("--- PoseBusters Summary (evaluated={evaluated}, skipped={skipped}) ---");
        println!(
            "Vina Sym Top-1 < 2.0 Å          : {sym1_ok}/{evaluated} ({:.1}%)",
            pct(sym1_ok)
        );
        if use_gnina {
            println!(
                "GNINA Top-1 < 2.0 Å             : {gnn1_ok}/{evaluated} ({:.1}%)",
                pct(gnn1_ok)
            );
            println!(
                "Consensus Top-1 < 2.0 Å         : {cons1_ok}/{evaluated} ({:.1}%)",
                pct(cons1_ok)
            );
            println!(
                "Consensus Top-1 < 2.0 Å & PB-OK : {cons1_pb_ok}/{evaluated} ({:.1}%)",
                pct(cons1_pb_ok)
            );
            println!("Median Consensus Top-1 RMSD     : {med:.2} Å");
            println!(
                "Mean time (dock / rescore)      : {:.2} s / {:.2} s",
                sum_dock_t / evaluated as f64,
                sum_gnn_t / evaluated as f64
            );
        } else {
            println!(
                "Vina Sym Top-1 < 2.0 Å & PB-OK  : {sym1_pb_ok}/{evaluated} ({:.1}%)",
                pct(sym1_pb_ok)
            );
            println!("Median Vina Sym Top-1 RMSD      : {med:.2} Å");
            println!(
                "Mean dock time                  : {:.2} s",
                sum_dock_t / evaluated as f64
            );
        }
        println!(
            "Sym Top-5 < 2.0 Å               : {sym5_ok}/{evaluated} ({:.1}%)",
            pct(sym5_ok)
        );
        println!(
            "Sym Top-9 < 2.0 Å               : {sym9_ok}/{evaluated} ({:.1}%)",
            pct(sym9_ok)
        );
    }
}
