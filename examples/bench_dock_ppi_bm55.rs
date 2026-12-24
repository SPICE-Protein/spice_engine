//! Full BM5.5 Unbound–Unbound Protein–Protein Docking & Ablation Benchmark
//! evaluated against Bound complex structures with standard CAPRI (`F_nat`, `iRMSD`, `LRMSD`) and `DockQ`.
#![cfg(feature = "dock")]

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use spice_engine::dock::math::{Vec3, dist_sqr, mat_vec, qnormalize, quat_to_mat};
use spice_engine::dock::ppi::*;

/// Horn (1987) exact 3D superposition: returns `(R, c_src, c_dst)` mapping `src -> dst` via
/// `c_dst + R * (p - c_src)`.
fn kabsch_transform(src: &[Vec3], dst: &[Vec3]) -> ([[f64; 3]; 3], Vec3, Vec3) {
    let n = src.len().min(dst.len());
    if n < 3 {
        return (
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
            [0.0; 3],
        );
    }
    let mut cs = [0.0; 3];
    let mut cd = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            cs[k] += src[i][k];
            cd[k] += dst[i][k];
        }
    }
    for k in 0..3 {
        cs[k] /= n as f64;
        cd[k] /= n as f64;
    }
    let mut s = [[0.0; 3]; 3];
    for i in 0..n {
        let a = [src[i][0] - cs[0], src[i][1] - cs[1], src[i][2] - cs[2]];
        let b = [dst[i][0] - cd[0], dst[i][1] - cd[1], dst[i][2] - cd[2]];
        for r in 0..3 {
            for c in 0..3 {
                s[r][c] += a[r] * b[c];
            }
        }
    }
    let mut k_mat = [
        [
            s[0][0] + s[1][1] + s[2][2],
            s[1][2] - s[2][1],
            s[2][0] - s[0][2],
            s[0][1] - s[1][0],
        ],
        [
            s[1][2] - s[2][1],
            s[0][0] - s[1][1] - s[2][2],
            s[0][1] + s[1][0],
            s[2][0] + s[0][2],
        ],
        [
            s[2][0] - s[0][2],
            s[0][1] + s[1][0],
            -s[0][0] + s[1][1] - s[2][2],
            s[1][2] + s[2][1],
        ],
        [
            s[0][1] - s[1][0],
            s[2][0] + s[0][2],
            s[1][2] + s[2][1],
            -s[0][0] - s[1][1] + s[2][2],
        ],
    ];
    let mut v = [[0.0; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..32 {
        let (mut p, mut q, mut mx) = (0, 1, 0.0f64);
        for i in 0..4 {
            for j in (i + 1)..4 {
                if k_mat[i][j].abs() > mx {
                    mx = k_mat[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if mx < 1e-12 {
            break;
        }
        let app = k_mat[p][p];
        let aqq = k_mat[q][q];
        let apq = k_mat[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let sn = t * c;
        k_mat[p][p] = app - t * apq;
        k_mat[q][q] = aqq + t * apq;
        k_mat[p][q] = 0.0;
        k_mat[q][p] = 0.0;
        for r in 0..4 {
            if r != p && r != q {
                let krp = k_mat[r][p];
                let krq = k_mat[r][q];
                k_mat[r][p] = c * krp - sn * krq;
                k_mat[p][r] = k_mat[r][p];
                k_mat[r][q] = sn * krp + c * krq;
                k_mat[q][r] = k_mat[r][q];
            }
        }
        for r in 0..4 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - sn * vrq;
            v[r][q] = sn * vrp + c * vrq;
        }
    }
    let best = (0..4)
        .max_by(|&a, &b| k_mat[a][a].total_cmp(&k_mat[b][b]))
        .unwrap_or(0);
    let q = qnormalize([v[0][best], v[1][best], v[2][best], v[3][best]]);
    (quat_to_mat(q), cs, cd)
}

fn apply_kabsch(p: Vec3, rot: &[[f64; 3]; 3], cs: Vec3, cd: Vec3) -> Vec3 {
    let r = mat_vec(rot, [p[0] - cs[0], p[1] - cs[1], p[2] - cs[2]]);
    [cd[0] + r[0], cd[1] + r[1], cd[2] + r[2]]
}

fn extract_residues(prot: &PpiProtein) -> Vec<(u8, Option<usize>)> {
    let max_res = prot.atoms.iter().map(|a| a.residue_idx).max().unwrap_or(0);
    let mut res = vec![(20u8, None); max_res + 1];
    for (i, a) in prot.atoms.iter().enumerate() {
        res[a.residue_idx].0 = a.aa_idx;
        if a.is_ca && res[a.residue_idx].1.is_none() {
            res[a.residue_idx].1 = Some(i);
        }
    }
    res
}

/// Match residues between unbound and bound proteins:
/// 1) Fast exact `(chain, resseq)` match if >= 50% of the smaller chain matches;
/// 2) Fallback to Needleman–Wunsch sequence alignment (handles renamed chains / offsets).
fn match_residues(
    u_prot: &PpiProtein,
    u_keys: &[(char, i32)],
    b_prot: &PpiProtein,
    b_keys: &[(char, i32)],
) -> Vec<(usize, usize)> {
    let u_res = extract_residues(u_prot);
    let b_res = extract_residues(b_prot);

    let mut b_by_key: HashMap<(char, i32), usize> = HashMap::new();
    for (bi, &k) in b_keys.iter().enumerate() {
        b_by_key.entry(k).or_insert(bi);
    }
    let mut exact = Vec::new();
    for (ui, &k) in u_keys.iter().enumerate() {
        if let Some(&bi) = b_by_key.get(&k) {
            if u_res[ui].1.is_some() && b_res[bi].1.is_some() {
                exact.push((ui, bi));
            }
        }
    }
    let min_len = u_res.len().min(b_res.len());
    if exact.len() >= 10 && exact.len() * 2 >= min_len {
        return exact;
    }

    // Needleman–Wunsch global alignment on `aa_idx`
    let nu = u_res.len();
    let nb = b_res.len();
    let w = nb + 1;
    let mut dp = vec![0i32; (nu + 1) * w];
    let mut bt = vec![0u8; (nu + 1) * w]; // 1: diag, 2: up (gap in b), 3: left (gap in u)
    for i in 1..=nu {
        dp[i * w] = -(i as i32) * 2;
        bt[i * w] = 2;
    }
    for j in 1..=nb {
        dp[j] = -(j as i32) * 2;
        bt[j] = 3;
    }
    for i in 1..=nu {
        for j in 1..=nb {
            let s_diag = dp[(i - 1) * w + (j - 1)]
                + if u_res[i - 1].0 == b_res[j - 1].0 {
                    3
                } else {
                    -1
                };
            let s_up = dp[(i - 1) * w + j] - 2;
            let s_left = dp[i * w + (j - 1)] - 2;
            let (best, dir) = if s_diag >= s_up && s_diag >= s_left {
                (s_diag, 1)
            } else if s_up >= s_left {
                (s_up, 2)
            } else {
                (s_left, 3)
            };
            dp[i * w + j] = best;
            bt[i * w + j] = dir;
        }
    }
    let mut aligned = Vec::new();
    let (mut i, mut j) = (nu, nb);
    while i > 0 || j > 0 {
        match bt[i * w + j] {
            1 => {
                if u_res[i - 1].0 == b_res[j - 1].0
                    && u_res[i - 1].1.is_some()
                    && b_res[j - 1].1.is_some()
                {
                    aligned.push((i - 1, j - 1));
                }
                i -= 1;
                j -= 1;
            }
            2 => i -= 1,
            _ => j -= 1,
        }
    }
    aligned.reverse();
    aligned
}

struct UnboundEvalContext<'a> {
    rec_u: &'a PpiProtein,
    lig_u: &'a PpiProtein,
    lig_b_coords: Vec<Vec3>,
    lig_ca_pairs: Vec<(usize, usize)>,
    native_contacts: HashSet<(usize, usize)>,
    iface_rec_u_ca: Vec<usize>,
    iface_rec_b_pos: Vec<Vec3>,
    iface_lig_u_ca: Vec<usize>,
    iface_lig_b_pos: Vec<Vec3>,
}

impl<'a> UnboundEvalContext<'a> {
    fn new(
        rec_u: &'a PpiProtein,
        rec_u_keys: &[(char, i32)],
        lig_u: &'a PpiProtein,
        lig_u_keys: &[(char, i32)],
        rec_b: &PpiProtein,
        rec_b_keys: &[(char, i32)],
        lig_b: &PpiProtein,
        lig_b_keys: &[(char, i32)],
    ) -> Option<Self> {
        let r_u_res = extract_residues(rec_u);
        let r_b_res = extract_residues(rec_b);
        let l_u_res = extract_residues(lig_u);
        let l_b_res = extract_residues(lig_b);

        let rec_pairs = match_residues(rec_u, rec_u_keys, rec_b, rec_b_keys);
        let lig_pairs = match_residues(lig_u, lig_u_keys, lig_b, lig_b_keys);
        if rec_pairs.len() < 3 || lig_pairs.is_empty() {
            return None;
        }

        let mut src_ca = Vec::with_capacity(rec_pairs.len());
        let mut dst_ca = Vec::with_capacity(rec_pairs.len());
        let mut rec_b_to_u: HashMap<usize, usize> = HashMap::with_capacity(rec_pairs.len());
        for &(ui, bi) in &rec_pairs {
            rec_b_to_u.insert(bi, ui);
            if let (Some(u_ca), Some(b_ca)) = (r_u_res[ui].1, r_b_res[bi].1) {
                src_ca.push(rec_b.atoms[b_ca].pos);
                dst_ca.push(rec_u.atoms[u_ca].pos);
            }
        }
        let (rot, cs, cd) = kabsch_transform(&src_ca, &dst_ca);
        let rec_b_coords: Vec<Vec3> = rec_b
            .atoms
            .iter()
            .map(|a| apply_kabsch(a.pos, &rot, cs, cd))
            .collect();
        let lig_b_coords: Vec<Vec3> = lig_b
            .atoms
            .iter()
            .map(|a| apply_kabsch(a.pos, &rot, cs, cd))
            .collect();

        let mut lig_ca_pairs = Vec::with_capacity(lig_pairs.len());
        let mut lig_b_to_u: HashMap<usize, usize> = HashMap::with_capacity(lig_pairs.len());
        for &(ui, bi) in &lig_pairs {
            lig_b_to_u.insert(bi, ui);
            if let (Some(u_ca), Some(b_ca)) = (l_u_res[ui].1, l_b_res[bi].1) {
                lig_ca_pairs.push((u_ca, b_ca));
            }
        }
        if lig_ca_pairs.is_empty() {
            return None;
        }

        let mut native_contacts = HashSet::new();
        let mut iface_rec_b = HashSet::new();
        let mut iface_lig_b = HashSet::new();
        for (ri, ra) in rec_b.atoms.iter().enumerate() {
            let Some(&ru_idx) = rec_b_to_u.get(&ra.residue_idx) else {
                continue;
            };
            let rp = rec_b_coords[ri];
            for (li, la) in lig_b.atoms.iter().enumerate() {
                let Some(&lu_idx) = lig_b_to_u.get(&la.residue_idx) else {
                    continue;
                };
                let d2 = dist_sqr(rp, lig_b_coords[li]);
                if d2 < 100.0 {
                    iface_rec_b.insert((ru_idx, ra.residue_idx));
                    iface_lig_b.insert((lu_idx, la.residue_idx));
                    if d2 < 25.0 {
                        native_contacts.insert((ru_idx, lu_idx));
                    }
                }
            }
        }
        if native_contacts.is_empty() {
            return None;
        }

        let mut iface_rec_u_ca = Vec::new();
        let mut iface_rec_b_pos = Vec::new();
        for (ui, bi) in iface_rec_b {
            if let (Some(u_ca), Some(b_ca)) = (r_u_res[ui].1, r_b_res[bi].1) {
                iface_rec_u_ca.push(u_ca);
                iface_rec_b_pos.push(rec_b_coords[b_ca]);
            }
        }
        let mut iface_lig_u_ca = Vec::new();
        let mut iface_lig_b_pos = Vec::new();
        for (ui, bi) in iface_lig_b {
            if let (Some(u_ca), Some(b_ca)) = (l_u_res[ui].1, l_b_res[bi].1) {
                iface_lig_u_ca.push(u_ca);
                iface_lig_b_pos.push(lig_b_coords[b_ca]);
            }
        }

        Some(Self {
            rec_u,
            lig_u,
            lig_b_coords,
            lig_ca_pairs,
            native_contacts,
            iface_rec_u_ca,
            iface_rec_b_pos,
            iface_lig_u_ca,
            iface_lig_b_pos,
        })
    }

    fn eval(&self, pose_coords: &[Vec3]) -> DockQMetrics {
        let mut l2 = 0.0;
        for &(ui, bi) in &self.lig_ca_pairs {
            l2 += dist_sqr(pose_coords[ui], self.lig_b_coords[bi]);
        }
        let lrmsd = (l2 / self.lig_ca_pairs.len() as f64).sqrt();

        let mut mod_iface =
            Vec::with_capacity(self.iface_rec_u_ca.len() + self.iface_lig_u_ca.len());
        let mut nat_iface =
            Vec::with_capacity(self.iface_rec_b_pos.len() + self.iface_lig_b_pos.len());
        for (&ui, &bp) in self.iface_rec_u_ca.iter().zip(&self.iface_rec_b_pos) {
            mod_iface.push(self.rec_u.atoms[ui].pos);
            nat_iface.push(bp);
        }
        for (&ui, &bp) in self.iface_lig_u_ca.iter().zip(&self.iface_lig_b_pos) {
            mod_iface.push(pose_coords[ui]);
            nat_iface.push(bp);
        }
        let irmsd = if mod_iface.len() >= 3 {
            superposed_rmsd(&mod_iface, &nat_iface)
        } else {
            lrmsd
        };

        let mut recovered = HashSet::new();
        for ra in &self.rec_u.atoms {
            let rk = ra.residue_idx;
            for (li, &lp) in pose_coords.iter().enumerate() {
                if dist_sqr(ra.pos, lp) < 25.0 {
                    let lk = self.lig_u.atoms[li].residue_idx;
                    if self.native_contacts.contains(&(rk, lk)) {
                        recovered.insert((rk, lk));
                    }
                }
            }
        }
        let fnat = recovered.len() as f64 / self.native_contacts.len() as f64;
        let dockq =
            (fnat + 1.0 / (1.0 + (irmsd / 1.5).powi(2)) + 1.0 / (1.0 + (lrmsd / 8.5).powi(2)))
                / 3.0;

        DockQMetrics {
            fnat,
            irmsd,
            lrmsd,
            dockq,
            quality: CapriQuality::from_dockq(dockq),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = PathBuf::from("build/bench/bm55_unbound/structures");
    let mut mode_str = "auto".to_string();
    let mut mode = PpiDockMode::Auto;
    let mut ablation = PpiAblationConfig::default();
    let mut abl_tags: Vec<String> = Vec::new();
    let mut so3_n: usize = SO3_FINE;
    let mut shard: Option<(usize, usize)> = None;
    let mut limit: Option<usize> = None;
    let mut csv_path: Option<String> = std::env::var("BENCH_CSV_OUT").ok();
    let mut dump_poses_dir: Option<PathBuf> = None;
    let mut score_lua: Option<PathBuf> = None;
    let mut rec_anm_modes = 0usize;
    let mut max_conformers = 8usize;
    let mut rec_anm_rmsd = 1.5f64;
    let mut lig_anm_modes = 0usize;
    let mut lig_anm_rmsd = 1.0f64;
    let mut top_per_rotation = 1usize;
    let mut secondary_peaks = 1usize;
    let mut max_hits = 2000usize;
    let mut adaptive_sampling = true;
    let mut diverse_clusters = false;
    let mut audit_sampling: Option<PathBuf> = None;
    let mut filters: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode_str = args[i + 1].to_ascii_lowercase();
                mode = match mode_str.as_str() {
                    "auto" => PpiDockMode::Auto,
                    "fft" => PpiDockMode::ForcePocketFft,
                    "surface" => PpiDockMode::ForceSurfaceChem,
                    other => panic!("unknown --mode {other}"),
                };
                i += 2;
            }
            "--ablate" if i + 1 < args.len() => {
                let tag = args[i + 1].to_ascii_lowercase();
                match tag.as_str() {
                    "no-gbsa" => ablation.enable_gbsa = false,
                    "no-chpi" => ablation.enable_ch_pi = false,
                    "no-relax" => ablation.enable_sidechain_relax = false,
                    "no-funnel" => ablation.enable_funnel_cluster = false,
                    other => panic!("unknown --ablate {other}"),
                }
                abl_tags.push(tag);
                i += 2;
            }
            "--so3" if i + 1 < args.len() => {
                so3_n = args[i + 1].parse().expect("invalid --so3");
                i += 2;
            }
            "--shard" if i + 1 < args.len() => {
                let parts: Vec<&str> = args[i + 1].split('/').collect();
                assert_eq!(parts.len(), 2, "expected --shard k/n");
                shard = Some((parts[0].parse().unwrap(), parts[1].parse().unwrap()));
                i += 2;
            }
            "--limit" if i + 1 < args.len() => {
                limit = Some(args[i + 1].parse().expect("invalid --limit"));
                i += 2;
            }
            "--csv" if i + 1 < args.len() => {
                csv_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--diverse-clusters" => {
                diverse_clusters = true;
                i += 1;
            }
            "--audit-sampling" if i + 1 < args.len() => {
                audit_sampling = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--dump-poses" if i + 1 < args.len() => {
                dump_poses_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--score-lua" if i + 1 < args.len() => {
                score_lua = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rec-anm-modes" if i + 1 < args.len() => {
                rec_anm_modes = args[i + 1].parse().expect("invalid --rec-anm-modes");
                i += 2;
            }
            "--max-conformers" if i + 1 < args.len() => {
                max_conformers = args[i + 1].parse().expect("invalid --max-conformers");
                i += 2;
            }
            "--rec-anm-rmsd" if i + 1 < args.len() => {
                rec_anm_rmsd = args[i + 1].parse().expect("invalid --rec-anm-rmsd");
                i += 2;
            }
            "--lig-anm-modes" if i + 1 < args.len() => {
                lig_anm_modes = args[i + 1].parse().expect("invalid --lig-anm-modes");
                i += 2;
            }
            "--lig-anm-rmsd" if i + 1 < args.len() => {
                lig_anm_rmsd = args[i + 1].parse().expect("invalid --lig-anm-rmsd");
                i += 2;
            }
            "--top-per-rotation" if i + 1 < args.len() => {
                top_per_rotation = args[i + 1].parse().expect("invalid --top-per-rotation");
                i += 2;
            }
            "--secondary-peaks" if i + 1 < args.len() => {
                secondary_peaks = args[i + 1].parse().expect("invalid --secondary-peaks");
                i += 2;
            }
            "--max-hits" if i + 1 < args.len() => {
                max_hits = args[i + 1].parse().expect("invalid --max-hits");
                i += 2;
            }
            "--adaptive-sampling" if i + 1 < args.len() => {
                adaptive_sampling = args[i + 1].parse().expect("invalid --adaptive-sampling");
                i += 2;
            }
            other if !other.starts_with('-') => {
                filters.push(other.to_ascii_uppercase());
                i += 1;
            }
            other => panic!("unknown arg {other}"),
        }
    }

    let abl_label = if abl_tags.is_empty() {
        "full".to_string()
    } else {
        abl_tags.join("+")
    };

    let mut pdbs: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("missing dir {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("._") {
                return None;
            }
            name.strip_suffix("_r_u.pdb").map(|p| p.to_string())
        })
        .collect();
    pdbs.sort();
    if !filters.is_empty() {
        pdbs.retain(|p| filters.iter().any(|f| f == &p.to_ascii_uppercase()));
    }
    if let Some((k, n)) = shard {
        pdbs = pdbs
            .into_iter()
            .enumerate()
            .filter(|(idx, _)| idx % n == k)
            .map(|(_, p)| p)
            .collect();
    }
    if let Some(lim) = limit {
        pdbs.truncate(lim);
    }

    let mut cfg = PpiDockConfig::default();
    cfg.mode = mode;
    cfg.diverse_pocket_clusters = diverse_clusters || cfg.diverse_pocket_clusters;
    cfg.ablation = ablation;
    cfg.custom_score_lua = score_lua;
    cfg.rec_anm_modes = rec_anm_modes;
    cfg.max_conformers = max_conformers.max(1);
    cfg.rec_anm_rmsd = rec_anm_rmsd.max(0.0);
    cfg.lig_anm_modes = lig_anm_modes;
    cfg.lig_anm_rmsd = lig_anm_rmsd.max(0.0);
    cfg.grid.top_per_rotation = top_per_rotation.max(1);
    cfg.grid.secondary_peaks = secondary_peaks;
    cfg.grid.max_hits = max_hits.max(100);
    cfg.adaptive_sampling.enabled = adaptive_sampling;
    cfg.num_rotations = so3_n;
    if so3_n <= 12_000 {
        cfg.zoom_top_k = 150;
        cfg.zoom_angle_deg = 4.5;
    }

    if let Some(ref d) = dump_poses_dir {
        std::fs::create_dir_all(d).expect("create dump-poses dir");
    }

    let mut csv_file = csv_path.map(|p| {
        let mut f = std::fs::File::create(&p).expect("create csv");
        writeln!(
            f,
            "pdb,mode,ablation,regime,rec_n,lig_n,top1_dq,top5_dq,top10_dq,best50_dq,best_all_dq,top1_fnat,top1_irmsd,top1_lrmsd,best10_lrmsd,best_rank,best_fnat,best_irmsd,best_lrmsd,top1_sasa,time_s"
        )
        .expect("write csv header");
        f.flush().expect("flush csv header");
        f
    });

    println!(
        "=== BM5.5 Unbound-Unbound Full Benchmark (n={}, mode={}, ablation={}, SO3={}, adaptive={}, top={}, sec={}, hits={}, rec_anm={}, conf={}, lig_anm={}) ===",
        pdbs.len(),
        mode_str,
        abl_label,
        cfg.num_rotations,
        cfg.adaptive_sampling.enabled,
        cfg.grid.top_per_rotation,
        cfg.grid.secondary_peaks,
        cfg.grid.max_hits,
        cfg.rec_anm_modes,
        cfg.max_conformers,
        cfg.lig_anm_modes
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

    let scramble_q = qnormalize([0.35, -0.62, 0.51, -0.48]);
    let scramble_t = [120.0, -85.0, 95.0];

    let mut total = 0usize;
    let (mut t1_acc, mut t5_acc, mut t10_acc, mut b50_acc) = (0usize, 0usize, 0usize, 0usize);
    let (mut t1_med, mut t5_med, mut t10_med) = (0usize, 0usize, 0usize);
    let mut sum_time = 0.0;

    for pdb in pdbs {
        let ru_p = dir.join(format!("{pdb}_r_u.pdb"));
        let lu_p = dir.join(format!("{pdb}_l_u.pdb"));
        let rb_p = dir.join(format!("{pdb}_r_b.pdb"));
        let lb_p = dir.join(format!("{pdb}_l_b.pdb"));
        if !lu_p.exists() || !rb_p.exists() || !lb_p.exists() {
            continue;
        }
        let Ok((mut rec_u, mut rec_u_keys)) = load_pdb_with_res_keys(&ru_p) else {
            eprintln!("skip {pdb}: failed to load rec_u");
            continue;
        };
        let Ok((mut lig_u_nat, mut lig_u_keys)) = load_pdb_with_res_keys(&lu_p) else {
            eprintln!("skip {pdb}: failed to load lig_u");
            continue;
        };
        let Ok((mut rec_b, mut rec_b_keys)) = load_pdb_with_res_keys(&rb_p) else {
            eprintln!("skip {pdb}: failed to load rec_b");
            continue;
        };
        let Ok((mut lig_b, mut lig_b_keys)) = load_pdb_with_res_keys(&lb_p) else {
            eprintln!("skip {pdb}: failed to load lig_b");
            continue;
        };
        if lig_u_nat.atoms.len() > rec_u.atoms.len() {
            std::mem::swap(&mut rec_u, &mut lig_u_nat);
            std::mem::swap(&mut rec_u_keys, &mut lig_u_keys);
            std::mem::swap(&mut rec_b, &mut lig_b);
            std::mem::swap(&mut rec_b_keys, &mut lig_b_keys);
        }
        let Some(eval_ctx) = UnboundEvalContext::new(
            &rec_u,
            &rec_u_keys,
            &lig_u_nat,
            &lig_u_keys,
            &rec_b,
            &rec_b_keys,
            &lig_b,
            &lig_b_keys,
        ) else {
            eprintln!("skip {pdb}: failed unbound-bound mapping");
            continue;
        };

        let nat_u_coords: Vec<Vec3> = lig_u_nat.atoms.iter().map(|a| a.pos).collect();
        let scrambled = transform_coords(&nat_u_coords, lig_u_nat.centroid, scramble_q, scramble_t);
        let mut lig_atoms = lig_u_nat.atoms.clone();
        for (a, p) in lig_atoms.iter_mut().zip(scrambled) {
            a.pos = p;
        }
        let lig_u = PpiProtein::from_atoms(lig_atoms).unwrap();

        let route = route_ppi_regime(&rec_u, &lig_u);
        let plan = if matches!(route.regime, PpiRegime::PocketBalanced) {
            plan_pocket_sampling(&rec_u, &lig_u, &cfg)
        } else {
            plan_fft_sampling(&rec_u, &lig_u, route.regime, &cfg)
        };
        println!(
            "PLAN {:<6} profile={} pilot={} complexity={:.3} rotations={} top={} secondary={} hits={} zoom_top={} zoom_deg={:.2} clusters={} refine={} semi={} reason={}",
            pdb,
            plan.profile
                .map_or("general", PocketSamplingProfile::short_label),
            plan.pilot_required,
            plan.complexity_score,
            plan.rotations,
            plan.top_per_rotation,
            plan.secondary_peaks,
            plan.max_hits,
            plan.zoom_top_k,
            plan.zoom_angle_deg,
            plan.max_clusters,
            plan.refine_top_n,
            plan.semi_flex_top_n,
            plan.reason
        );
        if let Some(dir) = &audit_sampling {
            cfg.dump_features = Some(dir.join(format!("{pdb}.jsonl")));
        }
        let t0 = Instant::now();
        let poses = dock_protein_protein(&rec_u, &lig_u, &cfg);
        let dt = t0.elapsed().as_secs_f64();

        // Native coordinates are used only after the blind search. Measure the pool
        // before clustering/refinement, not just the final ranked output.
        if let (Some(trace_id), Some(path)) = (
            std::env::var("SPICE_PPI_TRACE_ID")
                .ok()
                .and_then(|v| v.parse::<u64>().ok()),
            cfg.dump_features.as_ref(),
        ) {
            if path.is_file() {
                use std::io::BufRead;
                for line in std::io::BufReader::new(std::fs::File::open(path).unwrap()).lines() {
                    let value: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
                    if value.get("record_type").and_then(|v| v.as_str()) != Some("pose")
                        || value.get("provenance_id").and_then(|v| v.as_u64()) != Some(trace_id)
                    {
                        continue;
                    }
                    let coords: Vec<Vec3> = value["coords"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|c| {
                            [
                                c[0].as_f64().unwrap(),
                                c[1].as_f64().unwrap(),
                                c[2].as_f64().unwrap(),
                            ]
                        })
                        .collect();
                    let metric = eval_ctx.eval(&coords);
                    eprintln!(
                        "STAGE dump_eval id={} dockq={:.3} lrmsd={:.2} rank={}",
                        trace_id, metric.dockq, metric.lrmsd, value["rank"]
                    );
                }
            }
        }
        if let Some(path) = &cfg.dump_features {
            let path = path.with_extension("jsonl.fft.jsonl");
            if path.is_file() {
                use std::io::BufRead;
                fn default_provenance_id() -> usize {
                    usize::MAX
                }
                #[derive(serde::Deserialize)]
                struct Hit {
                    source: String,
                    q: [f64; 4],
                    translation: Vec3,
                    #[serde(default = "default_provenance_id")]
                    provenance_id: usize,
                }
                #[derive(Default)]
                struct Pool {
                    n: usize,
                    near: usize,
                    // Best unmodified hit (LRMSD, quaternion, translation).
                    best: Option<(f64, [f64; 4], Vec3)>,
                    // Pare away translation error only: no rotation or refit.
                    centered: Option<(f64, f64, f64)>, // centered LRMSD, centroid error, actual LRMSD
                    best_dockq: Option<(f64, usize, f64, usize)>, // DockQ, source rank, LRMSD, provenance
                }
                let mut centers = Vec::new();
                let mut probe: Option<(f64, [f64; 4], Vec3)> = None;
                let points: Vec<_> = eval_ctx
                    .lig_ca_pairs
                    .iter()
                    .map(|&(ui, _)| lig_u.atoms[ui].pos)
                    .collect();
                let mut pools = std::collections::BTreeMap::new();
                let all_points: Vec<_> = lig_u.atoms.iter().map(|a| a.pos).collect();
                for line in std::io::BufReader::new(std::fs::File::open(path).unwrap()).lines() {
                    let hit: Hit = serde_json::from_str(&line.unwrap()).unwrap();
                    let coords = transform_coords(&points, lig_u.centroid, hit.q, hit.translation);
                    let sum: f64 = coords
                        .iter()
                        .zip(&eval_ctx.lig_ca_pairs)
                        .map(|(&p, &(_, bi))| dist_sqr(p, eval_ctx.lig_b_coords[bi]))
                        .sum();
                    let lrmsd = (sum / points.len() as f64).sqrt();
                    let mut shift = [0.0; 3];
                    for (p, &(_, bi)) in coords.iter().zip(&eval_ctx.lig_ca_pairs) {
                        for j in 0..3 {
                            shift[j] += p[j] - eval_ctx.lig_b_coords[bi][j];
                        }
                    }
                    let shift2 = shift
                        .iter()
                        .map(|v| (v / points.len() as f64).powi(2))
                        .sum::<f64>();
                    let centered = (lrmsd.powi(2) - shift2).max(0.0).sqrt();
                    if hit.source == "cluster_center" {
                        centers.push((hit.q, hit.translation));
                    }
                    if hit.source == "fft" && probe.as_ref().is_none_or(|(b, _, _)| centered < *b) {
                        let target = std::array::from_fn(|j| {
                            hit.translation[j] - shift[j] / points.len() as f64
                        });
                        probe = Some((centered, hit.q, target));
                    }
                    let pool = pools.entry(hit.source).or_insert_with(Pool::default);
                    pool.n += 1;
                    pool.near += usize::from(lrmsd <= 10.0);
                    if pool.best.is_none_or(|b| lrmsd < b.0) {
                        pool.best = Some((lrmsd, hit.q, hit.translation));
                    }
                    if pool
                        .centered
                        .is_none_or(|b| centered < b.0 || (centered == b.0 && lrmsd < b.2))
                    {
                        pool.centered = Some((centered, shift2.sqrt(), lrmsd));
                    }
                    let dockq = eval_ctx
                        .eval(&transform_coords(
                            &all_points,
                            lig_u.centroid,
                            hit.q,
                            hit.translation,
                        ))
                        .dockq;
                    if pool.best_dockq.is_none_or(|b| dockq > b.0) {
                        pool.best_dockq = Some((dockq, pool.n, lrmsd, hit.provenance_id));
                    }
                }
                // Post hoc only: replay the most native-like retained orientation.
                // Compare legal separated translations at multiple depths on the same grid.
                if let Some((centered, q, target)) =
                    probe.filter(|_| cfg.mode == PpiDockMode::Auto && cfg.rec_anm_modes == 0)
                {
                    let masked = if cfg.auto_antibody_cdr {
                        detect_antibody_cdr_residues(&rec_u)
                            .map(|r| rec_u.clone().with_active_residues(&r))
                    } else {
                        None
                    };
                    let grid = if masked.is_some() {
                        cfg.grid.clone()
                    } else {
                        route
                            .regime
                            .apply_to_grid_with_config(&cfg.grid, &cfg.router)
                    };
                    grid_fft::inspect_translation_grid(
                        masked.as_ref().unwrap_or(&rec_u),
                        &lig_u,
                        q,
                        &grid,
                        |values, n, h| {
                            // Every voxel in this sphere yields matched-CA LRMSD <= 10 Å
                            // for this orientation; centered error cannot be removed by translation.
                            let mut best = f32::NEG_INFINITY;
                            let mut count = 0;
                            for (i, &v) in values.iter().enumerate() {
                                let ijk = [i / (n * n), i / n % n, i % n];
                                let pos = std::array::from_fn(|j| {
                                    rec_u.centroid[j] + (ijk[j] as f64 - (n / 2) as f64) * h
                                });
                                if dist_sqr(pos, target) + centered * centered <= 100.0 {
                                    best = best.max(v);
                                    count += 1;
                                }
                            }
                            if count > 0 {
                                let rank = 1 + values.iter().filter(|&&s| s > best).count();
                                println!(
                                    "GRID {pdb} near_voxels={count} best_near_score={:.3} best_near_voxel_rank={rank}/{}",
                                    best as f64 / values.len() as f64,
                                    values.len()
                                );
                            } else {
                                println!("GRID {pdb} near_voxels=0");
                            }
                        },
                    );
                    for k in [4, 16, 64] {
                        let peaks = fft_global_search(
                            masked.as_ref().unwrap_or(&rec_u),
                            &lig_u,
                            &[q],
                            &FftGridConfig {
                                top_per_rotation: k,
                                max_hits: k,
                                ..grid.clone()
                            },
                        );
                        if let Some((idx, distance)) = peaks
                            .iter()
                            .map(|h| dist_sqr(h.translation, target).sqrt())
                            .enumerate()
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                        {
                            println!(
                                "TRANSLATION {pdb} k={k} retained={} closest_peak_rank={} shift={distance:.2} lrmsd={:.2}",
                                peaks.len(),
                                idx + 1,
                                centered.hypot(distance)
                            );
                        }
                    }
                }
                for (source, pool) in pools {
                    let (best, q, t) = pool.best.unwrap();
                    let raw = eval_ctx.eval(&transform_coords(&all_points, lig_u.centroid, q, t));
                    if source == "fft" {
                        // Replay greedy removal in center-selection order, using the same
                        // ligand CA set and direct (not superposed) RMSD as cluster_hits.
                        let ca: Vec<_> = if lig_u.ca_indices.is_empty() {
                            lig_u.atoms.iter().step_by(4).map(|a| a.pos).collect()
                        } else {
                            lig_u
                                .ca_indices
                                .iter()
                                .map(|&i| lig_u.atoms[i].pos)
                                .collect()
                        };
                        let candidate = transform_coords(&ca, lig_u.centroid, q, t);
                        let mut first = None;
                        let mut nearest_shift = f64::INFINITY;
                        let population_seats = if diverse_clusters && plan.profile.is_some() {
                            plan.max_clusters - plan.max_clusters / 5
                        } else {
                            plan.max_clusters
                        };
                        for (i, &(cq, ct)) in centers.iter().enumerate() {
                            if i < population_seats {
                                nearest_shift = nearest_shift.min(dist_sqr(ct, t).sqrt());
                            }
                            let other = transform_coords(&ca, lig_u.centroid, cq, ct);
                            let d = (other
                                .iter()
                                .zip(&candidate)
                                .map(|(&a, &b)| dist_sqr(a, b))
                                .sum::<f64>()
                                / ca.len() as f64)
                                .sqrt();
                            if first.is_none() && d <= cfg.cluster_rmsd {
                                first = Some((i + 1, d));
                            }
                        }
                        println!(
                            "SELECTION {pdb} population_seats={population_seats} first_cover={first:?} nearest_population_translation={nearest_shift:.2} radius={:.2}",
                            cfg.cluster_rmsd
                        );
                    }
                    let (centered, shift, actual) = pool.centered.unwrap();
                    let (pool_best_dq, pool_best_rank, pool_best_lr, pool_best_id) =
                        pool.best_dockq.unwrap_or((0.0, 0, 999.0, usize::MAX));
                    println!(
                        "POOL {pdb} {source} n={} lrmsd_le_10={} best_lrmsd={best:.2} at_best_dockq={:.3} best_pool_dockq={pool_best_dq:.3} best_pool_rank={pool_best_rank} best_pool_id={pool_best_id} best_pool_lrmsd={pool_best_lr:.2} is_center={} best_centered={centered:.2} at_centered_shift={shift:.2} at_centered_lrmsd={actual:.2}",
                        pool.n,
                        pool.near,
                        raw.dockq,
                        centers.contains(&(q, t))
                    );
                }
            }
        }

        if std::env::var_os("SPICE_PPI_TRACE_RESCUE").is_some() {
            for (idx, pose) in poses.iter().enumerate() {
                if pose.is_uniform_fallback {
                    eprintln!(
                        "FINAL RESCUE rank={} rank_score={:.3} fft={:.3} vina={:.3} sasa={:.1} contacts={} polar={}",
                        idx + 1,
                        pose.rank_score,
                        pose.fft_score,
                        pose.vina_inter,
                        pose.buried_sasa,
                        pose.interface_contacts,
                        pose.polar_contacts
                    );
                }
            }
        }
        let metrics: Vec<DockQMetrics> = poses.iter().map(|p| eval_ctx.eval(&p.coords)).collect();
        if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
            for (i, (pose, metric)) in poses.iter().zip(&metrics).enumerate() {
                eprintln!(
                    "STAGE returned_eval rank={} id={} dockq={:.3} lrmsd={:.2} rank_score={:.3} uniform={}",
                    i + 1,
                    pose.provenance_id,
                    metric.dockq,
                    metric.lrmsd,
                    pose.rank_score,
                    pose.is_uniform_fallback
                );
            }
        }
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
        let best50 = metrics
            .iter()
            .take(50)
            .map(|m| m.dockq)
            .fold(0.0f64, f64::max);
        let best_all = metrics.iter().map(|m| m.dockq).fold(0.0f64, f64::max);
        let best_rk = metrics
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.dockq.total_cmp(&b.1.dockq))
            .map_or(0, |(idx, _)| idx + 1);
        let acc_rk = metrics
            .iter()
            .position(|m| m.dockq >= 0.23)
            .map_or_else(|| "-".to_string(), |idx| (idx + 1).to_string());
        let best_lrmsd = metrics
            .iter()
            .take(10)
            .map(|m| m.lrmsd)
            .fold(f64::MAX, f64::min);
        let sasa1 = poses.first().map_or(0.0, |p| p.buried_sasa);

        total += 1;
        sum_time += dt;
        if dq1 >= 0.23 {
            t1_acc += 1;
        }
        if dq5 >= 0.23 {
            t5_acc += 1;
        }
        if dq10 >= 0.23 {
            t10_acc += 1;
        }
        if best50 >= 0.23 {
            b50_acc += 1;
        }
        if dq1 >= 0.49 {
            t1_med += 1;
        }
        if dq5 >= 0.49 {
            t5_med += 1;
        }
        if dq10 >= 0.49 {
            t10_med += 1;
        }

        println!(
            "{:<6} {:>6} {:>7} {:>7} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>6} {:>6} {:>8.2} {:>8.0} {:>7.2}",
            pdb,
            route.regime.short_label(),
            rec_u.atoms.len(),
            lig_u.atoms.len(),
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
        if let Some(ref dump_dir) = dump_poses_dir {
            write_dumped_complex(dump_dir, &pdb, &rec_u, &lig_u, &poses, &metrics);
        }
        if let Some(ref mut f) = csv_file {
            let (t1_fnat, t1_irmsd, t1_lrmsd) = metrics
                .first()
                .map_or((0.0, 999.0, 999.0), |m| (m.fnat, m.irmsd, m.lrmsd));
            let (b_rank, b_fnat, b_irmsd, b_lrmsd) = metrics
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.dockq.total_cmp(&b.1.dockq))
                .map_or((0, 0.0, 999.0, 999.0), |(idx, m)| {
                    (idx, m.fnat, m.irmsd, m.lrmsd)
                });
            writeln!(
                f,
                "{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3},{:.3},{},{:.4},{:.3},{:.3},{:.1},{:.2}",
                pdb,
                mode_str,
                abl_label,
                route.regime.short_label(),
                rec_u.atoms.len(),
                lig_u.atoms.len(),
                dq1,
                dq5,
                dq10,
                best50,
                best_all,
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
            .expect("write csv row");
            f.flush().expect("flush csv row");
        }
    }

    if total > 0 {
        let pct = |k: usize| 100.0 * (k as f64) / (total as f64);
        println!("--- Summary ({total} Unbound BM5.5 complexes) ---");
        println!(
            "Acceptable (DockQ >= 0.23): Top-1 {t1_acc}/{total} ({:.1}%), Top-5 {t5_acc}/{total} ({:.1}%), Top-10 {t10_acc}/{total} ({:.1}%), Top-50 {b50_acc}/{total} ({:.1}%)",
            pct(t1_acc),
            pct(t5_acc),
            pct(t10_acc),
            pct(b50_acc)
        );
        println!(
            "Medium     (DockQ >= 0.49): Top-1 {t1_med}/{total} ({:.1}%), Top-5 {t5_med}/{total} ({:.1}%), Top-10 {t10_med}/{total} ({:.1}%)",
            pct(t1_med),
            pct(t5_med),
            pct(t10_med)
        );
        println!("Mean wall time: {:.2} s/complex", sum_time / (total as f64));
    }
}

const AA_3: [&str; 21] = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK",
];

fn write_pdb_atoms<W: Write>(
    w: &mut W,
    atoms: &[PpiAtom],
    coords_override: Option<&[Vec3]>,
    chain_base: u8,
) {
    for (idx, a) in atoms.iter().enumerate() {
        let p = coords_override.map_or(a.pos, |c| c[idx]);
        let resn = AA_3.get(a.aa_idx as usize).copied().unwrap_or("UNK");
        let ch = ((chain_base - b'A' + (a.chain_idx as u8 % 10)) % 26 + b'A') as char;
        let resseq = ((a.residue_idx % 9999) + 1) as usize;
        let elem = a
            .atom_name
            .chars()
            .find(|c| c.is_ascii_alphabetic())
            .unwrap_or('C');
        let aname = if a.atom_name.len() < 4 {
            format!(" {:<3}", a.atom_name)
        } else {
            a.atom_name[..4].to_string()
        };
        let _ = writeln!(
            w,
            "ATOM  {:>5} {:<4} {:>3} {:1}{:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00  0.00          {:>2}",
            (idx % 99999) + 1,
            aname,
            resn,
            ch,
            resseq,
            p[0],
            p[1],
            p[2],
            elem
        );
    }
}

fn write_dumped_complex(
    dir: &std::path::Path,
    pdb: &str,
    rec_u: &PpiProtein,
    lig_u: &PpiProtein,
    poses: &[RefinedPpiPose],
    metrics: &[DockQMetrics],
) {
    let rec_path = dir.join(format!("{pdb}_rec.pdb"));
    if let Ok(mut rf) = std::fs::File::create(&rec_path) {
        write_pdb_atoms(&mut rf, &rec_u.atoms, None, b'A');
        let _ = writeln!(rf, "END");
    }
    let lig_path = dir.join(format!("{pdb}_lig_top50.pdb"));
    if let Ok(mut lf) = std::fs::File::create(&lig_path) {
        for (i, (pose, m)) in poses.iter().zip(metrics.iter()).take(50).enumerate() {
            let _ = writeln!(lf, "MODEL     {:>4}", i + 1);
            let _ = writeln!(
                lf,
                "REMARK RANK {} VINA {:.4} GBSA {:.4} ELEC {:.4} MJ {:.4} ACE {:.4} VDW {:.4} POL {} CNT {} HOT {:.4} SASA {:.1} DOCKQ {:.4} FNAT {:.4} IRMSD {:.3} LRMSD {:.3}",
                i + 1,
                pose.vina_inter,
                pose.gbsa_pol,
                pose.elec_kcal,
                pose.mj_energy,
                pose.ace_desolv,
                pose.vdw_rep,
                pose.polar_contacts,
                pose.interface_contacts,
                pose.hotspot_score,
                pose.buried_sasa,
                m.dockq,
                m.fnat,
                m.irmsd,
                m.lrmsd
            );
            write_pdb_atoms(&mut lf, &lig_u.atoms, Some(&pose.coords), b'L');
            let _ = writeln!(lf, "ENDMDL");
        }
        let _ = writeln!(lf, "END");
    }
}
