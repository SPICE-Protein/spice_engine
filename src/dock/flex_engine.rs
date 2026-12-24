//! Receptor flexibility beyond a single rigid grid:
//!
//! 1. **Ensemble Docking / Relaxed Complex Scheme (RCS)**
//!    - Lin, Perryman, Schames & McCammon, *J. Am. Chem. Soc.* 2002, 124, 5632–5633.
//!    - Amaro, Baron & McCammon, *J. Comput.-Aided Mol. Des.* 2008, 22, 693–705.
//!    Docks a ligand across an ensemble of receptor conformations (e.g. apo MD snapshots
//!    from [`SpiceEngine`]) and aggregates affinities by minimum, weighted mean,
//!    Boltzmann free energy `-RT ln Σ p_i exp(-ΔG_i / RT)`, and Boltzmann-weighted average.
//!
//! 2. **Automatic Pocket Flexible Side-Chain Selection**
//!    - Ravindranath, Forli, Goodsell, Olson & Sanner, *PLOS Comput. Biol.* 2015, 11, e1004586 (ADFR).
//!    - Sherman et al., *J. Med. Chem.* 2006, 49, 534–553 (5 Å pocket shell).
//!    Automatically selects pocket-lining non-Gly/Ala/Pro residues from a [`SpiceEngine`],
//!    splits them into a rigid receptor + flexible side-chain torsion trees (`PTree`s rooted at Cα),
//!    and assembles the combined [`Ligand`] without external PDBQT preparation.

use std::collections::{HashMap, HashSet, VecDeque};

use rayon::prelude::*;

use super::atom::*;
use super::gaff::{engine_protein_atoms, receptor_from_engine};
use super::ligand::Ligand;
use super::math::{Vec3, dist_sqr};
use super::pdbqt::{PChild, PNode, PTree, ParseError, Receptor};
use super::{DockConfig, Pose, dock};
use crate::engine::SpiceEngine;
use crate::pocket::NativePocket;

/// Gas constant R in kcal / (mol · K).
pub const R_KCAL: f64 = 0.00198720425864083;

/// Compute a docking box `(center, size)` from a detected [`NativePocket`], with `padding` Å
/// added on each side and a minimum edge length of 15 Å.
pub fn box_from_pocket(pocket: &NativePocket, padding: f64) -> (Vec3, Vec3) {
    if pocket.voxels.is_empty() {
        let c = [
            pocket.center[0] as f64,
            pocket.center[1] as f64,
            pocket.center[2] as f64,
        ];
        return (c, [20.0, 20.0, 20.0]);
    }
    let mut lo = [f64::MAX; 3];
    let mut hi = [f64::MIN; 3];
    for v in &pocket.voxels {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k] as f64);
            hi[k] = hi[k].max(v[k] as f64);
        }
    }
    let mut center = [0.0; 3];
    let mut size = [0.0; 3];
    for k in 0..3 {
        center[k] = 0.5 * (lo[k] + hi[k]);
        size[k] = (hi[k] - lo[k] + 2.0 * padding).max(15.0);
    }
    (center, size)
}

// ============================================================================
// 1. Ensemble Docking (Relaxed Complex Scheme)
// ============================================================================

/// One receptor conformation in an ensemble (with statistical weight, e.g. cluster population).
pub struct EnsembleMember {
    pub receptor: Receptor,
    /// Relative prior weight `p_i > 0` (normalized internally; use `1.0` for uniform MD snapshots).
    pub weight: f64,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct EnsemblePose {
    pub member_index: usize,
    pub label: String,
    pub pose: Pose,
}

#[derive(Clone, Debug)]
pub struct EnsembleResult {
    /// Best pose found for each ensemble member (parallel to input `members`).
    pub per_member_best: Vec<Option<Pose>>,
    /// Best (minimum) affinity across all ensemble members (kcal/mol).
    pub best_score: f64,
    /// Prior-weighted arithmetic mean of per-member best affinities (kcal/mol).
    pub mean_score: f64,
    /// Thermodynamic ensemble free energy: `-RT ln(Σ p_i exp(-ΔG_i / RT))` (kcal/mol).
    pub boltzmann_free_energy: f64,
    /// Boltzmann-weighted average score: `Σ p_i ΔG_i exp(-ΔG_i / RT) / Σ p_i exp(-ΔG_i / RT)`.
    pub boltzmann_weighted_score: f64,
    /// All poses across all ensemble members, sorted best-first by affinity.
    pub poses: Vec<EnsemblePose>,
}

/// Dock `lig` against an ensemble of receptor conformations in parallel (Relaxed Complex Scheme).
///
/// `temp_k`: thermodynamic temperature in Kelvin used for Boltzmann aggregation (typically `300.0`).
pub fn dock_ensemble(
    members: &[EnsembleMember],
    lig: &Ligand,
    cfg: &DockConfig,
    temp_k: f64,
) -> EnsembleResult {
    assert!(
        !members.is_empty(),
        "ensemble must contain at least one receptor"
    );
    let per_member_poses: Vec<Vec<Pose>> = members
        .par_iter()
        .enumerate()
        .map(|(idx, m)| {
            let mut c = cfg.clone();
            c.seed = cfg
                .seed
                .wrapping_add((idx as u64).wrapping_mul(0x517C_C1B7));
            dock(&m.receptor, lig, &c)
        })
        .collect();

    let per_member_best: Vec<Option<Pose>> = per_member_poses
        .iter()
        .map(|v| v.first().cloned())
        .collect();

    // Normalize prior weights over members that produced at least one pose.
    let valid: Vec<(f64, f64)> = members
        .iter()
        .zip(&per_member_best)
        .filter_map(|(m, bp)| bp.as_ref().map(|p| (m.weight.max(1e-12), p.affinity)))
        .collect();

    let w_sum: f64 = valid.iter().map(|(w, _)| *w).sum();
    let rt = (R_KCAL * temp_k.max(1.0)).max(1e-6);

    let best_score = valid.iter().map(|(_, e)| *e).fold(f64::INFINITY, f64::min);
    let mean_score = if w_sum > 0.0 {
        valid.iter().map(|(w, e)| (*w / w_sum) * *e).sum()
    } else {
        f64::INFINITY
    };

    // Numerically stable log-sum-exp for Boltzmann aggregation.
    let (boltzmann_free_energy, boltzmann_weighted_score) = if w_sum > 0.0 && best_score.is_finite()
    {
        let mut z = 0.0;
        let mut num = 0.0;
        for &(w, e) in &valid {
            let p = w / w_sum;
            let b = p * (-(e - best_score) / rt).exp();
            z += b;
            num += b * e;
        }
        let fe = best_score - rt * z.ln();
        let bw = num / z;
        (fe, bw)
    } else {
        (f64::INFINITY, f64::INFINITY)
    };

    let mut poses = Vec::new();
    for (idx, (m, ps)) in members.iter().zip(per_member_poses).enumerate() {
        for pose in ps {
            poses.push(EnsemblePose {
                member_index: idx,
                label: m.label.clone(),
                pose,
            });
        }
    }
    poses.sort_by(|a, b| a.pose.affinity.total_cmp(&b.pose.affinity));

    EnsembleResult {
        per_member_best,
        best_score,
        mean_score,
        boltzmann_free_energy,
        boltzmann_weighted_score,
        poses,
    }
}

/// Sample `n_frames` receptor conformations from apo MD using [`SpiceEngine`] (Relaxed Complex
/// Scheme). Frame 0 is captured before stepping; each subsequent frame runs `steps_between` MD steps.
pub fn sample_receptor_ensemble(
    engine: &mut SpiceEngine,
    n_frames: usize,
    steps_between: usize,
) -> Result<Vec<EnsembleMember>, ParseError> {
    let n = n_frames.max(1);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if i > 0 {
            for _ in 0..steps_between {
                let res = engine.step(None);
                if res.crashed {
                    break;
                }
            }
        }
        let receptor = receptor_from_engine(engine)?;
        out.push(EnsembleMember {
            receptor,
            weight: 1.0 / n as f64,
            label: format!("md_frame_{i}"),
        });
    }
    Ok(out)
}

// ============================================================================
// 2. Automatic Pocket Flexible Side-Chain Selection
// ============================================================================

#[derive(Clone, Debug)]
pub struct AutoFlexConfig {
    /// Maximum number of flexible side chains (default 4, prevents DOF explosion).
    pub max_flex_residues: usize,
    /// Selection radius in Å around pocket center or reference ligand (Sherman 2006: 5.0 Å).
    pub pocket_radius: f64,
    /// Optional reference ligand heavy-atom coordinates: when provided, residues are prioritized
    /// by steric clashes (`d < 0.5 * (r_i + r_j)`, Ravindranath et al. 2015) and minimum distance.
    pub clash_ligand_coords: Option<Vec<Vec3>>,
}

impl Default for AutoFlexConfig {
    fn default() -> Self {
        AutoFlexConfig {
            max_flex_residues: 4,
            pocket_radius: 5.0,
            clash_ligand_coords: None,
        }
    }
}

fn is_backbone_name(name: &str) -> bool {
    matches!(
        name,
        "N" | "H" | "HN" | "H1" | "H2" | "H3" | "CA" | "HA" | "HA2" | "HA3" | "C" | "O" | "OXT"
    )
}

/// Build a single flexible-residue `PTree` rooted at `CA`, with branches for every acyclic
/// non-terminal rotatable side-chain bond (aromatic rings in PHE/TYR/TRP/HIS remain rigid).
fn build_sidechain_tree(
    ca_local: usize,
    sc_locals: &[usize],
    all_atoms: &[Atom],
    all_bonds: &[Vec<usize>],
) -> Option<PTree> {
    // Subgraph: CA + side-chain atoms
    let mut nodes: Vec<usize> = Vec::with_capacity(1 + sc_locals.len());
    nodes.push(ca_local);
    nodes.extend_from_slice(sc_locals);
    let idx_map: HashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let n = nodes.len();
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, &ku) in nodes.iter().enumerate() {
        for &kv in &all_bonds[ku] {
            if let Some(&v) = idx_map.get(&kv) {
                nb[u].push(v);
            }
        }
    }
    let is_h = |u: usize| all_atoms[nodes[u]].is_hydrogen();
    let heavy_deg = |u: usize| nb[u].iter().filter(|&&v| !is_h(v)).count();
    let connected_without = |u: usize, v: usize| -> bool {
        let mut seen = vec![false; n];
        let mut q = VecDeque::from([u]);
        seen[u] = true;
        while let Some(x) = q.pop_front() {
            for &y in &nb[x] {
                if (x == u && y == v) || (x == v && y == u) {
                    continue;
                }
                if !seen[y] {
                    if y == v {
                        return true;
                    }
                    seen[y] = true;
                    q.push_back(y);
                }
            }
        }
        false
    };

    // Rotatable side-chain bonds: acyclic bonds between heavy atoms (including CA–CB so χ1
    // rotates, and any internal side-chain bond whose distal end has at least one neighbor,
    // e.g. Ser/Thr Cβ–Oγ with Hγ).
    let mut rotatable: HashSet<(usize, usize)> = HashSet::new();
    for u in 0..n {
        if is_h(u) {
            continue;
        }
        for &v in &nb[u] {
            if v <= u || is_h(v) {
                continue;
            }
            if connected_without(u, v) {
                continue; // ring bond (Phe/Tyr/Trp/His)
            }
            // CA (u == 0) -> CB: rotatable if CB has any non-CA neighbor (heavy or polar H)
            let is_ca_cb = u == 0;
            let v_has_children = nb[v]
                .iter()
                .any(|&w| w != u && (!is_h(w) || all_atoms[nodes[w]].ad == AD_HD));
            let u_has_children = nb[u]
                .iter()
                .any(|&w| w != v && (!is_h(w) || all_atoms[nodes[w]].ad == AD_HD));
            // Exclude terminal methyl/carboxylate/guanidinium single-H-less leaves without children;
            // allow hydroxyl (O-HD) rotation like Thr OG1-HG1.
            let both_heavy_internal = heavy_deg(u) >= 2 && heavy_deg(v) >= 2;
            let polar_h_rotor = (all_atoms[nodes[v]].ad == AD_OA
                || all_atoms[nodes[v]].ad == AD_NA)
                && v_has_children
                && u != 0;
            if is_ca_cb || both_heavy_internal || (polar_h_rotor && u_has_children) {
                rotatable.insert((u, v));
            }
        }
    }
    if rotatable.is_empty() {
        return None;
    }

    // Partition into rigid groups across rotatable bonds.
    let mut group = vec![usize::MAX; n];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for s in 0..n {
        if group[s] != usize::MAX {
            continue;
        }
        let g = groups.len();
        let mut members = Vec::new();
        let mut q = VecDeque::from([s]);
        group[s] = g;
        while let Some(x) = q.pop_front() {
            members.push(x);
            for &y in &nb[x] {
                if rotatable.contains(&(x.min(y), x.max(y))) {
                    continue;
                }
                if group[y] == usize::MAX {
                    group[y] = g;
                    q.push_back(y);
                }
            }
        }
        groups.push(members);
    }

    let root_g = group[0]; // CA's group
    fn rec(
        g: usize,
        groups: &[Vec<usize>],
        group: &[usize],
        nb: &[Vec<usize>],
        rotatable: &HashSet<(usize, usize)>,
        nodes: &[usize],
        all_atoms: &[Atom],
        visited: &mut HashSet<usize>,
    ) -> PNode {
        visited.insert(g);
        let mut pnode = PNode {
            atoms: Vec::new(),
            children: Vec::new(),
        };
        for &u in &groups[g] {
            pnode
                .atoms
                .push((u as u32 + 1, all_atoms[nodes[u]].clone()));
        }
        for &u in &groups[g] {
            for &v in &nb[u] {
                if rotatable.contains(&(u.min(v), u.max(v))) && !visited.contains(&group[v]) {
                    let child = rec(
                        group[v], groups, group, nb, rotatable, nodes, all_atoms, visited,
                    );
                    pnode.children.push(PChild {
                        from: u as u32 + 1,
                        to: v as u32 + 1,
                        node: child,
                    });
                }
            }
        }
        pnode
    }
    let mut visited = HashSet::new();
    let root = rec(
        root_g,
        &groups,
        &group,
        &nb,
        &rotatable,
        &nodes,
        all_atoms,
        &mut visited,
    );
    if root.children.is_empty() {
        return None;
    }
    Some(PTree {
        root,
        torsdof: None,
    })
}

/// Automatically select pocket-lining flexible side chains from `engine`, build their torsion
/// trees, and return `(rigid_receptor, ligand_with_flex, selected_residue_indices)`.
pub fn auto_flex_from_engine(
    engine: &SpiceEngine,
    lig_tree: PTree,
    center: Vec3,
    size: Vec3,
    cfg: &AutoFlexConfig,
) -> Result<(Receptor, Ligand, Vec<usize>), ParseError> {
    let (keep, atoms, bonds) = engine_protein_atoms(engine)?;
    let state_to_local: HashMap<usize, usize> =
        keep.iter().enumerate().map(|(l, &s)| (s, l)).collect();

    let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
    let r2_max = cfg.pocket_radius * cfg.pocket_radius;

    // Score every eligible residue (non-Gly/Ala/Pro with at least one side-chain heavy atom in pocket).
    struct Cand {
        res_idx: usize,
        clash_count: usize,
        min_d2: f64,
        ca_local: usize,
        sc_locals: Vec<usize>,
    }
    let mut cands = Vec::new();
    for (res_idx, res) in engine.topology.residues.iter().enumerate() {
        if matches!(res.one_letter, 'G' | 'A' | 'P') {
            continue;
        }
        let mut ca_local = None;
        let mut sc_locals = Vec::new();
        for (&ai, name) in res.atom_indices.iter().zip(&res.atom_names) {
            let Some(&loc) = state_to_local.get(&ai) else {
                continue;
            };
            if name == "CA" {
                ca_local = Some(loc);
            } else if !is_backbone_name(name) {
                sc_locals.push(loc);
            }
        }
        let Some(ca_local) = ca_local else { continue };
        if sc_locals.is_empty() {
            continue;
        }

        let mut min_d2 = f64::MAX;
        let mut clash_count = 0usize;
        let mut in_box = false;
        for &loc in &sc_locals {
            if atoms[loc].is_hydrogen() {
                continue;
            }
            let p = atoms[loc].coords;
            if (0..3).all(|k| (p[k] - center[k]).abs() <= half[k]) {
                in_box = true;
            }
            if let Some(ref lig_pts) = cfg.clash_ligand_coords {
                for &lp in lig_pts {
                    let d2 = dist_sqr(p, lp);
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                    // Ravindranath et al. (2015) clash criterion: d < 0.5 * (r_i + r_j) ≈ 1.8 Å
                    if d2 < 1.8 * 1.8 {
                        clash_count += 1;
                    }
                }
            } else {
                let d2 = dist_sqr(p, center);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
        if in_box && min_d2 <= r2_max {
            cands.push(Cand {
                res_idx,
                clash_count,
                min_d2,
                ca_local,
                sc_locals,
            });
        }
    }

    // Prioritize clashing side chains first, then closest to pocket/ligand.
    cands.sort_by(|a, b| {
        b.clash_count
            .cmp(&a.clash_count)
            .then_with(|| a.min_d2.total_cmp(&b.min_d2))
    });

    let mut flex_trees = Vec::new();
    let mut selected_res = Vec::new();
    let mut excluded_from_rigid: HashSet<usize> = HashSet::new();
    for c in cands {
        if flex_trees.len() >= cfg.max_flex_residues {
            break;
        }
        if let Some(tree) = build_sidechain_tree(c.ca_local, &c.sc_locals, &atoms, &bonds) {
            excluded_from_rigid.insert(c.ca_local);
            for &loc in &c.sc_locals {
                excluded_from_rigid.insert(loc);
            }
            flex_trees.push(tree);
            selected_res.push(c.res_idx);
        }
    }

    let rigid_atoms: Vec<Atom> = atoms
        .into_iter()
        .enumerate()
        .filter(|(loc, _)| !excluded_from_rigid.contains(loc))
        .map(|(_, a)| a)
        .collect();
    let rigid_rec = Receptor::from_atoms(rigid_atoms);
    let lig = Ligand::from_tree_with_flex(lig_tree, &flex_trees, &rigid_rec)?;
    Ok((rigid_rec, lig, selected_res))
}
