//! Native Induced-Fit Docking (IFD) coupling `src/dock` with [`SpiceEngine`].
//!
//! Literature basis:
//! - Sherman, Day, Jacobson, Friesner & Farid, *J. Med. Chem.* 2006, 49, 534–553,
//!   *"Novel Procedure for Modeling Ligand/Receptor Induced Fit Effects"*.
//!
//! Protocol:
//! 1. **Soft-core docking**: dock into the initial receptor with scaled vdW radii
//!    (`soft_vdw_scale`, default `0.7`; Sherman 2006 uses `0.5`–`0.7`) to let the
//!    ligand enter tightly packed or closed binding sites.
//! 2. **Local all-atom pocket relaxation (backbone + side chains)**: for each top soft pose,
//!    select all protein residues within `refinement_radius` (default `5.0` Å, Sherman 2006)
//!    of any ligand heavy atom, keep them mobile (`static_ = false`) while freezing the outer
//!    protein (`static_ = true`), and run damped MD in [`SpiceEngine`] under the ligand's
//!    steric + H-bond force field (`external_force` in kcal/(mol·Å)).
//! 3. **Hard-core redocking & IFDScore**: rebuild the receptor from the adapted protein,
//!    redock with `vdw_scale = 1.0`, and rank complexes by
//!    `IFDScore = 1.0 * DockScore + 0.05 * ΔE_reorg`, where `ΔE_reorg = U_adapted − U_apo`
//!    is the force-field reorganization energy (kcal/mol) reported by [`SpiceEngine`].

use std::collections::HashSet;

use lin_alg::f32::Vec3 as Vec3f;

use super::atom::xs_grid_type;
use super::gaff::{engine_protein_atoms, receptor_from_engine};
use super::ligand::Ligand;
use super::math::{Vec3, dist_sqr, dot, sub};
use super::pdbqt::ParseError;
use super::scoring::{Precalc, ScoringKind};
use super::{DockConfig, Pose, dock};
use crate::engine::SpiceEngine;

#[derive(Clone, Debug)]
pub struct IfdConfig {
    /// Base docking configuration (box center/size, scoring kind, exhaustiveness, seed).
    pub dock: DockConfig,
    /// Stage-1 vdW scaling factor (Sherman et al. 2006: `0.5`–`0.7`; default `0.7`).
    pub soft_vdw_scale: f64,
    /// Number of Stage-1 soft poses carried into all-atom receptor relaxation (default `4`).
    pub n_initial_poses: usize,
    /// Pocket shell radius in Å: residues with any heavy atom within this distance of any
    /// ligand heavy atom are unfrozen (backbone + side chains). Sherman et al. 2006: `5.0` Å.
    pub refinement_radius: f64,
    /// Number of damped MD relaxation steps in [`SpiceEngine`] per candidate pose (default `40`).
    pub relax_md_steps: usize,
    /// Velocity damping factor per relaxation step (`0.0..=1.0`, default `0.85`) to prevent
    /// kinetic overshoot when resolving initial steric clashes.
    pub velocity_damping: f32,
    /// Component-wise cap on ligand→protein external force in kcal/(mol·Å) (default `25.0`).
    pub force_cap_kcal: f64,
    /// Weight on protein reorganization energy in IFDScore (Sherman et al. 2006: `0.05`).
    pub reorg_weight: f64,
}

impl IfdConfig {
    pub fn new(dock: DockConfig) -> Self {
        IfdConfig {
            dock,
            soft_vdw_scale: 0.7,
            n_initial_poses: 4,
            refinement_radius: 5.0,
            relax_md_steps: 40,
            velocity_damping: 0.85,
            force_cap_kcal: 25.0,
            reorg_weight: 0.05,
        }
    }
}

#[derive(Clone, Debug)]
pub struct IfdPose {
    /// Hard-core redocked pose in the adapted receptor.
    pub pose: Pose,
    /// Composite score: `pose.affinity + reorg_weight * reorg_energy_kcal` (Sherman et al. 2006).
    pub ifd_score: f64,
    /// Protein+solvent force-field reorganization energy `U_adapted − U_apo` (kcal/mol).
    pub reorg_energy_kcal: f64,
    /// Stage-1 soft-core docking affinity that seeded this branch (kcal/mol).
    pub soft_affinity: f64,
    /// Residue indices (into `engine.topology.residues`) unfrozen during relaxation.
    pub mobile_residues: Vec<usize>,
    /// Adapted atom coordinates (`engine.state.atoms` order) for this complex.
    pub adapted_coords: Vec<[f32; 3]>,
}

/// Compute per-atom ligand→protein forces (`kcal/(mol·Å)`) for the mobile protein atoms,
/// using the hard-core Vina potential so clashes push pocket atoms smoothly out of the way
/// and H-bond/hydrophobic contacts pull them into complementarity.
fn ligand_force_on_protein(
    engine: &SpiceEngine,
    mobile_typed: &[(usize, u8)],
    lig_coords: &[Vec3],
    lig_xs: &[u8],
    pre: &Precalc,
    cap: f64,
) -> Vec<Vec3f> {
    let mut f_ext = vec![Vec3f::new(0.0, 0.0, 0.0); engine.state.atoms.len()];
    let cut2 = pre.cutoff_sqr;
    for &(ai, r_xs) in mobile_typed {
        let ap = engine.state.atoms[ai].posit;
        let rp = [ap.x as f64, ap.y as f64, ap.z as f64];
        let mut fx = 0.0;
        let mut fy = 0.0;
        let mut fz = 0.0;
        for (li, &lp) in lig_coords.iter().enumerate() {
            let Some(l_xs) = xs_grid_type(lig_xs[li]) else {
                continue;
            };
            let r_vec = sub(rp, lp);
            let r2 = dot(r_vec, r_vec);
            if r2 < cut2 && r2 > 1e-8 {
                // E(r): gradient wrt r_p is dor * (r_p - l_p), so physical force F = -∇E = -dor * r_vec.
                let (_, dor) = pre.table(r_xs, l_xs).eval_deriv(r2);
                fx -= dor * r_vec[0];
                fy -= dor * r_vec[1];
                fz -= dor * r_vec[2];
            }
        }
        f_ext[ai] = Vec3f::new(
            fx.clamp(-cap, cap) as f32,
            fy.clamp(-cap, cap) as f32,
            fz.clamp(-cap, cap) as f32,
        );
    }
    f_ext
}

/// Run the 3-stage Induced-Fit Docking protocol on `engine` and `lig`.
///
/// The caller's `engine` coordinates, velocities, and `static_` flags are saved before the
/// run and restored on return; each returned [`IfdPose`] carries its own `adapted_coords`.
pub fn dock_induced_fit(
    engine: &mut SpiceEngine,
    lig: &Ligand,
    cfg: &IfdConfig,
) -> Result<Vec<IfdPose>, ParseError> {
    // Save original engine state (atoms + water) so each candidate starts identically and
    // the caller's engine is fully restored on return.
    let orig_pos: Vec<Vec3f> = engine.state.atoms.iter().map(|a| a.posit).collect();
    let orig_vel: Vec<Vec3f> = engine.state.atoms.iter().map(|a| a.vel).collect();
    let orig_static: Vec<bool> = engine.state.atoms.iter().map(|a| a.static_).collect();
    let orig_water = engine.state.water.clone();

    // Baseline apo potential energy (if not yet evaluated, run 1 zero-displacement step with
    // all atoms static so `potential_energy` is populated without moving the protein).
    let u_apo = if engine.state.potential_energy.is_finite() && engine.state.potential_energy != 0.0
    {
        engine.state.potential_energy
    } else {
        for a in &mut engine.state.atoms {
            a.static_ = true;
        }
        let r = engine.step(None);
        for (a, &s) in engine.state.atoms.iter_mut().zip(&orig_static) {
            a.static_ = s;
        }
        r.u_t_kcal
    };

    // Map protein state atom indices -> base XS types for ligand->protein force calculation.
    let (keep, mut prot_atoms, prot_bonds) = engine_protein_atoms(engine)?;
    super::atom::assign_xs_types(&mut prot_atoms, &prot_bonds);
    let mut state_to_xs = vec![super::atom::XS_NONE; engine.state.atoms.len()];
    for (&ai, a) in keep.iter().zip(&prot_atoms) {
        if let Some(base) = xs_grid_type(a.xs) {
            state_to_xs[ai] = base;
        }
    }

    // ---- Stage 1: Soft-core docking into the initial receptor
    let rec0 = receptor_from_engine(engine)?;
    let mut soft_cfg = cfg.dock.clone();
    soft_cfg.vdw_scale = cfg.soft_vdw_scale;
    soft_cfg.num_poses = soft_cfg.num_poses.max(cfg.n_initial_poses);
    let soft_poses = dock(&rec0, lig, &soft_cfg);

    let pre_force = Precalc::new(ScoringKind::Vina);
    let r2_shell = cfg.refinement_radius * cfg.refinement_radius;
    let mut results = Vec::new();

    for (idx, sp) in soft_poses
        .into_iter()
        .take(cfg.n_initial_poses.max(1))
        .enumerate()
    {
        // Restore apo snapshot (atoms + water) before relaxing for this candidate pose.
        for (i, a) in engine.state.atoms.iter_mut().enumerate() {
            a.posit = orig_pos[i];
            a.vel = Vec3f::new(0.0, 0.0, 0.0);
            a.static_ = true;
        }
        engine.state.water.clone_from(&orig_water);

        // Identify all residues within `refinement_radius` of any ligand heavy atom.
        let lig_heavy: Vec<Vec3> = (0..lig.n_ligand)
            .filter(|&i| !lig.atoms[i].is_hydrogen())
            .map(|i| sp.coords[i])
            .collect();

        let mut mobile_residues = Vec::new();
        let mut mobile_atoms: HashSet<usize> = HashSet::new();
        for (res_idx, res) in engine.topology.residues.iter().enumerate() {
            let near = res.atom_indices.iter().any(|&ai| {
                if ai >= engine.state.atoms.len()
                    || engine.state.atoms[ai].element == na_seq::Element::Hydrogen
                {
                    return false;
                }
                let p = engine.state.atoms[ai].posit;
                let rp = [p.x as f64, p.y as f64, p.z as f64];
                lig_heavy.iter().any(|&lp| dist_sqr(rp, lp) <= r2_shell)
            });
            if near {
                mobile_residues.push(res_idx);
                for &ai in &res.atom_indices {
                    if ai < engine.state.atoms.len() {
                        engine.state.atoms[ai].static_ = false;
                        mobile_atoms.insert(ai);
                    }
                }
            }
        }

        let mobile_typed: Vec<(usize, u8)> = mobile_atoms
            .iter()
            .copied()
            .filter_map(|ai| {
                let xs = state_to_xs[ai];
                (xs != super::atom::XS_NONE).then_some((ai, xs))
            })
            .collect();

        // ---- Stage 2: Damped all-atom relaxation (backbone + side chains) under ligand forces
        let mut u_adapted = u_apo;
        let mut crashed = false;
        let damp = cfg.velocity_damping.clamp(0.0, 1.0);
        for _ in 0..cfg.relax_md_steps {
            let f_ext = ligand_force_on_protein(
                engine,
                &mobile_typed,
                &sp.coords,
                &lig.xs[..lig.n_ligand],
                &pre_force,
                cfg.force_cap_kcal,
            );
            let step_res = engine.step_borrowed(Some(&f_ext));
            if step_res.crashed || !step_res.u_t_kcal.is_finite() {
                crashed = true;
                break;
            }
            u_adapted = step_res.u_t_kcal;
            for &ai in &mobile_atoms {
                engine.state.atoms[ai].vel *= damp;
            }
        }
        if crashed {
            continue;
        }

        // ---- Stage 3: Hard-core redocking into the adapted receptor + IFDScore
        let rec_adapted = receptor_from_engine(engine)?;
        let mut hard_cfg = cfg.dock.clone();
        hard_cfg.vdw_scale = 1.0;
        hard_cfg.seed = cfg
            .dock
            .seed
            .wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9));
        let redocked = dock(&rec_adapted, lig, &hard_cfg);
        if let Some(best) = redocked.into_iter().next() {
            let reorg = u_adapted - u_apo;
            let ifd_score = best.affinity + cfg.reorg_weight * reorg;
            let adapted_coords = engine
                .state
                .atoms
                .iter()
                .map(|a| [a.posit.x, a.posit.y, a.posit.z])
                .collect();
            results.push(IfdPose {
                pose: best,
                ifd_score,
                reorg_energy_kcal: reorg,
                soft_affinity: sp.affinity,
                mobile_residues,
                adapted_coords,
            });
        }
    }

    // Restore original engine state completely (atoms + water).
    for (i, a) in engine.state.atoms.iter_mut().enumerate() {
        a.posit = orig_pos[i];
        a.vel = orig_vel[i];
        a.static_ = orig_static[i];
    }
    engine.state.water = orig_water;

    results.sort_by(|a, b| a.ifd_score.total_cmp(&b.ifd_score));
    Ok(results)
}
