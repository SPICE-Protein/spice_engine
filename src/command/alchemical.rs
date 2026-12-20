//! CLI / `.secs` execution for `fep` / `alchemical` and `boresch` commands.

use crate::command::{BoreschAction, FepArgs};
use crate::engine::SpiceEngine;
use crate::engine::md_core::alchemical::{
    AlchemicalLegConfig, BoreschAnchors, BoreschRestraint, run_decoupling_leg, run_restraint_leg,
};

pub(super) fn execute_fep(engine: &mut SpiceEngine, args: &FepArgs) -> Result<Vec<String>, String> {
    let mut cfg = AlchemicalLegConfig::default();
    if let Some(ref lams) = args.lambdas {
        cfg.lambdas = lams.clone();
    } else if args.mode.eq_ignore_ascii_case("restraint") && args.windows == 12 {
        cfg.lambdas = AlchemicalLegConfig::default_restraint().lambdas;
    } else if args.windows >= 2 {
        let n = args.windows;
        cfg.lambdas = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
    }
    cfg.equil_steps = args.equil_steps;
    cfg.prod_steps = args.prod_steps;
    cfg.sample_interval = args.sample_interval.max(1);
    cfg.temp_k = args.temp_k;

    let (label, res) = match args.mode.to_ascii_lowercase().as_str() {
        "decouple" | "decoupling" => (
            "decoupling",
            run_decoupling_leg(&mut engine.state, &engine.dev, args.mol_idx, &cfg)
                .map_err(|e| format!("fep decoupling failed: {e}"))?,
        ),
        "restraint" | "boresch" => {
            let restraint = engine
                .state
                .alchemical
                .boresch
                .ok_or_else(|| {
                    "fep mode=restraint requires an active Boresch restraint (run `boresch auto` or `boresch set ...` first)".to_string()
                })?;
            (
                "restraint",
                run_restraint_leg(
                    &mut engine.state,
                    &engine.dev,
                    args.mol_idx,
                    &restraint,
                    &cfg,
                )
                .map_err(|e| format!("fep restraint leg failed: {e}"))?,
            )
        }
        other => {
            return Err(format!(
                "unknown fep mode '{other}' (expected 'decouple' or 'restraint')"
            ));
        }
    };

    Ok(vec![
        format!(
            "FEP/TI {label} (mol={}, windows={}, equil={}, prod={}, T={:.2} K):",
            args.mol_idx,
            cfg.lambdas.len(),
            cfg.equil_steps,
            cfg.prod_steps,
            cfg.temp_k
        ),
        format!(
            "  TI           : {:+.3} ± {:.3} kcal/mol",
            res.ti.free_energy, res.ti.standard_error
        ),
        format!(
            "  FEP (fwd/bwd): {:+.3} / {:+.3} kcal/mol",
            res.fep_forward, res.fep_backward
        ),
        format!(
            "  BAR          : {:+.3} ± {:.3} kcal/mol",
            res.bar_total, res.bar_err
        ),
        format!(
            "  MBAR         : {:+.3} ± {:.3} kcal/mol (min adjacent overlap = {:.3})",
            res.mbar.delta_f, res.mbar.delta_f_err, res.mbar.min_adjacent_overlap
        ),
    ])
}

pub(super) fn execute_boresch(
    engine: &mut SpiceEngine,
    action: &BoreschAction,
) -> Result<Vec<String>, String> {
    match action {
        BoreschAction::Auto {
            mol_idx,
            k_r,
            k_ang,
            lambda,
            temp_k,
        } => {
            let mol_count = engine.state.mol_start_indices.len();
            if *mol_idx >= mol_count {
                return Err(format!(
                    "boresch auto: mol={mol_idx} out of range for {mol_count} molecule(s)"
                ));
            }
            let start = engine.state.mol_start_indices[*mol_idx];
            let end = engine
                .state
                .mol_start_indices
                .get(*mol_idx + 1)
                .copied()
                .unwrap_or(engine.state.atoms.len());

            let mut rec_heavy = Vec::new();
            let mut lig_heavy = Vec::new();
            for (i, a) in engine.state.atoms.iter().enumerate() {
                if a.element == na_seq::Element::Hydrogen {
                    continue;
                }
                if (start..end).contains(&i) {
                    lig_heavy.push((i, a.posit));
                } else {
                    rec_heavy.push((i, a.posit));
                }
            }
            let mut rest =
                BoreschRestraint::auto_select(&rec_heavy, &lig_heavy, &engine.state.cell)
                    .map_err(|e| format!("boresch auto_select failed: {e}"))?;
            rest.k_r = *k_r;
            rest.k_theta_a = *k_ang;
            rest.k_theta_b = *k_ang;
            rest.k_phi_a = *k_ang;
            rest.k_phi_b = *k_ang;
            rest.k_phi_c = *k_ang;

            engine
                .state
                .configure_boresch_restraint(rest, *lambda)
                .map_err(|e| format!("boresch configure failed: {e}"))?;
            let dg_off = rest
                .analytical_correction_off(*temp_k)
                .map_err(|e| format!("boresch analytical_correction_off failed: {e}"))?;

            Ok(vec![
                format!(
                    "Boresch auto configured (mol={mol_idx}, anchors={:?}, λ_restr={:.3}):",
                    rest.anchors.as_array(),
                    lambda
                ),
                format!(
                    "  r0={:.2} Å, θA0={:.1}°, θB0={:.1}°, kr={:.1}, kang={:.1}",
                    rest.r0,
                    rest.theta_a0.to_degrees(),
                    rest.theta_b0.to_degrees(),
                    rest.k_r,
                    rest.k_theta_a
                ),
                format!(
                    "  ΔG_restr^off,analytic (Boresch 2003 Eq. 32 @ {temp_k:.2} K) = {dg_off:+.3} kcal/mol"
                ),
            ])
        }
        BoreschAction::Set {
            anchors,
            k_r,
            k_ang,
            lambda,
            temp_k,
        } => {
            let pos: Vec<lin_alg::f32::Vec3> = engine.state.atoms.iter().map(|a| a.posit).collect();
            let b_anchors = BoreschAnchors {
                r1: anchors[0],
                r2: anchors[1],
                r3: anchors[2],
                l1: anchors[3],
                l2: anchors[4],
                l3: anchors[5],
            };
            let rest =
                BoreschRestraint::from_positions(b_anchors, &pos, &engine.state.cell, *k_r, *k_ang)
                    .map_err(|e| format!("boresch set failed: {e}"))?;
            engine
                .state
                .configure_boresch_restraint(rest, *lambda)
                .map_err(|e| format!("boresch configure failed: {e}"))?;
            let dg_off = rest
                .analytical_correction_off(*temp_k)
                .map_err(|e| format!("boresch analytical_correction_off failed: {e}"))?;

            Ok(vec![
                format!(
                    "Boresch set (anchors={:?}, λ_restr={:.3}): r0={:.2} Å, θA0={:.1}°, θB0={:.1}°",
                    anchors,
                    lambda,
                    rest.r0,
                    rest.theta_a0.to_degrees(),
                    rest.theta_b0.to_degrees()
                ),
                format!(
                    "  ΔG_restr^off,analytic (Boresch 2003 Eq. 32 @ {temp_k:.2} K) = {dg_off:+.3} kcal/mol"
                ),
            ])
        }
        BoreschAction::Status { temp_k } => {
            let Some(rest) = engine.state.alchemical.boresch else {
                return Ok(vec!["Boresch restraint: none active".into()]);
            };
            let dg_off = rest
                .analytical_correction_off(*temp_k)
                .map_err(|e| format!("boresch analytical_correction_off failed: {e}"))?;
            Ok(vec![
                format!(
                    "Boresch active (anchors={:?}, λ_restr={:.3}, V_restr={:.3} kcal/mol):",
                    rest.anchors.as_array(),
                    engine.state.alchemical.restraint_lambda,
                    engine.state.alchemical.boresch_energy
                ),
                format!(
                    "  r0={:.2} Å, θA0={:.1}°, θB0={:.1}°, ΔG_restr^off,analytic (@ {temp_k:.2} K) = {dg_off:+.3} kcal/mol",
                    rest.r0,
                    rest.theta_a0.to_degrees(),
                    rest.theta_b0.to_degrees()
                ),
            ])
        }
        BoreschAction::Clear => {
            engine.state.clear_boresch_restraint();
            Ok(vec!["cleared Boresch restraint".into()])
        }
    }
}
