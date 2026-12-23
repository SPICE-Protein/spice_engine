//! Feedback from a small, rigid Pocket FFT sweep. Pilot hits are diagnostic only.
use super::*;

#[derive(Debug, PartialEq)]
enum Feedback {
    Keep,
    Broaden,
    Focus,
}

fn feedback(n: usize, clusters: &[PpiCluster]) -> Feedback {
    if n < 16 || clusters.is_empty() {
        return Feedback::Keep;
    }
    // Compare distinct basins, not near-duplicate hits in the best basin.
    let mut scores: Vec<_> = clusters.iter().map(|c| c.best_member_score).collect();
    if scores.iter().any(|s| !s.is_finite()) {
        return Feedback::Keep;
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    let share = clusters.iter().map(|c| c.size).max().unwrap_or(0) as f64 / n as f64;
    let gap = scores
        .get(1)
        .map(|s| (scores[0] - s) / scores[0].abs().max(s.abs()).max(1.0));
    if clusters.len() >= 3 && share <= 0.50 && gap.is_some_and(|g| g <= 0.05) {
        Feedback::Broaden
    } else if share >= 0.75 && (scores.len() == 1 || gap.is_some_and(|g| g >= 0.10)) {
        Feedback::Focus
    } else {
        Feedback::Keep
    }
}

fn profile_feedback(profile: Option<PocketSamplingProfile>, decision: Feedback) -> Feedback {
    // These profiles are explicitly multi-basin or conformationally soft. A concentrated
    // coarse basin is not evidence that the native basin is unique, so never spend their
    // diversity budget on the Focus branch.
    if matches!(
        profile,
        Some(
            PocketSamplingProfile::SoftUnbound
                | PocketSamplingProfile::MultiModal
                | PocketSamplingProfile::SymmetricRepeated
                | PocketSamplingProfile::ElongatedCleft
                | PocketSamplingProfile::LargeLigandTightPocket
        )
    ) && decision == Feedback::Focus
    {
        Feedback::Keep
    } else {
        decision
    }
}

pub(super) fn run_if_needed(
    plan: &mut FftSamplingPlan,
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiDockConfig,
    grid: &FftGridConfig,
    n_rot: usize,
) {
    if !plan.pilot_required || plan.profile.is_none() || n_rot < 64 {
        return;
    }
    // Keep overhead bounded even for explicitly small jobs. No zoom, ANM or refinement.
    let count = (n_rot / 4).min(6000);
    let pilot_grid = FftGridConfig {
        spacing: grid.spacing.max(2.0),
        max_grid_n: if grid.max_grid_n == 0 {
            64
        } else {
            grid.max_grid_n.min(64)
        },
        top_per_rotation: 1,
        secondary_peaks: 0,
        max_hits: plan.max_hits.min(128),
        ..grid.clone()
    };
    let hits = fft_global_search(rec, lig, &sample_so3(count), &pilot_grid);
    let clusters = cluster_hits(lig, &hits, cfg.cluster_rmsd, hits.len());
    let decision = profile_feedback(plan.profile, feedback(hits.len(), &clusters));
    let p = &cfg.adaptive_sampling;
    match decision {
        Feedback::Broaden => {
            plan.top_per_rotation = plan
                .top_per_rotation
                .saturating_add(1)
                .min(p.max_top_per_rotation.max(1));
            plan.secondary_peaks = plan
                .secondary_peaks
                .saturating_add(1)
                .min(p.max_secondary_peaks);
            plan.max_hits = plan
                .max_hits
                .saturating_add(plan.max_hits / 2)
                .min(p.max_max_hits.max(1));
        }
        Feedback::Focus => {
            plan.top_per_rotation = plan
                .top_per_rotation
                .saturating_sub(1)
                .max(p.min_top_per_rotation.min(p.max_top_per_rotation).max(1));
            plan.secondary_peaks = plan
                .secondary_peaks
                .saturating_sub(1)
                .max(p.min_secondary_peaks.min(p.max_secondary_peaks));
        }
        Feedback::Keep => {}
    }
    if cfg.dump_features.is_some() || std::env::var_os("SPICE_PPI_TRACE_PILOT").is_some() {
        eprintln!(
            "PB pilot: rotations={count} hits={} clusters={} decision={decision:?} -> top={} secondary={} max_hits={}",
            hits.len(),
            clusters.len(),
            plan.top_per_rotation,
            plan.secondary_peaks,
            plan.max_hits
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn basin(size: usize, score: f64) -> PpiCluster {
        PpiCluster {
            size,
            best_member_score: score,
            center: FftHit {
                q: [1.0, 0.0, 0.0, 0.0],
                translation: [0.0; 3],
                fft_score: score,
                is_uniform_fallback: false,
                is_isolated_basin: false,
                provenance_id: 0,
            },
            alternate_uniform: None,
            is_isolated_basin: false,
        }
    }

    #[test]
    fn pilot_fft_feeds_a_concentrated_pool_back_into_the_plan() {
        let protein = PpiProtein::from_atoms(vec![PpiAtom {
            pos: [0.0; 3],
            radius: 1.7,
            charge: 0.0,
            xs: 0,
            atom_name: "CA".into(),
            is_ca: true,
            backbone: BackboneRole::Ca,
            chain_idx: 0,
            residue_idx: 0,
            aa_idx: 0,
        }])
        .unwrap();
        let mut cfg = PpiDockConfig::default();
        cfg.cluster_rmsd = 1_000.0; // deliberately force a single basin
        let mut plan = plan_pocket_sampling(&protein, &protein, &cfg);
        // This test targets the Focus branch itself; use the profile for which focusing
        // is allowed rather than coupling it to the synthetic structure classifier.
        plan.profile = Some(PocketSamplingProfile::CompactDeep);
        plan.top_per_rotation = 3;
        plan.pilot_required = false;
        run_if_needed(&mut plan, &protein, &protein, &cfg, &cfg.grid, 128);
        assert_eq!(plan.top_per_rotation, 3);
        plan.pilot_required = true;
        run_if_needed(&mut plan, &protein, &protein, &cfg, &cfg.grid, 128);
        assert_eq!(plan.top_per_rotation, 2);
    }

    #[test]
    fn pilot_feedback_distinguishes_basins() {
        assert_eq!(
            feedback(30, &[basin(10, 98.), basin(10, 100.), basin(10, 97.)]),
            Feedback::Broaden
        );
        assert_eq!(
            feedback(30, &[basin(25, 100.), basin(5, 80.)]),
            Feedback::Focus
        );
        assert_eq!(
            feedback(30, &[basin(25, 100.), basin(5, 98.)]),
            Feedback::Keep
        );
        assert_eq!(feedback(5, &[basin(5, 99.)]), Feedback::Keep);
    }

    #[test]
    fn soft_profiles_never_focus_away_diversity_budget() {
        let profiles = [
            PocketSamplingProfile::SoftUnbound,
            PocketSamplingProfile::MultiModal,
            PocketSamplingProfile::SymmetricRepeated,
            PocketSamplingProfile::ElongatedCleft,
            PocketSamplingProfile::LargeLigandTightPocket,
        ];
        for profile in profiles {
            assert_eq!(
                profile_feedback(Some(profile), Feedback::Focus),
                Feedback::Keep
            );
        }
        assert_eq!(
            profile_feedback(Some(PocketSamplingProfile::CompactDeep), Feedback::Focus),
            Feedback::Focus
        );
    }
}
