//! Clean-room Protein–Protein Docking (Route A):
//! 1. **Uniform SO(3) rotation sampling** (Alexa, *CVPR* 2022, Super-Fibonacci spirals)
//! 2. **3D FFT global translation scan** with single-complex-FFT rPSC + screened electrostatics
//!    (Katchalski-Katzir et al. *PNAS* 1992; Chen & Weng *Proteins* 2003; Ohue et al. *Bioinformatics* 2014)
//! 3. **ClusPro-style greedy Cα LRMSD clustering** (Kozakov et al. *Nat. Protoc.* 2017)
//! 4. **6-DOF all-atom rigid-body BFGS refinement** + Shrake–Rupley `ΔSASA` & interface rescoring
//!
//! Supports blind global docking and HADDOCK-style information-driven docking via
//! [`PpiProtein::with_active_residues`].

pub mod anm;
pub mod cluster;
pub mod gbsa;
pub mod grid_fft;
pub mod lua_score;
pub mod metrics;
pub mod pairwise;
mod pilot;
pub mod protein;
pub mod refine;
pub mod so3;
pub mod sota_score;
pub mod surface_chem;

use rayon::prelude::*;

use super::math::{Vec3, add, dist_sqr};

pub use anm::{
    compute_anm_ca_modes, generate_anm_atom_displacements, generate_relevant_anm_atom_displacements,
};
pub use cluster::{PpiCluster, cluster_hits};
pub use gbsa::{GbsaBindingEnergy, GbsaContext};
pub use grid_fft::{
    FftGridConfig, FftHit, RealFft3d, fft_global_search, fft_search_with_zoom,
    fft_search_with_zoom_split,
};
pub use lua_score::{
    PpiScoreContext, PpiScoreFeatures, apply_lua_rescoring, write_ppi_feature_dump,
    write_ppi_fft_hit_dump,
};
pub use metrics::{CapriQuality, DockQMetrics, evaluate_dockq, superposed_rmsd};
pub use pairwise::{PairwiseEigen, eval_mj_interface};
pub use protein::{
    BackboneRole, PpiAtom, PpiProtein, from_pdb_file, load_mmcif_chains_resilient,
    load_pdb_with_res_keys,
};
pub use refine::{
    RecBins, RefinedPpiPose, eval_arom_pro_contacts, eval_ch_pi_interface, eval_hotspot_interface,
    ligand_ca_rmsd, refine_and_score, refine_and_score_surface_chem,
    refine_and_score_surface_chem_with_lig_anm, refine_and_score_with_lig_anm,
    relax_interface_semiflexible, relax_interface_sidechains, select_best_anm_conformer,
};
pub use so3::{
    SO3_COARSE, SO3_FINE, SO3_MEDIUM, dynamic_so3_count, local_so3_neighbors, sample_so3,
    transform_coords,
};
pub use sota_score::{AtomChemClass, SotaInterfaceScore, eval_sota_interface};
pub use surface_chem::{
    PpiRegime, PpiRouteDecision, PpiRouterConfig, SurfaceChemProfile, SurfacePatch,
    analyze_surface_chemistry, analyze_surface_chemistry_with_config, detect_antibody_cdr_residues,
    eval_antibody_cdr_asymmetry, fingerprint_complementarity, generate_patch_dock_seeds,
    route_ppi_regime, route_ppi_regime_with_config,
};

/// Track selection mode for PPI docking (for benchmarking & ablation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpiDockMode {
    Auto,
    ForcePocketFft,
    ForceSurfaceChem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PocketSamplingProfile {
    CompactDeep,
    ElongatedCleft,
    MultiModal,
    SymmetricRepeated,
    SoftUnbound,
    LargeLigandTightPocket,
}

impl PocketSamplingProfile {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::CompactDeep => "compact-deep",
            Self::ElongatedCleft => "elongated-cleft",
            Self::MultiModal => "multi-modal",
            Self::SymmetricRepeated => "symmetric-repeated",
            Self::SoftUnbound => "soft-unbound",
            Self::LargeLigandTightPocket => "large-ligand-tight",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdaptiveFftPolicy {
    pub enabled: bool,
    pub min_rotations: usize,
    pub max_rotations: usize,
    pub min_top_per_rotation: usize,
    pub max_top_per_rotation: usize,
    pub min_secondary_peaks: usize,
    pub max_secondary_peaks: usize,
    pub min_max_hits: usize,
    pub max_max_hits: usize,
    pub min_zoom_top_k: usize,
    pub max_zoom_top_k: usize,
    pub min_max_clusters: usize,
    pub max_max_clusters: usize,
    pub min_refine_top_n: usize,
    pub max_refine_top_n: usize,
    pub min_semi_flex_top_n: usize,
    pub max_semi_flex_top_n: usize,
}

impl Default for AdaptiveFftPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            min_rotations: 8_000,
            max_rotations: 70_000,
            min_top_per_rotation: 1,
            max_top_per_rotation: 4,
            min_secondary_peaks: 1,
            max_secondary_peaks: 4,
            min_max_hits: 2_000,
            max_max_hits: 12_000,
            min_zoom_top_k: 100,
            max_zoom_top_k: 400,
            min_max_clusters: 50,
            max_max_clusters: 180,
            min_refine_top_n: 40,
            max_refine_top_n: 140,
            min_semi_flex_top_n: 20,
            max_semi_flex_top_n: 70,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FftSamplingPlan {
    pub profile: Option<PocketSamplingProfile>,
    pub pilot_required: bool,
    pub complexity_score: f64,
    pub rotations: usize,
    pub top_per_rotation: usize,
    pub secondary_peaks: usize,
    pub max_hits: usize,
    pub zoom_top_k: usize,
    pub zoom_angle_deg: f64,
    pub max_clusters: usize,
    pub refine_top_n: usize,
    pub semi_flex_top_n: usize,
    pub reason: String,
}

pub fn plan_fft_sampling(
    rec: &PpiProtein,
    lig: &PpiProtein,
    regime: PpiRegime,
    cfg: &PpiDockConfig,
) -> FftSamplingPlan {
    let p = &cfg.adaptive_sampling;
    let base = cfg.num_rotations.max(1);
    let rec_term = (rec.atoms.len() as f64 / 3500.0).sqrt().clamp(0.0, 1.0);
    let lig_term = (lig.atoms.len() as f64 / 2000.0).sqrt().clamp(0.0, 1.0);
    let radius_term = (lig.max_radius / 35.0).clamp(0.0, 1.0);
    let flexibility = ((cfg.rec_anm_modes + cfg.lig_anm_modes) as f64 / 8.0).clamp(0.0, 1.0);
    let regime_term = match regime {
        PpiRegime::PocketBalanced => 1.0,
        PpiRegime::ElectrostaticFavored => 0.75,
        PpiRegime::HydrophobicPatch => 0.70,
    };
    let complexity = (0.40 * rec_term
        + 0.30 * lig_term
        + 0.18 * radius_term
        + 0.07 * flexibility
        + 0.05 * regime_term)
        .clamp(0.0, 1.0);
    if !p.enabled {
        return FftSamplingPlan {
            profile: None,
            pilot_required: false,
            complexity_score: complexity,
            rotations: base,
            top_per_rotation: cfg.grid.top_per_rotation.max(1),
            secondary_peaks: cfg.grid.secondary_peaks,
            max_hits: cfg.grid.max_hits.max(100),
            zoom_top_k: cfg.zoom_top_k,
            zoom_angle_deg: cfg.zoom_angle_deg,
            max_clusters: cfg.max_clusters.max(1),
            refine_top_n: cfg.max_clusters.max(1).min(40),
            semi_flex_top_n: cfg.max_clusters.max(1).min(20),
            reason: "adaptive sampling disabled".into(),
        };
    }
    let level = if complexity >= 0.82 {
        3
    } else if complexity >= 0.62 {
        2
    } else if complexity >= 0.42 {
        1
    } else {
        0
    };
    let lerp = |lo: usize, hi: usize| {
        let lo = lo.min(hi);
        lo.saturating_add(((hi - lo) as f64 * level as f64 / 3.0).round() as usize)
            .min(hi)
    };
    let rotation_factor = [1.0, 1.15, 1.35, 1.60][level];
    let rotations = ((base as f64 * rotation_factor).round() as usize).clamp(
        p.min_rotations.max(1),
        p.max_rotations.max(p.min_rotations.max(1)),
    );
    let zoom_angle_deg = if cfg.dynamic_so3 {
        (1.5 / lig.max_radius.max(12.0))
            .to_degrees()
            .clamp(2.0, 4.5)
    } else {
        cfg.zoom_angle_deg
    };
    FftSamplingPlan {
        profile: None,
        pilot_required: complexity >= 0.62,
        complexity_score: complexity,
        rotations,
        top_per_rotation: lerp(p.min_top_per_rotation, p.max_top_per_rotation).max(1),
        secondary_peaks: lerp(p.min_secondary_peaks, p.max_secondary_peaks),
        max_hits: lerp(p.min_max_hits, p.max_max_hits).max(100),
        zoom_top_k: lerp(p.min_zoom_top_k, p.max_zoom_top_k),
        zoom_angle_deg,
        max_clusters: cfg.max_clusters.max(1),
        refine_top_n: lerp(p.min_refine_top_n, p.max_refine_top_n)
            .min(cfg.max_clusters.max(1))
            .max(1),
        semi_flex_top_n: lerp(p.min_semi_flex_top_n, p.max_semi_flex_top_n)
            .min(cfg.max_clusters.max(1))
            .max(1),
        reason: format!(
            "level={level}, rec={:.2}, lig={:.2}, radius={:.2}, flex={:.2}",
            rec_term, lig_term, radius_term, flexibility
        ),
    }
}

fn classify_pocket_profile(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiDockConfig,
) -> PocketSamplingProfile {
    let rp = analyze_surface_chemistry_with_config(rec, &cfg.router);
    let lp = analyze_surface_chemistry_with_config(lig, &cfg.router);
    let patches = rp.patches.len() + lp.patches.len();
    let concavity = rp.pocket_concavity_frac.max(lp.pocket_concavity_frac);
    let planarity = if patches == 0 {
        0.0
    } else {
        rp.patches
            .iter()
            .chain(lp.patches.iter())
            .map(|p| p.planarity)
            .sum::<f64>()
            / patches as f64
    };
    let receptor_anisotropy = (rec.max_radius / lig.max_radius.max(1.0)).clamp(0.0, 8.0);
    let size_ratio = lig.atoms.len() as f64 / rec.atoms.len().max(1) as f64;
    // Receptor ANM is an execution option, not a geometric profile. Treating
    // `rec_anm_modes > 0` as a blanket SoftUnbound classification used to erase
    // MultiModal and LargeLigandTightPocket routing whenever flexibility was enabled.
    let soft = concavity < 0.10 && patches > 20;
    if soft {
        PocketSamplingProfile::SoftUnbound
    } else if size_ratio > 0.75 && concavity < 0.20 {
        PocketSamplingProfile::LargeLigandTightPocket
    } else if patches >= 45 || (patches >= 28 && planarity < 0.35) {
        PocketSamplingProfile::MultiModal
    } else if planarity > 0.62 && receptor_anisotropy > 2.0 {
        PocketSamplingProfile::ElongatedCleft
    } else if patches >= 24 && concavity > 0.20 {
        PocketSamplingProfile::SymmetricRepeated
    } else {
        PocketSamplingProfile::CompactDeep
    }
}

pub fn plan_pocket_sampling(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiDockConfig,
) -> FftSamplingPlan {
    if !cfg.adaptive_sampling.enabled {
        return plan_fft_sampling(rec, lig, PpiRegime::PocketBalanced, cfg);
    }
    let mut plan = plan_fft_sampling(rec, lig, PpiRegime::PocketBalanced, cfg);
    let profile = classify_pocket_profile(rec, lig, cfg);
    let (rf, top, secondary, hits, zoom, clusters, refine, semi, pilot) = match profile {
        PocketSamplingProfile::CompactDeep => (1.00, 2, 1, 4_000, 180, 70, 50, 25, false),
        PocketSamplingProfile::ElongatedCleft => (1.35, 3, 3, 8_000, 300, 100, 80, 35, true),
        PocketSamplingProfile::MultiModal => (1.55, 4, 5, 12_000, 400, 140, 110, 55, true),
        PocketSamplingProfile::SymmetricRepeated => (1.25, 3, 4, 8_000, 320, 110, 90, 40, true),
        PocketSamplingProfile::SoftUnbound => (1.40, 3, 3, 8_000, 320, 110, 90, 40, true),
        PocketSamplingProfile::LargeLigandTightPocket => {
            (1.60, 4, 4, 12_000, 400, 140, 120, 60, true)
        }
    };
    plan.profile = Some(profile);
    plan.pilot_required = pilot;
    let p = &cfg.adaptive_sampling;
    // Profile presets are preferences; the configured ceiling wins over a stale minimum.
    let bound = |n: usize, lo: usize, hi: usize| n.clamp(lo.min(hi), hi);
    plan.rotations = bound(
        (cfg.num_rotations as f64 * rf).round() as usize,
        p.min_rotations,
        p.max_rotations,
    )
    .max(1);
    plan.top_per_rotation = bound(top, p.min_top_per_rotation, p.max_top_per_rotation).max(1);
    plan.secondary_peaks = bound(secondary, p.min_secondary_peaks, p.max_secondary_peaks);
    plan.max_hits = bound(hits, p.min_max_hits, p.max_max_hits).max(1);
    plan.zoom_top_k = bound(zoom, p.min_zoom_top_k, p.max_zoom_top_k);
    plan.max_clusters = bound(clusters, p.min_max_clusters, p.max_max_clusters)
        .min(cfg.max_clusters)
        .max(1);
    plan.refine_top_n = bound(refine, p.min_refine_top_n, p.max_refine_top_n)
        .min(plan.max_clusters)
        .max(1);
    plan.semi_flex_top_n = bound(semi, p.min_semi_flex_top_n, p.max_semi_flex_top_n)
        .min(plan.refine_top_n)
        .max(1);
    plan.reason = format!("profile={}, static={}", profile.short_label(), plan.reason);
    plan
}

impl Default for PpiDockMode {
    fn default() -> Self {
        PpiDockMode::Auto
    }
}

/// Module-level ablation toggles for the Surface-Chemistry PPI track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PpiAblationConfig {
    pub enable_gbsa: bool,
    pub enable_ch_pi: bool,
    pub enable_sidechain_relax: bool,
    pub enable_funnel_cluster: bool,
}

impl Default for PpiAblationConfig {
    fn default() -> Self {
        Self {
            enable_gbsa: true,
            enable_ch_pi: true,
            enable_sidechain_relax: true,
            enable_funnel_cluster: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PpiDockConfig {
    /// Number of uniform SO(3) rotations (default `SO3_MEDIUM = 10_000`, ~10°).
    pub num_rotations: usize,
    /// Hierarchical local SO(3) zoom: expand the top `zoom_top_k` distinct rotations with
    /// 26 local `±zoom_angle_deg` neighbors (`0` disables local zoom; default `100`).
    pub zoom_top_k: usize,
    /// Angular half-step in degrees for local SO(3) zoom (default `4.5°`).
    pub zoom_angle_deg: f64,
    /// 3D FFT grid & scoring parameters.
    pub grid: FftGridConfig,
    /// ClusPro greedy clustering Cα LRMSD radius in Å (default `9.0` Å).
    pub cluster_rmsd: f64,
    /// Maximum number of cluster representatives kept and refined (default `30`).
    pub max_clusters: usize,
    /// Number of 6-DOF all-atom BFGS refinement steps per cluster representative (default `40`).
    pub refine_steps: usize,
    /// Compute Shrake–Rupley buried surface area ΔSASA (Å²) for each refined pose (default `true`).
    pub compute_sasa: bool,
    /// Enable automatic surface-chemistry regime routing (Balanced / Electrostatic / Hydrophobic; default `true`).
    pub auto_route: bool,
    /// Track selection override (`Auto`, `ForcePocketFft`, or `ForceSurfaceChem`).
    pub mode: PpiDockMode,
    /// Dynamically adapt SO(3) sample count & zoom step to `lig.max_radius` (default `true`).
    pub dynamic_so3: bool,
    /// Adaptive FFT budget policy derived from receptor/ligand complexity.
    pub adaptive_sampling: AdaptiveFftPolicy,
    /// Experimental: reserve up to one fifth of adaptive Pocket FFT cluster seats for translation diversity.
    pub diverse_pocket_clusters: bool,
    /// Auto-detect Antibody Fab (`H+L`) CDR paratope mask & ADARS asymmetry (default `true`).
    pub auto_antibody_cdr: bool,
    /// Surface-chemistry ablation toggles (all `true` by default).
    pub ablation: PpiAblationConfig,
    /// Configurable thresholds and scoring weights for the surface-chemistry PPI router.
    pub router: PpiRouterConfig,
    /// Optional external Lua scoring script (`function score(p, ctx)`) loaded when built with `--features lua-scoring`.
    pub custom_score_lua: Option<std::path::PathBuf>,
    /// Number of low-frequency receptor ANM modes used for an internal conformer ensemble.
    /// `0` preserves the rigid-receptor pipeline.
    pub rec_anm_modes: usize,
    /// Maximum number of receptor conformers searched when `rec_anm_modes > 0`.
    pub max_conformers: usize,
    /// Target Cα RMSD amplitude for receptor ANM conformers in Å.
    pub rec_anm_rmsd: f64,
    /// Number of ligand ANM modes optimized during final interface refinement.
    pub lig_anm_modes: usize,
    /// Target RMSD amplitude of each ligand mode in Å.
    pub lig_anm_rmsd: f64,
    /// Dump all retained pose features and coordinates to JSONL for offline rescoring.
    pub dump_features: Option<std::path::PathBuf>,
    /// Provenance namespace for multi-branch unbound searches.
    pub provenance_offset: usize,
}

impl Default for PpiDockConfig {
    fn default() -> Self {
        PpiDockConfig {
            num_rotations: SO3_FINE,
            zoom_top_k: 200,
            zoom_angle_deg: 2.5,
            grid: FftGridConfig::default(),
            cluster_rmsd: 9.0,
            max_clusters: 50,
            refine_steps: 60,
            compute_sasa: true,
            auto_route: true,
            mode: PpiDockMode::Auto,
            dynamic_so3: true,
            adaptive_sampling: AdaptiveFftPolicy::default(),
            diverse_pocket_clusters: true,
            auto_antibody_cdr: true,
            ablation: PpiAblationConfig::default(),
            router: PpiRouterConfig::default(),
            custom_score_lua: None,
            rec_anm_modes: 0,
            max_conformers: 8,
            rec_anm_rmsd: 1.5,
            lig_anm_modes: 0,
            lig_anm_rmsd: 1.0,
            dump_features: None,
            provenance_offset: 0,
        }
    }
}

/// Independent Surface-Chemistry PPI Docking Track for flat / non-pocket interfaces
/// (`ElectrostaticFavored` and `HydrophobicPatch`): bypasses rigid 3D FFT completely.
fn ppi_geometry_features(
    rec: &PpiProtein,
    bins: &RecBins,
    lig: &PpiProtein,
    coords: &[Vec3],
    interface_contacts: usize,
    polar_contacts: usize,
    clashes: usize,
) -> (usize, usize, f64, f64, f64, f64, f64, f64) {
    let mut rec_res = std::collections::HashSet::new();
    let mut lig_res = std::collections::HashSet::new();
    let mut rec_iface = Vec::new();
    let mut lig_iface = Vec::new();
    for (li, &lp) in coords.iter().enumerate() {
        let mut near = false;
        bins.near(lp, |ri| {
            if dist_sqr(lp, rec.atoms[ri].pos) < 4.5 * 4.5 {
                near = true;
                rec_res.insert(rec.atoms[ri].residue_idx);
            }
        });
        if near {
            lig_res.insert(lig.atoms[li].residue_idx);
            lig_iface.push(lp);
        }
    }
    for &ri in &rec_res {
        if let Some(a) = rec.atoms.iter().find(|a| a.residue_idx == ri) {
            rec_iface.push(a.pos);
        }
    }
    let centroid = |points: &[[f64; 3]]| -> [f64; 3] {
        if points.is_empty() {
            return [0.0; 3];
        }
        let mut c = [0.0; 3];
        for p in points {
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        let n = points.len() as f64;
        [c[0] / n, c[1] / n, c[2] / n]
    };
    let rc = centroid(&rec_iface);
    let lc = centroid(&lig_iface);
    let rec_total = rec
        .atoms
        .iter()
        .map(|a| (a.chain_idx, a.residue_idx))
        .collect::<std::collections::HashSet<_>>()
        .len()
        .max(1);
    let lig_total = lig
        .atoms
        .iter()
        .map(|a| (a.chain_idx, a.residue_idx))
        .collect::<std::collections::HashSet<_>>()
        .len()
        .max(1);
    let compactness = if lig_iface.len() > 1 {
        let mean_r = lig_iface
            .iter()
            .map(|p| dist_sqr(*p, lc).sqrt())
            .sum::<f64>()
            / lig_iface.len() as f64;
        1.0 / (1.0 + mean_r)
    } else {
        0.0
    };
    (
        rec_res.len(),
        lig_res.len(),
        rec_res.len() as f64 / rec_total as f64,
        lig_res.len() as f64 / lig_total as f64,
        compactness,
        polar_contacts as f64 / interface_contacts.max(1) as f64,
        clashes as f64 / interface_contacts.max(1) as f64,
        dist_sqr(rc, lc).sqrt(),
    )
}

fn receptor_interface_weights(rec: &PpiProtein, lig: &PpiProtein, cfg: &PpiDockConfig) -> Vec<f64> {
    let profile = analyze_surface_chemistry_with_config(rec, &cfg.router);
    let mut weights = vec![0.20; rec.ca_indices.len()];
    for patch in &profile.patches {
        let strength = (1.0
            + patch.sasa_area / 120.0
            + patch.mean_cv_global.abs() * 0.5
            + patch.mean_cv_local.abs() * 0.5)
            .clamp(1.0, 4.0);
        for (k, &ai) in rec.ca_indices.iter().enumerate() {
            if dist_sqr(rec.atoms[ai].pos, patch.center_pos) < 100.0 {
                weights[k] += strength;
            }
        }
    }
    if let Some(mask) = &rec.interface_mask {
        for (k, &ai) in rec.ca_indices.iter().enumerate() {
            if !mask.get(ai).copied().unwrap_or(false) {
                weights[k] *= 0.25;
            }
        }
    }
    let scale = (lig.max_radius / rec.max_radius.max(1.0)).clamp(0.5, 2.0);
    weights.iter_mut().for_each(|w| *w *= scale);
    weights
}

fn anm_receptor_conformers(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiDockConfig,
) -> Vec<PpiProtein> {
    if cfg.rec_anm_modes == 0 || cfg.max_conformers == 0 {
        return Vec::new();
    }
    let weights = receptor_interface_weights(rec, lig, cfg);
    let displacements = generate_relevant_anm_atom_displacements(
        rec,
        cfg.rec_anm_modes,
        cfg.rec_anm_rmsd,
        &weights,
        cfg.max_conformers,
    );
    displacements
        .into_iter()
        .take(cfg.max_conformers)
        .filter_map(|disp| {
            let mut atoms = rec.atoms.clone();
            for (atom, delta) in atoms.iter_mut().zip(disp) {
                atom.pos = add(atom.pos, delta);
            }
            PpiProtein::from_atoms(atoms).ok().map(|mut conformer| {
                conformer.interface_mask = rec.interface_mask.clone();
                conformer
            })
        })
        .collect()
}

fn dock_surface_chemistry(
    rec: &PpiProtein,
    lig: &PpiProtein,
    route: &PpiRouteDecision,
    cfg: &PpiDockConfig,
) -> Vec<RefinedPpiPose> {
    let bins = RecBins::new(rec, 8.0);
    let max_seeds = cfg.max_clusters.max(180);
    let seeds = generate_patch_dock_seeds(rec, lig, &bins, route, max_seeds);
    let mut poses: Vec<RefinedPpiPose> = seeds
        .par_iter()
        .map(|h| {
            refine_and_score_surface_chem_with_lig_anm(
                rec,
                &bins,
                lig,
                h.q,
                h.translation,
                h.fft_score,
                route.regime,
                cfg.refine_steps,
                cfg.compute_sasa,
                cfg.lig_anm_modes,
                cfg.lig_anm_rmsd,
            )
        })
        .collect();

    // Pre-sampling ANM ensemble (Cut 2): sample 2 low-frequency backbone conformers (±1.8 Å)
    // before rigid PatchDock seed generation so moderate Unbound hinge motion is captured early.
    if cfg.ablation.enable_sidechain_relax {
        let pre_anm = generate_anm_atom_displacements(lig, 1, 1.8);
        for disp in pre_anm.iter().take(2) {
            let mut anm_atoms = lig.atoms.clone();
            for (a, d) in anm_atoms.iter_mut().zip(disp.iter()) {
                a.pos[0] += d[0];
                a.pos[1] += d[1];
                a.pos[2] += d[2];
            }
            if let Ok(lig_anm) = PpiProtein::from_atoms(anm_atoms) {
                let anm_seeds = generate_patch_dock_seeds(rec, &lig_anm, &bins, route, 40);
                let anm_poses: Vec<RefinedPpiPose> = anm_seeds
                    .par_iter()
                    .map(|h| {
                        refine_and_score_surface_chem_with_lig_anm(
                            rec,
                            &bins,
                            &lig_anm,
                            h.q,
                            h.translation,
                            h.fft_score,
                            route.regime,
                            cfg.refine_steps,
                            cfg.compute_sasa,
                            cfg.lig_anm_modes,
                            cfg.lig_anm_rmsd,
                        )
                    })
                    .collect();
                poses.extend(anm_poses);
            }
        }
    }

    // 50-step dual side-chain relaxation on Top-180, then 40-step semi-flexible
    // backbone+sidechain adaptation on Top-40 (post-sidechain-relaxation) BEFORE final GB-OBC2 & all-atom rescoring.
    let top_n = poses.len().min(260);
    let ab = &cfg.ablation;
    let is_small_lig = lig.atoms.len() < 500;
    let base_score_with_gbsa = |_arom_pro: usize,
                                ch_pi: f64,
                                sota: SotaInterfaceScore,
                                p: &RefinedPpiPose,
                                use_gbsa: bool| {
        let underburial_pen = if p.buried_sasa < 350.0 {
            0.02 * (350.0 - p.buried_sasa)
        } else {
            0.0
        };
        let sasa_eff = p.buried_sasa.min(2200.0);
        let gb_term = if use_gbsa {
            0.05 * p.gbsa_pol.clamp(-60.0, 60.0)
        } else {
            0.0
        };
        let base = 0.80 * p.vina_inter
            + gb_term
            + 0.15 * p.elec_kcal.clamp(-40.0, 40.0)
            + 0.20 * p.mj_energy
            + 0.05 * p.ace_desolv
            + 0.20 * p.vdw_rep
            - 0.35 * (p.polar_contacts as f64)
            - 0.04 * (p.interface_contacts as f64)
            - 1.20 * p.hotspot_score
            - 0.004 * sasa_eff
            + underburial_pen;
        match route.regime {
            PpiRegime::ElectrostaticFavored => {
                base + 0.10 * sota.pair_energy - 1.50 * sota.packing_density
            }
            PpiRegime::HydrophobicPatch | PpiRegime::PocketBalanced => {
                base + 0.10 * sota.pair_energy - 2.00 * sota.packing_density + 0.50 * ch_pi
            }
        }
    };

    let zero_sota = SotaInterfaceScore::default();
    poses.sort_by(|a, b| {
        base_score_with_gbsa(0, 0.0, zero_sota, a, false)
            .total_cmp(&base_score_with_gbsa(0, 0.0, zero_sota, b, false))
    });
    let gbsa = ab.enable_gbsa.then(|| GbsaContext::new(rec, lig));
    let mut relaxed: Vec<RefinedPpiPose> = poses
        .into_par_iter()
        .enumerate()
        .map(|(idx, mut p)| {
            if ab.enable_sidechain_relax && idx < top_n {
                relax_interface_sidechains(rec, &bins, lig, &mut p, 50);
            }
            p
        })
        .collect();
    // Re-rank by pre-GBSA coarse score after side-chain relaxation so semi_n selects actual top poses.
    relaxed.sort_by(|a, b| {
        base_score_with_gbsa(0, 0.0, zero_sota, a, false)
            .total_cmp(&base_score_with_gbsa(0, 0.0, zero_sota, b, false))
    });
    let semi_n = relaxed.len().min(40);
    if ab.enable_sidechain_relax && semi_n > 0 {
        let anm_disps = generate_anm_atom_displacements(lig, 2, 1.5);
        relaxed[..semi_n].par_iter_mut().for_each(|p| {
            select_best_anm_conformer(rec, &bins, lig, p, &anm_disps);
            relax_interface_semiflexible(rec, &bins, lig, p, 40);
        });
    }
    let eval_with_feats: Vec<(f64, PpiScoreFeatures, RefinedPpiPose)> = relaxed
        .into_par_iter()
        .map(|mut p| {
            if let Some(ref gctx) = gbsa {
                p.gbsa_pol = gctx.eval_binding_energy(&p.coords).delta_g_pol;
            }
            let arom_pro = eval_arom_pro_contacts(rec, &bins, lig, &p.coords);
            let ch_pi = if ab.enable_ch_pi {
                eval_ch_pi_interface(rec, &bins, lig, &p.coords)
            } else {
                0.0
            };
            let sota = eval_sota_interface(rec, &bins, lig, &p.coords);
            let geom = ppi_geometry_features(
                rec,
                &bins,
                lig,
                &p.coords,
                p.interface_contacts,
                p.polar_contacts,
                p.clashes,
            );
            let sc = base_score_with_gbsa(arom_pro, ch_pi, sota, &p, ab.enable_gbsa);
            let feat = PpiScoreFeatures {
                vina_inter: p.vina_inter,
                elec_kcal: p.elec_kcal,
                gbsa_pol: p.gbsa_pol,
                vdw_rep: p.vdw_rep,
                ace_desolv: p.ace_desolv,
                mj_energy: p.mj_energy,
                sota_pair: sota.pair_energy,
                lk_desolv: sota.lk_desolv,
                unsat_polar: sota.unsat_polar,
                packing_density: sota.packing_density,
                ch_pi,
                arom_pro,
                buried_sasa: p.buried_sasa,
                interface_contacts: p.interface_contacts,
                polar_contacts: p.polar_contacts,
                clashes: p.clashes,
                hotspot_score: p.hotspot_score,
                cluster_size: p.cluster_size,
                ab_asym: 0.0,
                fft_score: p.fft_score,
                rec_interface_residues: geom.0,
                lig_interface_residues: geom.1,
                rec_interface_coverage: geom.2,
                lig_interface_coverage: geom.3,
                interface_compactness: geom.4,
                polar_fraction: geom.5,
                clash_fraction: geom.6,
                interface_centroid_dist: geom.7,
                interface_reorg_proxy: p.interface_reorg_proxy,
            };
            (sc, feat, p)
        })
        .collect();

    if let Some(ref dump_path) = cfg.dump_features {
        let dump_items: Vec<(PpiScoreFeatures, RefinedPpiPose)> = eval_with_feats
            .iter()
            .map(|(_, f, p)| (*f, p.clone()))
            .collect();
        let dump_ctx = PpiScoreContext {
            regime: route.regime.short_label(),
            rec_n: rec.atoms.len(),
            lig_n: lig.atoms.len(),
            is_small_lig,
            elec_complementarity: route.elec_complementarity,
            hydro_synergy: route.hydro_synergy,
            pocket_dominance: route.pocket_dominance,
            rec_anm_modes: cfg.rec_anm_modes,
            max_conformers: cfg.max_conformers,
            rec_anm_rmsd: cfg.rec_anm_rmsd,
            lig_anm_modes: cfg.lig_anm_modes,
            lig_anm_rmsd: cfg.lig_anm_rmsd,
        };
        write_ppi_feature_dump(dump_path, &dump_ctx, &dump_items).unwrap_or_else(|e| {
            panic!(
                "failed to write PPI feature dump {}: {e}",
                dump_path.display()
            )
        });
    }

    let evaluated: Vec<(f64, RefinedPpiPose)> = if let Some(ref lua_path) = cfg.custom_score_lua {
        let ctx = PpiScoreContext {
            regime: route.regime.short_label(),
            rec_n: rec.atoms.len(),
            lig_n: lig.atoms.len(),
            is_small_lig,
            elec_complementarity: route.elec_complementarity,
            hydro_synergy: route.hydro_synergy,
            pocket_dominance: route.pocket_dominance,
            rec_anm_modes: cfg.rec_anm_modes,
            max_conformers: cfg.max_conformers,
            rec_anm_rmsd: cfg.rec_anm_rmsd,
            lig_anm_modes: cfg.lig_anm_modes,
            lig_anm_rmsd: cfg.lig_anm_rmsd,
        };
        let items: Vec<(PpiScoreFeatures, RefinedPpiPose)> = eval_with_feats
            .into_iter()
            .map(|(_, f, p)| (f, p))
            .collect();
        let scores = apply_lua_rescoring(lua_path, &ctx, &items)
            .unwrap_or_else(|e| panic!("Lua scoring error: {e}"));
        scores
            .into_iter()
            .zip(items.into_iter().map(|(_, p)| p))
            .map(|(score, mut pose)| {
                pose.rank_score = score;
                (score, pose)
            })
            .collect()
    } else {
        eval_with_feats
            .into_iter()
            .map(|(sc, _, mut pose)| {
                pose.rank_score = sc;
                (sc, pose)
            })
            .collect()
    };

    if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
        for (i, (score, p)) in evaluated.iter().enumerate() {
            eprintln!(
                "STAGE evaluated rank={} id={} score={:.3} rank_score={:.3} uniform={}",
                i + 1,
                p.provenance_id,
                score,
                p.rank_score,
                p.is_uniform_fallback
            );
        }
    }
    if !ab.enable_funnel_cluster {
        let mut out = evaluated;
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        return out
            .into_iter()
            .take(cfg.max_clusters)
            .map(|(_, p)| p)
            .collect();
    }

    // Post-refinement ClusPro funnel-width clustering on top-60 low-energy poses.
    let mut by_energy: Vec<usize> = (0..evaluated.len()).collect();
    by_energy.sort_by(|&a, &b| evaluated[a].0.total_cmp(&evaluated[b].0));
    let low_e = &by_energy[..by_energy.len().min(60)];

    let mut final_poses: Vec<(f64, RefinedPpiPose)> = evaluated
        .iter()
        .enumerate()
        .map(|(i, (bscore, p))| {
            let neighbors = low_e
                .iter()
                .filter(|&&j| {
                    j != i && ligand_ca_rmsd(lig, &p.coords, &evaluated[j].1.coords) < 6.5
                })
                .count()
                .min(5);
            let final_score = *bscore - 0.15 * (neighbors as f64);
            let mut pose = p.clone();
            pose.rank_score = final_score;
            (final_score, pose)
        })
        .collect();

    final_poses.sort_by(|a, b| a.0.total_cmp(&b.0));
    if std::env::var_os("SPICE_PPI_TRACE_RESCUE").is_some() {
        let rescued = final_poses
            .iter()
            .filter(|(_, p)| p.is_uniform_fallback)
            .count();
        eprintln!(
            "RESCUE evaluated={} final_candidates={} final_rescue={}",
            evaluated.len(),
            final_poses.len(),
            rescued
        );
    }
    let out: Vec<RefinedPpiPose> = final_poses
        .into_iter()
        .take(cfg.max_clusters)
        .map(|(_, p)| p)
        .collect();
    out
}

fn should_search_ligand_variants(rec: &PpiProtein, lig: &PpiProtein, cfg: &PpiDockConfig) -> bool {
    if cfg.lig_anm_modes > 0 || lig.ca_indices.len() < 12 {
        return false;
    }
    let route = route_ppi_regime_with_config(rec, lig, &cfg.router);
    route.regime == PpiRegime::PocketBalanced
        && matches!(
            classify_pocket_profile(rec, lig, cfg),
            PocketSamplingProfile::SoftUnbound
        )
}

fn adaptive_uniform_rescue_indices(
    uniform_count: usize,
    max_clusters: usize,
    complexity: f64,
) -> Vec<usize> {
    if uniform_count <= 1 {
        return (0..uniform_count).collect();
    }
    let target = max_clusters.max(1);
    let complexity = complexity.clamp(0.0, 1.0);
    let quantile_count = ((target as f64) * (1.0 + complexity)).ceil() as usize;
    let density = (uniform_count as f64 / target as f64).max(1.0);
    let tail_count = ((uniform_count as f64 / density.sqrt()).ceil() as usize)
        .max(target)
        .min(uniform_count);
    let mut indices = Vec::with_capacity(quantile_count + tail_count);
    let denominator = quantile_count.saturating_sub(1).max(1);
    for k in 0..quantile_count.min(uniform_count) {
        indices.push(k * (uniform_count - 1) / denominator);
    }
    indices.extend(uniform_count - tail_count..uniform_count);
    indices.sort_unstable();
    indices.dedup();
    indices
}

/// Supplemental low-budget ligand conformer search for soft/unbound PocketBalanced inputs.
/// The rigid ligand search remains the baseline; ANM variants are additional candidate sources
/// whose refined poses are merged back in the common output frame.
fn dock_protein_protein_single_with_ligand_variants(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiDockConfig,
) -> Vec<RefinedPpiPose> {
    let baseline = dock_protein_protein_single(rec, lig, cfg);
    if !should_search_ligand_variants(rec, lig, cfg) {
        return baseline;
    }

    let displacements = generate_anm_atom_displacements(lig, 1, 1.2);
    if displacements.is_empty() {
        return baseline;
    }

    let mut variant_cfg = cfg.clone();
    // Supplemental branches are deliberately cheaper than the rigid baseline.
    variant_cfg.num_rotations = (cfg.num_rotations / 2).max(4_000);
    variant_cfg.adaptive_sampling.enabled = false;
    variant_cfg.grid.top_per_rotation = 1;
    variant_cfg.grid.secondary_peaks = 1;
    variant_cfg.grid.max_hits = cfg.grid.max_hits.min(1_500).max(100);
    variant_cfg.zoom_top_k = cfg.zoom_top_k.min(80);
    variant_cfg.max_clusters = cfg.max_clusters.min(20).max(1);
    variant_cfg.refine_steps = cfg.refine_steps.min(40);
    variant_cfg.lig_anm_modes = 0;
    // Keep the baseline audit dump authoritative; supplemental branches must not overwrite it.
    variant_cfg.dump_features = None;
    variant_cfg.provenance_offset = cfg.provenance_offset.saturating_add(1_000_000);

    let mut variant_candidates = Vec::new();
    for (variant_idx, displacement) in displacements.into_iter().take(2).enumerate() {
        let mut atoms = lig.atoms.clone();
        for (atom, delta) in atoms.iter_mut().zip(displacement) {
            atom.pos = add(atom.pos, delta);
        }
        let Ok(variant) = PpiProtein::from_atoms(atoms) else {
            continue;
        };
        let mut branch_cfg = variant_cfg.clone();
        branch_cfg.provenance_offset = cfg
            .provenance_offset
            .saturating_add((variant_idx + 1) * 1_000_000);
        variant_candidates.extend(dock_protein_protein_single(rec, &variant, &branch_cfg));
    }
    // Keep the complete baseline as the control pool. Supplemental ligand variants may
    // replace a baseline pose only when they are both novel and physically better; this
    // makes the merge adaptive to score distributions without evicting native basins by
    // an arbitrary branch quota.
    let mut merged = baseline;
    merged.sort_by(|a, b| a.rank_score.total_cmp(&b.rank_score));
    variant_candidates.sort_by(|a, b| a.rank_score.total_cmp(&b.rank_score));
    for pose in variant_candidates {
        let novel = merged.iter().all(|kept| {
            ligand_ca_rmsd(lig, &kept.coords, &pose.coords) >= cfg.cluster_rmsd.min(6.0)
        });
        if !novel {
            continue;
        }
        if merged.len() < cfg.max_clusters {
            merged.push(pose);
            continue;
        }
        let Some((worst_idx, worst)) = merged
            .iter()
            .enumerate()
            .filter(|(_, pose)| !pose.is_uniform_fallback)
            .max_by(|(_, a), (_, b)| a.rank_score.total_cmp(&b.rank_score))
        else {
            continue;
        };
        if pose.rank_score < worst.rank_score {
            merged[worst_idx] = pose;
        }
    }
    merged.sort_by(|a, b| a.rank_score.total_cmp(&b.rank_score));
    if let Some(trace_id) = std::env::var("SPICE_PPI_TRACE_ID")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        if let Some((rank, pose)) = merged
            .iter()
            .enumerate()
            .find(|(_, pose)| pose.provenance_id == trace_id)
        {
            eprintln!(
                "STAGE ligand_merge pre_truncate_rank={} id={} score={:.3} n={}",
                rank + 1,
                pose.provenance_id,
                pose.rank_score,
                merged.len()
            );
        } else {
            eprintln!(
                "STAGE ligand_merge missing id={} n={}",
                trace_id,
                merged.len()
            );
        }
    }
    merged.truncate(cfg.max_clusters.max(1));
    if let Some(trace_id) = std::env::var("SPICE_PPI_TRACE_ID")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        if let Some((rank, pose)) = merged
            .iter()
            .enumerate()
            .find(|(_, pose)| pose.provenance_id == trace_id)
        {
            eprintln!(
                "STAGE ligand_merge returned_rank={} id={} score={:.3} n={}",
                rank + 1,
                pose.provenance_id,
                pose.rank_score,
                merged.len()
            );
        } else {
            eprintln!(
                "STAGE ligand_merge returned_missing id={} n={}",
                trace_id,
                merged.len()
            );
        }
    }
    merged
}

/// Run the full Protein–Protein docking pipeline, optionally with an internal receptor ANM ensemble.
pub fn dock_protein_protein(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiDockConfig,
) -> Vec<RefinedPpiPose> {
    if cfg.rec_anm_modes == 0 || cfg.max_conformers == 0 {
        return dock_protein_protein_single_with_ligand_variants(rec, lig, cfg);
    }

    let mut single_cfg = cfg.clone();
    single_cfg.rec_anm_modes = 0;
    single_cfg.max_conformers = 0;
    let route = if cfg.auto_route && rec.interface_mask.is_none() {
        Some(route_ppi_regime_with_config(rec, lig, &cfg.router))
    } else {
        None
    };
    let balanced = route
        .as_ref()
        .map(|r| matches!(r.regime, PpiRegime::PocketBalanced))
        .unwrap_or(rec.interface_mask.is_some() || !cfg.auto_route);
    if !balanced {
        return dock_protein_protein_single_with_ligand_variants(rec, lig, &single_cfg);
    }

    // Ensemble members are ranked together below; prevent per-member files or Lua scores
    // from overwriting/ordering only one conformer at a time.
    let mut search_cfg = single_cfg.clone();
    // The single-receptor path does not recurse into the ensemble wrapper, so keep
    // receptor modes enabled there for local induced-fit on top docking poses.
    search_cfg.rec_anm_modes = cfg.rec_anm_modes;
    search_cfg.max_conformers = 0;
    search_cfg.dump_features = None;
    let mut baseline_cfg = search_cfg.clone();
    baseline_cfg.rec_anm_modes = 0;
    baseline_cfg.max_conformers = 0;
    let baseline_poses = dock_protein_protein_single_with_ligand_variants(rec, lig, &baseline_cfg);
    let mut receptors = vec![rec.clone()];
    receptors.extend(anm_receptor_conformers(rec, lig, cfg));

    // Cheap rigid pilot: use the same scoring path, but a small FFT/refinement budget
    // to identify receptor conformers that actually improve interface complementarity.
    // The original unbound receptor is always retained as a control.
    if receptors.len() > 1 {
        let mut pilot_cfg = search_cfg.clone();
        pilot_cfg.rec_anm_modes = 0;
        pilot_cfg.max_conformers = 0;
        pilot_cfg.num_rotations = 3_000;
        pilot_cfg.dynamic_so3 = false;
        pilot_cfg.adaptive_sampling.enabled = false;
        pilot_cfg.grid.top_per_rotation = 1;
        pilot_cfg.grid.secondary_peaks = 0;
        pilot_cfg.grid.max_hits = 300;
        pilot_cfg.max_clusters = 8;
        pilot_cfg.refine_steps = 8;
        pilot_cfg.compute_sasa = false;
        pilot_cfg.ablation.enable_sidechain_relax = false;
        pilot_cfg.ablation.enable_gbsa = false;
        pilot_cfg.ablation.enable_funnel_cluster = false;
        let mut ranked: Vec<(f64, usize)> = receptors
            .iter()
            .enumerate()
            .map(|(idx, receptor)| {
                let poses = dock_protein_protein_single(receptor, lig, &pilot_cfg);
                let best = poses
                    .iter()
                    .map(|p| p.rank_score)
                    .min_by(|a, b| a.total_cmp(b))
                    .unwrap_or(f64::INFINITY);
                (best, idx)
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let keep = cfg.max_conformers.max(1).min(ranked.len());
        let mut selected = std::collections::HashSet::new();
        selected.insert(0usize);
        for (_, idx) in ranked {
            if selected.len() >= keep {
                break;
            }
            selected.insert(idx);
        }
        receptors = receptors
            .into_iter()
            .enumerate()
            .filter_map(|(idx, receptor)| selected.contains(&idx).then_some(receptor))
            .collect();
    }

    // Keep a quota from every receptor branch. The rigid unbound branch is a
    // control, not a candidate source that flexible conformers may crowd out.
    let receptor_branch_count = receptors.len();
    let flexible_slots = if receptor_branch_count > 1 {
        (cfg.max_clusters / 5).max(receptor_branch_count - 1)
    } else {
        0
    };
    let baseline_slots = cfg.max_clusters.saturating_sub(flexible_slots).max(1);
    let mut branches: Vec<Vec<RefinedPpiPose>> = Vec::with_capacity(receptor_branch_count);
    for (idx, receptor) in receptors.into_iter().enumerate() {
        let mut branch = if idx == 0 {
            baseline_poses.clone()
        } else {
            let mut branch_cfg = search_cfg.clone();
            branch_cfg.provenance_offset =
                cfg.provenance_offset.saturating_add((idx + 1) * 1_000_000);
            dock_protein_protein_single_with_ligand_variants(&receptor, lig, &branch_cfg)
        };
        branch.sort_by(|a, b| a.rank_score.total_cmp(&b.rank_score));
        let cap = if idx == 0 {
            baseline_slots
        } else {
            (flexible_slots / receptor_branch_count.saturating_sub(1)).max(1)
        };
        branch.truncate(cap);
        if let Some(trace_id) = std::env::var("SPICE_PPI_TRACE_ID")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            if let Some((rank, pose)) = branch
                .iter()
                .enumerate()
                .find(|(_, pose)| pose.provenance_id == trace_id)
            {
                eprintln!(
                    "STAGE ensemble_branch idx={} retained_rank={} id={} score={:.3} cap={} n={}",
                    idx,
                    rank + 1,
                    pose.provenance_id,
                    pose.rank_score,
                    cap,
                    branch.len()
                );
            }
        }
        branches.push(branch);
    }

    // All ANM conformers remain in the same reference frame. Merge branch quotas
    // by ligand pose. Absolute physical scores are not directly comparable across
    // receptor conformers, so use within-branch rank as the primary ensemble score.
    let mut selected = Vec::with_capacity(cfg.max_clusters);
    // Admit the rigid control branch completely before flexible branches. This
    // makes the baseline a hard floor: an ensemble duplicate cannot suppress it.
    for branch in branches.iter().take(1) {
        // The rigid branch has already passed its own funnel clustering. Keep its
        // representatives verbatim so ensemble deduplication cannot erase a
        // baseline native-like pose before the final output cap.
        selected.extend(branch.iter().cloned());
    }
    for branch in branches.iter().skip(1) {
        for pose in branch {
            if selected.len() >= cfg.max_clusters {
                break;
            }
            if selected.iter().all(|kept: &RefinedPpiPose| {
                ligand_ca_rmsd(lig, &kept.coords, &pose.coords) >= cfg.cluster_rmsd.min(6.0)
            }) {
                selected.push(pose.clone());
            }
        }
        if selected.len() >= cfg.max_clusters {
            break;
        }
    }
    selected.sort_by(|a, b| a.rank_score.total_cmp(&b.rank_score));
    if let Some(trace_id) = std::env::var("SPICE_PPI_TRACE_ID")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        if let Some((rank, pose)) = selected
            .iter()
            .enumerate()
            .find(|(_, pose)| pose.provenance_id == trace_id)
        {
            eprintln!(
                "STAGE ensemble_selected pre_truncate_rank={} id={} score={:.3} n={}",
                rank + 1,
                pose.provenance_id,
                pose.rank_score,
                selected.len()
            );
        } else {
            eprintln!(
                "STAGE ensemble_selected missing id={} n={}",
                trace_id,
                selected.len()
            );
        }
    }
    selected.truncate(cfg.max_clusters);
    selected
}

/// Rigid-receptor PPI pipeline used directly and by the ANM ensemble wrapper.
fn dock_protein_protein_single(
    rec: &PpiProtein,
    lig: &PpiProtein,
    cfg: &PpiDockConfig,
) -> Vec<RefinedPpiPose> {
    let rec_cdr = if cfg.auto_antibody_cdr
        && rec.interface_mask.is_none()
        && cfg.mode != PpiDockMode::ForceSurfaceChem
    {
        detect_antibody_cdr_residues(rec).map(|r| rec.clone().with_active_residues(&r))
    } else {
        None
    };
    let rec = rec_cdr.as_ref().unwrap_or(rec);

    let (route_opt, regime, grid_cfg) = if rec.interface_mask.is_some() {
        let route = (cfg.auto_route && cfg.mode == PpiDockMode::Auto)
            .then(|| route_ppi_regime_with_config(rec, lig, &cfg.router));
        (route, PpiRegime::PocketBalanced, cfg.grid.clone())
    } else {
        match cfg.mode {
            PpiDockMode::ForcePocketFft => (None, PpiRegime::PocketBalanced, cfg.grid.clone()),
            PpiDockMode::ForceSurfaceChem => {
                let route = route_ppi_regime_with_config(rec, lig, &cfg.router);
                return dock_surface_chemistry(rec, lig, &route, cfg);
            }
            PpiDockMode::Auto => {
                if cfg.auto_route {
                    let route = route_ppi_regime_with_config(rec, lig, &cfg.router);
                    if matches!(
                        route.regime,
                        PpiRegime::ElectrostaticFavored | PpiRegime::HydrophobicPatch
                    ) {
                        return dock_surface_chemistry(rec, lig, &route, cfg);
                    }
                    let g = route
                        .regime
                        .apply_to_grid_with_config(&cfg.grid, &cfg.router);
                    let reg = route.regime;
                    (Some(route), reg, g)
                } else {
                    (None, PpiRegime::PocketBalanced, cfg.grid.clone())
                }
            }
        }
    };

    let mut sampling = if matches!(regime, PpiRegime::PocketBalanced) {
        plan_pocket_sampling(rec, lig, cfg)
    } else {
        plan_fft_sampling(rec, lig, regime, cfg)
    };
    let n_rot = if cfg.dynamic_so3 {
        let count = dynamic_so3_count(lig.max_radius, sampling.rotations);
        if sampling.profile.is_some() {
            count.clamp(
                cfg.adaptive_sampling
                    .min_rotations
                    .min(sampling.rotations)
                    .max(1),
                sampling.rotations,
            )
        } else {
            count
        }
    } else {
        sampling.rotations
    };
    pilot::run_if_needed(&mut sampling, rec, lig, cfg, &grid_cfg, n_rot);
    let rotations = sample_so3(n_rot);
    let (mut hits, mut secondary_hits) = fft_search_with_zoom_split(
        rec,
        lig,
        &rotations,
        &FftGridConfig {
            top_per_rotation: sampling.top_per_rotation,
            secondary_peaks: sampling.secondary_peaks,
            max_hits: sampling.max_hits,
            translation_diversity: sampling.profile.is_some(),
            uniform_rotation_fallback: if matches!(
                sampling.profile,
                Some(PocketSamplingProfile::SoftUnbound)
            ) {
                3000
            } else {
                0
            },
            uniform_translation_fallback_ranks: if matches!(
                sampling.profile,
                Some(PocketSamplingProfile::SoftUnbound)
            ) {
                vec![128, 192, 256, 320, 384, 448, 512]
            } else {
                Vec::new()
            },
            ..grid_cfg.clone()
        },
        sampling.zoom_top_k,
        sampling.zoom_angle_deg,
    );
    let mut next_provenance_id = cfg.provenance_offset;
    for hit in &mut hits {
        hit.provenance_id = next_provenance_id;
        next_provenance_id += 1;
    }
    for hit in &mut secondary_hits {
        hit.provenance_id = next_provenance_id;
        next_provenance_id += 1;
    }
    let preserve_pb_pose = if sampling.profile.is_some() {
        let mut scores: Vec<f64> = hits.iter().map(|h| h.fft_score).collect();
        scores.sort_by(|a, b| b.total_cmp(a));
        scores.get(1).is_some_and(|second| {
            (scores[0] - second) / scores[0].abs().max(second.abs()).max(1.0) < 0.06
        })
    } else {
        false
    };
    // Scale the representative budget from geometry complexity and candidate density.
    // Dense PB searches need more than one fixed cluster quota because many active basins
    // can remain after the first greedy pass. The final output cap is applied later.
    let candidate_density = hits.len() as f64 / sampling.max_clusters.max(1) as f64;
    let density_term = (candidate_density.max(1.0).ln() / 100.0_f64.ln()).clamp(0.0, 1.0);
    let complexity_term = sampling.complexity_score.clamp(0.0, 1.0);
    let flexible_profile = matches!(
        sampling.profile,
        Some(
            PocketSamplingProfile::MultiModal
                | PocketSamplingProfile::SymmetricRepeated
                | PocketSamplingProfile::ElongatedCleft
                | PocketSamplingProfile::LargeLigandTightPocket
        )
    );
    let budget_factor = if flexible_profile {
        (1.5 + 1.25 * complexity_term + 0.75 * density_term).max(2.0)
    } else if preserve_pb_pose {
        2.0
    } else {
        1.0
    };
    let cluster_budget = ((sampling.max_clusters as f64) * budget_factor).ceil() as usize;
    let cluster_budget = cluster_budget
        .min(
            sampling
                .max_clusters
                .saturating_mul(4)
                .max(sampling.max_clusters),
        )
        .max(sampling.max_clusters);
    let cluster_radius = if sampling.profile == Some(PocketSamplingProfile::SoftUnbound) {
        cfg.cluster_rmsd.min(6.0)
    } else {
        cfg.cluster_rmsd
    };
    let coverage_reserve = if sampling.profile == Some(PocketSamplingProfile::SoftUnbound) {
        0
    } else {
        sampling.profile.map_or(0, |_| {
            let density = (hits.len() as f64 / cluster_budget.max(1) as f64).max(1.0);
            let density_term = (density.ln() / 100.0_f64.ln()).clamp(0.0, 1.0);
            let fraction =
                (0.25 + 0.35 * sampling.complexity_score.clamp(0.0, 1.0) + 0.10 * density_term)
                    .clamp(0.25, 0.75);
            ((cluster_budget as f64) * fraction).ceil() as usize
        })
    };
    let uniform_reserve = usize::from(sampling.profile == Some(PocketSamplingProfile::SoftUnbound))
        * 50.min(cluster_budget);
    let clusters = cluster::cluster_with_reserve(
        lig,
        &hits,
        cluster_radius,
        cluster_budget,
        coverage_reserve.min(cluster_budget / 2),
        true,
        uniform_reserve,
    );
    if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
        for (i, c) in clusters.iter().enumerate() {
            eprintln!(
                "STAGE cluster idx={} id={} alt={} fft={:.3} size={} uniform={}",
                i + 1,
                c.center.provenance_id,
                c.alternate_uniform
                    .as_ref()
                    .map_or(usize::MAX, |h| h.provenance_id),
                c.center.fft_score,
                c.size,
                c.center.is_uniform_fallback
            );
        }
    }
    if let Some(ref dump_path) = cfg.dump_features {
        let mut raw = Vec::with_capacity(hits.len() + secondary_hits.len());
        raw.extend(hits.iter().map(|h| {
            (
                h.clone(),
                if h.is_uniform_fallback {
                    "fft_uniform"
                } else {
                    "fft"
                },
            )
        }));
        raw.extend(secondary_hits.iter().cloned().map(|h| (h, "secondary")));
        if preserve_pb_pose {
            raw.extend(
                clusters
                    .iter()
                    .map(|c| (c.center.clone(), "cluster_center")),
            );
        }
        let raw_path = std::path::PathBuf::from(format!("{}.fft.jsonl", dump_path.display()));
        write_ppi_fft_hit_dump(&raw_path, &raw).unwrap_or_else(|e| {
            panic!(
                "failed to write PPI FFT hit dump {}: {e}",
                raw_path.display()
            )
        });
    }

    let pre = refine::ppi_precalc();
    let bins = RecBins::new(rec, 8.0);
    let local_rec_modes = if matches!(regime, PpiRegime::PocketBalanced) && cfg.rec_anm_modes > 0 {
        let weights = receptor_interface_weights(rec, lig, cfg);
        generate_relevant_anm_atom_displacements(
            rec,
            cfg.rec_anm_modes.min(3),
            cfg.rec_anm_rmsd.min(1.2),
            &weights,
            cfg.rec_anm_modes.min(3),
        )
        .into_iter()
        .take(2)
        .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    // Preserve the wider PB candidate pool without disabling physical refinement. Unbound
    // poses need the soft-to-hard funnel precisely when several FFT basins are competitive.
    let effective_refine_steps = cfg.refine_steps;
    let mut poses: Vec<RefinedPpiPose> = clusters
        .par_iter()
        .map(|c| {
            let mut pose = refine_and_score_with_lig_anm(
                rec,
                &bins,
                lig,
                &pre,
                c.center.q,
                c.center.translation,
                c.center.fft_score,
                c.size,
                if c.center.is_uniform_fallback {
                    0
                } else {
                    effective_refine_steps
                },
                cfg.compute_sasa,
                cfg.lig_anm_modes,
                cfg.lig_anm_rmsd,
            );
            pose.is_uniform_fallback = c.center.is_uniform_fallback;
            pose.is_isolated_basin = c.is_isolated_basin || c.center.is_isolated_basin;
            pose.provenance_id = c.center.provenance_id;
            if pose.is_uniform_fallback && std::env::var_os("SPICE_PPI_TRACE_RESCUE").is_some() {
                eprintln!(
                    "RESCUE refined q={:?} fft={:.3} rank={:.3} vina={:.3} coords={}",
                    pose.q,
                    pose.fft_score,
                    pose.rank_score,
                    pose.vina_inter,
                    pose.coords.len()
                );
            }
            pose
        })
        .collect();
    if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
        for p in &poses {
            eprintln!(
                "STAGE refined id={} fft={:.3} rank={:.3} uniform={}",
                p.provenance_id, p.fft_score, p.rank_score, p.is_uniform_fallback
            );
        }
    }
    if sampling.profile == Some(PocketSamplingProfile::SoftUnbound) {
        let alternates: Vec<RefinedPpiPose> = clusters
            .par_iter()
            .filter_map(|c| c.alternate_uniform.as_ref())
            .map(|h| {
                let mut pose = refine_and_score_with_lig_anm(
                    rec,
                    &bins,
                    lig,
                    &pre,
                    h.q,
                    h.translation,
                    h.fft_score,
                    1,
                    0,
                    cfg.compute_sasa,
                    cfg.lig_anm_modes,
                    cfg.lig_anm_rmsd,
                );
                pose.is_uniform_fallback = true;
                pose.is_isolated_basin = h.is_isolated_basin;
                pose.provenance_id = h.provenance_id;
                if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
                    eprintln!(
                        "STAGE rescue_refined id={} fft={:.3} rank={:.3} source=alternate",
                        pose.provenance_id, pose.fft_score, pose.rank_score
                    );
                }
                Some(pose)
            })
            .flatten()
            .collect();
        poses.extend(alternates);
        let uniform_hits: Vec<&FftHit> = hits.iter().filter(|h| h.is_uniform_fallback).collect();
        if uniform_hits.len() > 1 {
            let rescue_indices = if sampling.profile == Some(PocketSamplingProfile::SoftUnbound) {
                let mut indices: Vec<usize> = (0..50.min(uniform_hits.len()))
                    .map(|k| k * (uniform_hits.len() - 1) / 49.min(uniform_hits.len() - 1).max(1))
                    .collect();
                let tail_start = uniform_hits.len().saturating_sub(814);
                indices.extend(tail_start..uniform_hits.len());
                let density =
                    (uniform_hits.len() as f64 / sampling.max_clusters.max(1) as f64).max(1.0);
                let mid_count = ((density.sqrt() * sampling.max_clusters as f64).ceil() as usize)
                    .min(uniform_hits.len());
                let mid_center = uniform_hits.len() / 2;
                let mid_start = mid_center.saturating_sub(mid_count / 2);
                let mid_end = (mid_start + mid_count).min(uniform_hits.len());
                indices.extend(mid_start..mid_end);
                indices.sort_unstable();
                indices.dedup();
                indices
            } else {
                adaptive_uniform_rescue_indices(
                    uniform_hits.len(),
                    sampling.max_clusters,
                    sampling.complexity_score,
                )
            };
            let quantile_poses: Vec<RefinedPpiPose> = rescue_indices
                .into_iter()
                .map(|idx| {
                    let h = uniform_hits[idx];
                    let mut pose = refine_and_score_with_lig_anm(
                        rec,
                        &bins,
                        lig,
                        &pre,
                        h.q,
                        h.translation,
                        h.fft_score,
                        1,
                        0,
                        cfg.compute_sasa,
                        cfg.lig_anm_modes,
                        cfg.lig_anm_rmsd,
                    );
                    pose.is_uniform_fallback = true;
                    pose.is_isolated_basin = h.is_isolated_basin;
                    pose.provenance_id = h.provenance_id;
                    if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
                        eprintln!(
                            "STAGE rescue_refined id={} fft={:.3} rank={:.3} source=quantile",
                            pose.provenance_id, pose.fft_score, pose.rank_score
                        );
                    }
                    pose
                })
                .collect();
            poses.extend(quantile_poses);
        }
    }

    if !local_rec_modes.is_empty() {
        // Let the second Router decide how many basins receive local receptor-mode fitting.
        // Soft/unbound and multi-basin profiles need wider conformational coverage; compact
        // pockets can spend the same budget on fewer, more focused fits.
        let local_rec_fit_n = match sampling.profile {
            Some(PocketSamplingProfile::SoftUnbound)
            | Some(PocketSamplingProfile::MultiModal)
            | Some(PocketSamplingProfile::SymmetricRepeated)
            | Some(PocketSamplingProfile::ElongatedCleft)
            | Some(PocketSamplingProfile::LargeLigandTightPocket) => sampling.refine_top_n.min(30),
            _ => sampling.refine_top_n.min(12),
        };
        let rec_fit: Vec<RefinedPpiPose> = clusters
            .iter()
            .take(local_rec_fit_n)
            .collect::<Vec<_>>()
            .par_iter()
            .map(|c| {
                refine::refine_and_score_with_receptor_modes(
                    rec,
                    lig,
                    &pre,
                    c.center.q,
                    c.center.translation,
                    c.center.fft_score,
                    c.size,
                    &local_rec_modes,
                    cfg.refine_steps.min(20),
                    cfg.compute_sasa,
                )
            })
            .collect();
        poses.extend(rec_fit);
    }

    if !secondary_hits.is_empty() {
        let sec_poses: Vec<RefinedPpiPose> = secondary_hits
            .par_iter()
            .map(|h| {
                refine_and_score_with_lig_anm(
                    rec,
                    &bins,
                    lig,
                    &pre,
                    h.q,
                    h.translation,
                    h.fft_score,
                    1,
                    effective_refine_steps,
                    cfg.compute_sasa,
                    cfg.lig_anm_modes,
                    cfg.lig_anm_rmsd,
                )
            })
            .collect();
        poses.extend(sec_poses);
    }

    // PocketBalanced is intentionally pure pocket-FFT docking. SurfaceChem is used only
    // by the ElectrostaticFavored / HydrophobicPatch early-return branches above.

    // Pre-sort coarsely, relax Top-80 with 40-step dual side-chain relaxation, re-sort and
    // run Top-40 ANM + semi-flexible adaptation, then apply unified GB-OBC2 + CH-pi + funnel-width rescoring.
    let r = &cfg.router;
    let ab = &cfg.ablation;
    let _ = regime;
    let is_small_lig = lig.atoms.len() < 500;
    let coarse_bal = |p: &RefinedPpiPose| {
        let polar_frac = (p.polar_contacts as f64) / (p.interface_contacts.max(1) as f64);
        let overburial_pen = if p.buried_sasa > r.overburial_cap_balanced && polar_frac < 0.08 {
            0.008 * (p.buried_sasa - r.overburial_cap_balanced)
        } else {
            0.0
        };
        let sasa_eff = if is_small_lig {
            p.buried_sasa.min(950.0)
        } else {
            p.buried_sasa
        };
        p.vina_inter
            + 0.50 * p.mj_energy
            + 0.20 * p.ace_desolv
            + 0.22 * p.elec_kcal.clamp(-40.0, 40.0)
            + 0.10 * p.vdw_rep
            - 0.25 * (p.polar_contacts as f64)
            - r.sasa_weight_balanced * sasa_eff
            + overburial_pen
            - 0.06 * (p.cluster_size.min(30) as f64)
    };
    poses.sort_by(|a, b| coarse_bal(a).total_cmp(&coarse_bal(b)));

    let top_n = poses.len().min(sampling.refine_top_n);
    let gbsa = ab.enable_gbsa.then(|| GbsaContext::new(rec, lig));
    let mut relaxed: Vec<RefinedPpiPose> = poses
        .into_par_iter()
        .enumerate()
        .map(|(idx, mut p)| {
            if ab.enable_sidechain_relax && idx < top_n {
                relax_interface_sidechains(rec, &bins, lig, &mut p, 40);
            }
            p
        })
        .collect();
    relaxed.sort_by(|a, b| coarse_bal(a).total_cmp(&coarse_bal(b)));
    let semi_n = relaxed.len().min(sampling.semi_flex_top_n);
    if ab.enable_sidechain_relax && semi_n > 0 {
        let anm_disps = generate_anm_atom_displacements(lig, 2, 1.5);
        relaxed[..semi_n].par_iter_mut().for_each(|p| {
            select_best_anm_conformer(rec, &bins, lig, p, &anm_disps);
            relax_interface_semiflexible(rec, &bins, lig, p, 40);
        });
    }
    let eval_with_feats: Vec<(f64, PpiScoreFeatures, RefinedPpiPose)> = relaxed
        .into_par_iter()
        .map(|mut p| {
            if let Some(ref gctx) = gbsa {
                p.gbsa_pol = gctx.eval_binding_energy(&p.coords).delta_g_pol;
            }
            let ch_pi = if ab.enable_ch_pi {
                eval_ch_pi_interface(rec, &bins, lig, &p.coords)
            } else {
                0.0
            };
            let ab_asym = if rec.interface_mask.is_some() {
                eval_antibody_cdr_asymmetry(rec, &bins, &p.coords)
            } else {
                0.0
            };
            let sota_eff_sasa = p.buried_sasa.min(2200.0);
            let gb_term = if ab.enable_gbsa {
                0.05 * p.gbsa_pol.clamp(-60.0, 60.0)
            } else {
                0.0
            };
            let sota = eval_sota_interface(rec, &bins, lig, &p.coords);
            let geom = ppi_geometry_features(
                rec,
                &bins,
                lig,
                &p.coords,
                p.interface_contacts,
                p.polar_contacts,
                p.clashes,
            );
            let underburial_pen = if p.buried_sasa < 350.0 {
                0.02 * (350.0 - p.buried_sasa)
            } else {
                0.0
            };
            let sc = 0.80 * p.vina_inter
                + gb_term
                + 0.15 * p.elec_kcal.clamp(-40.0, 40.0)
                + 0.20 * p.mj_energy
                + 0.05 * p.ace_desolv
                + 0.20 * p.vdw_rep
                - 0.35 * (p.polar_contacts as f64)
                - 0.04 * (p.interface_contacts as f64)
                - 1.20 * p.hotspot_score
                - 0.004 * sota_eff_sasa
                + underburial_pen
                + 0.08 * sota.pair_energy
                - 1.00 * sota.packing_density
                + ab_asym
                - 0.03 * (p.cluster_size.min(30) as f64);
            let feat = PpiScoreFeatures {
                vina_inter: p.vina_inter,
                elec_kcal: p.elec_kcal,
                gbsa_pol: p.gbsa_pol,
                vdw_rep: p.vdw_rep,
                ace_desolv: p.ace_desolv,
                mj_energy: p.mj_energy,
                sota_pair: sota.pair_energy,
                lk_desolv: sota.lk_desolv,
                unsat_polar: sota.unsat_polar,
                packing_density: sota.packing_density,
                ch_pi,
                arom_pro: 0,
                buried_sasa: p.buried_sasa,
                interface_contacts: p.interface_contacts,
                polar_contacts: p.polar_contacts,
                clashes: p.clashes,
                hotspot_score: p.hotspot_score,
                cluster_size: p.cluster_size,
                ab_asym,
                fft_score: p.fft_score,
                rec_interface_residues: geom.0,
                lig_interface_residues: geom.1,
                rec_interface_coverage: geom.2,
                lig_interface_coverage: geom.3,
                interface_compactness: geom.4,
                polar_fraction: geom.5,
                clash_fraction: geom.6,
                interface_centroid_dist: geom.7,
                interface_reorg_proxy: p.interface_reorg_proxy,
            };
            (sc, feat, p)
        })
        .collect();

    if let Some(ref dump_path) = cfg.dump_features {
        let dump_items: Vec<(PpiScoreFeatures, RefinedPpiPose)> = eval_with_feats
            .iter()
            .map(|(_, f, p)| (*f, p.clone()))
            .collect();
        let (elec_comp, hydro_syn, pocket_dom) = route_opt.as_ref().map_or((0.0, 0.0, 0.0), |rt| {
            (
                rt.elec_complementarity,
                rt.hydro_synergy,
                rt.pocket_dominance,
            )
        });
        let dump_ctx = PpiScoreContext {
            regime: regime.short_label(),
            rec_n: rec.atoms.len(),
            lig_n: lig.atoms.len(),
            is_small_lig,
            elec_complementarity: elec_comp,
            hydro_synergy: hydro_syn,
            pocket_dominance: pocket_dom,
            rec_anm_modes: cfg.rec_anm_modes,
            max_conformers: cfg.max_conformers,
            rec_anm_rmsd: cfg.rec_anm_rmsd,
            lig_anm_modes: cfg.lig_anm_modes,
            lig_anm_rmsd: cfg.lig_anm_rmsd,
        };
        write_ppi_feature_dump(dump_path, &dump_ctx, &dump_items).unwrap_or_else(|e| {
            panic!(
                "failed to write PPI feature dump {}: {e}",
                dump_path.display()
            )
        });
    }

    let evaluated: Vec<(f64, RefinedPpiPose)> = if let Some(ref lua_path) = cfg.custom_score_lua {
        let (elec_comp, hydro_syn, pocket_dom) = route_opt.as_ref().map_or((0.0, 0.0, 0.0), |rt| {
            (
                rt.elec_complementarity,
                rt.hydro_synergy,
                rt.pocket_dominance,
            )
        });
        let ctx = PpiScoreContext {
            regime: regime.short_label(),
            rec_n: rec.atoms.len(),
            lig_n: lig.atoms.len(),
            is_small_lig,
            elec_complementarity: elec_comp,
            hydro_synergy: hydro_syn,
            pocket_dominance: pocket_dom,
            rec_anm_modes: cfg.rec_anm_modes,
            max_conformers: cfg.max_conformers,
            rec_anm_rmsd: cfg.rec_anm_rmsd,
            lig_anm_modes: cfg.lig_anm_modes,
            lig_anm_rmsd: cfg.lig_anm_rmsd,
        };
        let items: Vec<(PpiScoreFeatures, RefinedPpiPose)> = eval_with_feats
            .into_iter()
            .map(|(_, f, p)| (f, p))
            .collect();
        let scores = apply_lua_rescoring(lua_path, &ctx, &items)
            .unwrap_or_else(|e| panic!("Lua scoring error: {e}"));
        scores
            .into_iter()
            .zip(items.into_iter().map(|(_, p)| p))
            .map(|(score, mut pose)| {
                pose.rank_score = score;
                (score, pose)
            })
            .collect()
    } else {
        eval_with_feats
            .into_iter()
            .map(|(sc, _, mut pose)| {
                pose.rank_score = sc;
                (sc, pose)
            })
            .collect()
    };

    if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
        for (i, (score, p)) in evaluated.iter().enumerate() {
            eprintln!(
                "STAGE evaluated rank={} id={} score={:.3} rank_score={:.3} uniform={}",
                i + 1,
                p.provenance_id,
                score,
                p.rank_score,
                p.is_uniform_fallback
            );
        }
    }
    if !ab.enable_funnel_cluster {
        let mut out = evaluated;
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        return out
            .into_iter()
            .take(cfg.max_clusters)
            .map(|(_, p)| p)
            .collect();
    }

    let mut by_energy: Vec<usize> = (0..evaluated.len()).collect();
    by_energy.sort_by(|&a, &b| evaluated[a].0.total_cmp(&evaluated[b].0));
    let low_e = &by_energy[..by_energy.len().min(60)];

    let mut final_poses: Vec<(f64, RefinedPpiPose)> = evaluated
        .iter()
        .enumerate()
        .map(|(i, (bscore, p))| {
            let neighbors = low_e
                .iter()
                .filter(|&&j| {
                    j != i && ligand_ca_rmsd(lig, &p.coords, &evaluated[j].1.coords) < 6.5
                })
                .count()
                .min(5);
            let final_score = *bscore - 0.15 * (neighbors as f64);
            let mut pose = p.clone();
            pose.rank_score = final_score;
            (final_score, pose)
        })
        .collect();

    final_poses.sort_by(|a, b| a.0.total_cmp(&b.0));
    if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
        for (i, (score, p)) in final_poses.iter().enumerate() {
            eprintln!(
                "STAGE final rank={} id={} score={:.3} uniform={}",
                i + 1,
                p.provenance_id,
                score,
                p.is_uniform_fallback
            );
        }
    }
    let mut out: Vec<RefinedPpiPose> = final_poses
        .into_iter()
        .take(cfg.max_clusters)
        .map(|(_, p)| p)
        .collect();
    let mut rescue_pool: Vec<RefinedPpiPose> = evaluated
        .iter()
        .filter(|(_, p)| p.is_uniform_fallback)
        .map(|(_, p)| p.clone())
        .collect();
    let rescue_ordered = rescue_pool.clone();
    rescue_pool.sort_by(|a, b| a.rank_score.total_cmp(&b.rank_score));
    let rescue_quota = rescue_pool.len().min(cfg.max_clusters);
    // Reserve a score-ranked slice directly from the complete rescue pool before filling
    // the remaining seats by spatial diversity. Selecting diversity first can discard a
    // native-like basin before the score-ranked safeguard gets a chance to see it.
    let isolated_count = rescue_pool.iter().filter(|p| p.is_isolated_basin).count();
    let score_quota = rescue_quota.min(if isolated_count > 0 {
        isolated_count.max((cfg.max_clusters / 3).max(1))
    } else {
        (cfg.max_clusters / 3).max(1)
    });
    let mut retained_rescue = {
        let mut isolated = rescue_ordered
            .iter()
            .filter(|p| p.is_isolated_basin)
            .take(score_quota)
            .cloned()
            .collect::<Vec<_>>();
        if isolated.len() < score_quota {
            isolated.extend(
                rescue_pool
                    .iter()
                    .filter(|p| !p.is_isolated_basin)
                    .take(score_quota - isolated.len())
                    .cloned(),
            );
        }
        isolated
    };
    let mut diverse_rescue = rescue_pool
        .into_iter()
        .skip(score_quota)
        .collect::<Vec<_>>();
    while retained_rescue.len() < rescue_quota && !diverse_rescue.is_empty() {
        let best_idx = diverse_rescue
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let da = retained_rescue
                    .iter()
                    .map(|kept| ligand_ca_rmsd(lig, &kept.coords, &a.coords))
                    .fold(f64::INFINITY, f64::min);
                let db = retained_rescue
                    .iter()
                    .map(|kept| ligand_ca_rmsd(lig, &kept.coords, &b.coords))
                    .fold(f64::INFINITY, f64::min);
                da.total_cmp(&db)
                    .then_with(|| b.rank_score.total_cmp(&a.rank_score))
            })
            .map(|(i, _)| i)
            .unwrap();
        retained_rescue.push(diverse_rescue.swap_remove(best_idx));
    }
    let rescue_poses = retained_rescue;
    let mut normal: Vec<RefinedPpiPose> = out
        .into_iter()
        .filter(|p| !p.is_uniform_fallback)
        .take(cfg.max_clusters.saturating_sub(rescue_quota))
        .collect();
    normal.extend(rescue_poses);
    out = normal;
    if std::env::var_os("SPICE_PPI_TRACE_RESCUE").is_some() {
        eprintln!(
            "RESCUE quota={} output={} output_rescue={}",
            rescue_quota,
            out.len(),
            out.iter().filter(|p| p.is_uniform_fallback).count()
        );
    }
    if std::env::var_os("SPICE_PPI_TRACE_RESCUE").is_some() {
        eprintln!(
            "RESCUE output={} output_rescue={}",
            out.len(),
            out.iter().filter(|p| p.is_uniform_fallback).count()
        );
    }
    if std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
        for (i, p) in out.iter().enumerate() {
            eprintln!(
                "STAGE returned rank={} id={} rank_score={:.3} uniform={}",
                i + 1,
                p.provenance_id,
                p.rank_score,
                p.is_uniform_fallback
            );
        }
    }
    out
}
