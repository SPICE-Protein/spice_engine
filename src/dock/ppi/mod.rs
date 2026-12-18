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
pub mod protein;
pub mod refine;
pub mod so3;
pub mod sota_score;
pub mod surface_chem;

use rayon::prelude::*;

pub use anm::{compute_anm_ca_modes, generate_anm_atom_displacements};
pub use cluster::{PpiCluster, cluster_hits};
pub use gbsa::{GbsaBindingEnergy, GbsaContext};
pub use grid_fft::{
    FftGridConfig, FftHit, RealFft3d, fft_global_search, fft_search_with_zoom,
    fft_search_with_zoom_split,
};
pub use lua_score::{PpiScoreContext, PpiScoreFeatures, apply_lua_rescoring};
pub use metrics::{CapriQuality, DockQMetrics, evaluate_dockq, superposed_rmsd};
pub use pairwise::{PairwiseEigen, eval_mj_interface};
pub use protein::{
    BackboneRole, PpiAtom, PpiProtein, from_pdb_file, load_mmcif_chains_resilient,
    load_pdb_with_res_keys,
};
pub use refine::{
    RecBins, RefinedPpiPose, eval_arom_pro_contacts, eval_ch_pi_interface, eval_hotspot_interface,
    ligand_ca_rmsd, refine_and_score, refine_and_score_surface_chem, relax_interface_semiflexible,
    relax_interface_sidechains, select_best_anm_conformer,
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
    /// Auto-detect Antibody Fab (`H+L`) CDR paratope mask & ADARS asymmetry (default `true`).
    pub auto_antibody_cdr: bool,
    /// Surface-chemistry ablation toggles (all `true` by default).
    pub ablation: PpiAblationConfig,
    /// Configurable thresholds and scoring weights for the surface-chemistry PPI router.
    pub router: PpiRouterConfig,
    /// Optional external Lua scoring script (`function score(p, ctx)`) loaded when built with `--features lua-scoring`.
    pub custom_score_lua: Option<std::path::PathBuf>,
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
            auto_antibody_cdr: true,
            ablation: PpiAblationConfig::default(),
            router: PpiRouterConfig::default(),
            custom_score_lua: None,
        }
    }
}

/// Independent Surface-Chemistry PPI Docking Track for flat / non-pocket interfaces
/// (`ElectrostaticFavored` and `HydrophobicPatch`): bypasses rigid 3D FFT completely.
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
            refine_and_score_surface_chem(
                rec,
                &bins,
                lig,
                h.q,
                h.translation,
                h.fft_score,
                route.regime,
                cfg.refine_steps,
                cfg.compute_sasa,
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
                        refine_and_score_surface_chem(
                            rec,
                            &bins,
                            &lig_anm,
                            h.q,
                            h.translation,
                            h.fft_score,
                            route.regime,
                            cfg.refine_steps,
                            cfg.compute_sasa,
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
    let r = &cfg.router;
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
            };
            (sc, feat, p)
        })
        .collect();

    let evaluated: Vec<(f64, RefinedPpiPose)> = if let Some(ref lua_path) = cfg.custom_score_lua {
        let ctx = PpiScoreContext {
            regime: route.regime.short_label(),
            rec_n: rec.atoms.len(),
            lig_n: lig.atoms.len(),
            is_small_lig,
            elec_complementarity: route.elec_complementarity,
            hydro_synergy: route.hydro_synergy,
            pocket_dominance: route.pocket_dominance,
        };
        let items: Vec<(PpiScoreFeatures, RefinedPpiPose)> =
            eval_with_feats.into_iter().map(|(_, f, p)| (f, p)).collect();
        let scores = apply_lua_rescoring(lua_path, &ctx, &items)
            .unwrap_or_else(|e| panic!("Lua scoring error: {e}"));
        scores
            .into_iter()
            .zip(items.into_iter().map(|(_, p)| p))
            .collect()
    } else {
        eval_with_feats.into_iter().map(|(sc, _, p)| (sc, p)).collect()
    };

    if !ab.enable_funnel_cluster {
        let mut out = evaluated;
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        return out.into_iter().map(|(_, p)| p).collect();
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
            (*bscore - 0.15 * (neighbors as f64), p.clone())
        })
        .collect();

    final_poses.sort_by(|a, b| a.0.total_cmp(&b.0));
    final_poses.into_iter().map(|(_, p)| p).collect()
}

/// Run the full Protein–Protein Docking pipeline (routed between PocketBalanced 3D FFT
/// and independent Surface-Chemistry Track) and return refined poses ordered by composite score.
pub fn dock_protein_protein(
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
                    let g = route.regime.apply_to_grid_with_config(&cfg.grid, &cfg.router);
                    let reg = route.regime;
                    (Some(route), reg, g)
                } else {
                    (None, PpiRegime::PocketBalanced, cfg.grid.clone())
                }
            }
        }
    };

    let n_rot = if cfg.dynamic_so3 {
        dynamic_so3_count(lig.max_radius, cfg.num_rotations)
    } else {
        cfg.num_rotations
    };
    let zoom_deg = if cfg.dynamic_so3 {
        (1.5 / lig.max_radius.max(12.0)).to_degrees().clamp(2.0, 4.5)
    } else {
        cfg.zoom_angle_deg
    };
    let rotations = sample_so3(n_rot);
    let (hits, secondary_hits) = fft_search_with_zoom_split(
        rec,
        lig,
        &rotations,
        &grid_cfg,
        cfg.zoom_top_k,
        zoom_deg,
    );
    let clusters = cluster_hits(lig, &hits, cfg.cluster_rmsd, cfg.max_clusters);

    let pre = refine::ppi_precalc();
    let bins = RecBins::new(rec, 8.0);
    let mut poses: Vec<RefinedPpiPose> = clusters
        .par_iter()
        .map(|c| {
            refine_and_score(
                rec,
                &bins,
                lig,
                &pre,
                c.center.q,
                c.center.translation,
                c.center.fft_score,
                c.size,
                cfg.refine_steps,
                cfg.compute_sasa,
            )
        })
        .collect();

    if !secondary_hits.is_empty() {
        let sec_poses: Vec<RefinedPpiPose> = secondary_hits
            .par_iter()
            .map(|h| {
                refine_and_score(
                    rec,
                    &bins,
                    lig,
                    &pre,
                    h.q,
                    h.translation,
                    h.fft_score,
                    1,
                    cfg.refine_steps,
                    cfg.compute_sasa,
                )
            })
            .collect();
        poses.extend(sec_poses);
    }

    // Dual-track merge: when in Auto PocketBalanced mode (including Antibody CDR), also inject
    // top-120 SurfaceChem seeds (~3 s) so borderline/antibody Unbound complexes get loop/patch sampling.
    if let Some(ref route) = route_opt {
        let sc_seeds = generate_patch_dock_seeds(rec, lig, &bins, route, 120);
        if !sc_seeds.is_empty() {
            let sc_poses: Vec<RefinedPpiPose> = sc_seeds
                .par_iter()
                .map(|h| {
                    refine_and_score_surface_chem(
                        rec,
                        &bins,
                        lig,
                        h.q,
                        h.translation,
                        h.fft_score,
                        route.regime,
                        cfg.refine_steps,
                        cfg.compute_sasa,
                    )
                })
                .collect();
            poses.extend(sc_poses);
        }
    }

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

    let top_n = poses.len().min(40);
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
    let semi_n = relaxed.len().min(20);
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
            let polar_frac = (p.polar_contacts as f64) / (p.interface_contacts.max(1) as f64);
            let overburial_pen =
                if p.buried_sasa > r.overburial_cap_balanced && polar_frac < 0.08 {
                    0.008 * (p.buried_sasa - r.overburial_cap_balanced)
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
            };
            (sc, feat, p)
        })
        .collect();

    let evaluated: Vec<(f64, RefinedPpiPose)> = if let Some(ref lua_path) = cfg.custom_score_lua {
        let (elec_comp, hydro_syn, pocket_dom) = route_opt
            .as_ref()
            .map_or((0.0, 0.0, 0.0), |rt| {
                (rt.elec_complementarity, rt.hydro_synergy, rt.pocket_dominance)
            });
        let ctx = PpiScoreContext {
            regime: regime.short_label(),
            rec_n: rec.atoms.len(),
            lig_n: lig.atoms.len(),
            is_small_lig,
            elec_complementarity: elec_comp,
            hydro_synergy: hydro_syn,
            pocket_dominance: pocket_dom,
        };
        let items: Vec<(PpiScoreFeatures, RefinedPpiPose)> =
            eval_with_feats.into_iter().map(|(_, f, p)| (f, p)).collect();
        let scores = apply_lua_rescoring(lua_path, &ctx, &items)
            .unwrap_or_else(|e| panic!("Lua scoring error: {e}"));
        scores
            .into_iter()
            .zip(items.into_iter().map(|(_, p)| p))
            .collect()
    } else {
        eval_with_feats.into_iter().map(|(sc, _, p)| (sc, p)).collect()
    };

    if !ab.enable_funnel_cluster {
        let mut out = evaluated;
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        return out.into_iter().map(|(_, p)| p).collect();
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
            (*bscore - 0.15 * (neighbors as f64), p.clone())
        })
        .collect();

    final_poses.sort_by(|a, b| a.0.total_cmp(&b.0));
    final_poses.into_iter().map(|(_, p)| p).collect()
}
