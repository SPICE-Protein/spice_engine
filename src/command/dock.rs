use crate::engine::SpiceEngine;

#[cfg(feature = "dock")]
use super::DockPoseSummary;
use super::{CommandReport, CommandSession, DockArgs, DockPpiArgs};

#[cfg(not(feature = "dock"))]
pub(super) fn execute_dock(
    _session: &CommandSession,
    _engine: &mut SpiceEngine,
    _args: &DockArgs,
) -> Result<CommandReport, String> {
    Err(
        "docking requires the `dock` feature (rebuild with `--features dock` or `--features tui`)"
            .into(),
    )
}

#[cfg(all(feature = "dock", target_arch = "wasm32"))]
pub(super) fn execute_dock(
    _session: &CommandSession,
    _engine: &mut SpiceEngine,
    _args: &DockArgs,
) -> Result<CommandReport, String> {
    Err("dock command (disk I/O for ligand files) is not available on wasm32".into())
}

#[cfg(not(feature = "dock"))]
pub(super) fn execute_dock_ppi(
    _session: &CommandSession,
    _engine: &SpiceEngine,
    _args: &DockPpiArgs,
) -> Result<CommandReport, String> {
    Err("PPI docking requires the `dock` feature (rebuild with `--features dock` or `--features tui`)".into())
}

#[cfg(all(feature = "dock", target_arch = "wasm32"))]
pub(super) fn execute_dock_ppi(
    _session: &CommandSession,
    _engine: &SpiceEngine,
    _args: &DockPpiArgs,
) -> Result<CommandReport, String> {
    Err("dock_ppi command (disk I/O) is not available on wasm32".into())
}

#[cfg(all(feature = "dock", not(target_arch = "wasm32")))]
fn load_ligand_for_dock(path: &str) -> Result<crate::dock::Ligand, String> {
    let p = std::path::Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdbqt" => {
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("failed to read ligand '{path}': {e}"))?;
            crate::dock::Ligand::from_pdbqt(&text)
                .map_err(|e| format!("failed to parse PDBQT '{path}': {e}"))
        }
        "sdf" => {
            let sdf =
                bio_files::Sdf::load(p).map_err(|e| format!("failed to load SDF '{path}': {e}"))?;
            crate::dock::gaff::ligand_from_generic(&sdf.atoms, &sdf.bonds)
                .map_err(|e| format!("failed to parameterize SDF '{path}': {e}"))
        }
        "mol2" => {
            let mol2 = bio_files::mol2::Mol2::load(p)
                .map_err(|e| format!("failed to load MOL2 '{path}': {e}"))?;
            crate::dock::gaff::ligand_from_generic(&mol2.atoms, &mol2.bonds)
                .map_err(|e| format!("failed to parameterize MOL2 '{path}': {e}"))
        }
        other => Err(format!(
            "unsupported ligand format '.{other}' (expected .pdbqt, .sdf, or .mol2)"
        )),
    }
}

#[cfg(all(feature = "dock", not(target_arch = "wasm32")))]
fn write_dock_poses_pdb(
    path: &str,
    lig: &crate::dock::Ligand,
    poses: &[crate::dock::Pose],
) -> Result<(), String> {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (idx, pose) in poses.iter().enumerate() {
        let _ = writeln!(out, "MODEL     {:>4}", idx + 1);
        let _ = writeln!(
            out,
            "REMARK VINA RESULT: {:9.3} kcal/mol  (inter={:.3}, intra={:.3})",
            pose.affinity, pose.inter, pose.intra
        );
        for (a_idx, atom) in lig.atoms.iter().enumerate() {
            let c = pose.coords.get(a_idx).copied().unwrap_or(atom.coords);
            let ad_name = crate::dock::atom::ad_kind(atom.ad)
                .map(|k| k.name)
                .unwrap_or("C");
            let elem = ad_name
                .chars()
                .take_while(|ch| ch.is_ascii_alphabetic())
                .take(2)
                .collect::<String>()
                .to_ascii_uppercase();
            let atom_name = format!("A{}", a_idx + 1);
            let _ = writeln!(
                out,
                "HETATM{:>5} {:<4} LIG A   1    {:>8.3}{:>8.3}{:>8.3}  1.00  0.00          {:>2}",
                (a_idx + 1).min(99999),
                &atom_name[..atom_name.len().min(4)],
                c[0],
                c[1],
                c[2],
                elem
            );
        }
        let _ = writeln!(out, "ENDMDL");
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
        }
    }
    std::fs::write(path, out).map_err(|e| format!("failed to write poses to '{path}': {e}"))
}

#[cfg(all(feature = "dock", not(target_arch = "wasm32")))]
fn load_ligand_tree_for_dock(path: &str) -> Result<crate::dock::pdbqt::PTree, String> {
    let p = std::path::Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdbqt" => {
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("failed to read ligand '{path}': {e}"))?;
            crate::dock::pdbqt::parse_ligand_tree(&text)
                .map_err(|e| format!("failed to parse PDBQT '{path}': {e}"))
        }
        "sdf" => {
            let sdf =
                bio_files::Sdf::load(p).map_err(|e| format!("failed to load SDF '{path}': {e}"))?;
            crate::dock::gaff::tree_from_generic(&sdf.atoms, &sdf.bonds)
                .map_err(|e| format!("failed to parameterize SDF '{path}': {e}"))
        }
        "mol2" => {
            let mol2 = bio_files::mol2::Mol2::load(p)
                .map_err(|e| format!("failed to load MOL2 '{path}': {e}"))?;
            crate::dock::gaff::tree_from_generic(&mol2.atoms, &mol2.bonds)
                .map_err(|e| format!("failed to parameterize MOL2 '{path}': {e}"))
        }
        other => Err(format!(
            "unsupported ligand format '.{other}' (expected .pdbqt, .sdf, or .mol2)"
        )),
    }
}

#[cfg(all(feature = "dock", not(target_arch = "wasm32")))]
pub(super) fn execute_dock(
    session: &CommandSession,
    engine: &mut SpiceEngine,
    args: &DockArgs,
) -> Result<CommandReport, String> {
    let scoring = match args.scoring.to_ascii_lowercase().as_str() {
        "vina" => crate::dock::ScoringKind::Vina,
        "vinardo" => crate::dock::ScoringKind::Vinardo,
        "ad4" | "ad42" => crate::dock::ScoringKind::Ad42,
        other => {
            return Err(format!(
                "unknown scoring '{other}' (expected vina | vinardo | ad4)"
            ));
        }
    };

    let mut logs = Vec::new();
    // Capture pocket volume/druggability for Lua scoring context
    let (center, pocket_volume, pocket_druggability) = if let Some(c) = args.center {
        (
            c,
            args.pocket_volume.max(0.0),
            args.pocket_druggability.clamp(0.0, 1.0),
        )
    } else {
        let pockets = crate::pocket::calculate_engine_pockets(engine, 1.0);
        if pockets.is_empty() {
            return Err("no binding pockets detected; specify center=x,y,z explicitly".into());
        }
        let idx = args.pocket_index.unwrap_or(1);
        if idx == 0 || idx > pockets.len() {
            return Err(format!(
                "pocket={idx} out of range (detected {} pocket(s))",
                pockets.len()
            ));
        }
        let p = &pockets[idx - 1];
        logs.push(format!(
            "using pocket #{} (id={}, vol={:.1} Å³, drug={:.2}) at [{:.2}, {:.2}, {:.2}]",
            idx, p.id, p.volume, p.druggability, p.center[0], p.center[1], p.center[2]
        ));
        (
            [p.center[0] as f64, p.center[1] as f64, p.center[2] as f64],
            p.volume as f64,
            p.druggability as f64,
        )
    };

    let size = args.size.unwrap_or([20.0, 20.0, 20.0]);
    let mut cfg = crate::dock::DockConfig::new(center, size);
    cfg.exhaustiveness = args.exhaustiveness.max(1);
    cfg.num_poses = args.num_poses.max(1);
    cfg.scoring = scoring;
    cfg.seed = args.seed;
    cfg.vdw_scale = args.vdw_scale;
    cfg.pocket_volume = pocket_volume;
    cfg.pocket_druggability = pocket_druggability;
    cfg.custom_score_lua = args.score_lua.as_ref().map(std::path::PathBuf::from);
    cfg.dump_features = args.dump_features.as_ref().map(std::path::PathBuf::from);

    let (rec, lig, mut poses) = if args.ifd {
        let rec = crate::dock::gaff::receptor_from_engine(engine)
            .map_err(|e| format!("failed to build receptor from engine: {e}"))?;
        let lig = load_ligand_for_dock(&args.ligand_path)?;
        let ifd_cfg = crate::dock::IfdConfig::new(cfg.clone());
        logs.push(format!(
            "running 3-stage Induced-Fit Docking for '{}' (heavy_atoms={}, torsions={})...",
            args.ligand_path,
            lig.n_ligand,
            lig.num_torsions()
        ));
        let ifd_poses = crate::dock::dock_induced_fit(engine, &lig, &ifd_cfg)
            .map_err(|e| format!("IFD failed: {e}"))?;
        let poses: Vec<crate::dock::Pose> = ifd_poses.into_iter().map(|ip| ip.pose).collect();
        (rec, lig, poses)
    } else if args.flex {
        let lig_tree = load_ligand_tree_for_dock(&args.ligand_path)?;
        let flex_cfg = crate::dock::AutoFlexConfig::default();
        let (rec, lig, flex_res) =
            crate::dock::auto_flex_from_engine(engine, lig_tree, center, size, &flex_cfg)
                .map_err(|e| format!("auto-flex setup failed: {e}"))?;
        logs.push(format!(
            "flexible-receptor docking '{}' ({} flex residues, heavy_atoms={}, torsions={})...",
            args.ligand_path,
            flex_res.len(),
            lig.n_ligand,
            lig.num_torsions()
        ));
        let poses = crate::dock::dock(&rec, &lig, &cfg);
        (rec, lig, poses)
    } else {
        let rec = crate::dock::gaff::receptor_from_engine(engine)
            .map_err(|e| format!("failed to build receptor from engine: {e}"))?;
        let lig = load_ligand_for_dock(&args.ligand_path)?;
        logs.push(format!(
            "docking '{}' (heavy_atoms={}, torsions={}) box=[{:.1}, {:.1}, {:.1}] Å scoring={:?} exh={} vdw_scale={:.2}...",
            args.ligand_path,
            lig.n_ligand,
            lig.num_torsions(),
            size[0],
            size[1],
            size[2],
            scoring,
            cfg.exhaustiveness,
            cfg.vdw_scale
        ));
        let poses = crate::dock::dock(&rec, &lig, &cfg);
        (rec, lig, poses)
    };

    let mut cnn_scores: Vec<Option<(f32, f32)>> = vec![None; poses.len()];
    if args.gnina && !poses.is_empty() {
        #[cfg(feature = "inference")]
        {
            let rescored = crate::dock::rescore_poses_consensus(&rec, &lig, &poses)?;
            let mut reordered = Vec::with_capacity(poses.len());
            let mut reordered_cnn = Vec::with_capacity(poses.len());
            for (orig_idx, gs, _cons) in rescored {
                reordered.push(poses[orig_idx].clone());
                reordered_cnn.push(Some((gs.cnn_score, gs.cnn_affinity)));
            }
            poses = reordered;
            cnn_scores = reordered_cnn;
        }
        #[cfg(not(feature = "inference"))]
        {
            logs.push("warning: gnina=true ignored because `inference` feature is disabled".into());
        }
    }

    if poses.is_empty() {
        logs.push("docking completed with 0 valid poses".into());
    } else {
        logs.push(format!("docking complete: {} pose(s):", poses.len()));
        for (i, pose) in poses.iter().enumerate() {
            if let Some((cs, ca)) = cnn_scores[i] {
                logs.push(format!(
                    "  pose #{}: cnn_score={:.3}, cnn_aff={:.2} pK, affinity={:.3} kcal/mol",
                    i + 1,
                    cs,
                    ca,
                    pose.affinity
                ));
            } else {
                logs.push(format!(
                    "  pose #{}: affinity={:.3} kcal/mol (inter={:.3}, intra={:.3})",
                    i + 1,
                    pose.affinity,
                    pose.inter,
                    pose.intra
                ));
            }
        }
    }

    let lig_stem = std::path::Path::new(&args.ligand_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("docked");

    if let Some(ref dir) = args.export_dir {
        let (cif_p, cxc_p) = crate::dock::write_mol_dock_bundle(
            std::path::Path::new(dir),
            lig_stem,
            &rec,
            &lig,
            &poses,
            poses.len(),
        )
        .map_err(|e| format!("failed to export mmCIF+ChimeraX bundle: {e}"))?;
        logs.push(format!(
            "exported mmCIF + ChimeraX script: {} & {}",
            cif_p.display(),
            cxc_p.display()
        ));
    }

    if let Some(ref out_path) = args.out_path {
        let p = std::path::Path::new(out_path);
        let is_cif = p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cif") || e.eq_ignore_ascii_case("mmcif"));
        if is_cif {
            let parent = p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or(lig_stem);
            let (cif_p, cxc_p) =
                crate::dock::write_mol_dock_bundle(parent, stem, &rec, &lig, &poses, poses.len())
                    .map_err(|e| format!("failed to write mmCIF+ChimeraX bundle: {e}"))?;
            logs.push(format!(
                "saved {} pose(s) to {} & {}",
                poses.len(),
                cif_p.display(),
                cxc_p.display()
            ));
        } else {
            write_dock_poses_pdb(out_path, &lig, &poses)?;
            logs.push(format!(
                "saved {} docked pose(s) to {out_path}",
                poses.len()
            ));
        }
    }

    let summaries: Vec<DockPoseSummary> = poses
        .iter()
        .enumerate()
        .map(|(i, p)| DockPoseSummary {
            rank: i + 1,
            affinity: p.affinity,
            inter: p.inter,
            intra: p.intra,
            cnn_score: cnn_scores[i].map(|x| x.0),
            cnn_affinity: cnn_scores[i].map(|x| x.1),
        })
        .collect();

    let mut r = session.report_with_logs(engine, logs);
    r.dock_poses = Some(summaries);
    Ok(r)
}

#[cfg(all(feature = "dock", not(target_arch = "wasm32")))]
pub(super) fn execute_dock_ppi(
    session: &CommandSession,
    engine: &SpiceEngine,
    args: &DockPpiArgs,
) -> Result<CommandReport, String> {
    let mut rec = crate::dock::ppi::PpiProtein::from_engine(engine)
        .map_err(|e| format!("failed to build PPI receptor from engine: {e}"))?;
    if !args.active_rec_residues.is_empty() {
        rec = rec.with_active_residues(&args.active_rec_residues);
    }

    let cif = bio_files::MmCif::load(std::path::Path::new(&args.ligand_path))
        .map_err(|e| format!("failed to load ligand mmCIF '{}': {e}", args.ligand_path))?;
    let chain_id = if let Some(ref ch) = args.chain {
        ch.clone()
    } else {
        cif.chains
            .first()
            .map(|c| c.id.clone())
            .ok_or_else(|| format!("no chains found in '{}'", args.ligand_path))?
    };
    let lig = crate::dock::ppi::PpiProtein::from_mmcif_chain(&cif, &chain_id)
        .map_err(|e| format!("failed to build PPI ligand chain '{chain_id}': {e}"))?;

    let mut cfg = crate::dock::ppi::PpiDockConfig::default();
    cfg.num_rotations = args.num_rotations.max(100);
    cfg.max_clusters = args.max_clusters.max(1);
    cfg.refine_steps = args.refine_steps;
    cfg.zoom_top_k = args.zoom_top_k;
    cfg.auto_route = args.auto_route;
    cfg.custom_score_lua = args.score_lua.as_ref().map(std::path::PathBuf::from);
    cfg.dump_features = args.dump_features.as_ref().map(std::path::PathBuf::from);
    cfg.rec_anm_modes = args.rec_anm_modes;
    cfg.max_conformers = args.max_conformers.max(1);
    cfg.rec_anm_rmsd = args.rec_anm_rmsd.max(0.0);
    cfg.lig_anm_modes = args.lig_anm_modes;
    cfg.lig_anm_rmsd = args.lig_anm_rmsd.max(0.0);
    cfg.adaptive_sampling.enabled = args.adaptive_sampling;
    let p = &session.ppi_router;
    cfg.router = crate::dock::ppi::PpiRouterConfig {
        cv_local_radius: p.cv_local,
        cv_global_radius: p.cv_global,
        cv_local_thresh: p.cv_local_thresh,
        cv_global_thresh: p.cv_global_thresh,
        pocket_dominance_thresh: p.pocket_thresh,
        elec_comp_thresh: p.elec_thresh,
        hydro_synergy_thresh: p.hydro_thresh,
        sasa_weight_balanced: p.sasa_bal,
        sasa_weight_elec: p.sasa_elec,
        sasa_weight_hydro: p.sasa_hydro,
        overburial_cap_balanced: p.cap_bal,
        overburial_cap_elec: p.cap_elec,
        overburial_cap_hydro: p.cap_hydro,
        elec_fft_scale: p.elec_fft_scale as f32,
        hydro_pairwise_scale: p.hydro_pairwise_scale as f32,
    };

    let mut logs = vec![format!(
        "PPI docking '{}' (chain={}, lig_atoms={}, rec_atoms={}, rots={}, clusters={})...",
        args.ligand_path,
        chain_id,
        lig.atoms.len(),
        rec.atoms.len(),
        cfg.num_rotations,
        cfg.max_clusters
    )];

    let poses = crate::dock::ppi::dock_protein_protein(&rec, &lig, &cfg);
    logs.push(format!("PPI docking complete: {} cluster(s):", poses.len()));
    for (i, p) in poses.iter().take(10).enumerate() {
        logs.push(format!(
            "  cluster #{}: size={}, vina={:.2}, mj={:.2}, ace={:.2}, elec={:.2}, sasa={:.0} Å², contacts={}, clashes={}",
            i + 1,
            p.cluster_size,
            p.vina_inter,
            p.mj_energy,
            p.ace_desolv,
            p.elec_kcal,
            p.buried_sasa,
            p.interface_contacts,
            p.clashes
        ));
    }

    if let Some(ref out_path) = args.out_path {
        let p = std::path::Path::new(out_path);
        let parent = p
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("ppi_docked");
        let (cif_p, cxc_p) = crate::dock::write_ppi_dock_bundle(
            parent,
            stem,
            &rec,
            &lig,
            &poses,
            poses.len().min(10),
            None,
        )
        .map_err(|e| format!("failed to write PPI mmCIF+ChimeraX bundle: {e}"))?;
        logs.push(format!(
            "saved top {} PPI pose(s) to {} & {}",
            poses.len().min(10),
            cif_p.display(),
            cxc_p.display()
        ));
    }

    if let Some(ref export_dir) = args.export_dir {
        let stem = std::path::Path::new(&args.ligand_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("ppi_docked");
        let (cif_p, cxc_p) = crate::dock::write_ppi_dock_bundle(
            std::path::Path::new(export_dir),
            stem,
            &rec,
            &lig,
            &poses,
            poses.len().min(10),
            None,
        )
        .map_err(|e| format!("failed to export PPI mmCIF+ChimeraX bundle: {e}"))?;
        logs.push(format!(
            "exported top {} PPI pose(s) to {} & {}",
            poses.len().min(10),
            cif_p.display(),
            cxc_p.display()
        ));
    }

    Ok(session.report_with_logs(engine, logs))
}
