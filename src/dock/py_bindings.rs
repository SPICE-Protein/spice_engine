//! PyO3 Python bindings for small-molecule docking (rigid/flexible/IFD/GNINA 1.3),
//! protein–protein docking (3D FFT + PIPER MJ96 + ZRANK2 ACE + ClusPro + BFGS),
//! DockQ evaluation, and mmCIF + ChimeraX (.cxc) visualization export.

use std::path::Path;

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use super::gaff::{ligand_from_generic, receptor_from_engine, tree_from_generic};
use super::pdbqt::{PTree, Receptor, parse_ligand_tree};
use super::ppi::{
    CapriQuality, PpiDockConfig, PpiProtein, RefinedPpiPose, dock_protein_protein as run_ppi,
    evaluate_dockq,
};
use super::{
    AutoFlexConfig, DockConfig, IfdConfig, Ligand, Pose, ScoringKind, auto_flex_from_engine, dock,
    dock_induced_fit, write_mol_dock_bundle, write_ppi_dock_bundle,
};
use crate::engine::SpiceEngine;
use crate::pocket::calculate_engine_pockets;

fn py_val(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn py_io(msg: impl ToString) -> PyErr {
    PyIOError::new_err(msg.to_string())
}

fn parse_scoring(s: &str) -> PyResult<ScoringKind> {
    match s.to_ascii_lowercase().as_str() {
        "vina" => Ok(ScoringKind::Vina),
        "vinardo" => Ok(ScoringKind::Vinardo),
        "ad4" | "ad42" => Ok(ScoringKind::Ad42),
        other => Err(py_val(format!(
            "unknown scoring '{other}' (expected 'vina', 'vinardo', or 'ad4')"
        ))),
    }
}

pub(crate) fn load_receptor_file(path: &str) -> PyResult<Receptor> {
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let text = std::fs::read_to_string(p).map_err(py_io)?;
    match ext.as_str() {
        "pdbqt" => Receptor::from_pdbqt(&text).map_err(py_val),
        "pdb" => Receptor::from_pdb(&text).map_err(py_val),
        other => Err(py_val(format!(
            "unsupported receptor format '.{other}' (expected .pdbqt or .pdb)"
        ))),
    }
}

pub(crate) fn load_ligand_file(path: &str) -> PyResult<Ligand> {
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdbqt" => {
            let text = std::fs::read_to_string(p).map_err(py_io)?;
            Ligand::from_pdbqt(&text).map_err(py_val)
        }
        "sdf" => {
            let sdf = bio_files::Sdf::load(p).map_err(py_io)?;
            ligand_from_generic(&sdf.atoms, &sdf.bonds).map_err(py_val)
        }
        "mol2" => {
            let mol2 = bio_files::mol2::Mol2::load(p).map_err(py_io)?;
            ligand_from_generic(&mol2.atoms, &mol2.bonds).map_err(py_val)
        }
        other => Err(py_val(format!(
            "unsupported ligand format '.{other}' (expected .pdbqt, .sdf, or .mol2)"
        ))),
    }
}

pub(crate) fn load_ligand_tree_file(path: &str) -> PyResult<PTree> {
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdbqt" => {
            let text = std::fs::read_to_string(p).map_err(py_io)?;
            parse_ligand_tree(&text).map_err(py_val)
        }
        "sdf" => {
            let sdf = bio_files::Sdf::load(p).map_err(py_io)?;
            tree_from_generic(&sdf.atoms, &sdf.bonds).map_err(py_val)
        }
        "mol2" => {
            let mol2 = bio_files::mol2::Mol2::load(p).map_err(py_io)?;
            tree_from_generic(&mol2.atoms, &mol2.bonds).map_err(py_val)
        }
        other => Err(py_val(format!(
            "unsupported ligand format '.{other}' (expected .pdbqt, .sdf, or .mol2)"
        ))),
    }
}

#[pyclass(name = "DockPose", module = "spice_engine")]
#[derive(Clone)]
pub struct PyDockPose {
    #[pyo3(get)]
    pub affinity: f64,
    #[pyo3(get)]
    pub inter: f64,
    #[pyo3(get)]
    pub intra: f64,
    #[pyo3(get)]
    pub coords: Vec<[f64; 3]>,
    #[pyo3(get)]
    pub flex_coords: Vec<[f64; 3]>,
    #[pyo3(get)]
    pub cnn_score: Option<f32>,
    #[pyo3(get)]
    pub cnn_affinity: Option<f32>,
    #[pyo3(get)]
    pub cnn_vs: Option<f32>,
}

#[pymethods]
impl PyDockPose {
    fn __repr__(&self) -> String {
        match self.cnn_score {
            Some(cs) => format!(
                "DockPose(affinity={:.3}, cnn_score={:.3}, cnn_affinity={:.2})",
                self.affinity,
                cs,
                self.cnn_affinity.unwrap_or(0.0)
            ),
            None => format!(
                "DockPose(affinity={:.3}, inter={:.3}, intra={:.3})",
                self.affinity, self.inter, self.intra
            ),
        }
    }
}

#[pyclass(name = "PpiPose", module = "spice_engine")]
#[derive(Clone)]
pub struct PyPpiPose {
    #[pyo3(get)]
    pub cluster_size: usize,
    #[pyo3(get)]
    pub fft_score: f64,
    #[pyo3(get)]
    pub vina_inter: f64,
    #[pyo3(get)]
    pub elec_kcal: f64,
    #[pyo3(get)]
    pub mj_energy: f64,
    #[pyo3(get)]
    pub ace_desolv: f64,
    #[pyo3(get)]
    pub vdw_rep: f64,
    #[pyo3(get)]
    pub buried_sasa: f64,
    #[pyo3(get)]
    pub interface_contacts: usize,
    #[pyo3(get)]
    pub clashes: usize,
    #[pyo3(get)]
    pub coords: Vec<[f64; 3]>,
}

#[pymethods]
impl PyPpiPose {
    fn __repr__(&self) -> String {
        format!(
            "PpiPose(cluster={}, vina={:.2}, ace={:.2}, sasa={:.0}, contacts={}, clashes={})",
            self.cluster_size,
            self.vina_inter,
            self.ace_desolv,
            self.buried_sasa,
            self.interface_contacts,
            self.clashes
        )
    }
}

impl From<&RefinedPpiPose> for PyPpiPose {
    fn from(p: &RefinedPpiPose) -> Self {
        Self {
            cluster_size: p.cluster_size,
            fft_score: p.fft_score,
            vina_inter: p.vina_inter,
            elec_kcal: p.elec_kcal,
            mj_energy: p.mj_energy,
            ace_desolv: p.ace_desolv,
            vdw_rep: p.vdw_rep,
            buried_sasa: p.buried_sasa,
            interface_contacts: p.interface_contacts,
            clashes: p.clashes,
            coords: p.coords.clone(),
        }
    }
}

#[pyclass(name = "DockQ", module = "spice_engine")]
#[derive(Clone)]
pub struct PyDockQ {
    #[pyo3(get)]
    pub dockq: f64,
    #[pyo3(get)]
    pub fnat: f64,
    #[pyo3(get)]
    pub irmsd: f64,
    #[pyo3(get)]
    pub lrmsd: f64,
    #[pyo3(get)]
    pub capri_class: String,
}

#[pymethods]
impl PyDockQ {
    fn __repr__(&self) -> String {
        format!(
            "DockQ(dockq={:.3}, class='{}', fnat={:.3}, irmsd={:.2}, lrmsd={:.2})",
            self.dockq, self.capri_class, self.fnat, self.irmsd, self.lrmsd
        )
    }
}

pub(crate) fn finish_mol_dock(
    rec: &Receptor,
    lig: &Ligand,
    mut poses: Vec<Pose>,
    gnina: bool,
    export_dir: Option<&str>,
    export_stem: Option<&str>,
) -> PyResult<Vec<PyDockPose>> {
    let mut cnn: Vec<Option<(f32, f32, f32)>> = vec![None; poses.len()];
    if gnina && !poses.is_empty() {
        #[cfg(feature = "inference")]
        {
            let rescored = super::rescore_poses_consensus(rec, lig, &poses).map_err(py_val)?;
            let mut new_poses = Vec::with_capacity(poses.len());
            let mut new_cnn = Vec::with_capacity(poses.len());
            for (idx, gs, _cons) in rescored {
                new_poses.push(poses[idx].clone());
                new_cnn.push(Some((gs.cnn_score, gs.cnn_affinity, gs.cnn_vs)));
            }
            poses = new_poses;
            cnn = new_cnn;
        }
        #[cfg(not(feature = "inference"))]
        {
            return Err(py_val("gnina=True requires the `inference` feature"));
        }
    }

    if let Some(dir) = export_dir {
        let stem = export_stem.unwrap_or("docked");
        write_mol_dock_bundle(Path::new(dir), stem, rec, lig, &poses, poses.len())
            .map_err(py_io)?;
    }

    Ok(poses
        .into_iter()
        .enumerate()
        .map(|(i, p)| PyDockPose {
            affinity: p.affinity,
            inter: p.inter,
            intra: p.intra,
            coords: p.coords,
            flex_coords: p.flex_coords,
            cnn_score: cnn[i].map(|x| x.0),
            cnn_affinity: cnn[i].map(|x| x.1),
            cnn_vs: cnn[i].map(|x| x.2),
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (
    receptor_path,
    ligand_path,
    center,
    size=[20.0, 20.0, 20.0],
    scoring="vina",
    exhaustiveness=8,
    num_poses=9,
    seed=0,
    vdw_scale=1.0,
    gnina=false,
    export_dir=None,
    export_stem=None,
    score_lua=None,
    pocket_volume=0.0,
    pocket_druggability=0.0,
    dump_features=None
))]
#[allow(clippy::too_many_arguments)]
pub fn dock_molecule(
    receptor_path: &str,
    ligand_path: &str,
    center: [f64; 3],
    size: [f64; 3],
    scoring: &str,
    exhaustiveness: usize,
    num_poses: usize,
    seed: u64,
    vdw_scale: f64,
    gnina: bool,
    export_dir: Option<&str>,
    export_stem: Option<&str>,
    score_lua: Option<&str>,
    pocket_volume: f64,
    pocket_druggability: f64,
    dump_features: Option<&str>,
) -> PyResult<Vec<PyDockPose>> {
    let rec = load_receptor_file(receptor_path)?;
    let lig = load_ligand_file(ligand_path)?;
    let mut cfg = DockConfig::new(center, size);
    cfg.scoring = parse_scoring(scoring)?;
    cfg.exhaustiveness = exhaustiveness.max(1);
    cfg.num_poses = num_poses.max(1);
    cfg.seed = seed;
    cfg.vdw_scale = vdw_scale;
    cfg.pocket_volume = pocket_volume;
    cfg.pocket_druggability = pocket_druggability;
    cfg.custom_score_lua = score_lua.map(std::path::PathBuf::from);
    cfg.dump_features = dump_features.map(std::path::PathBuf::from);

    let poses = dock(&rec, &lig, &cfg);
    let stem = export_stem.or_else(|| Path::new(ligand_path).file_stem().and_then(|s| s.to_str()));
    finish_mol_dock(&rec, &lig, poses, gnina, export_dir, stem)
}

#[pyfunction]
#[pyo3(signature = (
    receptor_cif,
    receptor_chain,
    ligand_cif,
    ligand_chain,
    num_rotations=70000,
    max_grid_n=128,
    zoom_top_k=200,
    zoom_angle_deg=2.5,
    max_clusters=50,
    refine_steps=60,
    active_rec_residues=None,
    active_lig_residues=None,
    compute_sasa=true,
    export_dir=None,
    export_stem=None,
    score_lua=None,
    dump_features=None,
    rec_anm_modes=0,
    max_conformers=8,
    rec_anm_rmsd=1.5,
    lig_anm_modes=0,
    lig_anm_rmsd=1.0,
    adaptive_sampling=true
))]
#[allow(clippy::too_many_arguments)]
pub fn dock_protein_protein(
    receptor_cif: &str,
    receptor_chain: &str,
    ligand_cif: &str,
    ligand_chain: &str,
    num_rotations: usize,
    max_grid_n: usize,
    zoom_top_k: usize,
    zoom_angle_deg: f64,
    max_clusters: usize,
    refine_steps: usize,
    active_rec_residues: Option<Vec<usize>>,
    active_lig_residues: Option<Vec<usize>>,
    compute_sasa: bool,
    export_dir: Option<&str>,
    export_stem: Option<&str>,
    score_lua: Option<&str>,
    dump_features: Option<&str>,
    rec_anm_modes: usize,
    max_conformers: usize,
    rec_anm_rmsd: f64,
    lig_anm_modes: usize,
    lig_anm_rmsd: f64,
    adaptive_sampling: bool,
) -> PyResult<Vec<PyPpiPose>> {
    let r_cif = bio_files::MmCif::load(Path::new(receptor_cif)).map_err(py_io)?;
    let l_cif = bio_files::MmCif::load(Path::new(ligand_cif)).map_err(py_io)?;
    let mut rec = PpiProtein::from_mmcif_chain(&r_cif, receptor_chain).map_err(py_val)?;
    let mut lig = PpiProtein::from_mmcif_chain(&l_cif, ligand_chain).map_err(py_val)?;
    if let Some(active) = active_rec_residues {
        rec = rec.with_active_residues(&active);
    }
    if let Some(active) = active_lig_residues {
        lig = lig.with_active_residues(&active);
    }

    let mut cfg = PpiDockConfig::default();
    cfg.num_rotations = num_rotations.max(100);
    cfg.grid.max_grid_n = max_grid_n;
    cfg.zoom_top_k = zoom_top_k;
    cfg.zoom_angle_deg = zoom_angle_deg;
    cfg.max_clusters = max_clusters.max(1);
    cfg.refine_steps = refine_steps;
    cfg.compute_sasa = compute_sasa;
    cfg.custom_score_lua = score_lua.map(std::path::PathBuf::from);
    cfg.dump_features = dump_features.map(std::path::PathBuf::from);
    cfg.rec_anm_modes = rec_anm_modes;
    cfg.max_conformers = max_conformers.max(1);
    cfg.rec_anm_rmsd = rec_anm_rmsd.max(0.0);
    cfg.lig_anm_modes = lig_anm_modes;
    cfg.lig_anm_rmsd = lig_anm_rmsd.max(0.0);
    cfg.adaptive_sampling.enabled = adaptive_sampling;

    let poses = run_ppi(&rec, &lig, &cfg);
    if let Some(dir) = export_dir {
        let stem = export_stem.unwrap_or("ppi_docked");
        write_ppi_dock_bundle(
            Path::new(dir),
            stem,
            &rec,
            &lig,
            &poses,
            poses.len().min(10),
            None,
        )
        .map_err(py_io)?;
    }

    Ok(poses.iter().map(PyPpiPose::from).collect())
}

#[pyfunction]
pub fn evaluate_ppi_dockq(
    receptor_cif: &str,
    receptor_chain: &str,
    ligand_cif: &str,
    ligand_chain: &str,
    predicted_coords: Vec<[f64; 3]>,
) -> PyResult<PyDockQ> {
    let r_cif = bio_files::MmCif::load(Path::new(receptor_cif)).map_err(py_io)?;
    let l_cif = bio_files::MmCif::load(Path::new(ligand_cif)).map_err(py_io)?;
    let rec = PpiProtein::from_mmcif_chain(&r_cif, receptor_chain).map_err(py_val)?;
    let lig = PpiProtein::from_mmcif_chain(&l_cif, ligand_chain).map_err(py_val)?;
    let nat: Vec<[f64; 3]> = lig.atoms.iter().map(|a| a.pos).collect();
    if predicted_coords.len() != nat.len() {
        return Err(py_val(format!(
            "predicted_coords length {} != ligand atom count {}",
            predicted_coords.len(),
            nat.len()
        )));
    }
    let m = evaluate_dockq(&rec, &lig, &nat, &predicted_coords);
    let capri_class = match m.quality {
        CapriQuality::High => "High",
        CapriQuality::Medium => "Medium",
        CapriQuality::Acceptable => "Acceptable",
        CapriQuality::Incorrect => "Incorrect",
    }
    .to_string();
    Ok(PyDockQ {
        dockq: m.dockq,
        fnat: m.fnat,
        irmsd: m.irmsd,
        lrmsd: m.lrmsd,
        capri_class,
    })
}

pub(crate) fn engine_dock_ligand(
    engine: &mut SpiceEngine,
    ligand_path: &str,
    pocket_index: Option<usize>,
    center: Option<[f64; 3]>,
    size: [f64; 3],
    scoring: &str,
    exhaustiveness: usize,
    num_poses: usize,
    seed: u64,
    vdw_scale: f64,
    gnina: bool,
    flex: bool,
    ifd: bool,
    export_dir: Option<&str>,
    export_stem: Option<&str>,
) -> PyResult<Vec<PyDockPose>> {
    let box_center = if let Some(c) = center {
        c
    } else {
        let pockets = calculate_engine_pockets(engine, 1.0);
        if pockets.is_empty() {
            return Err(py_val(
                "no binding pockets detected; pass center=[x,y,z] explicitly",
            ));
        }
        let idx = pocket_index.unwrap_or(1);
        if idx == 0 || idx > pockets.len() {
            return Err(py_val(format!(
                "pocket_index={idx} out of range (detected {} pocket(s))",
                pockets.len()
            )));
        }
        let p = &pockets[idx - 1];
        [p.center[0] as f64, p.center[1] as f64, p.center[2] as f64]
    };

    let mut cfg = DockConfig::new(box_center, size);
    cfg.scoring = parse_scoring(scoring)?;
    cfg.exhaustiveness = exhaustiveness.max(1);
    cfg.num_poses = num_poses.max(1);
    cfg.seed = seed;
    cfg.vdw_scale = vdw_scale;

    let (rec, lig, poses) = if ifd {
        let rec = receptor_from_engine(engine).map_err(py_val)?;
        let lig = load_ligand_file(ligand_path)?;
        let ifd_cfg = IfdConfig::new(cfg);
        let ifd_poses = dock_induced_fit(engine, &lig, &ifd_cfg).map_err(py_val)?;
        let poses: Vec<Pose> = ifd_poses.into_iter().map(|ip| ip.pose).collect();
        (rec, lig, poses)
    } else if flex {
        let lig_tree = load_ligand_tree_file(ligand_path)?;
        let flex_cfg = AutoFlexConfig::default();
        let (rec, lig, _) =
            auto_flex_from_engine(engine, lig_tree, box_center, size, &flex_cfg).map_err(py_val)?;
        let poses = dock(&rec, &lig, &cfg);
        (rec, lig, poses)
    } else {
        let rec = receptor_from_engine(engine).map_err(py_val)?;
        let lig = load_ligand_file(ligand_path)?;
        let poses = dock(&rec, &lig, &cfg);
        (rec, lig, poses)
    };

    let stem = export_stem.or_else(|| Path::new(ligand_path).file_stem().and_then(|s| s.to_str()));
    finish_mol_dock(&rec, &lig, poses, gnina, export_dir, stem)
}

pub(crate) fn engine_dock_protein(
    engine: &SpiceEngine,
    ligand_cif: &str,
    ligand_chain: Option<&str>,
    num_rotations: usize,
    max_clusters: usize,
    refine_steps: usize,
    active_rec_residues: Option<Vec<usize>>,
    compute_sasa: bool,
    export_dir: Option<&str>,
    export_stem: Option<&str>,
) -> PyResult<Vec<PyPpiPose>> {
    let mut rec = PpiProtein::from_engine(engine).map_err(py_val)?;
    if let Some(active) = active_rec_residues {
        rec = rec.with_active_residues(&active);
    }

    let l_cif = bio_files::MmCif::load(Path::new(ligand_cif)).map_err(py_io)?;
    let chain_id = match ligand_chain {
        Some(ch) => ch.to_string(),
        None => l_cif
            .chains
            .first()
            .map(|c| c.id.clone())
            .ok_or_else(|| py_val(format!("no chains found in '{ligand_cif}'")))?,
    };
    let lig = PpiProtein::from_mmcif_chain(&l_cif, &chain_id).map_err(py_val)?;

    let mut cfg = PpiDockConfig::default();
    cfg.num_rotations = num_rotations.max(100);
    cfg.max_clusters = max_clusters.max(1);
    cfg.refine_steps = refine_steps;
    cfg.compute_sasa = compute_sasa;

    let poses = run_ppi(&rec, &lig, &cfg);
    if let Some(dir) = export_dir {
        let stem = export_stem.unwrap_or("ppi_docked");
        write_ppi_dock_bundle(
            Path::new(dir),
            stem,
            &rec,
            &lig,
            &poses,
            poses.len().min(10),
            None,
        )
        .map_err(py_io)?;
    }

    Ok(poses.iter().map(PyPpiPose::from).collect())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDockPose>()?;
    m.add_class::<PyPpiPose>()?;
    m.add_class::<PyDockQ>()?;
    m.add_function(wrap_pyfunction!(dock_molecule, m)?)?;
    m.add_function(wrap_pyfunction!(dock_protein_protein, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_ppi_dockq, m)?)?;
    Ok(())
}
