//! Tests for mmCIF + ChimeraX (.cxc) visualization export.
#![cfg(feature = "dock")]

use std::path::Path;

use bio_files::MmCif;
use spice_engine::dock::ppi::*;
use spice_engine::dock::*;

#[test]
fn exports_mol_dock_mmcif_and_chimerax_roundtrip() {
    let rec = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1iep_receptor.pdbqt").unwrap(),
    )
    .unwrap();
    let lig =
        Ligand::from_pdbqt(&std::fs::read_to_string("data/test/dock/1iep_ligand.pdbqt").unwrap())
            .unwrap();
    let pose = Pose {
        conf: lig.initial_conf(),
        coords: lig.atoms[..lig.n_ligand].iter().map(|a| a.coords).collect(),
        flex_coords: Vec::new(),
        affinity: -13.21,
        inter: -14.50,
        intra: 0.40,
    };

    let tmp = std::env::temp_dir().join("spice_dock_export_mol_test");
    let (cif_path, cxc_path) =
        write_mol_dock_bundle(&tmp, "1iep_docked", &rec, &lig, &[pose], 1).unwrap();

    let mm = MmCif::load(&cif_path).expect("generated mol mmCIF should parse cleanly");
    assert!(mm.atoms.len() >= rec.atoms.len() + lig.n_ligand - 4);
    assert!(mm.chains.iter().any(|c| c.id == "L"));

    let cxc = std::fs::read_to_string(&cxc_path).unwrap();
    assert!(cxc.contains("open 1iep_docked.cif"));
    assert!(cxc.contains("cartoon"));
    assert!(cxc.contains("hbonds"));
    assert!(cxc.contains("lighting full"));
    assert!(cxc.contains("save 1iep_docked.png"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn exports_ppi_dock_mmcif_and_chimerax_roundtrip() {
    let cif = MmCif::load(Path::new("build/bench/bm55/1BRS.cif")).unwrap();
    let rec = PpiProtein::from_mmcif_chain(&cif, "A").unwrap();
    let lig = PpiProtein::from_mmcif_chain(&cif, "D").unwrap();
    let nat_coords: Vec<[f64; 3]> = lig.atoms.iter().map(|a| a.pos).collect();

    let pose = RefinedPpiPose {
        q: [1.0, 0.0, 0.0, 0.0],
        translation: lig.centroid,
        coords: nat_coords.clone(),
        fft_score: 180.0,
        cluster_size: 25,
        vina_inter: -14.5,
        elec_kcal: -8.5,
        mj_energy: -12.0,
        ace_desolv: -18.0,
        vdw_rep: 0.5,
        buried_sasa: 1600.0,
        interface_contacts: 220,
        polar_contacts: 18,
        clashes: 0,
        hotspot_score: 8.5,
        gbsa_pol: -4.2,
        rank_score: -14.5,
        interface_reorg_proxy: 0.0,
    };

    let tmp = std::env::temp_dir().join("spice_dock_export_ppi_test");
    let (cif_path, cxc_path) =
        write_ppi_dock_bundle(&tmp, "1brs_ppi", &rec, &lig, &[pose], 1, Some(&nat_coords)).unwrap();

    let mm = MmCif::load(&cif_path).expect("generated PPI mmCIF should parse cleanly");
    assert_eq!(mm.atoms.len(), rec.atoms.len() + 2 * lig.atoms.len());
    assert!(mm.chains.iter().any(|c| c.id == "A"));
    assert!(mm.chains.iter().any(|c| c.id == "B"));
    assert!(mm.chains.iter().any(|c| c.id == "C"));

    let cxc = std::fs::read_to_string(&cxc_path).unwrap();
    assert!(cxc.contains("open 1brs_ppi.cif"));
    assert!(cxc.contains("cartoon"));
    assert!(cxc.contains("hbonds"));
    assert!(cxc.contains("lighting full"));
    assert!(cxc.contains("color /C"));
    assert!(cxc.contains("save 1brs_ppi.png"));

    let _ = std::fs::remove_dir_all(&tmp);
}
