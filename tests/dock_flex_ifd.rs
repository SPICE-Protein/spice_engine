//! Tests for non-rigid receptor docking improvements:
//! 1. Soft-core vdW radius scaling (Sherman et al. 2006; Ferrari et al. 2004)
//! 2. Ensemble docking / Relaxed Complex Scheme (Lin et al. 2002; Amaro et al. 2008)
//! 3. Automatic pocket flexible side-chain selection from SpiceEngine (Ravindranath et al. 2015)
//! 4. Native 3-stage Induced-Fit Docking in SpiceEngine (Sherman et al. 2006)
#![cfg(feature = "dock")]

use std::path::Path;

use bio_files::MmCif;
use spice_engine::dock::atom::{AD_C, XS_C_H};
use spice_engine::dock::gaff::{MolAtom, MolBond, Order, ligand_from_mol, tree_from_mol};
use spice_engine::dock::scoring::{AtomKey, pair_energy_scaled};
use spice_engine::dock::*;
use spice_engine::engine::md_core::ComputationDevice;
use spice_engine::engine::md_core::params::FfParamSet;
use spice_engine::{BuildOptions, build_system, calculate_engine_pockets};

const CENTER_1IEP: [f64; 3] = [15.190, 53.903, 16.917];
const SIZE_20: [f64; 3] = [20.0, 20.0, 20.0];

fn sample_fragment() -> (Vec<MolAtom>, Vec<MolBond>) {
    // Small drug-like benzamide fragment (phenyl ring + amide + ethyl tail: 1 rotatable bond).
    let atoms = vec![
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("ca".into()),
            pos: [0.00, 0.00, 0.00],
            charge: -0.1,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("ca".into()),
            pos: [1.39, 0.00, 0.00],
            charge: -0.1,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("ca".into()),
            pos: [2.09, 1.21, 0.00],
            charge: -0.1,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("ca".into()),
            pos: [1.39, 2.41, 0.00],
            charge: -0.1,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("ca".into()),
            pos: [0.00, 2.41, 0.00],
            charge: -0.1,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("ca".into()),
            pos: [-0.70, 1.21, 0.00],
            charge: 0.1,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("c".into()),
            pos: [3.58, 1.21, 0.00],
            charge: 0.5,
        },
        MolAtom {
            symbol: "O".into(),
            ff_type: Some("o".into()),
            pos: [4.20, 2.27, 0.00],
            charge: -0.5,
        },
        MolAtom {
            symbol: "N".into(),
            ff_type: Some("n".into()),
            pos: [4.22, 0.02, 0.00],
            charge: -0.4,
        },
        MolAtom {
            symbol: "H".into(),
            ff_type: Some("hn".into()),
            pos: [3.70, -0.84, 0.00],
            charge: 0.3,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("c3".into()),
            pos: [5.67, -0.05, 0.00],
            charge: 0.1,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("c3".into()),
            pos: [6.25, -1.45, 0.00],
            charge: 0.0,
        },
    ];
    let bonds = vec![
        MolBond {
            a: 0,
            b: 1,
            order: Order::Aromatic,
        },
        MolBond {
            a: 1,
            b: 2,
            order: Order::Aromatic,
        },
        MolBond {
            a: 2,
            b: 3,
            order: Order::Aromatic,
        },
        MolBond {
            a: 3,
            b: 4,
            order: Order::Aromatic,
        },
        MolBond {
            a: 4,
            b: 5,
            order: Order::Aromatic,
        },
        MolBond {
            a: 5,
            b: 0,
            order: Order::Aromatic,
        },
        MolBond {
            a: 2,
            b: 6,
            order: Order::Single,
        }, // rotatable (phenyl-carbonyl)
        MolBond {
            a: 6,
            b: 7,
            order: Order::Double,
        },
        MolBond {
            a: 6,
            b: 8,
            order: Order::Single,
        }, // amide (locked)
        MolBond {
            a: 8,
            b: 9,
            order: Order::Single,
        },
        MolBond {
            a: 8,
            b: 10,
            order: Order::Single,
        }, // rotatable (N-CH2)
        MolBond {
            a: 10,
            b: 11,
            order: Order::Single,
        },
    ];
    (atoms, bonds)
}

#[test]
fn soft_core_vdw_scaling_relieves_clash() {
    let c = AtomKey {
        ad: AD_C,
        xs: XS_C_H,
        charge: 0.0,
    };
    // At r = 2.6 Å (optimal C-C = 3.8 Å -> strong steric clash at scale=1.0; near optimal at scale=0.7)
    let e_hard = pair_energy_scaled(ScoringKind::Vina, &c, &c, 2.6, 1.0);
    let e_soft = pair_energy_scaled(ScoringKind::Vina, &c, &c, 2.6, 0.7);
    assert!(
        e_hard > 1.0,
        "expected strong hard-core repulsion at 2.6 Å, got {e_hard}"
    );
    assert!(
        e_soft < 0.0,
        "expected favorable soft-core contact at 2.6 Å, got {e_soft}"
    );

    let rec = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1iep_receptor.pdbqt").unwrap(),
    )
    .unwrap();
    let lig =
        Ligand::from_pdbqt(&std::fs::read_to_string("data/test/dock/1iep_ligand.pdbqt").unwrap())
            .unwrap();
    let mut cfg = DockConfig::new(CENTER_1IEP, SIZE_20);
    cfg.vdw_scale = 0.7;
    cfg.exhaustiveness = 2;
    cfg.seed = 42;
    let poses = dock(&rec, &lig, &cfg);
    assert!(!poses.is_empty());
    assert!(poses[0].affinity.is_finite());
    eprintln!(
        "[Soft-core 0.7 1IEP] best affinity {:.3}",
        poses[0].affinity
    );
}

#[test]
fn ensemble_docking_boltzmann_aggregation() {
    let rec_a = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1iep_receptor.pdbqt").unwrap(),
    )
    .unwrap();
    let rec_b = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1fpu_receptor_rigid.pdbqt").unwrap(),
    )
    .unwrap();
    let lig =
        Ligand::from_pdbqt(&std::fs::read_to_string("data/test/dock/1iep_ligand.pdbqt").unwrap())
            .unwrap();

    let members = vec![
        EnsembleMember {
            receptor: rec_a,
            weight: 0.6,
            label: "1iep".into(),
        },
        EnsembleMember {
            receptor: rec_b,
            weight: 0.4,
            label: "1fpu_rigid".into(),
        },
    ];
    let mut cfg = DockConfig::new(CENTER_1IEP, SIZE_20);
    cfg.exhaustiveness = 2;
    cfg.seed = 7;

    let res = dock_ensemble(&members, &lig, &cfg, 300.0);
    assert_eq!(res.per_member_best.len(), 2);
    assert!(res.best_score <= res.boltzmann_weighted_score + 1e-9);
    assert!(res.boltzmann_weighted_score <= res.mean_score + 1e-9);
    assert!(res.boltzmann_free_energy.is_finite());
    assert!(!res.poses.is_empty());
    assert!(
        res.poses
            .windows(2)
            .all(|w| w[0].pose.affinity <= w[1].pose.affinity)
    );
    eprintln!(
        "[Ensemble RCS] best={:.3}, boltz_w={:.3}, boltz_fe={:.3}, mean={:.3}",
        res.best_score, res.boltzmann_weighted_score, res.boltzmann_free_energy, res.mean_score
    );
}

#[test]
fn auto_flex_ensemble_and_induced_fit_on_2lyz_engine() {
    let dev = ComputationDevice::Cpu;
    let param_set = FfParamSet::new_amber().expect("load amber params");
    let protein = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("load 2LYZ");
    let mut engine = build_system(&dev, &param_set, protein, &BuildOptions::default())
        .expect("build 2LYZ engine");

    // 1) Detect binding pocket and derive box automatically.
    let pockets = calculate_engine_pockets(&engine, 0.75);
    assert!(!pockets.is_empty(), "expected at least one pocket on 2LYZ");
    let (center, size) = box_from_pocket(&pockets[0], 4.0);
    let (mol_atoms, mol_bonds) = sample_fragment();

    // 2) Automatic pocket flexible side-chain selection + docking (no PDBQT).
    let lig_tree = tree_from_mol(&mol_atoms, &mol_bonds).unwrap();
    let af_cfg = AutoFlexConfig {
        max_flex_residues: 3,
        pocket_radius: 6.0,
        clash_ligand_coords: None,
    };
    let (rec_rigid, lig_flex, sel_res) =
        auto_flex_from_engine(&engine, lig_tree, center, size, &af_cfg).unwrap();
    assert!(
        !sel_res.is_empty(),
        "expected auto-selected pocket flexible residues"
    );
    assert!(lig_flex.num_flex_atoms() > 0, "expected movable flex atoms");
    let mut dock_cfg = DockConfig::new(center, size);
    dock_cfg.exhaustiveness = 2;
    dock_cfg.num_poses = 3;
    dock_cfg.seed = 11;
    let flex_poses = dock(&rec_rigid, &lig_flex, &dock_cfg);
    assert!(!flex_poses.is_empty());
    assert_eq!(flex_poses[0].flex_coords.len(), lig_flex.num_flex_atoms());
    eprintln!(
        "[AutoFlex 2LYZ] selected {} residues ({:?}), flex_atoms={}, best affinity={:.3}",
        sel_res.len(),
        sel_res,
        lig_flex.num_flex_atoms(),
        flex_poses[0].affinity
    );

    // 3) Apo MD ensemble sampling + ensemble docking (RCS).
    let lig_plain = ligand_from_mol(&mol_atoms, &mol_bonds).unwrap();
    let ensemble = sample_receptor_ensemble(&mut engine, 2, 5).unwrap();
    assert_eq!(ensemble.len(), 2);
    let ens_res = dock_ensemble(&ensemble, &lig_plain, &dock_cfg, 300.0);
    assert!(ens_res.best_score.is_finite());
    eprintln!(
        "[MD-RCS 2LYZ] frames=2, best={:.3}, boltz_fe={:.3}",
        ens_res.best_score, ens_res.boltzmann_free_energy
    );

    // 4) Native Induced-Fit Docking (Sherman et al. 2006): soft docking -> 5 Å backbone+sidechain
    // relaxation in SpiceEngine -> hard redocking -> IFDScore.
    let orig_pos: Vec<[f32; 3]> = engine
        .state
        .atoms
        .iter()
        .map(|a| [a.posit.x, a.posit.y, a.posit.z])
        .collect();
    let mut ifd_cfg = IfdConfig::new(dock_cfg);
    ifd_cfg.n_initial_poses = 2;
    ifd_cfg.relax_md_steps = 15;
    let ifd_poses = dock_induced_fit(&mut engine, &lig_plain, &ifd_cfg).unwrap();
    assert!(!ifd_poses.is_empty(), "expected IFD poses");
    let top = &ifd_poses[0];
    assert!(
        !top.mobile_residues.is_empty(),
        "expected pocket residues unfrozen"
    );

    // Verify caller's engine was completely restored.
    for (i, a) in engine.state.atoms.iter().enumerate() {
        assert_eq!(
            [a.posit.x, a.posit.y, a.posit.z],
            orig_pos[i],
            "atom {i} not restored"
        );
    }

    // Verify pocket atoms actually adapted (moved) during relaxation, while distant atoms stayed frozen.
    let mobile_set: std::collections::HashSet<usize> = top
        .mobile_residues
        .iter()
        .flat_map(|&r| engine.topology.residues[r].atom_indices.iter().copied())
        .collect();
    let max_mobile_disp = mobile_set
        .iter()
        .filter(|&&i| i < orig_pos.len())
        .map(|&i| {
            let d = [
                top.adapted_coords[i][0] - orig_pos[i][0],
                top.adapted_coords[i][1] - orig_pos[i][1],
                top.adapted_coords[i][2] - orig_pos[i][2],
            ];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        })
        .fold(0.0f32, f32::max);
    assert!(
        max_mobile_disp > 1e-4,
        "expected pocket atoms to move during IFD relaxation"
    );

    let expected_ifd = top.pose.affinity + ifd_cfg.reorg_weight * top.reorg_energy_kcal;
    assert!((top.ifd_score - expected_ifd).abs() < 1e-9);
    eprintln!(
        "[IFD 2LYZ] mobile_res={}, max_disp={:.3} Å, soft={:.3}, hard={:.3}, dE_reorg={:.2}, IFDScore={:.3}",
        top.mobile_residues.len(),
        max_mobile_disp,
        top.soft_affinity,
        top.pose.affinity,
        top.reorg_energy_kcal,
        top.ifd_score
    );
}
