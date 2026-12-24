//! Vina-port checks on the examples shipped with AutoDock Vina:
//! - 1IEP (Abl–imatinib): rigid Vina (-13.23) and AD4.2 (-14.72)
//! - 1FPU (Abl T315I–imatinib): flexible receptor side chain (-11.63)
//! - BACE-1: macrocycle with glue closure atoms (-11.17)
//! - Engine/GAFF2 ligand builder (`gaff::ligand_from_generic`, `gaff::ligand_from_mol`)
#![cfg(feature = "dock")]

use std::path::Path;

use spice_engine::dock::gaff::{MolAtom, MolBond, Order, ligand_from_generic, ligand_from_mol};
use spice_engine::dock::math::dist_sqr;
use spice_engine::dock::search::{AUTHENTIC_V, Objective};
use spice_engine::dock::*;

const CENTER_1IEP: [f64; 3] = [15.190, 53.903, 16.917];
const SIZE_20: [f64; 3] = [20.0, 20.0, 20.0];
const CENTER_BACE1: [f64; 3] = [30.103, 6.152, 15.584];

fn load_1iep() -> (Receptor, Ligand) {
    let rec = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1iep_receptor.pdbqt").unwrap(),
    )
    .unwrap();
    let lig =
        Ligand::from_pdbqt(&std::fs::read_to_string("data/test/dock/1iep_ligand.pdbqt").unwrap())
            .unwrap();
    (rec, lig)
}

fn heavy_rmsd_lig(lig: &Ligand, a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let idxs: Vec<usize> = (0..lig.n_ligand)
        .filter(|&i| !lig.atoms[i].is_hydrogen())
        .collect();
    let s: f64 = idxs.iter().map(|&i| dist_sqr(a[i], b[i])).sum();
    (s / idxs.len() as f64).sqrt()
}

fn check_grad_fd(lig: &Ligand, inter: &dyn Inter, pairs: &PairSet, seed: u64) {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut c = lig.initial_conf();
    let n = c.num_floats();
    let p: Vec<f64> = (0..n).map(|_| rng.random_range(-0.25..0.25)).collect();
    c.increment(&p, 1.0);

    let mut st = lig.new_state();
    let mut g = vec![0.0; n];
    let mut obj = Objective::new(lig, pairs, inter, AUTHENTIC_V, &mut st);
    let e0 = obj.eval(&c, &mut g);
    assert!(e0.is_finite(), "energy not finite: {e0}");

    let h = 1e-5;
    let mut scratch = vec![0.0; n];
    let mut bad = Vec::new();
    for k in 0..n {
        let mut dir = vec![0.0; n];
        dir[k] = 1.0;
        let (mut cp, mut cm) = (c.clone(), c.clone());
        cp.increment(&dir, h);
        cm.increment(&dir, -h);
        let fd = (obj.eval(&cp, &mut scratch) - obj.eval(&cm, &mut scratch)) / (2.0 * h);
        let tol = 1e-3 * (1.0 + g[k].abs().max(fd.abs()));
        if (fd - g[k]).abs() >= tol.max(0.05 * g[k].abs()) {
            bad.push(format!("dof {k}: analytic {} vs fd {fd}", g[k]));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn ligand_tree_reproduces_input_coordinates() {
    let (_, lig) = load_1iep();
    let mut st = lig.new_state();
    lig.set(&lig.initial_conf(), &mut st);
    for (i, a) in lig.atoms.iter().enumerate() {
        assert!(dist_sqr(a.coords, st.coords[i]) < 1e-12, "atom {i}");
    }
    assert_eq!(lig.num_torsions(), 7);
}

#[test]
fn analytic_gradient_matches_finite_difference() {
    let (rec, lig) = load_1iep();
    let pre = Precalc::new(ScoringKind::Vina);
    let pairs = PairSet::new(&lig, ScoringKind::Vina);
    let dims = GridDims::new(CENTER_1IEP, SIZE_20, 0.375);
    let grids = GridMaps::build(&rec, &dims, &pre, &lig.keys[..lig.num_atoms()]);
    check_grad_fd(&lig, &grids, &pairs, 7);
}

#[test]
fn docks_1iep_near_vina_reference() {
    let (rec, lig) = load_1iep();
    let mut cfg = DockConfig::new(CENTER_1IEP, SIZE_20);
    cfg.exhaustiveness = 8;
    cfg.seed = 1;
    let poses = dock(&rec, &lig, &cfg);
    let ref_coords: Vec<[f64; 3]> = lig.atoms.iter().map(|a| a.coords).collect();
    let best = &poses[0];
    let rmsd = heavy_rmsd_lig(&lig, &best.coords, &ref_coords);
    let min_rmsd = poses
        .iter()
        .map(|p| heavy_rmsd_lig(&lig, &p.coords, &ref_coords))
        .fold(f64::MAX, f64::min);
    eprintln!(
        "[Vina 1IEP] best affinity {:.3}, rmsd {:.2}, best-of-{} rmsd {:.2}",
        best.affinity,
        rmsd,
        poses.len(),
        min_rmsd
    );
    assert!(best.affinity < -10.0, "affinity {}", best.affinity);
    assert!(min_rmsd < 3.0, "no pose near crystal pose: {min_rmsd}");
}

#[test]
fn docks_1iep_ad42_scoring() {
    let (rec, lig) = load_1iep();
    let mut cfg = DockConfig::new(CENTER_1IEP, SIZE_20);
    cfg.scoring = ScoringKind::Ad42;
    cfg.exhaustiveness = 4;
    cfg.seed = 2;
    let poses = dock(&rec, &lig, &cfg);
    let ref_coords: Vec<[f64; 3]> = lig.atoms.iter().map(|a| a.coords).collect();
    let best = &poses[0];
    let rmsd = heavy_rmsd_lig(&lig, &best.coords, &ref_coords);
    let min_rmsd = poses
        .iter()
        .map(|p| heavy_rmsd_lig(&lig, &p.coords, &ref_coords))
        .fold(f64::MAX, f64::min);
    eprintln!(
        "[AD4.2 1IEP] best affinity {:.3}, rmsd {:.2}, best-of-{} rmsd {:.2}",
        best.affinity,
        rmsd,
        poses.len(),
        min_rmsd
    );
    assert!(best.affinity < -9.0, "AD4.2 affinity {}", best.affinity);
    assert!(
        min_rmsd < 3.5,
        "AD4.2 no pose near crystal pose: {min_rmsd}"
    );
}

#[test]
fn docks_1fpu_with_flexible_sidechain() {
    let rec = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1fpu_receptor_rigid.pdbqt").unwrap(),
    )
    .unwrap();
    let flex_txt = std::fs::read_to_string("data/test/dock/1fpu_receptor_flex.pdbqt").unwrap();
    let lig_txt = std::fs::read_to_string("data/test/dock/1iep_ligand.pdbqt").unwrap();
    let lig = Ligand::from_pdbqt_flex(&lig_txt, &flex_txt, &rec).unwrap();

    assert!(
        lig.num_flex_atoms() > 0,
        "expected flexible side-chain atoms"
    );
    assert!(lig.num_torsions() > 7, "expected ligand + flex torsions");
    assert!(!lig.pairs.inter.is_empty(), "expected ligand-flex pairs");

    // Input coordinates round-trip for both ligand and flex atoms.
    let mut st = lig.new_state();
    lig.set(&lig.initial_conf(), &mut st);
    for (i, a) in lig.atoms.iter().enumerate() {
        assert!(dist_sqr(a.coords, st.coords[i]) < 1e-12, "mov atom {i}");
    }

    // Analytic gradient check including flexible-residue torsions.
    let pre = Precalc::new(ScoringKind::Vina);
    let pairs = PairSet::new(&lig, ScoringKind::Vina);
    let dims = GridDims::new(CENTER_1IEP, SIZE_20, 0.375);
    let grids = GridMaps::build(&rec, &dims, &pre, &lig.keys[..lig.num_atoms()]);
    check_grad_fd(&lig, &grids, &pairs, 11);

    let mut cfg = DockConfig::new(CENTER_1IEP, SIZE_20);
    cfg.exhaustiveness = 4;
    cfg.seed = 3;
    let poses = dock(&rec, &lig, &cfg);
    let best = &poses[0];
    assert_eq!(best.flex_coords.len(), lig.num_flex_atoms());
    eprintln!(
        "[Flex 1FPU] best affinity {:.3}, flex_atoms {}",
        best.affinity,
        best.flex_coords.len()
    );
    assert!(best.affinity < -9.0, "Flex affinity {}", best.affinity);
}

#[test]
fn docks_bace1_macrocycle_with_glue_atoms() {
    let rec = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/BACE_1_receptor.pdbqt").unwrap(),
    )
    .unwrap();
    let lig =
        Ligand::from_pdbqt(&std::fs::read_to_string("data/test/dock/BACE_1_ligand.pdbqt").unwrap())
            .unwrap();
    assert_eq!(
        lig.pairs.glue.len(),
        2,
        "expected 2 glue pairs (CG0-G0) in BACE_1 macrocycle"
    );

    let mut cfg = DockConfig::new(CENTER_BACE1, SIZE_20);
    cfg.exhaustiveness = 8;
    cfg.seed = 5;
    let poses = dock(&rec, &lig, &cfg);
    let best = &poses[0];

    // Check ring closure: each (CG0, G0) glue pair should sit close to 0 Å apart.
    let max_glue_dist = lig
        .pairs
        .glue
        .iter()
        .map(|&(a, b)| dist_sqr(best.coords[a], best.coords[b]).sqrt())
        .fold(0.0f64, f64::max);
    eprintln!(
        "[Macrocycle BACE-1] best affinity {:.3}, inter {:.3}, max glue closure dist {:.3} Å",
        best.affinity, best.inter, max_glue_dist
    );
    // Vina 1.2.5 scores the reference BACE-1 MODEL 1 at inter = -18.08, affinity = -8.01 (21.5 tors).
    assert!(
        best.affinity < -5.5,
        "Macrocycle affinity {}",
        best.affinity
    );
    assert!(best.inter < -12.0, "Macrocycle inter {}", best.inter);
    assert!(
        max_glue_dist < 0.5,
        "macrocycle ring did not stay closed: {max_glue_dist} Å"
    );
}

#[test]
fn builds_and_docks_ligand_from_gaff2_generic_atoms() {
    // 1) Load 1IEP ligand directly from SDF (AtomGeneric + BondGeneric) without PDBQT.
    let sdf = bio_files::Sdf::load(Path::new("data/test/dock/1iep_ligand.sdf")).unwrap();
    let lig = ligand_from_generic(&sdf.atoms, &sdf.bonds).unwrap();
    let mut st = lig.new_state();
    lig.set(&lig.initial_conf(), &mut st);
    for (i, a) in lig.atoms.iter().enumerate() {
        assert!(dist_sqr(a.coords, st.coords[i]) < 1e-12, "sdf atom {i}");
    }
    assert_eq!(
        lig.num_torsions(),
        7,
        "1IEP SDF should match PDBQT's 7 rotatable bonds (amide locked)"
    );

    let rec = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1iep_receptor.pdbqt").unwrap(),
    )
    .unwrap();
    let mut cfg = DockConfig::new(CENTER_1IEP, SIZE_20);
    cfg.exhaustiveness = 8;
    cfg.seed = 9;
    let poses = dock(&rec, &lig, &cfg);
    let ref_coords: Vec<[f64; 3]> = lig.atoms.iter().map(|a| a.coords).collect();
    let best = &poses[0];
    let min_rmsd = poses
        .iter()
        .map(|p| heavy_rmsd_lig(&lig, &p.coords, &ref_coords))
        .fold(f64::MAX, f64::min);
    eprintln!(
        "[GAFF/SDF 1IEP] torsions {}, best affinity {:.3}, best-of-{} rmsd {:.2}",
        lig.num_torsions(),
        best.affinity,
        poses.len(),
        min_rmsd
    );
    assert!(
        best.affinity < -10.0,
        "SDF ligand affinity {}",
        best.affinity
    );
    assert!(
        min_rmsd < 3.0,
        "SDF ligand no pose near crystal: {min_rmsd}"
    );

    // 2) Verify GAFF2 amide bond is rigid while aliphatic C-C single bond is rotatable.
    let atoms = vec![
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("c3".into()),
            pos: [0.0, 0.0, 0.0],
            charge: 0.0,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("c3".into()),
            pos: [1.5, 0.0, 0.0],
            charge: 0.0,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("c".into()),
            pos: [2.5, 1.1, 0.0],
            charge: 0.5,
        },
        MolAtom {
            symbol: "O".into(),
            ff_type: Some("o".into()),
            pos: [2.5, 2.3, 0.0],
            charge: -0.5,
        },
        MolAtom {
            symbol: "N".into(),
            ff_type: Some("n".into()),
            pos: [3.6, 0.4, 0.0],
            charge: -0.4,
        },
        MolAtom {
            symbol: "C".into(),
            ff_type: Some("c3".into()),
            pos: [4.8, 1.2, 0.0],
            charge: 0.4,
        },
    ];
    let bonds = vec![
        MolBond {
            a: 0,
            b: 1,
            order: Order::Single,
        },
        MolBond {
            a: 1,
            b: 2,
            order: Order::Single,
        }, // rotatable (c3-c)
        MolBond {
            a: 2,
            b: 3,
            order: Order::Double,
        },
        MolBond {
            a: 2,
            b: 4,
            order: Order::Single,
        }, // amide (c-n) -> rigid!
        MolBond {
            a: 4,
            b: 5,
            order: Order::Single,
        }, // terminal heavy-deg(5)==1 -> rigid
    ];
    let mol = ligand_from_mol(&atoms, &bonds).unwrap();
    assert_eq!(
        mol.num_torsions(),
        1,
        "only the non-amide internal single bond should rotate"
    );
}
