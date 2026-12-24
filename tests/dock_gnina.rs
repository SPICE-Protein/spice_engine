//! GNINA 1.3 default 3-model ensemble rescoring tests (`dense_1.3`,
//! `dense_1.3_PT_KD_3`, `crossdock_default2018_KD_4`).
#![cfg(all(feature = "dock", feature = "inference"))]

use spice_engine::dock::*;

#[test]
fn gnina_1iep_native_vs_decoy() {
    let rec = Receptor::from_pdbqt(
        &std::fs::read_to_string("data/test/dock/1iep_receptor.pdbqt").unwrap(),
    )
    .unwrap();
    let lig =
        Ligand::from_pdbqt(&std::fs::read_to_string("data/test/dock/1iep_ligand.pdbqt").unwrap())
            .unwrap();

    let scorer = GninaScorer::global().expect("load embedded GNINA 1.3 weights");
    let native_coords: Vec<[f64; 3]> = lig.atoms[..lig.n_ligand].iter().map(|a| a.coords).collect();
    let decoy_coords: Vec<[f64; 3]> = native_coords
        .iter()
        .map(|&[x, y, z]| [x + 6.0, y, z])
        .collect();

    let nat = scorer.score_pose(&rec, &lig, &native_coords).unwrap();
    let dec = scorer.score_pose(&rec, &lig, &decoy_coords).unwrap();
    println!("1IEP native: {nat:?}");
    println!("1IEP decoy : {dec:?}");

    assert!(
        nat.cnn_score > 0.70,
        "expected native cnn_score > 0.70, got {:.4}",
        nat.cnn_score
    );
    assert!(
        nat.cnn_affinity > 5.0,
        "expected native cnn_affinity > 5.0, got {:.4}",
        nat.cnn_affinity
    );
    assert!(
        dec.cnn_score < 0.25,
        "expected decoy cnn_score < 0.25, got {:.4}",
        dec.cnn_score
    );
    assert!(nat.cnn_score > dec.cnn_score + 0.45);
}
