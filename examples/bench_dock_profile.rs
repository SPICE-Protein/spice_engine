//! Detailed profiler for the production small-molecule docking path.
#![cfg(feature = "dock")]

use spice_engine::dock::{DockConfig, Ligand, Receptor, ScoringKind, dock_profiled};
use std::path::Path;

fn main() {
    let receptor_text = std::fs::read_to_string("data/test/dock/1iep_receptor.pdbqt").unwrap();
    let ligand_text = std::fs::read_to_string("data/test/dock/1iep_ligand.pdbqt").unwrap();
    let receptor = Receptor::from_pdbqt(&receptor_text).unwrap();
    let ligand = Ligand::from_pdbqt(&ligand_text).unwrap();
    let mut cfg = DockConfig::new([10.0, 20.0, 10.0], [20.0, 20.0, 20.0]);
    cfg.scoring = ScoringKind::Vina;
    cfg.exhaustiveness = std::env::var("SPICE_DOCK_EXHAUSTIVENESS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    cfg.num_poses = 9;
    cfg.seed = 1;
    cfg.no_refine = std::env::var_os("SPICE_DOCK_NO_REFINE").is_some();
    let repeats = std::env::var("SPICE_DOCK_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    println!(
        "dock_profile input=receptor:{} ligand:{}",
        receptor.atoms.len(),
        ligand.num_atoms()
    );
    for i in 0..repeats {
        let start = std::time::Instant::now();
        let (poses, report) = dock_profiled(&receptor, &ligand, &cfg);
        println!(
            "iteration={} poses={} wall_ms={:.3}",
            i + 1,
            poses.len(),
            start.elapsed().as_secs_f64() * 1000.0
        );
        for line in report.to_lines() {
            println!("{}", line);
        }
    }
    let _ = Path::new(".");
}
