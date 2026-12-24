#[cfg(feature = "dock")]
use crate::dock::{DockConfig, DockProfilerReport, Ligand, Receptor, ScoringKind, dock_profiled};
#[cfg(feature = "dock")]
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub struct DockProfilerArgs {
    pub receptor: String,
    pub ligand: String,
    pub center: [f64; 3],
    pub size: [f64; 3],
    pub exhaustiveness: usize,
    pub poses: usize,
    pub scoring: String,
    pub seed: u64,
    pub no_refine: bool,
    pub repeats: usize,
}
impl Default for DockProfilerArgs {
    fn default() -> Self {
        Self {
            receptor: "data/test/dock/1iep_receptor.pdbqt".into(),
            ligand: "data/test/dock/1iep_ligand.pdbqt".into(),
            center: [10.0, 20.0, 10.0],
            size: [20.0, 20.0, 20.0],
            exhaustiveness: 8,
            poses: 9,
            scoring: "vina".into(),
            seed: 1,
            no_refine: false,
            repeats: 3,
        }
    }
}

#[cfg(feature = "dock")]
pub fn run_dock_profiler(
    args: &DockProfilerArgs,
) -> Result<Vec<(Vec<String>, DockProfilerReport)>, String> {
    let receptor = Receptor::from_pdbqt(
        &std::fs::read_to_string(PathBuf::from(&args.receptor)).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let ligand = Ligand::from_pdbqt(
        &std::fs::read_to_string(PathBuf::from(&args.ligand)).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let mut cfg = DockConfig::new(args.center, args.size);
    cfg.exhaustiveness = args.exhaustiveness;
    cfg.num_poses = args.poses;
    cfg.seed = args.seed;
    cfg.no_refine = args.no_refine;
    cfg.scoring = match args.scoring.as_str() {
        "vina" => ScoringKind::Vina,
        "vinardo" => ScoringKind::Vinardo,
        "ad4" | "ad42" => ScoringKind::Ad42,
        x => return Err(format!("unknown scoring '{x}'")),
    };
    let mut out = Vec::new();
    for _ in 0..args.repeats.max(1) {
        let (poses, report) = dock_profiled(&receptor, &ligand, &cfg);
        let mut lines = report.to_lines();
        lines.push(format!("dock_profiler_poses={}", poses.len()));
        out.push((lines, report));
    }
    Ok(out)
}
