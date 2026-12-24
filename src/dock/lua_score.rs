//! Open PMI (protein–small-molecule) scoring feature vector (`PmiScoreFeatures`, `PmiScoreContext`)
//! and optional external Lua scoring engine (`--features lua-scoring`).

use std::path::Path;

use super::atom::{Atom, xs_h_bond_possible, xs_is_hydrophobic};
use super::math::{Vec3, dist_sqr};
use super::pdbqt::Receptor;
use super::scoring::ScoringKind;

/// All physical and geometric parameters exposed to external scoring scripts
/// for protein–small-molecule docking (`function score(p, ctx)`).
///
/// All `f64` fields except the `usize` counts.
#[derive(Clone, Copy, Debug, Default)]
pub struct PmiScoreFeatures {
    /// Vina inter-molecular component (kcal/mol). Same as `inter`.
    pub vina_inter: f64,
    /// Vina intra-molecular component (kcal/mol). Same as `intra`.
    pub vina_intra: f64,
    /// Final affinity after conf-independent torsion correction (kcal/mol).
    pub affinity: f64,
    /// Raw receptor–ligand interaction energy (kcal/mol).
    pub inter: f64,
    /// Ligand internal + receptor–flex interaction energy (kcal/mol).
    pub intra: f64,
    /// Total number of movable ligand atoms (including H).
    pub num_ligand_atoms: usize,
    /// Number of active rotatable bonds.
    pub num_rotatable_bonds: usize,
    /// AutoDock torsional degrees of freedom for the torsion entropy term.
    pub torsdof: f64,
    /// Number of non-hydrogen ligand atoms.
    pub num_heavy_atoms: usize,
    /// Number of H-bond donor XS atom types in the ligand.
    pub num_h_bond_donors: usize,
    /// Number of H-bond acceptor XS atom types in the ligand.
    pub num_h_bond_acceptors: usize,
    /// Heavy-atom receptor–ligand pairs within 4.0 Å where both atoms are hydrophobic.
    pub hydrophobic_contacts: usize,
    /// Receptor–ligand atom pairs within 3.5 Å where H-bonding is geometrically possible.
    pub polar_contacts: usize,
    /// Receptor–ligand heavy-atom pairs within 2.0 Å (steric clashes).
    pub clashes: usize,
    /// Minimum contact distance observed across all receptor–ligand heavy-atom pairs (Å).
    pub min_contact_dist: f64,
    /// Maximum soft-repulsive vdW overlap accumulated over all close pairs
    /// (`sum max(0, r_optimal − d)² / r_optimal²` for d < 3.0 Å, capped at 1,000).
    pub vdw_rep_total: f64,
}

/// Complex-level context passed as `ctx` to `score(p, ctx)`.
#[derive(Clone, Copy, Debug)]
pub struct PmiScoreContext {
    /// Number of receptor heavy atoms.
    pub rec_n: usize,
    /// Number of ligand heavy atoms.
    pub lig_n: usize,
    /// Pocket volume (Å³) if the docking box was derived from pocket detection, else 0.
    pub pocket_volume: f64,
    /// Pocket druggability score [0–1] if derived from pocket detection, else 0.
    pub pocket_druggability: f64,
    /// Scoring function used: `"vina"`, `"vinardo"`, or `"ad4"`.
    pub scoring: &'static str,
    /// Docking box center and size (Å).
    pub center: [f64; 3],
    pub size: [f64; 3],
    /// Grid spacing and search controls used for this run.
    pub granularity: f64,
    pub exhaustiveness: usize,
    pub num_poses: usize,
    pub min_rmsd: f64,
    pub seed: u64,
    pub no_refine: bool,
    pub vdw_scale: f64,
}

/// Per-pose contact metrics computed from receptor and ligand coordinates.
/// Used to populate the contact-based fields in `PmiScoreFeatures`.
pub struct PmiContactMetrics {
    pub hydrophobic_contacts: usize,
    pub polar_contacts: usize,
    pub clashes: usize,
    pub min_contact_dist: f64,
    pub vdw_rep_total: f64,
}

/// Compute receptor–ligand contact metrics for one docked pose.
///
/// `lig_atoms` are the original ligand atom definitions (AD/XS types, radii),
/// `pose_coords` are the final per-atom coordinates for those atoms (ligand heavy atoms only),
/// `rec` is the rigid receptor.
pub fn eval_pmi_contacts(
    rec: &Receptor,
    lig_atoms: &[Atom],
    pose_coords: &[Vec3],
) -> PmiContactMetrics {
    let mut hydrophobic_contacts = 0usize;
    let mut polar_contacts = 0usize;
    let mut clashes = 0usize;
    let mut min_contact_dist = f64::MAX;
    let mut vdw_rep_total = 0.0f64;

    for (li, lp) in pose_coords.iter().enumerate() {
        let la = &lig_atoms[li];
        if la.is_hydrogen() {
            continue;
        }
        for ra in &rec.atoms {
            if ra.is_hydrogen() {
                continue;
            }
            let d2 = dist_sqr(*lp, ra.coords);
            let d = d2.sqrt();
            if d < min_contact_dist {
                min_contact_dist = d;
            }
            if d < 2.0 {
                clashes += 1;
            }
            if d < 4.0 && xs_is_hydrophobic(la.xs) && xs_is_hydrophobic(ra.xs) {
                hydrophobic_contacts += 1;
            }
            if d < 3.5 && xs_h_bond_possible(la.xs, ra.xs) {
                polar_contacts += 1;
            }
            // Soft-repulsive vdW overlap: penalise pairs closer than the optimal sum of radii.
            if d < 3.0 {
                use super::atom::ad_kind;
                let r_sum = match (ad_kind(la.ad), ad_kind(ra.ad)) {
                    (Some(ka), Some(kb)) => ka.radius + kb.radius,
                    _ => 3.4,
                };
                if d < r_sum {
                    let ov = (r_sum - d) / r_sum.max(1.0);
                    vdw_rep_total = (vdw_rep_total + ov * ov * 10.0).min(1_000.0);
                }
            }
        }
    }
    if min_contact_dist == f64::MAX {
        min_contact_dist = 0.0;
    }
    PmiContactMetrics {
        hydrophobic_contacts,
        polar_contacts,
        clashes,
        min_contact_dist,
        vdw_rep_total,
    }
}

impl ScoringKind {
    pub fn short_name(self) -> &'static str {
        match self {
            ScoringKind::Vina => "vina",
            ScoringKind::Vinardo => "vinardo",
            ScoringKind::Ad42 => "ad4",
        }
    }
}

#[cfg(feature = "lua-scoring")]
pub struct LuaScorer {
    lua: mlua::Lua,
}

#[cfg(feature = "lua-scoring")]
impl LuaScorer {
    /// Load and compile a Lua scoring script from `path`.
    /// The script must define `function score(p, ctx)`.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read Lua scoring script {}: {e}", path.display()))?;
        Self::from_source(&src)
    }

    /// Compile a Lua scoring script from source string.
    pub fn from_source(src: &str) -> Result<Self, String> {
        let lua = mlua::Lua::new();
        lua.load(src)
            .exec()
            .map_err(|e| format!("Lua script load error: {e}"))?;
        let has_fn = lua.globals().get::<mlua::Function>("score").is_ok();
        if !has_fn {
            return Err("Lua scoring script must define `function score(p, ctx)`".to_string());
        }
        Ok(Self { lua })
    }

    /// Evaluate `score(p, ctx)` for one pose. Lower score = better rank (like Vina affinity).
    pub fn eval(&self, feat: &PmiScoreFeatures, ctx: &PmiScoreContext) -> Result<f64, String> {
        let p = self.lua.create_table().map_err(|e| e.to_string())?;
        p.set("vina_inter", feat.vina_inter)
            .map_err(|e| e.to_string())?;
        p.set("vina_intra", feat.vina_intra)
            .map_err(|e| e.to_string())?;
        p.set("affinity", feat.affinity)
            .map_err(|e| e.to_string())?;
        p.set("inter", feat.inter).map_err(|e| e.to_string())?;
        p.set("intra", feat.intra).map_err(|e| e.to_string())?;
        p.set("num_ligand_atoms", feat.num_ligand_atoms)
            .map_err(|e| e.to_string())?;
        p.set("num_rotatable_bonds", feat.num_rotatable_bonds)
            .map_err(|e| e.to_string())?;
        p.set("torsdof", feat.torsdof).map_err(|e| e.to_string())?;
        p.set("num_heavy_atoms", feat.num_heavy_atoms)
            .map_err(|e| e.to_string())?;
        p.set("num_h_bond_donors", feat.num_h_bond_donors)
            .map_err(|e| e.to_string())?;
        p.set("num_h_bond_acceptors", feat.num_h_bond_acceptors)
            .map_err(|e| e.to_string())?;
        p.set("hydrophobic_contacts", feat.hydrophobic_contacts)
            .map_err(|e| e.to_string())?;
        p.set("polar_contacts", feat.polar_contacts)
            .map_err(|e| e.to_string())?;
        p.set("clashes", feat.clashes).map_err(|e| e.to_string())?;
        p.set("min_contact_dist", feat.min_contact_dist)
            .map_err(|e| e.to_string())?;
        p.set("vdw_rep_total", feat.vdw_rep_total)
            .map_err(|e| e.to_string())?;

        let c = self.lua.create_table().map_err(|e| e.to_string())?;
        c.set("rec_n", ctx.rec_n).map_err(|e| e.to_string())?;
        c.set("lig_n", ctx.lig_n).map_err(|e| e.to_string())?;
        c.set("pocket_volume", ctx.pocket_volume)
            .map_err(|e| e.to_string())?;
        c.set("pocket_druggability", ctx.pocket_druggability)
            .map_err(|e| e.to_string())?;
        c.set("scoring", ctx.scoring).map_err(|e| e.to_string())?;
        c.set("center", ctx.center.to_vec())
            .map_err(|e| e.to_string())?;
        c.set("size", ctx.size.to_vec())
            .map_err(|e| e.to_string())?;
        c.set("granularity", ctx.granularity)
            .map_err(|e| e.to_string())?;
        c.set("exhaustiveness", ctx.exhaustiveness)
            .map_err(|e| e.to_string())?;
        c.set("num_poses", ctx.num_poses)
            .map_err(|e| e.to_string())?;
        c.set("min_rmsd", ctx.min_rmsd).map_err(|e| e.to_string())?;
        c.set("seed", ctx.seed).map_err(|e| e.to_string())?;
        c.set("no_refine", ctx.no_refine)
            .map_err(|e| e.to_string())?;
        c.set("vdw_scale", ctx.vdw_scale)
            .map_err(|e| e.to_string())?;

        let func: mlua::Function = self
            .lua
            .globals()
            .get("score")
            .map_err(|e| format!("missing `score` function: {e}"))?;
        func.call::<f64>((p, c))
            .map_err(|e| format!("Lua `score(p, ctx)` runtime error: {e}"))
    }
}

/// Evaluate a list of `(PmiScoreFeatures, payload)` using an external Lua script.
/// Returns the Lua-computed score for each pose in the same order.
/// Write the retained PMI samples and all Lua-visible inputs as JSONL for offline rescoring.
/// The first line is the complex context; every following line is one pose.
pub fn write_pmi_sample_dump(
    path: &Path,
    ctx: &PmiScoreContext,
    samples: &[(f64, Vec<Vec3>)],
) -> std::io::Result<()> {
    use std::io::Write;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::File::create(path)?;
    let context = serde_json::json!({
        "record_type": "context",
        "sample_dump": true,
        "rec_n": ctx.rec_n,
        "lig_n": ctx.lig_n,
        "pocket_volume": ctx.pocket_volume,
        "pocket_druggability": ctx.pocket_druggability,
        "scoring": ctx.scoring,
        "center": ctx.center,
        "size": ctx.size,
        "granularity": ctx.granularity,
        "exhaustiveness": ctx.exhaustiveness,
        "num_poses": ctx.num_poses,
        "min_rmsd": ctx.min_rmsd,
        "seed": ctx.seed,
        "no_refine": ctx.no_refine,
        "vdw_scale": ctx.vdw_scale,
    });
    writeln!(file, "{}", serde_json::to_string(&context).unwrap())?;
    for (index, (energy, coords)) in samples.iter().enumerate() {
        let record = serde_json::json!({
            "record_type": "sample",
            "index": index,
            "search_energy": energy,
            "coords": coords.iter().map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>(),
        });
        writeln!(file, "{}", serde_json::to_string(&record).unwrap())?;
    }
    Ok(())
}

/// Write the retained PMI samples and all Lua-visible inputs as JSONL for offline rescoring.
/// The first line is the complex context; every following line is one pose.
pub fn write_pmi_feature_dump(
    path: &Path,
    ctx: &PmiScoreContext,
    items: &[(PmiScoreFeatures, super::Pose)],
) -> std::io::Result<()> {
    use std::io::Write;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::File::create(path)?;
    let context = serde_json::json!({
        "record_type": "context",
        "rec_n": ctx.rec_n,
        "lig_n": ctx.lig_n,
        "pocket_volume": ctx.pocket_volume,
        "pocket_druggability": ctx.pocket_druggability,
        "scoring": ctx.scoring,
        "center": ctx.center,
        "size": ctx.size,
        "granularity": ctx.granularity,
        "exhaustiveness": ctx.exhaustiveness,
        "num_poses": ctx.num_poses,
        "min_rmsd": ctx.min_rmsd,
        "seed": ctx.seed,
        "no_refine": ctx.no_refine,
        "vdw_scale": ctx.vdw_scale,
    });
    writeln!(file, "{}", serde_json::to_string(&context).unwrap())?;

    for (rank, (feat, pose)) in items.iter().enumerate() {
        let pose = serde_json::json!({
            "record_type": "pose",
            "rank": rank + 1,
            "features": {
                "vina_inter": feat.vina_inter,
                "vina_intra": feat.vina_intra,
                "affinity": feat.affinity,
                "inter": feat.inter,
                "intra": feat.intra,
                "num_ligand_atoms": feat.num_ligand_atoms,
                "num_rotatable_bonds": feat.num_rotatable_bonds,
                "torsdof": feat.torsdof,
                "num_heavy_atoms": feat.num_heavy_atoms,
                "num_h_bond_donors": feat.num_h_bond_donors,
                "num_h_bond_acceptors": feat.num_h_bond_acceptors,
                "hydrophobic_contacts": feat.hydrophobic_contacts,
                "polar_contacts": feat.polar_contacts,
                "clashes": feat.clashes,
                "min_contact_dist": feat.min_contact_dist,
                "vdw_rep_total": feat.vdw_rep_total,
            },
            "coords": pose.coords.iter().map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>(),
        });
        writeln!(file, "{}", serde_json::to_string(&pose).unwrap())?;
    }
    Ok(())
}

pub fn apply_lua_rescoring<T>(
    lua_path: &Path,
    ctx: &PmiScoreContext,
    items: &[(PmiScoreFeatures, T)],
) -> Result<Vec<f64>, String> {
    #[cfg(feature = "lua-scoring")]
    {
        let scorer = LuaScorer::from_file(lua_path)?;
        let mut out = Vec::with_capacity(items.len());
        for (feat, _) in items {
            out.push(scorer.eval(feat, ctx)?);
        }
        Ok(out)
    }
    #[cfg(not(feature = "lua-scoring"))]
    {
        let _ = (ctx, items);
        Err(format!(
            "custom_score_lua ({}) requires building with `--features lua-scoring`",
            lua_path.display()
        ))
    }
}
