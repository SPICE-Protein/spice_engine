//! Open PPI scoring feature vector (`PpiScoreFeatures`, `PpiScoreContext`) and
//! optional external Lua scoring engine (`--features lua-scoring`).

use std::path::Path;

use super::grid_fft::FftHit;

/// All physical, statistical, and geometric interface parameters exposed to external
/// scoring scripts (e.g. Lua `score(p, ctx)`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PpiScoreFeatures {
    pub vina_inter: f64,
    pub elec_kcal: f64,
    pub gbsa_pol: f64,
    pub vdw_rep: f64,
    pub ace_desolv: f64,
    pub mj_energy: f64,
    pub sota_pair: f64,
    pub lk_desolv: f64,
    pub unsat_polar: usize,
    pub packing_density: f64,
    pub ch_pi: f64,
    pub arom_pro: usize,
    pub buried_sasa: f64,
    pub interface_contacts: usize,
    pub polar_contacts: usize,
    pub clashes: usize,
    pub hotspot_score: f64,
    pub cluster_size: usize,
    pub ab_asym: f64,
    pub fft_score: f64,
    /// Interface geometric descriptors for native-like shape and residue coverage.
    pub rec_interface_residues: usize,
    pub lig_interface_residues: usize,
    pub rec_interface_coverage: f64,
    pub lig_interface_coverage: f64,
    pub interface_compactness: f64,
    pub polar_fraction: f64,
    pub clash_fraction: f64,
    pub interface_centroid_dist: f64,
    pub interface_reorg_proxy: f64,
}

/// Complex-level routing and size metadata passed as `ctx` to `score(p, ctx)`.
#[derive(Clone, Copy, Debug)]
pub struct PpiScoreContext {
    pub regime: &'static str,
    pub rec_n: usize,
    pub lig_n: usize,
    pub is_small_lig: bool,
    pub elec_complementarity: f64,
    pub hydro_synergy: f64,
    pub pocket_dominance: f64,
    pub rec_anm_modes: usize,
    pub max_conformers: usize,
    pub rec_anm_rmsd: f64,
    pub lig_anm_modes: usize,
    pub lig_anm_rmsd: f64,
}

#[cfg(feature = "lua-scoring")]
pub struct LuaScorer {
    lua: mlua::Lua,
}

#[cfg(feature = "lua-scoring")]
impl LuaScorer {
    /// Load and compile a Lua scoring script from `path`. The script must define `function score(p, ctx)`.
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

    /// Evaluate `score(p, ctx)` for one pose. Lower score = better rank.
    pub fn eval(&self, feat: &PpiScoreFeatures, ctx: &PpiScoreContext) -> Result<f64, String> {
        let p = self.lua.create_table().map_err(|e| e.to_string())?;
        p.set("vina_inter", feat.vina_inter)
            .map_err(|e| e.to_string())?;
        p.set("elec_kcal", feat.elec_kcal)
            .map_err(|e| e.to_string())?;
        p.set("gbsa_pol", feat.gbsa_pol)
            .map_err(|e| e.to_string())?;
        p.set("vdw_rep", feat.vdw_rep).map_err(|e| e.to_string())?;
        p.set("ace_desolv", feat.ace_desolv)
            .map_err(|e| e.to_string())?;
        p.set("mj_energy", feat.mj_energy)
            .map_err(|e| e.to_string())?;
        p.set("sota_pair", feat.sota_pair)
            .map_err(|e| e.to_string())?;
        p.set("lk_desolv", feat.lk_desolv)
            .map_err(|e| e.to_string())?;
        p.set("unsat_polar", feat.unsat_polar)
            .map_err(|e| e.to_string())?;
        p.set("packing_density", feat.packing_density)
            .map_err(|e| e.to_string())?;
        p.set("ch_pi", feat.ch_pi).map_err(|e| e.to_string())?;
        p.set("arom_pro", feat.arom_pro)
            .map_err(|e| e.to_string())?;
        p.set("buried_sasa", feat.buried_sasa)
            .map_err(|e| e.to_string())?;
        p.set("interface_contacts", feat.interface_contacts)
            .map_err(|e| e.to_string())?;
        p.set("polar_contacts", feat.polar_contacts)
            .map_err(|e| e.to_string())?;
        p.set("clashes", feat.clashes).map_err(|e| e.to_string())?;
        p.set("hotspot_score", feat.hotspot_score)
            .map_err(|e| e.to_string())?;
        p.set("cluster_size", feat.cluster_size)
            .map_err(|e| e.to_string())?;
        p.set("ab_asym", feat.ab_asym).map_err(|e| e.to_string())?;
        p.set("fft_score", feat.fft_score)
            .map_err(|e| e.to_string())?;
        p.set("rec_interface_residues", feat.rec_interface_residues)
            .map_err(|e| e.to_string())?;
        p.set("lig_interface_residues", feat.lig_interface_residues)
            .map_err(|e| e.to_string())?;
        p.set("rec_interface_coverage", feat.rec_interface_coverage)
            .map_err(|e| e.to_string())?;
        p.set("lig_interface_coverage", feat.lig_interface_coverage)
            .map_err(|e| e.to_string())?;
        p.set("interface_compactness", feat.interface_compactness)
            .map_err(|e| e.to_string())?;
        p.set("polar_fraction", feat.polar_fraction)
            .map_err(|e| e.to_string())?;
        p.set("clash_fraction", feat.clash_fraction)
            .map_err(|e| e.to_string())?;
        p.set("interface_centroid_dist", feat.interface_centroid_dist)
            .map_err(|e| e.to_string())?;
        p.set("interface_reorg_proxy", feat.interface_reorg_proxy)
            .map_err(|e| e.to_string())?;

        let c = self.lua.create_table().map_err(|e| e.to_string())?;
        c.set("regime", ctx.regime).map_err(|e| e.to_string())?;
        c.set("rec_n", ctx.rec_n).map_err(|e| e.to_string())?;
        c.set("lig_n", ctx.lig_n).map_err(|e| e.to_string())?;
        c.set("is_small_lig", ctx.is_small_lig)
            .map_err(|e| e.to_string())?;
        c.set("elec_complementarity", ctx.elec_complementarity)
            .map_err(|e| e.to_string())?;
        c.set("hydro_synergy", ctx.hydro_synergy)
            .map_err(|e| e.to_string())?;
        c.set("pocket_dominance", ctx.pocket_dominance)
            .map_err(|e| e.to_string())?;
        c.set("rec_anm_modes", ctx.rec_anm_modes)
            .map_err(|e| e.to_string())?;
        c.set("max_conformers", ctx.max_conformers)
            .map_err(|e| e.to_string())?;
        c.set("rec_anm_rmsd", ctx.rec_anm_rmsd)
            .map_err(|e| e.to_string())?;
        c.set("lig_anm_modes", ctx.lig_anm_modes)
            .map_err(|e| e.to_string())?;
        c.set("lig_anm_rmsd", ctx.lig_anm_rmsd)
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

/// Write raw FFT/secondary hits for offline candidate analysis.
pub fn write_ppi_fft_hit_dump(path: &Path, hits: &[(FftHit, &'static str)]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::File::create(path)?;
    for (index, (hit, source)) in hits.iter().enumerate() {
        let record = serde_json::json!({
            "record_type": "fft_hit",
            "index": index,
            "source": source,
            "q": hit.q,
            "translation": hit.translation,
            "fft_score": hit.fft_score,
            "provenance_id": hit.provenance_id,
            "uniform_fallback": hit.is_uniform_fallback,
        });
        writeln!(file, "{}", serde_json::to_string(&record).unwrap())?;
    }
    Ok(())
}

/// Write all retained PPI samples and Lua-visible inputs as JSONL for offline rescoring.
pub fn write_ppi_feature_dump(
    path: &Path,
    ctx: &PpiScoreContext,
    items: &[(PpiScoreFeatures, super::RefinedPpiPose)],
) -> std::io::Result<()> {
    use std::io::Write;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::File::create(path)?;
    let context = serde_json::json!({
        "record_type": "context",
        "regime": ctx.regime,
        "rec_n": ctx.rec_n,
        "lig_n": ctx.lig_n,
        "is_small_lig": ctx.is_small_lig,
        "elec_complementarity": ctx.elec_complementarity,
        "hydro_synergy": ctx.hydro_synergy,
        "pocket_dominance": ctx.pocket_dominance,
        "rec_anm_modes": ctx.rec_anm_modes,
        "max_conformers": ctx.max_conformers,
        "rec_anm_rmsd": ctx.rec_anm_rmsd,
        "lig_anm_modes": ctx.lig_anm_modes,
        "lig_anm_rmsd": ctx.lig_anm_rmsd,
    });
    writeln!(file, "{}", serde_json::to_string(&context).unwrap())?;

    for (rank, (feat, pose)) in items.iter().enumerate() {
        let record = serde_json::json!({
            "record_type": "pose",
            "rank": rank + 1,
            "provenance_id": pose.provenance_id,
            "features": {
                "vina_inter": feat.vina_inter,
                "elec_kcal": feat.elec_kcal,
                "gbsa_pol": feat.gbsa_pol,
                "vdw_rep": feat.vdw_rep,
                "ace_desolv": feat.ace_desolv,
                "mj_energy": feat.mj_energy,
                "sota_pair": feat.sota_pair,
                "lk_desolv": feat.lk_desolv,
                "unsat_polar": feat.unsat_polar,
                "packing_density": feat.packing_density,
                "ch_pi": feat.ch_pi,
                "arom_pro": feat.arom_pro,
                "buried_sasa": feat.buried_sasa,
                "interface_contacts": feat.interface_contacts,
                "polar_contacts": feat.polar_contacts,
                "clashes": feat.clashes,
                "hotspot_score": feat.hotspot_score,
                "cluster_size": feat.cluster_size,
                "ab_asym": feat.ab_asym,
                "fft_score": feat.fft_score,
                "interface_reorg_proxy": pose.interface_reorg_proxy,
                "uniform_fallback": pose.is_uniform_fallback,
                "rec_interface_residues": feat.rec_interface_residues,
                "lig_interface_residues": feat.lig_interface_residues,
                "rec_interface_coverage": feat.rec_interface_coverage,
                "lig_interface_coverage": feat.lig_interface_coverage,
                "interface_compactness": feat.interface_compactness,
                "polar_fraction": feat.polar_fraction,
                "clash_fraction": feat.clash_fraction,
                "interface_centroid_dist": feat.interface_centroid_dist,
                "interface_reorg_proxy": feat.interface_reorg_proxy,
            },
            "coords": pose.coords.iter().map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>(),
        });
        writeln!(file, "{}", serde_json::to_string(&record).unwrap())?;
    }
    Ok(())
}

/// Evaluate a list of `(PpiScoreFeatures, payload)` using an external Lua script if provided.
pub fn apply_lua_rescoring<T>(
    lua_path: &Path,
    ctx: &PpiScoreContext,
    items: &[(PpiScoreFeatures, T)],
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
