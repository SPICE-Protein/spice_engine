//! Open PPI scoring feature vector (`PpiScoreFeatures`, `PpiScoreContext`) and
//! optional external Lua scoring engine (`--features lua-scoring`).

use std::path::Path;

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
        p.set("vina_inter", feat.vina_inter).map_err(|e| e.to_string())?;
        p.set("elec_kcal", feat.elec_kcal).map_err(|e| e.to_string())?;
        p.set("gbsa_pol", feat.gbsa_pol).map_err(|e| e.to_string())?;
        p.set("vdw_rep", feat.vdw_rep).map_err(|e| e.to_string())?;
        p.set("ace_desolv", feat.ace_desolv).map_err(|e| e.to_string())?;
        p.set("mj_energy", feat.mj_energy).map_err(|e| e.to_string())?;
        p.set("sota_pair", feat.sota_pair).map_err(|e| e.to_string())?;
        p.set("lk_desolv", feat.lk_desolv).map_err(|e| e.to_string())?;
        p.set("unsat_polar", feat.unsat_polar).map_err(|e| e.to_string())?;
        p.set("packing_density", feat.packing_density).map_err(|e| e.to_string())?;
        p.set("ch_pi", feat.ch_pi).map_err(|e| e.to_string())?;
        p.set("arom_pro", feat.arom_pro).map_err(|e| e.to_string())?;
        p.set("buried_sasa", feat.buried_sasa).map_err(|e| e.to_string())?;
        p.set("interface_contacts", feat.interface_contacts).map_err(|e| e.to_string())?;
        p.set("polar_contacts", feat.polar_contacts).map_err(|e| e.to_string())?;
        p.set("clashes", feat.clashes).map_err(|e| e.to_string())?;
        p.set("hotspot_score", feat.hotspot_score).map_err(|e| e.to_string())?;
        p.set("cluster_size", feat.cluster_size).map_err(|e| e.to_string())?;
        p.set("ab_asym", feat.ab_asym).map_err(|e| e.to_string())?;
        p.set("fft_score", feat.fft_score).map_err(|e| e.to_string())?;

        let c = self.lua.create_table().map_err(|e| e.to_string())?;
        c.set("regime", ctx.regime).map_err(|e| e.to_string())?;
        c.set("rec_n", ctx.rec_n).map_err(|e| e.to_string())?;
        c.set("lig_n", ctx.lig_n).map_err(|e| e.to_string())?;
        c.set("is_small_lig", ctx.is_small_lig).map_err(|e| e.to_string())?;
        c.set("elec_complementarity", ctx.elec_complementarity).map_err(|e| e.to_string())?;
        c.set("hydro_synergy", ctx.hydro_synergy).map_err(|e| e.to_string())?;
        c.set("pocket_dominance", ctx.pocket_dominance).map_err(|e| e.to_string())?;

        let func: mlua::Function = self
            .lua
            .globals()
            .get("score")
            .map_err(|e| format!("missing `score` function: {e}"))?;
        func.call::<f64>((p, c))
            .map_err(|e| format!("Lua `score(p, ctx)` runtime error: {e}"))
    }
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
