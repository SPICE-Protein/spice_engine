use std::collections::BTreeMap;

use crate::engine::TrajectoryFormat;
use crate::metrics::Metric;

use super::{
    BoreschAction, DockArgs, DockPpiArgs, EngineCommand, EquilArgs, FepArgs, OpenArgs, PlotAction,
    PocketsArgs, PpiRouterAction, ProfilerArgs, TrajOnArgs,
};

pub(super) const METRIC_CATALOG: &[(Metric, &str, &[&str])] = &[
    (Metric::M1, "M1", &["m1"]),
    (Metric::M2, "M2", &["m2"]),
    (Metric::M3, "M3", &["m3"]),
    (Metric::M4, "M4", &["m4"]),
    (Metric::M5, "M5", &["m5"]),
    (
        Metric::StabilityMargin,
        "StabilityMargin",
        &["margin", "stability"],
    ),
    (
        Metric::PotentialEnergyKcal,
        "PotentialEnergyKcal",
        &["u", "energy", "pe", "u_kcal"],
    ),
    (
        Metric::PotentialEnergyKj,
        "PotentialEnergyKj",
        &["u_kj", "pe_kj"],
    ),
    (
        Metric::KineticEnergyKcal,
        "KineticEnergyKcal",
        &["ke", "ke_kcal"],
    ),
    (
        Metric::TotalEnergyKcal,
        "TotalEnergyKcal",
        &["etot", "total_energy"],
    ),
    (
        Metric::PotentialEnergyBondedKcal,
        "PotentialEnergyBondedKcal",
        &["u_bonded", "bonded"],
    ),
    (
        Metric::PotentialEnergyNonbondedKcal,
        "PotentialEnergyNonbondedKcal",
        &["u_nonbonded", "nonbonded"],
    ),
    (
        Metric::PotentialEnergyBetweenMolsKcal,
        "PotentialEnergyBetweenMolsKcal",
        &["u_between_mols"],
    ),
    (Metric::UHistoryKcal, "UHistoryKcal", &["u_history"]),
    (Metric::DhDl, "DhDl", &["dhdl", "dh_dl"]),
    (
        Metric::TemperatureK,
        "TemperatureK",
        &["temp", "t", "t_kin"],
    ),
    (
        Metric::SoluteTemperatureK,
        "SoluteTemperatureK",
        &["tsol", "solute_t"],
    ),
    (
        Metric::WaterTemperatureK,
        "WaterTemperatureK",
        &["twat", "water_t"],
    ),
    (
        Metric::PressureBar,
        "PressureBar",
        &["pressure", "p", "p_bar"],
    ),
    (Metric::VirialComponents, "VirialComponents", &["virial"]),
    (Metric::BoxExtent, "BoxExtent", &["box", "extent"]),
    (Metric::BoxVolume, "BoxVolume", &["vol", "volume"]),
    (Metric::Density, "Density", &["density", "rho"]),
    (Metric::NetChargeE, "NetChargeE", &["charge", "net_charge"]),
    (
        Metric::EffectiveIonicStrengthM,
        "EffectiveIonicStrengthM",
        &["ionic", "i_eff"],
    ),
    (Metric::RadiusOfGyration, "RadiusOfGyration", &["rg"]),
    (
        Metric::RefRadiusOfGyration,
        "RefRadiusOfGyration",
        &["rg_ref"],
    ),
    (
        Metric::SecondaryStructureRefCount,
        "SecondaryStructureRefCount",
        &["ss_ref"],
    ),
    (
        Metric::SecondaryStructureKeptCount,
        "SecondaryStructureKeptCount",
        &["ss_kept"],
    ),
    (
        Metric::SurfaceChargedResidueCount,
        "SurfaceChargedResidueCount",
        &["surface_charged"],
    ),
    (Metric::RmsfCa, "RmsfCa", &["rmsf"]),
    (
        Metric::PerResidueRmsfCa,
        "PerResidueRmsfCa",
        &["per_res_rmsf"],
    ),
    (
        Metric::TimeAveragedCa,
        "TimeAveragedCa",
        &["pseudo_labels", "avg_ca"],
    ),
    (Metric::CoordsCa, "CoordsCa", &["ca", "coords_ca"]),
    (Metric::CoordsAll, "CoordsAll", &["coords_all"]),
    (Metric::VelocitiesAll, "VelocitiesAll", &["vel_all"]),
    (Metric::ForcesAll, "ForcesAll", &["forces_all"]),
    (
        Metric::PerResidueMaxForce,
        "PerResidueMaxForce",
        &["max_force"],
    ),
    (Metric::WaterCoords, "WaterCoords", &["water_coords"]),
    (Metric::WaterVelocities, "WaterVelocities", &["water_vel"]),
    (Metric::AtomSasa, "AtomSasa", &["atom_sasa"]),
    (Metric::TotalSasa, "TotalSasa", &["sasa", "total_sasa"]),
    (Metric::HydrogenBonds, "HydrogenBonds", &["hbonds_detail"]),
    (
        Metric::HydrogenBondCount,
        "HydrogenBondCount",
        &["hbonds", "hbond_count"],
    ),
    (Metric::Pockets, "Pockets", &["pockets"]),
    (Metric::StepCount, "StepCount", &["step", "steps"]),
    (Metric::TimePs, "TimePs", &["time", "t_ps"]),
    (
        Metric::LastClampedCount,
        "LastClampedCount",
        &["clamped", "n_clamped"],
    ),
    (Metric::LastClampedMag, "LastClampedMag", &["clamped_mag"]),
];

/// Canonical name of a `Metric` variant.
pub fn metric_canonical_name(m: Metric) -> &'static str {
    METRIC_CATALOG
        .iter()
        .find(|(v, _, _)| *v == m)
        .map(|(_, name, _)| *name)
        .unwrap_or("Unknown")
}

/// Parse a `Metric` from its canonical name or ChimeraX-style short alias (case-insensitive).
pub fn parse_metric_name(name: &str) -> Option<Metric> {
    let norm = name.trim().to_ascii_lowercase().replace('-', "_");
    for &(metric, canonical, aliases) in METRIC_CATALOG {
        if canonical.to_ascii_lowercase() == norm {
            return Some(metric);
        }
        if aliases.iter().any(|&a| a == norm) {
            return Some(metric);
        }
    }
    None
}

/// Parse a `TrajectoryFormat` name (case-insensitive).
pub fn parse_format_name(name: &str) -> Option<TrajectoryFormat> {
    match name.trim().to_ascii_lowercase().as_str() {
        "dcd" => Some(TrajectoryFormat::Dcd),
        "xtc" => Some(TrajectoryFormat::Xtc),
        "trr" => Some(TrajectoryFormat::Trr),
        "pdb" => Some(TrajectoryFormat::Pdb),
        _ => None,
    }
}

/// Expand `$var` and `${var}` placeholders using `vars` (respecting single-quoted literals).
pub fn expand_vars(line: &str, vars: &BTreeMap<String, String>) -> String {
    if vars.is_empty() || !line.contains('$') {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    let mut in_single_quote = false;
    let mut in_double_quote = false;

    while let Some(c) = chars.next() {
        match c {
            '\'' if !in_double_quote => {
                in_single_quote = !in_single_quote;
                out.push(c);
            }
            '"' if !in_single_quote => {
                in_double_quote = !in_double_quote;
                out.push(c);
            }
            '$' if !in_single_quote => {
                if chars.peek() == Some(&'{') {
                    chars.next();
                    let mut name = String::new();
                    let mut closed = false;
                    while let Some(&nc) = chars.peek() {
                        if nc == '}' {
                            chars.next();
                            closed = true;
                            break;
                        }
                        name.push(nc);
                        chars.next();
                    }
                    if closed && !name.is_empty() {
                        if let Some(val) = vars.get(&name) {
                            out.push_str(val);
                        } else {
                            out.push_str("${");
                            out.push_str(&name);
                            out.push('}');
                        }
                    } else {
                        out.push_str("${");
                        out.push_str(&name);
                    }
                } else {
                    let mut name = String::new();
                    while let Some(&nc) = chars.peek() {
                        if nc.is_ascii_alphanumeric() || nc == '_' {
                            name.push(nc);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    if name.is_empty() {
                        out.push('$');
                    } else if let Some(val) = vars.get(&name) {
                        out.push_str(val);
                    } else {
                        out.push('$');
                        out.push_str(&name);
                    }
                }
            }
            _ => out.push(c),
        }
    }
    out
}

fn tokenize(line: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut chars = line.chars().peekable();

    while let Some(c) = chars.next() {
        match in_quote {
            Some(q) if c == q => {
                in_quote = None;
            }
            Some(_) => {
                cur.push(c);
            }
            None => match c {
                '\'' | '"' => {
                    in_quote = Some(c);
                }
                '#' => break,
                '/' if chars.peek() == Some(&'/') => break,
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(c),
            },
        }
    }

    if in_quote.is_some() {
        return Err("unterminated quote in command".to_string());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    Ok(tokens)
}

pub fn split_semicolons(line: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut chars = line.chars().peekable();

    while let Some(c) = chars.next() {
        match in_quote {
            Some(q) if c == q => {
                in_quote = None;
                cur.push(c);
            }
            Some(_) => cur.push(c),
            None => match c {
                '\'' | '"' => {
                    in_quote = Some(c);
                    cur.push(c);
                }
                '#' => break,
                '/' if chars.peek() == Some(&'/') => break,
                ';' => {
                    if !cur.trim().is_empty() {
                        parts.push(cur.trim().to_string());
                    }
                    cur.clear();
                }
                _ => cur.push(c),
            },
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur.trim().to_string());
    }
    parts
}

fn parse_bool(v: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean '{v}' (expected true/false)")),
    }
}

fn split_kv(tok: &str) -> Option<(&str, &str)> {
    tok.split_once('=')
}

fn parse_metrics_list(tokens: &[String]) -> Result<Vec<Metric>, String> {
    if tokens.is_empty() {
        return Err("expected at least one Metric name (e.g. PotentialEnergyKcal or rg)".into());
    }
    let mut out = Vec::with_capacity(tokens.len());
    for t in tokens {
        let m = parse_metric_name(t).ok_or_else(|| {
            format!("unknown Metric '{t}' (use `help metrics` or Tab completion)")
        })?;
        out.push(m);
    }
    Ok(out)
}

fn parse_float_list(v: &str, what: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for part in v.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        out.push(
            p.parse::<f32>()
                .map_err(|_| format!("bad {what} value '{p}'"))?,
        );
    }
    if out.is_empty() {
        return Err(format!("{what} list is empty"));
    }
    Ok(out)
}

fn parse_pme_points(v: &str) -> Result<Vec<(f32, f32)>, String> {
    let mut out = Vec::new();
    for part in v.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (spacing, alpha) = p
            .split_once(':')
            .or_else(|| p.split_once('/'))
            .or_else(|| p.split_once('@'))
            .ok_or_else(|| format!("pme point '{p}' must be spacing:alpha"))?;
        let spacing: f32 = spacing
            .parse()
            .map_err(|_| format!("bad pme spacing '{spacing}'"))?;
        let alpha: f32 = alpha
            .parse()
            .map_err(|_| format!("bad pme alpha '{alpha}'"))?;
        out.push((spacing, alpha));
    }
    if out.is_empty() {
        return Err("pme list is empty".into());
    }
    Ok(out)
}

/// `profiler <md|...> [key=value ...]` — target first, options after.
/// `profiler md` with no options uses the defaults of `tests/benchmark_md.rs`
/// (100 measured steps, 10 warm-up steps, 310 K, no sweeps).
fn parse_profiler_args(args: &[String]) -> Result<EngineCommand, String> {
    let usage = "usage: profiler <md> [steps=100] [warmup=10] [temp=310] [sweep=none|skin|pme|all] [structure=path.cif] [skin=1,2,3,4] [pme=1.25:0.22,1.0:0.26] [sweep_steps=<steps>] [pme_cache=false]";
    let mut out = ProfilerArgs::default();
    let mut target_set = false;
    for tok in args {
        if let Some((k, v)) = split_kv(tok) {
            if !target_set {
                return Err(format!(
                    "profiler expects a target name before options; {usage}"
                ));
            }
            if out.target == "dock" {
                match k.to_ascii_lowercase().as_str() {
                    "receptor" | "rec" => out.dock.receptor = v.to_string(),
                    "ligand" | "lig" => out.dock.ligand = v.to_string(),
                    "exhaustiveness" | "exh" => {
                        out.dock.exhaustiveness =
                            v.parse().map_err(|_| format!("bad exhaustiveness '{v}'"))?
                    }
                    "poses" | "num_poses" => {
                        out.dock.poses = v.parse().map_err(|_| format!("bad poses '{v}'"))?
                    }
                    "scoring" | "score" => out.dock.scoring = v.to_ascii_lowercase(),
                    "seed" => out.dock.seed = v.parse().map_err(|_| format!("bad seed '{v}'"))?,
                    "no_refine" => out.dock.no_refine = parse_bool(v)?,
                    "repeats" | "repeat" => {
                        out.dock.repeats = v.parse().map_err(|_| format!("bad repeats '{v}'"))?
                    }
                    "center" => out.dock.center = parse_vec3_f64(v, "center")?,
                    "size" => out.dock.size = parse_vec3_f64(v, "size")?,
                    other => return Err(format!("unknown profiler dock option '{other}'")),
                }
                continue;
            }
            match k.to_ascii_lowercase().as_str() {
                "steps" | "n" | "prod" => {
                    out.md.steps = v.parse().map_err(|_| format!("bad steps '{v}'"))?;
                    if out.md.steps == 0 {
                        return Err("profiler md steps must be > 0".into());
                    }
                }
                "warmup" | "warm_up" | "warm" => {
                    out.md.warmup = v.parse().map_err(|_| format!("bad warmup '{v}'"))?;
                }
                "temp" | "temp_k" | "t" => {
                    out.md.temp_k = v.parse().map_err(|_| format!("bad temp '{v}'"))?;
                }
                "sweep" | "sweeps" => {
                    let sweep = v.to_ascii_lowercase();
                    match sweep.as_str() {
                        "none" | "off" | "false" => {
                            out.md.no_sweep = true;
                            out.md.skin.clear();
                            out.md.pme.clear();
                        }
                        "skin" => {
                            out.md.no_sweep = false;
                            out.md.skin = vec![1.0, 2.0, 3.0, 4.0];
                            out.md.pme.clear();
                        }
                        "pme" => {
                            out.md.no_sweep = false;
                            out.md.pme = vec![(1.25, 0.22), (1.0, 0.26), (0.8, 0.30)];
                            out.md.skin.clear();
                        }
                        "all" | "both" | "on" | "true" => {
                            out.md.no_sweep = false;
                            out.md.skin = vec![1.0, 2.0, 3.0, 4.0];
                            out.md.pme = vec![(1.25, 0.22), (1.0, 0.26), (0.8, 0.30)];
                        }
                        "full" | "default" => {
                            out.md.no_sweep = false;
                            out.md.skin = vec![1.0, 2.0, 3.0, 4.0];
                            out.md.pme = vec![(1.25, 0.22), (1.0, 0.26), (0.8, 0.30)];
                        }
                        other => {
                            return Err(format!(
                                "unknown sweep '{other}' (none | skin | pme | all | full)"
                            ));
                        }
                    }
                }
                "structure" | "cif" | "input" => {
                    out.md.structure = Some(v.to_string());
                }
                "skin" | "skins" | "skins_a" => {
                    out.md.skin = parse_float_list(v, "skin")?;
                    out.md.no_sweep = false;
                }
                "pme" | "pme_points" => {
                    out.md.pme = parse_pme_points(v)?;
                    out.md.no_sweep = false;
                }
                "sweep_steps" | "sweep_n" => {
                    let n: usize = v.parse().map_err(|_| format!("bad sweep_steps '{v}'"))?;
                    if n == 0 {
                        return Err("profiler md sweep_steps must be > 0".into());
                    }
                    out.md.sweep_steps = Some(n);
                }
                "pme_cache" | "pme_cache_check" => {
                    out.md.pme_cache = parse_bool(v)?;
                }
                "quiet" => {
                    out.md.quiet = parse_bool(v)?;
                }
                "water_simd" | "water" => {
                    let mode = v.to_ascii_lowercase();
                    if !matches!(mode.as_str(), "auto" | "on" | "off") {
                        return Err("water_simd must be auto|on|off".into());
                    }
                    out.md.water_simd = mode;
                }
                "water_ww_accumulator" | "ww_accumulator" => {
                    let mode = v.to_ascii_lowercase();
                    if !matches!(mode.as_str(), "dense" | "sparse") {
                        return Err("water_ww_accumulator must be dense|sparse".into());
                    }
                    out.md.water_ww_accumulator = mode;
                }
                other => return Err(format!("unknown profiler md option '{other}'")),
            }
        } else if !target_set {
            let t = tok.to_ascii_lowercase();
            match t.as_str() {
                "md" | "dock" => {
                    out.target = t;
                    target_set = true;
                }
                other => {
                    return Err(format!(
                        "unknown profiler '{other}' (available: md; ppi/pmi planned)"
                    ));
                }
            }
        } else {
            return Err(format!("unexpected profiler argument '{tok}'; {usage}"));
        }
    }
    if !target_set {
        return Err(format!("profiler requires a target: md; {usage}"));
    }
    Ok(EngineCommand::Profiler(out))
}

fn parse_open_args(args: &[String], usage: &str, cmd_name: &str) -> Result<OpenArgs, String> {
    if args.is_empty() {
        return Err(usage.to_string());
    }
    let mut out = OpenArgs::default();
    let mut got_path = false;
    for tok in args {
        if let Some((k, v)) = split_kv(tok) {
            match k.to_ascii_lowercase().as_str() {
                "ph" => out.ph = v.parse().map_err(|_| format!("bad ph '{v}'"))?,
                "temp" | "temp_k" => {
                    out.temp_k = v.parse().map_err(|_| format!("bad temp '{v}'"))?
                }
                "pressure" | "pressure_bar" => {
                    out.pressure_bar = v.parse().map_err(|_| format!("bad pressure '{v}'"))?
                }
                "ionic" | "ionic_strength_m" => {
                    out.ionic_strength_m = v.parse().map_err(|_| format!("bad ionic '{v}'"))?
                }
                "box_pad" | "box_pad_a" => {
                    out.box_pad_a = v.parse().map_err(|_| format!("bad box_pad '{v}'"))?
                }
                "relax" | "relax_iters" => {
                    out.relax_iters = v.parse().map_err(|_| format!("bad relax_iters '{v}'"))?
                }
                "tolerance" => {
                    out.tolerance = v.parse().map_err(|_| format!("bad tolerance '{v}'"))?
                }
                "strict" | "strict_incomplete" => out.strict_incomplete = parse_bool(v)?,
                "forcefield" | "force_field" | "ff" => out.force_field = v.to_ascii_lowercase(),
                "water" | "water_model" => out.water_model = v.to_ascii_lowercase(),
                "repair" | "repair_sidechains" | "repair_missing_sidechains" => {
                    out.repair_missing_sidechains = match v.to_ascii_lowercase().as_str() {
                        "auto" | "true" | "yes" | "on" => true,
                        "none" | "false" | "no" | "off" => false,
                        _ => return Err(format!("bad repair mode '{v}' (use auto or none)")),
                    }
                }
                other => return Err(format!("unknown {cmd_name} option '{other}'")),
            }
        } else if !got_path {
            out.path = tok.clone();
            got_path = true;
        } else {
            return Err(format!("unexpected positional arg '{tok}' in {cmd_name}"));
        }
    }
    if out.path.is_empty() {
        return Err(usage.to_string());
    }
    Ok(out)
}

fn parse_vec3_f64(v: &str, name: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = v.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("{name} expects x,y,z (got '{v}')"));
    }
    let x: f64 = parts[0]
        .trim()
        .parse()
        .map_err(|_| format!("bad {name} x '{}'", parts[0]))?;
    let y: f64 = parts[1]
        .trim()
        .parse()
        .map_err(|_| format!("bad {name} y '{}'", parts[1]))?;
    let z: f64 = parts[2]
        .trim()
        .parse()
        .map_err(|_| format!("bad {name} z '{}'", parts[2]))?;
    Ok([x, y, z])
}

/// Tokenize an extension command using the same quoting and comment rules as built-ins.
pub fn parse_extension_tokens(line: &str) -> Result<(String, Vec<String>), String> {
    let tokens = tokenize(line)?;
    let Some((verb, args)) = tokens.split_first() else {
        return Err("empty command".into());
    };
    Ok((verb.to_ascii_lowercase(), args.to_vec()))
}

/// Parse a single SPICE Engine Command line.
pub fn parse_command(line: &str) -> Result<EngineCommand, String> {
    let tokens = tokenize(line)?;
    if tokens.is_empty() {
        return Err("empty command".to_string());
    }
    let verb = tokens[0].to_ascii_lowercase();
    let args = &tokens[1..];

    match verb.as_str() {
        "open" => Ok(EngineCommand::Open(parse_open_args(
            args,
            "usage: open <path.pdb|path.cif> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15] [repair=auto]",
            "open",
        )?)),

        "open_pdb" | "open-pdb" => Ok(EngineCommand::OpenPdb(parse_open_args(
            args,
            "usage: open_pdb <pdb_id> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15]",
            "open_pdb",
        )?)),

        "equilibrate" | "equil" => {
            let mut out = EquilArgs::default();
            for tok in args {
                let (k, v) = split_kv(tok)
                    .ok_or_else(|| format!("equilibrate expects key=value, got '{tok}'"))?;
                match k.to_ascii_lowercase().as_str() {
                    "ramp" | "ramp_steps" => {
                        out.ramp_steps = v.parse().map_err(|_| format!("bad ramp '{v}'"))?
                    }
                    "hold" | "hold_steps" => {
                        out.hold_steps = v.parse().map_err(|_| format!("bad hold '{v}'"))?
                    }
                    "t_start" | "t_start_k" => {
                        out.t_start_k = v.parse().map_err(|_| format!("bad t_start '{v}'"))?
                    }
                    "gamma" | "friction_gamma" => {
                        out.friction_gamma = v.parse().map_err(|_| format!("bad gamma '{v}'"))?
                    }
                    "k_restraint" => {
                        out.k_restraint = v.parse().map_err(|_| format!("bad k_restraint '{v}'"))?
                    }
                    "restrain_h" | "restrain_hydrogens" => out.restrain_hydrogens = parse_bool(v)?,
                    other => return Err(format!("unknown equilibrate option '{other}'")),
                }
            }
            Ok(EngineCommand::Equilibrate(out))
        }

        "repeat" | "loop" => {
            if args.len() < 2 {
                return Err("usage: repeat <count> <command>".into());
            }
            let count = args[0]
                .parse()
                .map_err(|_| format!("repeat expects integer count, got '{}'", args[0]))?;
            if count == 0 {
                return Err("repeat count must be greater than zero".into());
            }
            Ok(EngineCommand::Repeat {
                count,
                command: args[1..].join(" "),
            })
        }

        "run" => {
            if args.is_empty() {
                Ok(EngineCommand::Run { steps: None })
            } else if args.len() == 1 {
                let steps: usize = args[0]
                    .parse()
                    .map_err(|_| format!("run expects integer step count, got '{}'", args[0]))?;
                Ok(EngineCommand::Run { steps: Some(steps) })
            } else {
                Err("usage: run [steps]".into())
            }
        }

        "step" => {
            let count = if args.is_empty() {
                1
            } else if args.len() == 1 {
                args[0]
                    .parse()
                    .map_err(|_| format!("step expects integer count, got '{}'", args[0]))?
            } else {
                return Err("usage: step [n]".into());
            };
            Ok(EngineCommand::Step { count })
        }

        "pause" => Ok(EngineCommand::Pause),
        "resume" => Ok(EngineCommand::Resume),

        "reset" => {
            let what = args.first().map(|s| s.to_ascii_lowercase());
            match what.as_deref() {
                None | Some("velocities") | Some("vel") => Ok(EngineCommand::ResetVelocities),
                Some("labels") | Some("pseudo_labels") => Ok(EngineCommand::ResetLabels),
                Some(other) => Err(format!(
                    "unknown reset target '{other}' (velocities | labels)"
                )),
            }
        }

        "set" => {
            if args.len() < 2 {
                return Err("usage: set <temp|dt|gamma|pressure|integrator> <value> ...".into());
            }
            let key = args[0].to_ascii_lowercase();
            match key.as_str() {
                "temp" | "temperature" => {
                    let temp_k: f32 = args[1]
                        .parse()
                        .map_err(|_| format!("bad temp '{}'", args[1]))?;
                    let mut solute_k = None;
                    for tok in &args[2..] {
                        if let Some((k, v)) = split_kv(tok) {
                            if k.eq_ignore_ascii_case("solute")
                                || k.eq_ignore_ascii_case("solute_k")
                            {
                                solute_k =
                                    Some(v.parse().map_err(|_| format!("bad solute_k '{v}'"))?);
                            } else {
                                return Err(format!("unknown set temp option '{k}'"));
                            }
                        } else {
                            return Err(format!("unexpected arg '{tok}' in set temp"));
                        }
                    }
                    Ok(EngineCommand::SetTemp { temp_k, solute_k })
                }
                "dt" | "timestep" => {
                    let dt_ps = args[1]
                        .parse()
                        .map_err(|_| format!("bad dt '{}'", args[1]))?;
                    Ok(EngineCommand::SetTimestep { dt_ps })
                }
                "gamma" => {
                    let gamma = args[1]
                        .parse()
                        .map_err(|_| format!("bad gamma '{}'", args[1]))?;
                    Ok(EngineCommand::SetGamma { gamma })
                }
                "pressure" | "p" => {
                    let pressure_bar = args[1]
                        .parse()
                        .map_err(|_| format!("bad pressure '{}'", args[1]))?;
                    Ok(EngineCommand::SetPressure { pressure_bar })
                }
                "integrator" => Ok(EngineCommand::SetIntegrator {
                    mode: args[1].to_ascii_lowercase(),
                }),
                other => Err(format!(
                    "unknown set target '{other}' (temp | dt | gamma | pressure | integrator)"
                )),
            }
        }

        "restraint" => {
            if args.is_empty() {
                return Err("usage: restraint <add i j r0 k | clear>".into());
            }
            match args[0].to_ascii_lowercase().as_str() {
                "clear" => Ok(EngineCommand::RestraintClear),
                "add" => {
                    if args.len() != 5 {
                        return Err("usage: restraint add <atom_i> <atom_j> <r0> <k>".into());
                    }
                    let i = args[1]
                        .parse()
                        .map_err(|_| format!("bad atom_i '{}'", args[1]))?;
                    let j = args[2]
                        .parse()
                        .map_err(|_| format!("bad atom_j '{}'", args[2]))?;
                    let r0 = args[3]
                        .parse()
                        .map_err(|_| format!("bad r0 '{}'", args[3]))?;
                    let k = args[4]
                        .parse()
                        .map_err(|_| format!("bad k '{}'", args[4]))?;
                    Ok(EngineCommand::RestraintAdd { i, j, r0, k })
                }
                other => Err(format!("unknown restraint subcommand '{other}'")),
            }
        }

        "plot" => {
            if args.is_empty() {
                return Err("usage: plot <add|remove|clear|window|preset> ...".into());
            }
            match args[0].to_ascii_lowercase().as_str() {
                "add" => Ok(EngineCommand::Plot(PlotAction::Add(parse_metrics_list(
                    &args[1..],
                )?))),
                "remove" | "rm" => Ok(EngineCommand::Plot(PlotAction::Remove(parse_metrics_list(
                    &args[1..],
                )?))),
                "clear" => Ok(EngineCommand::Plot(PlotAction::Clear)),
                "window" => {
                    let w: usize = args
                        .get(1)
                        .ok_or("usage: plot window <N>")?
                        .parse()
                        .map_err(|_| "plot window expects positive integer")?;
                    Ok(EngineCommand::Plot(PlotAction::Window(w.max(10))))
                }
                "preset" => {
                    let p = args
                        .get(1)
                        .ok_or("usage: plot preset <thermo|structure|all5>")?
                        .to_ascii_lowercase();
                    Ok(EngineCommand::Plot(PlotAction::Preset(p)))
                }
                _ => {
                    // Convenience: `plot PotentialEnergyKcal Rg` acts like `plot add ...`
                    Ok(EngineCommand::Plot(PlotAction::Add(parse_metrics_list(
                        args,
                    )?)))
                }
            }
        }

        "watch" => Ok(EngineCommand::Watch(parse_metrics_list(args)?)),
        "measure" => Ok(EngineCommand::Measure(parse_metrics_list(args)?)),

        "pockets" => {
            let mut out = PocketsArgs::default();
            for tok in args {
                let (k, v) = split_kv(tok)
                    .ok_or_else(|| format!("pockets expects key=value, got '{tok}'"))?;
                match k.to_ascii_lowercase().as_str() {
                    "spacing" | "grid_spacing" => {
                        out.grid_spacing = v.parse().map_err(|_| format!("bad spacing '{v}'"))?
                    }
                    "top" | "n" => out.top = v.parse().map_err(|_| format!("bad top '{v}'"))?,
                    other => return Err(format!("unknown pockets option '{other}'")),
                }
            }
            Ok(EngineCommand::Pockets(out))
        }

        "profiler" | "profile" => parse_profiler_args(args),
        "benchmark" | "bench" => {
            let mut v = vec!["md".to_string()];
            v.extend(args.iter().cloned());
            let cmd = parse_profiler_args(&v)?;
            match cmd {
                EngineCommand::Profiler(args) => Ok(EngineCommand::Benchmark(args)),
                _ => unreachable!(),
            }
        }

        "analyze" => {
            let name = args
                .first()
                .ok_or("usage: analyze <name> [selection=...] [key=value ...]")?
                .clone();
            let mut selection = None;
            let mut arguments = Vec::new();
            for tok in &args[1..] {
                let (key, value) = split_kv(tok)
                    .ok_or_else(|| format!("analyze expects key=value, got '{tok}'"))?;
                if key.eq_ignore_ascii_case("selection") || key.eq_ignore_ascii_case("select") {
                    selection = Some(value.to_string());
                } else {
                    arguments.push((key.to_string(), value.to_string()));
                }
            }
            Ok(EngineCommand::Analyze {
                name,
                selection,
                arguments,
            })
        }

        "select" => Ok(EngineCommand::Select {
            expression: args.join(" "),
        }),

        "if" => {
            let then_at = args
                .iter()
                .position(|arg| arg.eq_ignore_ascii_case("then"))
                .ok_or("usage: if <condition> then <command>")?;
            if then_at == 0 || then_at + 1 >= args.len() {
                return Err("usage: if <condition> then <command>".into());
            }
            Ok(EngineCommand::If {
                condition: args[..then_at].join(" "),
                command: args[then_at + 1..].join(" "),
            })
        }

        "workflow" => {
            let action = args
                .first()
                .ok_or("usage: workflow <continue|stop|checkpoint|limit> [value]")?
                .to_ascii_lowercase();
            let value = args.get(1).cloned();
            if args.len() > 2 {
                return Err("usage: workflow <continue|stop|checkpoint|limit> [value]".into());
            }
            Ok(EngineCommand::Workflow { action, value })
        }

        "dock" => {
            let usage = "usage: dock <lig.pdbqt|sdf|mol2> [pocket=1 | center=x,y,z] [size=20|x,y,z] [exhaustiveness=8] [poses=9] [scoring=vina|vinardo|ad4] [seed=0] [vdw_scale=1.0] [gnina=false] [flex=false] [ifd=false] [out=poses.cif|poses.pdb] [export=dir] [score_lua=script.lua] [dump=features.jsonl]";
            if args.is_empty() {
                return Err(usage.into());
            }
            let mut out = DockArgs::default();
            let mut got_lig = false;
            for tok in args {
                if let Some((k, v)) = split_kv(tok) {
                    match k.to_ascii_lowercase().as_str() {
                        "pocket" | "pocket_index" => {
                            out.pocket_index =
                                Some(v.parse().map_err(|_| format!("bad pocket '{v}'"))?);
                        }
                        "center" => {
                            out.center = Some(parse_vec3_f64(v, "center")?);
                        }
                        "size" => {
                            if v.contains(',') {
                                out.size = Some(parse_vec3_f64(v, "size")?);
                            } else {
                                let s: f64 = v.parse().map_err(|_| format!("bad size '{v}'"))?;
                                out.size = Some([s, s, s]);
                            }
                        }
                        "exhaustiveness" | "exh" => {
                            out.exhaustiveness =
                                v.parse().map_err(|_| format!("bad exhaustiveness '{v}'"))?;
                        }
                        "poses" | "num_poses" => {
                            out.num_poses = v.parse().map_err(|_| format!("bad poses '{v}'"))?;
                        }
                        "scoring" | "score" => {
                            out.scoring = v.to_ascii_lowercase();
                        }
                        "seed" => {
                            out.seed = v.parse().map_err(|_| format!("bad seed '{v}'"))?;
                        }
                        "vdw_scale" | "soft" => {
                            out.vdw_scale =
                                v.parse().map_err(|_| format!("bad vdw_scale '{v}'"))?;
                        }
                        "gnina" => {
                            out.gnina = parse_bool(v)?;
                        }
                        "flex" => {
                            out.flex = parse_bool(v)?;
                        }
                        "ifd" => {
                            out.ifd = parse_bool(v)?;
                        }
                        "out" | "out_path" => {
                            out.out_path = Some(v.to_string());
                        }
                        "export" | "export_dir" => {
                            out.export_dir = Some(v.to_string());
                        }
                        "score_lua" | "score-lua" | "lua" => {
                            out.score_lua = Some(v.to_string());
                        }
                        "dump" | "dump_features" | "features" => {
                            out.dump_features = Some(v.to_string());
                        }
                        "pocket_volume" => {
                            out.pocket_volume =
                                v.parse().map_err(|_| format!("bad pocket_volume '{v}'"))?;
                        }
                        "pocket_druggability" | "druggability" => {
                            out.pocket_druggability = v
                                .parse()
                                .map_err(|_| format!("bad pocket_druggability '{v}'"))?;
                        }
                        other => return Err(format!("unknown dock option '{other}'")),
                    }
                } else if !got_lig {
                    out.ligand_path = tok.clone();
                    got_lig = true;
                } else {
                    return Err(format!("unexpected positional arg '{tok}' in dock"));
                }
            }
            if out.ligand_path.is_empty() {
                return Err(usage.into());
            }
            Ok(EngineCommand::Dock(out))
        }

        "dock_ppi" => {
            let usage = "usage: dock_ppi <lig.cif> [chain=A] [rotations=70000] [clusters=50] [refine=60] [zoom=200] [active=1,2,3] [rec_anm_modes=0] [max_conformers=8] [rec_anm_rmsd=1.5] [lig_anm_modes=0] [lig_anm_rmsd=1.0] [score_lua=script.lua] [dump=features.jsonl] [out=ppi.cif]";
            if args.is_empty() {
                return Err(usage.into());
            }
            let mut out = DockPpiArgs::default();
            let mut got_lig = false;
            for tok in args {
                if let Some((k, v)) = split_kv(tok) {
                    match k.to_ascii_lowercase().as_str() {
                        "chain" => out.chain = Some(v.to_string()),
                        "rotations" | "rots" => {
                            out.num_rotations =
                                v.parse().map_err(|_| format!("bad rotations '{v}'"))?;
                        }
                        "clusters" | "max_clusters" => {
                            out.max_clusters =
                                v.parse().map_err(|_| format!("bad clusters '{v}'"))?;
                        }
                        "refine" | "refine_steps" => {
                            out.refine_steps =
                                v.parse().map_err(|_| format!("bad refine '{v}'"))?;
                        }
                        "zoom" | "zoom_top_k" => {
                            out.zoom_top_k = v.parse().map_err(|_| format!("bad zoom '{v}'"))?;
                        }
                        "active" => {
                            let mut ids = Vec::new();
                            for part in v.split(',') {
                                let t = part.trim();
                                if !t.is_empty() {
                                    ids.push(
                                        t.parse::<usize>()
                                            .map_err(|_| format!("bad residue '{t}'"))?,
                                    );
                                }
                            }
                            out.active_rec_residues = ids;
                        }
                        "out" | "out_path" => out.out_path = Some(v.to_string()),
                        "export" | "export_dir" => out.export_dir = Some(v.to_string()),
                        "rec_anm_modes" | "rec_modes" => {
                            out.rec_anm_modes =
                                v.parse().map_err(|_| format!("bad rec_anm_modes '{v}'"))?;
                        }
                        "max_conformers" | "conformers" => {
                            out.max_conformers =
                                v.parse().map_err(|_| format!("bad max_conformers '{v}'"))?;
                        }
                        "rec_anm_rmsd" | "rec_rmsd" => {
                            out.rec_anm_rmsd =
                                v.parse().map_err(|_| format!("bad rec_anm_rmsd '{v}'"))?;
                        }
                        "lig_anm_modes" | "lig_modes" => {
                            out.lig_anm_modes =
                                v.parse().map_err(|_| format!("bad lig_anm_modes '{v}'"))?;
                        }
                        "lig_anm_rmsd" | "lig_rmsd" => {
                            out.lig_anm_rmsd =
                                v.parse().map_err(|_| format!("bad lig_anm_rmsd '{v}'"))?;
                        }
                        "adaptive_sampling" | "adaptive_fft" => {
                            out.adaptive_sampling = parse_bool(v)?;
                        }
                        "score_lua" | "score-lua" | "lua" => out.score_lua = Some(v.to_string()),
                        "dump" | "dump_features" | "features" => {
                            out.dump_features = Some(v.to_string())
                        }
                        "auto_route" => {
                            out.auto_route = parse_bool(v)?;
                        }
                        other => return Err(format!("unknown dock_ppi option '{other}'")),
                    }
                } else if !got_lig {
                    out.ligand_path = tok.clone();
                    got_lig = true;
                } else {
                    return Err(format!("unexpected positional arg '{tok}' in dock_ppi"));
                }
            }
            if out.ligand_path.is_empty() {
                return Err(usage.into());
            }
            Ok(EngineCommand::DockPpi(out))
        }

        "fep" | "alchemical" => {
            let mut out = FepArgs::default();
            for tok in args {
                if let Some((k, v)) = tok.split_once('=') {
                    match k.to_ascii_lowercase().as_str() {
                        "mode" => out.mode = v.to_ascii_lowercase(),
                        "mol" | "mol_idx" => {
                            out.mol_idx =
                                v.parse().map_err(|_| format!("invalid mol '{v}' in fep"))?;
                        }
                        "windows" | "n" => {
                            out.windows = v
                                .parse()
                                .map_err(|_| format!("invalid windows '{v}' in fep"))?;
                        }
                        "lambdas" => {
                            let mut lams = Vec::new();
                            for item in v.split(',') {
                                let val: f64 = item
                                    .trim()
                                    .parse()
                                    .map_err(|_| format!("invalid lambda '{item}' in fep"))?;
                                lams.push(val);
                            }
                            out.lambdas = Some(lams);
                        }
                        "equil" | "equil_steps" => {
                            out.equil_steps = v
                                .parse()
                                .map_err(|_| format!("invalid equil '{v}' in fep"))?;
                        }
                        "prod" | "prod_steps" => {
                            out.prod_steps = v
                                .parse()
                                .map_err(|_| format!("invalid prod '{v}' in fep"))?;
                        }
                        "interval" | "sample_interval" => {
                            out.sample_interval = v
                                .parse()
                                .map_err(|_| format!("invalid interval '{v}' in fep"))?;
                        }
                        "temp" | "temp_k" => {
                            out.temp_k = v
                                .parse()
                                .map_err(|_| format!("invalid temp '{v}' in fep"))?;
                        }
                        other => return Err(format!("unknown fep option '{other}'")),
                    }
                } else {
                    return Err(format!("unexpected positional arg '{tok}' in fep"));
                }
            }
            Ok(EngineCommand::Fep(out))
        }

        "boresch" => {
            let usage = "usage: boresch <auto [mol=0] | set r1,r2,r3,l1,l2,l3 | status | clear> [kr=10] [kang=10] [lambda=1.0] [temp=298.15]";
            if args.is_empty() {
                return Err(usage.into());
            }
            let sub = args[0].to_ascii_lowercase();
            let mut mol_idx = 0usize;
            let mut k_r = 10.0f64;
            let mut k_ang = 10.0f64;
            let mut lambda = 1.0f64;
            let mut temp_k = 298.15f64;
            let mut anchors_opt: Option<[usize; 6]> = None;

            for tok in &args[1..] {
                if let Some((k, v)) = tok.split_once('=') {
                    match k.to_ascii_lowercase().as_str() {
                        "mol" | "mol_idx" => {
                            mol_idx = v
                                .parse()
                                .map_err(|_| format!("invalid mol '{v}' in boresch"))?;
                        }
                        "kr" | "k_r" => {
                            k_r = v
                                .parse()
                                .map_err(|_| format!("invalid kr '{v}' in boresch"))?;
                        }
                        "kang" | "k_ang" => {
                            k_ang = v
                                .parse()
                                .map_err(|_| format!("invalid kang '{v}' in boresch"))?;
                        }
                        "lambda" | "rlam" => {
                            lambda = v
                                .parse()
                                .map_err(|_| format!("invalid lambda '{v}' in boresch"))?;
                        }
                        "temp" | "temp_k" => {
                            temp_k = v
                                .parse()
                                .map_err(|_| format!("invalid temp '{v}' in boresch"))?;
                        }
                        "anchors" => {
                            let parts: Vec<usize> = v
                                .split(',')
                                .map(|s| s.trim().parse::<usize>())
                                .collect::<Result<Vec<_>, _>>()
                                .map_err(|_| format!("invalid anchors '{v}' in boresch"))?;
                            if parts.len() != 6 {
                                return Err(
                                    "boresch anchors must have 6 comma-separated atom indices"
                                        .into(),
                                );
                            }
                            anchors_opt =
                                Some([parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]]);
                        }
                        other => return Err(format!("unknown boresch option '{other}'")),
                    }
                } else if sub == "set" && anchors_opt.is_none() {
                    let parts: Vec<usize> = tok
                        .split(',')
                        .map(|s| s.trim().parse::<usize>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| format!("invalid anchors '{tok}' in boresch set"))?;
                    if parts.len() != 6 {
                        return Err(
                            "boresch set requires 6 comma-separated atom indices r1,r2,r3,l1,l2,l3"
                                .into(),
                        );
                    }
                    anchors_opt =
                        Some([parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]]);
                } else {
                    return Err(format!("unexpected positional arg '{tok}' in boresch"));
                }
            }

            match sub.as_str() {
                "auto" => Ok(EngineCommand::Boresch(BoreschAction::Auto {
                    mol_idx,
                    k_r,
                    k_ang,
                    lambda,
                    temp_k,
                })),
                "set" => {
                    let anchors = anchors_opt.ok_or_else(|| usage.to_string())?;
                    Ok(EngineCommand::Boresch(BoreschAction::Set {
                        anchors,
                        k_r,
                        k_ang,
                        lambda,
                        temp_k,
                    }))
                }
                "status" => Ok(EngineCommand::Boresch(BoreschAction::Status { temp_k })),
                "clear" => Ok(EngineCommand::Boresch(BoreschAction::Clear)),
                _ => Err(usage.into()),
            }
        }

        "ppi_router" => {
            if args.is_empty() || args[0].eq_ignore_ascii_case("show") {
                return Ok(EngineCommand::PpiRouter(PpiRouterAction::Show));
            }
            if args[0].eq_ignore_ascii_case("reset") {
                return Ok(EngineCommand::PpiRouter(PpiRouterAction::Reset));
            }
            let slice = if args[0].eq_ignore_ascii_case("set") {
                &args[1..]
            } else {
                args
            };
            let mut pairs = Vec::new();
            for tok in slice {
                let (k, v) = tok
                    .split_once('=')
                    .ok_or_else(|| format!("expected key=value in ppi_router, got '{tok}'"))?;
                let val: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid float '{v}' for '{k}' in ppi_router"))?;
                pairs.push((k.to_ascii_lowercase(), val));
            }
            if pairs.is_empty() {
                return Err("usage: ppi_router <show | reset | set key=val ...>".into());
            }
            Ok(EngineCommand::PpiRouter(PpiRouterAction::Set(pairs)))
        }

        "traj" => {
            if args.is_empty() {
                return Err("usage: traj <on|off|flush|clear> [options]".into());
            }
            match args[0].to_ascii_lowercase().as_str() {
                "off" => Ok(EngineCommand::TrajOff),
                "flush" => Ok(EngineCommand::TrajFlush),
                "clear" => Ok(EngineCommand::TrajClear),
                "on" => {
                    let mut cfg = TrajOnArgs::default();
                    for tok in &args[1..] {
                        let (k, v) = split_kv(tok)
                            .ok_or_else(|| format!("traj on expects key=value, got '{tok}'"))?;
                        match k.to_ascii_lowercase().as_str() {
                            "memory" | "memory_every" => {
                                cfg.memory_every =
                                    Some(v.parse().map_err(|_| format!("bad memory '{v}'"))?)
                            }
                            "dcd" | "dcd_every" => {
                                cfg.dcd_every =
                                    Some(v.parse().map_err(|_| format!("bad dcd '{v}'"))?)
                            }
                            "trr" | "trr_every" => {
                                cfg.trr_every =
                                    Some(v.parse().map_err(|_| format!("bad trr '{v}'"))?)
                            }
                            "xtc" | "xtc_every" => {
                                cfg.xtc_every =
                                    Some(v.parse().map_err(|_| format!("bad xtc '{v}'"))?)
                            }
                            "out" | "out_dir" => cfg.out_dir = Some(v.to_string()),
                            "prefix" | "file_prefix" => cfg.file_prefix = Some(v.to_string()),
                            "flush" | "flush_interval" => {
                                cfg.flush_interval =
                                    Some(v.parse().map_err(|_| format!("bad flush '{v}'"))?)
                            }
                            "water" | "include_water" => cfg.include_water = parse_bool(v)?,
                            other => return Err(format!("unknown traj on option '{other}'")),
                        }
                    }
                    if cfg.memory_every.is_none()
                        && cfg.dcd_every.is_none()
                        && cfg.trr_every.is_none()
                        && cfg.xtc_every.is_none()
                    {
                        cfg.memory_every = Some(10);
                    }
                    Ok(EngineCommand::TrajOn(cfg))
                }
                other => Err(format!("unknown traj subcommand '{other}'")),
            }
        }

        "save" => {
            if args.len() < 2 {
                return Err(
                    "usage: save <traj|frame|state> <path> [format=dcd|xtc|trr|pdb] [water=true]"
                        .into(),
                );
            }
            let kind = args[0].to_ascii_lowercase();
            let path = args[1].clone();
            if matches!(kind.as_str(), "state" | "ckpt" | "checkpoint") {
                if args.len() > 2 {
                    return Err("usage: save state <path.ckpt>".into());
                }
                return Ok(EngineCommand::SaveState { path });
            }
            let mut format = if kind == "frame" {
                TrajectoryFormat::Pdb
            } else {
                TrajectoryFormat::Dcd
            };
            let mut include_water = true;
            for tok in &args[2..] {
                let (k, v) =
                    split_kv(tok).ok_or_else(|| format!("save expects key=value, got '{tok}'"))?;
                match k.to_ascii_lowercase().as_str() {
                    "format" | "fmt" => {
                        format = parse_format_name(v)
                            .ok_or_else(|| format!("unknown format '{v}' (dcd|xtc|trr|pdb)"))?;
                    }
                    "water" | "include_water" => include_water = parse_bool(v)?,
                    other => return Err(format!("unknown save option '{other}'")),
                }
            }
            match kind.as_str() {
                "traj" | "trajectory" => Ok(EngineCommand::SaveTraj {
                    path,
                    format,
                    include_water,
                }),
                "frame" => Ok(EngineCommand::SaveFrame {
                    path,
                    format,
                    include_water,
                }),
                other => Err(format!(
                    "unknown save target '{other}' (traj | frame | state)"
                )),
            }
        }

        "load" => {
            if args.len() == 2
                && matches!(
                    args[0].to_ascii_lowercase().as_str(),
                    "state" | "ckpt" | "checkpoint"
                )
            {
                Ok(EngineCommand::LoadState {
                    path: args[1].clone(),
                })
            } else if args.len() == 1
                && !matches!(
                    args[0].to_ascii_lowercase().as_str(),
                    "state" | "ckpt" | "checkpoint"
                )
            {
                Ok(EngineCommand::LoadState {
                    path: args[0].clone(),
                })
            } else {
                Err("usage: load state <path.ckpt>".into())
            }
        }

        "restore" => {
            let path = args.first().ok_or("usage: restore <path.ckpt>")?.clone();
            Ok(EngineCommand::LoadState { path })
        }

        "let" => {
            if args.is_empty() {
                return Err("usage: let <name> <value> (or let name=value)".into());
            }
            let (name, value) = if args.len() == 1 {
                let (k, v) =
                    split_kv(&args[0]).ok_or("usage: let <name> <value> (or let name=value)")?;
                (k.to_string(), v.to_string())
            } else if let Some((k, v)) = split_kv(&args[0]) {
                let mut val = v.to_string();
                if !args[1..].is_empty() {
                    if !val.is_empty() {
                        val.push(' ');
                    }
                    val.push_str(&args[1..].join(" "));
                }
                (k.to_string(), val)
            } else {
                (args[0].clone(), args[1..].join(" "))
            };
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(format!(
                    "invalid variable name '{name}' (use ASCII letters, digits, or _)"
                ));
            }
            Ok(EngineCommand::Let { name, value })
        }

        "vars" | "env" => Ok(EngineCommand::Vars),

        "status" | "info" => Ok(EngineCommand::Status),

        "script" | "source" => {
            let path = args.first().ok_or("usage: script <path.secs>")?.clone();
            Ok(EngineCommand::Script { path })
        }

        "help" | "?" => Ok(EngineCommand::Help {
            topic: args.first().cloned(),
        }),

        "quit" | "exit" | "q" => Ok(EngineCommand::Quit),

        other => Err(format!(
            "unknown command '{other}' (type `help` for commands)"
        )),
    }
}

/// Parse a `.secs` (SPICE Engine Command Script) text into `(line_number, EngineCommand)` pairs.
pub fn parse_secs(script: &str) -> Result<Vec<(usize, EngineCommand)>, String> {
    let mut cmds = Vec::new();
    for (idx, raw_line) in script.lines().enumerate() {
        let line_no = idx + 1;
        for part in split_semicolons(raw_line) {
            let cmd = parse_command(&part).map_err(|e| format!("line {line_no}: {e}"))?;
            cmds.push((line_no, cmd));
        }
    }
    Ok(cmds)
}

/// Autocomplete helper for TUI / Web / GUI command bars.
/// Returns candidate completions for the token currently being typed.
pub fn complete_command(prefix: &str) -> Vec<String> {
    let schema = super::builtin_command_schema();
    let trimmed_start = prefix.trim_start();
    let ends_with_space = prefix.ends_with(char::is_whitespace);
    let parts: Vec<&str> = trimmed_start.split_whitespace().collect();

    let verbs = schema.verbs();

    if parts.is_empty() || (parts.len() == 1 && !ends_with_space) {
        let p = parts.first().copied().unwrap_or("").to_ascii_lowercase();
        return verbs
            .iter()
            .filter(|v| v.to_ascii_lowercase().starts_with(&p))
            .cloned()
            .collect();
    }

    let verb = parts[0].to_ascii_lowercase();
    let current = if ends_with_space {
        ""
    } else {
        parts.last().copied().unwrap_or("")
    };
    let cur_low = current.to_ascii_lowercase();

    let candidates: Vec<String> = match verb.as_str() {
        "open" | "open_pdb" | "open-pdb" => [
            "ph=",
            "temp=",
            "pressure=",
            "ionic=",
            "box_pad=",
            "relax=",
            "tolerance=",
            "strict=false",
            "repair=auto",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "plot"
            if (parts.len() == 1 && ends_with_space) || (parts.len() == 2 && !ends_with_space) =>
        {
            ["add", "remove", "clear", "window", "preset"]
                .iter()
                .map(|s| (*s).to_string())
                .chain(
                    METRIC_CATALOG
                        .iter()
                        .map(|(_, name, _)| (*name).to_string()),
                )
                .collect()
        }
        "plot"
            if parts
                .get(1)
                .is_some_and(|s| s.eq_ignore_ascii_case("preset")) =>
        {
            ["thermo", "structure", "all5"]
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        }
        "plot" | "watch" | "measure" => METRIC_CATALOG
            .iter()
            .map(|(_, name, _)| (*name).to_string())
            .collect(),
        "set"
            if (parts.len() == 1 && ends_with_space) || (parts.len() == 2 && !ends_with_space) =>
        {
            ["temp", "dt", "gamma", "pressure", "integrator"]
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        }
        "set"
            if parts
                .get(1)
                .is_some_and(|s| s.eq_ignore_ascii_case("integrator")) =>
        {
            ["langevin_middle", "langevin_strong", "nve"]
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        }
        "traj"
            if (parts.len() == 1 && ends_with_space) || (parts.len() == 2 && !ends_with_space) =>
        {
            ["on", "off", "flush", "clear"]
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        }
        "traj" => [
            "memory=",
            "xtc=",
            "dcd=",
            "trr=",
            "out=",
            "prefix=",
            "flush=",
            "water=false",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "save"
            if (parts.len() == 1 && ends_with_space) || (parts.len() == 2 && !ends_with_space) =>
        {
            ["traj", "frame", "state"]
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        }
        "load"
            if (parts.len() == 1 && ends_with_space) || (parts.len() == 2 && !ends_with_space) =>
        {
            ["state"].iter().map(|s| (*s).to_string()).collect()
        }
        "save" => [
            "format=dcd",
            "format=xtc",
            "format=trr",
            "format=pdb",
            "water=false",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "reset" => ["velocities", "labels"]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        "restraint" => ["add", "clear"].iter().map(|s| (*s).to_string()).collect(),
        "pockets" => ["spacing=", "top="]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        "profiler" | "profile"
            if (parts.len() == 1 && ends_with_space) || (parts.len() == 2 && !ends_with_space) =>
        {
            ["md"].iter().map(|s| (*s).to_string()).collect()
        }
        "profiler" | "profile" => [
            "steps=",
            "warmup=",
            "temp=",
            "sweep=none",
            "sweep=skin",
            "sweep=pme",
            "sweep=all",
            "structure=",
            "skin=",
            "pme=",
            "sweep_steps=",
            "pme_cache=true",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "dock" => [
            "pocket=",
            "center=",
            "size=",
            "exhaustiveness=",
            "poses=",
            "scoring=vina",
            "scoring=vinardo",
            "scoring=ad4",
            "seed=",
            "vdw_scale=",
            "gnina=true",
            "flex=true",
            "ifd=true",
            "out=",
            "export=",
            "score_lua=",
            "dump=",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "dock_ppi" => [
            "chain=",
            "rotations=",
            "clusters=",
            "refine=",
            "zoom=",
            "active=",
            "auto_route=true",
            "out=",
            "export=",
            "rec_anm_modes=",
            "max_conformers=",
            "rec_anm_rmsd=",
            "lig_anm_modes=",
            "lig_anm_rmsd=",
            "adaptive_sampling=true",
            "score_lua=",
            "dump=",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "ppi_router" => [
            "show",
            "reset",
            "set",
            "cv_local=",
            "cv_global=",
            "cv_local_thresh=",
            "cv_global_thresh=",
            "pocket_thresh=",
            "elec_thresh=",
            "hydro_thresh=",
            "sasa_bal=",
            "sasa_elec=",
            "sasa_hydro=",
            "cap_bal=",
            "cap_elec=",
            "cap_hydro=",
            "elec_fft_scale=",
            "hydro_pairwise_scale=",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "fep" | "alchemical" => [
            "mode=decouple",
            "mode=restraint",
            "mol=",
            "windows=",
            "lambdas=",
            "equil=",
            "prod=",
            "interval=",
            "temp=",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "help" => [
            "metrics",
            "simulation",
            "analysis",
            "scripting",
            "plugins",
            "profiler",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        "repeat" | "loop" => Vec::new(),
        "boresch" => [
            "auto", "set", "status", "clear", "mol=", "kr=", "kang=", "lambda=", "temp=",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        _ => Vec::new(),
    };

    candidates
        .into_iter()
        .filter(|c| c.to_ascii_lowercase().starts_with(&cur_low))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TrajectoryFormat;
    use crate::command::{
        DockArgs, DockPpiArgs, EngineCommand, PlotAction, PocketsArgs, ProfilerArgs, TrajOnArgs,
    };

    #[test]
    fn parses_open_repair_modes() {
        let EngineCommand::Open(auto) = parse_command("open model.pdb repair=auto").unwrap() else {
            panic!("expected open");
        };
        assert!(auto.repair_missing_sidechains);
        let EngineCommand::Open(none) = parse_command("open model.cif repair=none").unwrap() else {
            panic!("expected open");
        };
        assert!(!none.repair_missing_sidechains);
        assert!(parse_command("open model.pdb repair=bad").is_err());
    }

    #[test]
    fn parses_profiler_md_command() {
        assert_eq!(
            parse_command("profiler md").unwrap(),
            EngineCommand::Profiler(ProfilerArgs::default())
        );
        // `profile` is accepted as an alias.
        assert_eq!(
            parse_command("profile md steps=5").unwrap(),
            EngineCommand::Profiler(ProfilerArgs {
                md: crate::profiler::MdProfilerArgs {
                    steps: 5,
                    ..Default::default()
                },
                ..Default::default()
            })
        );
        let EngineCommand::Profiler(args) =
            parse_command(
                "profiler md steps=200 warmup=5 temp=300 sweep=all structure=model.cif skin=1.5,3 pme=1.0:0.26,0.8:0.30 sweep_steps=7 pme_cache=true",
            )
            .unwrap()
        else {
            panic!("expected profiler");
        };
        assert_eq!(args.target, "md");
        assert_eq!(args.md.steps, 200);
        assert_eq!(args.md.warmup, 5);
        assert_eq!(args.md.temp_k, 300.0);
        assert!(!args.md.no_sweep);
        assert_eq!(args.md.structure.as_deref(), Some("model.cif"));
        assert_eq!(args.md.skin, vec![1.5, 3.0]);
        assert_eq!(args.md.pme, vec![(1.0, 0.26), (0.8, 0.30)]);
        assert_eq!(args.md.sweep_steps, Some(7));
        assert!(args.md.pme_cache);

        // `sweep=skin` clears the PME points and vice versa; bare `sweep=all`
        // keeps both default point sets.
        let EngineCommand::Profiler(skin_only) = parse_command("profiler md sweep=skin").unwrap()
        else {
            panic!("expected profiler");
        };
        assert!(!skin_only.md.no_sweep);
        assert!(skin_only.md.pme.is_empty());
        assert!(!skin_only.md.skin.is_empty());
        let EngineCommand::Profiler(all) = parse_command("profiler md sweep=all").unwrap() else {
            panic!("expected profiler");
        };
        assert!(!all.md.no_sweep);
        assert!(!all.md.skin.is_empty());
        assert!(!all.md.pme.is_empty());

        assert!(parse_command("profiler").is_err());
        assert_eq!(
            parse_command("profiler md").unwrap(),
            EngineCommand::Profiler(ProfilerArgs::default())
        );
        assert!(parse_command("profiler md steps=0").is_err());
        assert!(parse_command("profiler md sweep=bogus").is_err());
        assert!(parse_command("profiler md bogus=1").is_err());
        assert!(parse_command("profiler md pme=1.0").is_err());
        let err = parse_command("profiler ppi").unwrap_err();
        assert!(err.contains("available: md"), "{err}");

        let p = complete_command("pro");
        assert!(p.contains(&"profiler".to_string()));
        assert!(complete_command("profiler ").contains(&"md".to_string()));
        let opts = complete_command("profiler md ");
        assert!(opts.contains(&"steps=".to_string()));
        assert!(opts.contains(&"sweep=all".to_string()));
        assert!(complete_command("profiler md ste").contains(&"steps=".to_string()));
    }

    #[test]
    fn parses_chimerax_style_commands_and_aliases() {
        assert_eq!(
            parse_command("plot add u rg tsol").unwrap(),
            EngineCommand::Plot(PlotAction::Add(vec![
                Metric::PotentialEnergyKcal,
                Metric::RadiusOfGyration,
                Metric::SoluteTemperatureK,
            ]))
        );
        assert_eq!(
            parse_command("traj on xtc=50 out=./trajs prefix=prod water=false").unwrap(),
            EngineCommand::TrajOn(TrajOnArgs {
                xtc_every: Some(50),
                out_dir: Some("./trajs".into()),
                file_prefix: Some("prod".into()),
                include_water: false,
                ..Default::default()
            })
        );
        assert_eq!(
            parse_command("save frame out/snap.pdb format=pdb water=false").unwrap(),
            EngineCommand::SaveFrame {
                path: "out/snap.pdb".into(),
                format: TrajectoryFormat::Pdb,
                include_water: false,
            }
        );
        assert_eq!(
            parse_command("save state run1.ckpt").unwrap(),
            EngineCommand::SaveState {
                path: "run1.ckpt".into()
            }
        );
        assert_eq!(
            parse_command("load state run1.ckpt").unwrap(),
            EngineCommand::LoadState {
                path: "run1.ckpt".into()
            }
        );
        assert_eq!(
            parse_command("restore run1.ckpt").unwrap(),
            EngineCommand::LoadState {
                path: "run1.ckpt".into()
            }
        );
        assert_eq!(
            parse_command("let steps 500").unwrap(),
            EngineCommand::Let {
                name: "steps".into(),
                value: "500".into()
            }
        );
        assert_eq!(
            parse_command("repeat 3 step 10").unwrap(),
            EngineCommand::Repeat {
                count: 3,
                command: "step 10".into()
            }
        );
        assert_eq!(parse_command("vars").unwrap(), EngineCommand::Vars);
        assert_eq!(parse_command("status").unwrap(), EngineCommand::Status);
    }

    #[test]
    fn expands_interpreter_variables() {
        let mut vars = BTreeMap::new();
        vars.insert("steps".into(), "250".into());
        vars.insert("out".into(), "run1.ckpt".into());
        assert_eq!(expand_vars("run $steps", &vars), "run 250");
        assert_eq!(
            expand_vars("save state ${out}", &vars),
            "save state run1.ckpt"
        );
        assert_eq!(expand_vars("let msg '$steps'", &vars), "let msg '$steps'");
    }

    #[test]
    fn parses_secs_script_with_comments_and_semicolons() {
        let script = r#"
            # Equilibrate and run
            equilibrate ramp=100 hold=50
            set temp 310 solute=310; plot preset thermo
            run 200 // short production
            save frame snap.pdb
        "#;
        let cmds = parse_secs(script).unwrap();
        assert_eq!(cmds.len(), 5);
    }

    #[test]
    fn completion_suggests_verbs_and_metrics() {
        assert!(complete_command("pl").contains(&"plot".to_string()));
        assert!(
            complete_command("plot add Potential").contains(&"PotentialEnergyKcal".to_string())
        );
        assert!(complete_command("save traj out.dcd ").contains(&"format=dcd".to_string()));
        assert!(complete_command("save st").contains(&"state".to_string()));
        assert!(complete_command("lo").contains(&"load".to_string()));
        assert!(complete_command("po").contains(&"pockets".to_string()));
        assert!(complete_command("do").contains(&"dock".to_string()));
        assert!(complete_command("dock lig.sdf ").contains(&"pocket=".to_string()));
    }

    #[test]
    fn parses_pockets_and_dock_commands() {
        assert_eq!(
            parse_command("pockets").unwrap(),
            EngineCommand::Pockets(PocketsArgs::default())
        );
        assert_eq!(
            parse_command("pockets spacing=0.8 top=3").unwrap(),
            EngineCommand::Pockets(PocketsArgs {
                grid_spacing: 0.8,
                top: 3,
            })
        );
        assert_eq!(
            parse_command(
                "dock ligands/ibuprofen.sdf pocket=1 size=22 exhaustiveness=12 poses=5 scoring=vinardo seed=42 out=poses.pdb"
            )
            .unwrap(),
            EngineCommand::Dock(DockArgs {
                ligand_path: "ligands/ibuprofen.sdf".into(),
                pocket_index: Some(1),
                center: None,
                size: Some([22.0, 22.0, 22.0]),
                exhaustiveness: 12,
                num_poses: 5,
                scoring: "vinardo".into(),
                seed: 42,
                out_path: Some("poses.pdb".into()),
                ..Default::default()
            })
        );
        assert_eq!(
            parse_command("dock lig.pdbqt center=1.5,-2.0,3.25 size=18,20,24 scoring=ad4").unwrap(),
            EngineCommand::Dock(DockArgs {
                ligand_path: "lig.pdbqt".into(),
                pocket_index: None,
                center: Some([1.5, -2.0, 3.25]),
                size: Some([18.0, 20.0, 24.0]),
                scoring: "ad4".into(),
                ..Default::default()
            })
        );
        assert_eq!(
            parse_command(
                "dock lig.sdf pocket=1 gnina=true flex=true vdw_scale=0.7 export=out_dir"
            )
            .unwrap(),
            EngineCommand::Dock(DockArgs {
                ligand_path: "lig.sdf".into(),
                pocket_index: Some(1),
                vdw_scale: 0.7,
                gnina: true,
                flex: true,
                export_dir: Some("out_dir".into()),
                ..Default::default()
            })
        );
        assert_eq!(
            parse_command("dock lig.sdf score_lua=custom.lua dump=features.jsonl pocket_volume=900 pocket_druggability=0.8").unwrap(),
            EngineCommand::Dock(DockArgs {
                ligand_path: "lig.sdf".into(),
                score_lua: Some("custom.lua".into()),
                dump_features: Some("features.jsonl".into()),
                pocket_volume: 900.0,
                pocket_druggability: 0.8,
                ..Default::default()
            })
        );
        assert_eq!(
            parse_command("dock_ppi lig.cif chain=D rotations=10000 clusters=30 active=12,15 rec_anm_modes=3 max_conformers=4 rec_anm_rmsd=1.8 lig_anm_modes=2 lig_anm_rmsd=1.2 out=ppi.cif export=ppi_dir score_lua=ppi.lua dump=ppi.jsonl").unwrap(),
            EngineCommand::DockPpi(DockPpiArgs {
                ligand_path: "lig.cif".into(),
                chain: Some("D".into()),
                num_rotations: 10000,
                max_clusters: 30,
                active_rec_residues: vec![12, 15],
                out_path: Some("ppi.cif".into()),
                export_dir: Some("ppi_dir".into()),
                score_lua: Some("ppi.lua".into()),
                dump_features: Some("ppi.jsonl".into()),
                rec_anm_modes: 3,
                max_conformers: 4,
                rec_anm_rmsd: 1.8,
                lig_anm_modes: 2,
                lig_anm_rmsd: 1.2,
                ..Default::default()
            })
        );
        assert_eq!(
            parse_command("fep mode=restraint mol=1 lambdas=0.0,0.5,1.0 equil=100 prod=300")
                .unwrap(),
            EngineCommand::Fep(FepArgs {
                mode: "restraint".into(),
                mol_idx: 1,
                lambdas: Some(vec![0.0, 0.5, 1.0]),
                equil_steps: 100,
                prod_steps: 300,
                ..Default::default()
            })
        );
        assert_eq!(
            parse_command("boresch set 0,1,2,10,11,12 kr=12.0 kang=8.0 lambda=0.5").unwrap(),
            EngineCommand::Boresch(BoreschAction::Set {
                anchors: [0, 1, 2, 10, 11, 12],
                k_r: 12.0,
                k_ang: 8.0,
                lambda: 0.5,
                temp_k: 298.15,
            })
        );
        assert!(complete_command("bo").contains(&"boresch".to_string()));
        assert!(complete_command("boresch ").contains(&"auto".to_string()));
        assert!(complete_command("fep ").contains(&"mode=restraint".to_string()));
        assert!(complete_command("dock_ppi lig.cif ").contains(&"export=".to_string()));
        assert!(complete_command("ppi_").contains(&"ppi_router".to_string()));
        assert!(complete_command("ppi_router ").contains(&"cv_global=".to_string()));
        assert_eq!(
            parse_command("ppi_router set cv_global=22.0 sasa_elec=0.0008").unwrap(),
            EngineCommand::PpiRouter(PpiRouterAction::Set(vec![
                ("cv_global".into(), 22.0),
                ("sasa_elec".into(), 0.0008),
            ]))
        );
    }
}
