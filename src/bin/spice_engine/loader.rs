use super::worker::{EngineStatus, UiSnapshot};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use na_seq::Element;

use spice_engine::builder::BuildOptions;
use spice_engine::command::{CommandSession, OpenArgs, format_metric_line, metric_canonical_name};
use spice_engine::engine::SpiceEngine;
use spice_engine::engine::md_core::ComputationDevice;
use spice_engine::env::EnvParams;
use spice_engine::forcefield::parameters::FfParamSet;
use spice_engine::metrics::{Metric, MetricsData};
use spice_engine::structure::{
    AtomInput, StructureInput, build_from_input, one_letter_from_resname,
};

pub(super) fn mmcif_to_input(mm: &bio_files::MmCif) -> Result<StructureInput, String> {
    let mut input = StructureInput::default();
    let mut atom_chain = HashMap::new();
    for chain in &mm.chains {
        for &atom_sn in &chain.atom_sns {
            atom_chain.insert(atom_sn, chain.id.clone());
        }
    }
    for r in &mm.residues {
        if matches!(r.res_type, bio_files::ResidueType::Water) {
            continue;
        }
        let res_name = match &r.res_type {
            bio_files::ResidueType::AminoAcid(aa) => {
                aa.to_str(na_seq::AaIdent::ThreeLetters).to_string()
            }
            _ => continue,
        };
        for sn in &r.atom_sns {
            let Some(a) = mm.atoms.iter().find(|a| &a.serial_number == sn) else {
                continue;
            };
            input.push(AtomInput {
                chain_id: r
                    .atom_sns
                    .iter()
                    .find_map(|sn| atom_chain.get(sn).cloned())
                    .unwrap_or_else(|| "A".to_string()),
                res_seq: r.serial_number as i32,
                res_name: res_name.clone(),
                atom_name: a
                    .type_in_res
                    .as_ref()
                    .map(|t| t.to_string())
                    .or_else(|| a.type_in_res_general.clone())
                    .unwrap_or_default(),
                element: a.element,
                x: a.posit.x as f32,
                y: a.posit.y as f32,
                z: a.posit.z as f32,
                occupancy: a.occupancy.unwrap_or(1.0),
            });
        }
    }
    if input.atoms.is_empty() {
        return Err("no amino-acid residues found in mmCIF".to_string());
    }
    Ok(input)
}

pub(super) fn load_mmcif_to_input(path: &Path) -> Result<StructureInput, String> {
    let mm = bio_files::MmCif::load(path).map_err(|e| format!("mmcif load error: {e}"))?;
    mmcif_to_input(&mm)
}

fn pdb_element(atom_name: &str, field: &str) -> Element {
    let symbol = field.trim();
    if !symbol.is_empty() {
        if let Ok(e) = Element::from_letter(symbol) {
            return e;
        }
    }
    let name = atom_name.trim_start_matches(|c: char| c.is_ascii_digit());
    let symbol = name.chars().take(2).collect::<String>();
    Element::from_letter(&symbol[..1.min(symbol.len())]).unwrap_or(Element::Other)
}

pub(super) fn load_pdb_to_input(path: &Path) -> Result<StructureInput, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("PDB read error: {e}"))?;
    let mut input = StructureInput::default();
    let mut selected: HashMap<(String, i32, char, String), (f32, char, AtomInput)> = HashMap::new();
    let mut model = 0usize;
    for line in text.lines() {
        if line.starts_with("MODEL") {
            model += 1;
            if model > 1 {
                break;
            }
            continue;
        }
        if line.starts_with("ENDMDL") {
            if model > 0 {
                break;
            }
            continue;
        }
        if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
            continue;
        }
        if line.len() < 54 {
            continue;
        }
        let atom_name = line[12..16].trim().to_string();
        let alt = line.as_bytes().get(16).copied().unwrap_or(b' ') as char;
        let res_name = line[17..20].trim().to_ascii_uppercase();
        if one_letter_from_resname(&res_name).is_none() {
            continue;
        }
        let chain = line[21..22].to_string();
        let res_seq: i32 = line[22..26].trim().parse().unwrap_or(0);
        let insertion = line.as_bytes().get(26).copied().unwrap_or(b' ') as char;
        let insertion_code = match insertion {
            ' ' | '\0' => 0,
            c if c.is_ascii_uppercase() => (c as i32) - ('A' as i32) + 1,
            c if c.is_ascii_lowercase() => (c as i32) - ('a' as i32) + 1,
            _ => 99,
        };
        let key_seq = res_seq.saturating_mul(100) + insertion_code;
        let occupancy: f32 = line
            .get(54..60)
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(1.0);
        let element = pdb_element(&atom_name, line.get(76..78).unwrap_or(""));
        let x: f32 = line[30..38].trim().parse().unwrap_or(0.0);
        let y: f32 = line[38..46].trim().parse().unwrap_or(0.0);
        let z: f32 = line[46..54].trim().parse().unwrap_or(0.0);
        let atom = AtomInput {
            chain_id: chain.clone(),
            res_seq: key_seq,
            res_name,
            atom_name,
            element,
            x,
            y,
            z,
            occupancy,
        };
        let key = (chain, key_seq, insertion, atom.atom_name.clone());
        let alt_rank = |c: char| match c {
            ' ' => 3,
            'A' => 2,
            '1' => 1,
            _ => 0,
        };
        if selected.get(&key).is_none_or(|(old_occ, old_alt, _)| {
            occupancy > *old_occ || (occupancy == *old_occ && alt_rank(alt) > alt_rank(*old_alt))
        }) {
            selected.insert(key, (occupancy, alt, atom));
        }
    }
    let mut atoms: Vec<_> = selected.into_values().map(|(_, _, atom)| atom).collect();
    atoms.sort_by(|a, b| {
        a.chain_id
            .cmp(&b.chain_id)
            .then(a.res_seq.cmp(&b.res_seq))
            .then(a.atom_name.cmp(&b.atom_name))
    });
    input.atoms = atoms;
    if input.atoms.is_empty() {
        return Err("no standard amino-acid ATOM records found in PDB".to_string());
    }
    Ok(input)
}

#[cfg(feature = "network")]
pub(super) fn load_rcsb_to_input(pdb_id: &str) -> Result<StructureInput, String> {
    let mm = bio_files::MmCif::load_rcsb(pdb_id)
        .map_err(|e| format!("RCSB PDB '{pdb_id}' download/parse error: {e}"))?;
    mmcif_to_input(&mm)
}

#[cfg(not(feature = "network"))]
pub(super) fn load_rcsb_to_input(_pdb_id: &str) -> Result<StructureInput, String> {
    Err("open_pdb requires the `network` feature to be enabled".to_string())
}

pub(super) fn build_engine_from_input(
    param_set: &FfParamSet,
    input: &StructureInput,
    args: &OpenArgs,
) -> Result<SpiceEngine, String> {
    let env = EnvParams::new_raw(
        args.ph,
        args.temp_k,
        args.pressure_bar,
        args.ionic_strength_m,
    );
    let mut opts = BuildOptions::default();
    opts.env = env;
    opts.relax_iters = Some(args.relax_iters);
    opts.energy_minimization_tolerance = args.tolerance;
    opts.strict_incomplete_residues = args.strict_incomplete;
    opts.repair_missing_sidechains = args.repair_missing_sidechains;
    opts.force_field = match args.force_field.as_str() {
        "amber19" | "amber" => spice_engine::forcefield::ForceFieldSelection::Amber19,
        "charmm36m" | "charmm" => spice_engine::forcefield::ForceFieldSelection::Charmm36m,
        "martini3" | "martini" => spice_engine::forcefield::ForceFieldSelection::Martini3,
        other => return Err(format!("unknown force field '{other}'")),
    };
    opts.water_model = match args.water_model.as_str() {
        "opc" => spice_engine::engine::md_core::WaterModel::Opc,
        "tip3p" => spice_engine::engine::md_core::WaterModel::Tip3p,
        "tip4p" => spice_engine::engine::md_core::WaterModel::Tip4p,
        "spce" | "spc/e" => spice_engine::engine::md_core::WaterModel::Spce,
        other => return Err(format!("unknown water model '{other}'")),
    };
    if args.box_pad_a > 0.0 {
        opts.box_padding_angstrom = args.box_pad_a;
    }
    build_from_input(&ComputationDevice::Cpu, param_set, input, &opts)
}

pub(super) fn build_engine_from_open(
    param_set: &FfParamSet,
    args: &OpenArgs,
) -> Result<SpiceEngine, String> {
    let path = Path::new(&args.path);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let input = match ext.as_str() {
        "pdb" | "ent" => load_pdb_to_input(path)?,
        "cif" | "mmcif" => load_mmcif_to_input(path)?,
        _ => {
            return Err(format!(
                "unsupported structure format '.{ext}' (expected .pdb, .ent, .cif, or .mmcif)"
            ));
        }
    };
    build_engine_from_input(param_set, &input, args)
}

pub(super) fn extract_metric_scalar(m: Metric, d: &MetricsData) -> Option<f64> {
    match m {
        Metric::M1 => d.m1,
        Metric::M2 => d.m2,
        Metric::M3 => d.m3,
        Metric::M4 => d.m4,
        Metric::M5 => d.m5,
        Metric::StabilityMargin => d.stability_margin,
        Metric::PotentialEnergyKcal => d.potential_energy_kcal,
        Metric::PotentialEnergyKj => d.potential_energy_kj,
        Metric::KineticEnergyKcal => d.kinetic_energy_kcal,
        Metric::TotalEnergyKcal => d.total_energy_kcal,
        Metric::PotentialEnergyBondedKcal => d.potential_energy_bonded_kcal,
        Metric::PotentialEnergyNonbondedKcal => d.potential_energy_nonbonded_kcal,
        Metric::DhDl => d.dh_dl,
        Metric::TemperatureK => d.temperature_k,
        Metric::SoluteTemperatureK => d.solute_temperature_k,
        Metric::WaterTemperatureK => d.water_temperature_k,
        Metric::PressureBar => d.pressure_bar,
        Metric::BoxVolume => d.box_volume.map(f64::from),
        Metric::Density => d.density,
        Metric::NetChargeE => d.net_charge_e.map(f64::from),
        Metric::EffectiveIonicStrengthM => d.effective_ionic_strength_m.map(f64::from),
        Metric::RadiusOfGyration => d.radius_of_gyration,
        Metric::RefRadiusOfGyration => d.ref_radius_of_gyration,
        Metric::SecondaryStructureRefCount => d.secondary_structure_ref_count.map(|v| v as f64),
        Metric::SecondaryStructureKeptCount => d.secondary_structure_kept_count.map(|v| v as f64),
        Metric::SurfaceChargedResidueCount => d.surface_charged_residue_count.map(|v| v as f64),
        Metric::RmsfCa => d.rmsf_ca,
        Metric::TotalSasa => d.total_sasa,
        Metric::HydrogenBondCount => d.hydrogen_bond_count.map(|v| v as f64),
        Metric::Pockets => d
            .pockets
            .as_ref()
            .and_then(|v| v.first())
            .map(|p| f64::from(p.volume)),
        Metric::StepCount => d.step_count.map(|v| v as f64),
        Metric::TimePs => d.time_ps,
        Metric::LastClampedCount => d.last_clamped_count.map(|v| v as f64),
        Metric::LastClampedMag => d.last_clamped_mag.map(f64::from),
        _ => None,
    }
}

pub(super) fn make_snapshot(
    engine: Option<&SpiceEngine>,
    session: &CommandSession,
    structure_name: &str,
    running: bool,
    crashed: Option<String>,
    include_points: bool,
) -> UiSnapshot {
    let Some(eng) = engine else {
        return UiSnapshot {
            loaded: false,
            structure_name: structure_name.to_string(),
            n_atoms: 0,
            n_residues: 0,
            step_count: 0,
            time_ps: 0.0,
            running: false,
            engine_status: match &crashed {
                Some(err) => EngineStatus::Crashed(err.clone()),
                None => EngineStatus::Idle,
            },
            traj_enabled: false,
            snapshot_count: 0,
            crashed,
            plot_metrics: session.plot_metrics.clone(),
            watch_values: Vec::new(),
            new_points: Vec::new(),
            plot_window: session.plot_window,
        };
    };

    let subscribed = session.subscribed_metrics();
    let data = eng.read_metrics(&subscribed, Some(&session.metrics_options));
    let mut watch_values = Vec::with_capacity(session.watch_metrics.len());
    for &m in &session.watch_metrics {
        let formatted = format_metric_line(m, &data);
        if let Some((k, v)) = formatted.split_once(": ") {
            watch_values.push((k.to_string(), v.to_string()));
        } else {
            watch_values.push((metric_canonical_name(m).to_string(), formatted));
        }
    }

    let mut new_points = Vec::new();
    if include_points {
        let x = eng.state.time;
        for &m in &session.plot_metrics {
            if let Some(y) = extract_metric_scalar(m, &data) {
                if y.is_finite() {
                    new_points.push((m, x, y));
                }
            }
        }
    }

    let engine_status = if let Some(ref err) = crashed {
        EngineStatus::Crashed(err.clone())
    } else if running {
        EngineStatus::Running
    } else {
        EngineStatus::Paused
    };

    UiSnapshot {
        loaded: true,
        structure_name: structure_name.to_string(),
        n_atoms: eng.state.atoms.len(),
        n_residues: eng.topology.residues.len(),
        step_count: eng.state.step_count,
        time_ps: eng.state.time,
        running,
        engine_status,
        traj_enabled: eng.is_trajectory_enabled(),
        snapshot_count: eng.snapshot_count(),
        crashed,
        plot_metrics: session.plot_metrics.clone(),
        watch_values,
        new_points,
        plot_window: session.plot_window,
    }
}
