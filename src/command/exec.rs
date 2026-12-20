use std::collections::HashSet;
use std::path::PathBuf;

use crate::engine::{SpiceEngine, TrajectoryConfig};
use crate::equilibrate::{EquilConfig, equilibrate};
use crate::metrics::{Metric, MetricsData};

use super::alchemical::{execute_boresch, execute_fep};
use super::dock::{execute_dock, execute_dock_ppi};
use super::parse::{
    METRIC_CATALOG, expand_vars, metric_canonical_name, parse_command, split_semicolons,
};
use super::{CommandReport, CommandSession, EngineCommand, PlotAction};

impl CommandSession {
    /// All metrics currently needed for UI updates (`plot_metrics ∪ watch_metrics`).
    pub fn subscribed_metrics(&self) -> Vec<Metric> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for &m in self.plot_metrics.iter().chain(self.watch_metrics.iter()) {
            if seen.insert(m) {
                out.push(m);
            }
        }
        out
    }

    pub(super) fn report_with_logs(
        &self,
        engine: &SpiceEngine,
        logs: Vec<String>,
    ) -> CommandReport {
        CommandReport {
            logs,
            metrics: None,
            plot_metrics: self.plot_metrics.clone(),
            watch_metrics: self.watch_metrics.clone(),
            plot_window: self.plot_window,
            steps_executed: 0,
            traj_enabled: engine.is_trajectory_enabled(),
            paused: None,
            should_quit: false,
            open_request: None,
            open_pdb_request: None,
            script_request: None,
            load_state_request: None,
            dock_poses: None,
        }
    }

    /// Execute a parsed `EngineCommand` against `engine`.
    pub fn execute(
        &mut self,
        engine: &mut SpiceEngine,
        cmd: &EngineCommand,
    ) -> Result<CommandReport, String> {
        match cmd {
            EngineCommand::Open(args) => {
                let mut r =
                    self.report_with_logs(engine, vec![format!("open requested: {}", args.path)]);
                r.open_request = Some(args.clone());
                Ok(r)
            }
            EngineCommand::OpenPdb(args) => {
                let mut r = self
                    .report_with_logs(engine, vec![format!("open_pdb requested: {}", args.path)]);
                r.open_pdb_request = Some(args.clone());
                Ok(r)
            }
            EngineCommand::Script { path } => {
                let mut r =
                    self.report_with_logs(engine, vec![format!("script requested: {path}")]);
                r.script_request = Some(path.clone());
                Ok(r)
            }
            EngineCommand::Equilibrate(args) => {
                let cfg = EquilConfig {
                    ramp_steps: args.ramp_steps,
                    t_start_k: args.t_start_k,
                    k_restraint: args.k_restraint,
                    hold_steps: args.hold_steps,
                    restrain_hydrogens: args.restrain_hydrogens,
                    friction_gamma: args.friction_gamma,
                };
                equilibrate(engine, &cfg)?;
                Ok(self.report_with_logs(
                    engine,
                    vec![format!(
                        "equilibrated: ramp={} hold={} T_start={}K gamma={}",
                        args.ramp_steps, args.hold_steps, args.t_start_k, args.friction_gamma
                    )],
                ))
            }
            EngineCommand::Run { steps: Some(n) } | EngineCommand::Step { count: n } => {
                let mut executed = 0usize;
                let mut crash_msg = None;
                for _ in 0..*n {
                    let sr = engine.step(None);
                    executed += 1;
                    if sr.crashed {
                        crash_msg = sr.crash_reason.or_else(|| Some("crashed".into()));
                        break;
                    }
                }
                let mut logs = vec![format!(
                    "ran {executed} step(s) (step={}, t={:.3} ps, U={:.2} kcal/mol)",
                    engine.state.step_count, engine.state.time, engine.state.potential_energy
                )];
                if let Some(reason) = crash_msg {
                    logs.push(format!("WARNING: simulation stopped early: {reason}"));
                }
                let mut r = self.report_with_logs(engine, logs);
                r.steps_executed = executed;
                Ok(r)
            }
            EngineCommand::Run { steps: None } | EngineCommand::Resume => {
                let mut r = self.report_with_logs(engine, vec!["simulation resumed".into()]);
                r.paused = Some(false);
                Ok(r)
            }
            EngineCommand::Pause => {
                let mut r = self.report_with_logs(engine, vec!["simulation paused".into()]);
                r.paused = Some(true);
                Ok(r)
            }
            EngineCommand::ResetVelocities => {
                engine.reset_velocities();
                Ok(self.report_with_logs(engine, vec!["velocities reset to zero".into()]))
            }
            EngineCommand::ResetLabels => {
                engine.reset_pseudo_labels();
                Ok(self.report_with_logs(engine, vec!["pseudo-label accumulator reset".into()]))
            }
            EngineCommand::SetTemp { temp_k, solute_k } => {
                engine.set_temperature(*temp_k);
                engine.set_solute_temperature(*solute_k);
                let msg = match solute_k {
                    Some(sk) => format!("temperature set: bath={temp_k} K, solute={sk} K"),
                    None => format!("temperature set: bath={temp_k} K"),
                };
                Ok(self.report_with_logs(engine, vec![msg]))
            }
            EngineCommand::SetTimestep { dt_ps } => {
                engine.dt_ps = *dt_ps;
                Ok(self.report_with_logs(engine, vec![format!("timestep set: dt={dt_ps} ps")]))
            }
            EngineCommand::SetGamma { gamma } => {
                engine.set_langevin_gamma(*gamma);
                Ok(self.report_with_logs(engine, vec![format!("langevin gamma set: {gamma}")]))
            }
            EngineCommand::SetPressure { pressure_bar } => {
                if *pressure_bar > 0.0 {
                    let mut cfg = crate::engine::md_core::BarostatCfg::default();
                    cfg.pressure_target = *pressure_bar;
                    engine.state.cfg.barostat_cfg = Some(cfg);
                    Ok(self.report_with_logs(
                        engine,
                        vec![format!("barostat enabled: P={pressure_bar} bar")],
                    ))
                } else {
                    engine.state.cfg.barostat_cfg = None;
                    Ok(self.report_with_logs(engine, vec!["barostat disabled (NVT)".into()]))
                }
            }
            EngineCommand::SetIntegrator { mode } => {
                let integrator = match mode.as_str() {
                    "langevin_middle" => {
                        crate::engine::md_core::Integrator::LangevinMiddle { gamma: 0.5 }
                    }
                    "langevin_strong" => {
                        crate::engine::md_core::Integrator::LangevinMiddle { gamma: 10.0 }
                    }
                    "nve" => {
                        crate::engine::md_core::Integrator::VerletVelocity { thermostat: None }
                    }
                    other => {
                        return Err(format!(
                            "unknown integrator '{other}' (langevin_middle | langevin_strong | nve)"
                        ));
                    }
                };
                engine.state.cfg.integrator = integrator;
                Ok(self.report_with_logs(engine, vec![format!("integrator set: {mode}")]))
            }
            EngineCommand::RestraintAdd { i, j, r0, k } => {
                engine.add_distance_restraint(*i, *j, *r0, *k);
                Ok(self.report_with_logs(
                    engine,
                    vec![format!("added restraint ({i}, {j}) r0={r0} Å k={k}")],
                ))
            }
            EngineCommand::RestraintClear => {
                engine.clear_distance_restraints();
                Ok(self.report_with_logs(engine, vec!["cleared all distance restraints".into()]))
            }
            EngineCommand::Plot(action) => {
                let msg = match action {
                    PlotAction::Add(list) => {
                        for &m in list {
                            if !self.plot_metrics.contains(&m) {
                                self.plot_metrics.push(m);
                            }
                        }
                        format!(
                            "plot metrics: {}",
                            self.plot_metrics
                                .iter()
                                .map(|m| metric_canonical_name(*m))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    }
                    PlotAction::Remove(list) => {
                        self.plot_metrics.retain(|m| !list.contains(m));
                        format!("removed {} metric(s) from plot", list.len())
                    }
                    PlotAction::Clear => {
                        self.plot_metrics.clear();
                        "cleared plot".to_string()
                    }
                    PlotAction::Window(w) => {
                        self.plot_window = *w;
                        format!("plot window set to {w} samples")
                    }
                    PlotAction::Preset(p) => match p.as_str() {
                        "thermo" => {
                            self.plot_metrics = vec![
                                Metric::PotentialEnergyKcal,
                                Metric::SoluteTemperatureK,
                                Metric::WaterTemperatureK,
                            ];
                            "plot preset: thermo".to_string()
                        }
                        "structure" => {
                            self.plot_metrics = vec![
                                Metric::RadiusOfGyration,
                                Metric::HydrogenBondCount,
                                Metric::RmsfCa,
                            ];
                            "plot preset: structure".to_string()
                        }
                        "all5" => {
                            self.plot_metrics =
                                vec![Metric::M1, Metric::M2, Metric::M3, Metric::M4, Metric::M5];
                            "plot preset: all5 (M1..M5)".to_string()
                        }
                        other => {
                            return Err(format!(
                                "unknown plot preset '{other}' (thermo | structure | all5)"
                            ));
                        }
                    },
                };
                Ok(self.report_with_logs(engine, vec![msg]))
            }
            EngineCommand::Watch(list) => {
                self.watch_metrics = list.clone();
                let names: Vec<_> = list.iter().map(|m| metric_canonical_name(*m)).collect();
                Ok(self
                    .report_with_logs(engine, vec![format!("watch panel: {}", names.join(", "))]))
            }
            EngineCommand::Measure(list) => {
                let data = engine.read_metrics(list, Some(&self.metrics_options));
                let mut logs = Vec::new();
                for &m in list {
                    logs.push(format_metric_line(m, &data));
                }
                let mut r = self.report_with_logs(engine, logs);
                r.metrics = Some(data);
                Ok(r)
            }
            EngineCommand::Pockets(args) => {
                let pockets = crate::pocket::calculate_engine_pockets(engine, args.grid_spacing);
                let mut logs = Vec::new();
                if pockets.is_empty() {
                    logs.push("no binding pockets detected".into());
                } else {
                    let show_n = pockets.len().min(args.top.max(1));
                    logs.push(format!(
                        "detected {} pocket(s) (showing top {show_n}, spacing={:.2} Å):",
                        pockets.len(),
                        args.grid_spacing
                    ));
                    for (idx, p) in pockets.iter().take(show_n).enumerate() {
                        logs.push(format!(
                            "  #{} (id={}) vol={:.1} Å³ drug={:.2} center=[{:.2}, {:.2}, {:.2}] res={}",
                            idx + 1,
                            p.id,
                            p.volume,
                            p.druggability,
                            p.center[0],
                            p.center[1],
                            p.center[2],
                            p.surface_residues.len()
                        ));
                    }
                }
                let mut data = MetricsData::default();
                data.pockets = Some(pockets);
                let mut r = self.report_with_logs(engine, logs);
                r.metrics = Some(data);
                Ok(r)
            }
            EngineCommand::Dock(args) => execute_dock(self, engine, args),
            EngineCommand::DockPpi(args) => execute_dock_ppi(self, engine, args),
            EngineCommand::Fep(args) => {
                let logs = execute_fep(engine, args)?;
                Ok(self.report_with_logs(engine, logs))
            }
            EngineCommand::Boresch(action) => {
                let logs = execute_boresch(engine, action)?;
                Ok(self.report_with_logs(engine, logs))
            }
            EngineCommand::PpiRouter(action) => {
                let logs = execute_ppi_router(self, action)?;
                Ok(self.report_with_logs(engine, logs))
            }
            EngineCommand::TrajOn(args) => {
                let cfg = TrajectoryConfig {
                    memory_every: args.memory_every,
                    dcd_every: args.dcd_every,
                    trr_every: args.trr_every,
                    xtc_every: args.xtc_every,
                    velocities_every: None,
                    forces_every: None,
                    energy_every: None,
                    out_dir: args.out_dir.as_ref().map(PathBuf::from),
                    file_prefix: args.file_prefix.clone(),
                    flush_interval: args.flush_interval,
                    include_water: args.include_water,
                };
                engine.enable_trajectory(cfg);
                Ok(self.report_with_logs(
                    engine,
                    vec![format!(
                        "trajectory enabled (memory={:?}, dcd={:?}, trr={:?}, xtc={:?}, water={})",
                        args.memory_every,
                        args.dcd_every,
                        args.trr_every,
                        args.xtc_every,
                        args.include_water
                    )],
                ))
            }
            EngineCommand::TrajOff => {
                engine.disable_trajectory();
                Ok(self.report_with_logs(engine, vec!["trajectory recording disabled".into()]))
            }
            EngineCommand::TrajFlush => {
                #[cfg(target_arch = "wasm32")]
                return Err("traj flush (disk I/O) is not available on wasm32".into());
                #[cfg(not(target_arch = "wasm32"))]
                {
                    engine.flush_trajectory();
                    Ok(self
                        .report_with_logs(engine, vec!["flushed trajectory queues to disk".into()]))
                }
            }
            EngineCommand::TrajClear => {
                engine.clear_snapshots();
                Ok(self.report_with_logs(engine, vec!["cleared snapshots and queues".into()]))
            }
            EngineCommand::SaveTraj {
                path,
                format,
                include_water,
            } => {
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (path, format, include_water);
                    return Err("save traj (disk I/O) is not available on wasm32".into());
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let n = engine
                        .save_trajectory(path, *format, *include_water)
                        .map_err(|e| e.to_string())?;
                    Ok(self.report_with_logs(
                        engine,
                        vec![format!("saved {n} frames to {path} ({format:?})")],
                    ))
                }
            }
            EngineCommand::SaveFrame {
                path,
                format,
                include_water,
            } => {
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (path, format, include_water);
                    return Err("save frame (disk I/O) is not available on wasm32".into());
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    engine
                        .save_frame(path, *format, *include_water)
                        .map_err(|e| e.to_string())?;
                    Ok(self.report_with_logs(
                        engine,
                        vec![format!("saved current frame to {path} ({format:?})")],
                    ))
                }
            }
            EngineCommand::SaveState { path } => {
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = path;
                    return Err("save state (disk I/O) is not available on wasm32".into());
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    crate::checkpoint::save_checkpoint(path, engine, Some(self))?;
                    Ok(self.report_with_logs(
                        engine,
                        vec![format!(
                            "saved state checkpoint to {path} (step={}, t={:.3} ps)",
                            engine.state.step_count, engine.state.time
                        )],
                    ))
                }
            }
            EngineCommand::LoadState { path } => {
                let mut r =
                    self.report_with_logs(engine, vec![format!("load state requested: {path}")]);
                r.load_state_request = Some(path.clone());
                Ok(r)
            }
            EngineCommand::Let { name, value } => {
                self.vars.insert(name.clone(), value.clone());
                Ok(self.report_with_logs(engine, vec![format!("let {name} = {value}")]))
            }
            EngineCommand::Vars => {
                let logs = if self.vars.is_empty() {
                    vec!["(no variables set)".into()]
                } else {
                    self.vars
                        .iter()
                        .map(|(k, v)| format!("{k} = {v}"))
                        .collect()
                };
                Ok(self.report_with_logs(engine, logs))
            }
            EngineCommand::Status => {
                let s = &engine.state;
                let ext = s.cell.extent;
                let logs = vec![
                    format!(
                        "step={} t={:.3} ps dt={:.4} ps U={:.2} kcal/mol T_kin={:.2} K",
                        s.step_count,
                        s.time,
                        engine.dt_ps,
                        s.potential_energy,
                        s.last_temperature_k
                    ),
                    format!(
                        "atoms={} waters={} residues={} box=[{:.2}, {:.2}, {:.2}] Å",
                        s.atoms.len(),
                        s.water.len(),
                        engine.topology.residues.len(),
                        ext.x,
                        ext.y,
                        ext.z
                    ),
                    format!(
                        "traj={} snapshots={} restraints={} vars={}",
                        if engine.is_trajectory_enabled() {
                            "on"
                        } else {
                            "off"
                        },
                        engine.snapshot_count(),
                        s.distance_restraints.len(),
                        self.vars.len()
                    ),
                ];
                Ok(self.report_with_logs(engine, logs))
            }
            EngineCommand::Help { topic } => {
                let logs = help_lines(topic.as_deref());
                Ok(self.report_with_logs(engine, logs))
            }
            EngineCommand::Quit => {
                let mut r = self.report_with_logs(engine, vec!["exiting...".into()]);
                r.should_quit = true;
                Ok(r)
            }
        }
    }

    /// Parse and execute a single command line (expanding `$var` / `${var}`).
    pub fn execute_line(
        &mut self,
        engine: &mut SpiceEngine,
        line: &str,
    ) -> Result<CommandReport, String> {
        let expanded = expand_vars(line, &self.vars);
        let cmd = parse_command(&expanded)?;
        self.execute(engine, &cmd)
    }

    /// Parse and execute a `.secs` script string (expanding `$var` / `${var}` per line).
    pub fn execute_secs(
        &mut self,
        engine: &mut SpiceEngine,
        script: &str,
    ) -> Result<Vec<CommandReport>, String> {
        let mut reports = Vec::new();
        for (idx, raw_line) in script.lines().enumerate() {
            let line_no = idx + 1;
            for part in split_semicolons(raw_line) {
                let expanded = expand_vars(&part, &self.vars);
                let cmd = parse_command(&expanded).map_err(|e| format!("line {line_no}: {e}"))?;
                let r = self
                    .execute(engine, &cmd)
                    .map_err(|e| format!("line {line_no}: {e}"))?;
                let quit = r.should_quit;
                reports.push(r);
                if quit {
                    return Ok(reports);
                }
            }
        }
        Ok(reports)
    }

    /// Read and execute a `.secs` script file from disk (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn execute_secs_file(
        &mut self,
        engine: &mut SpiceEngine,
        path: impl AsRef<std::path::Path>,
    ) -> Result<Vec<CommandReport>, String> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read '{}': {e}", path.as_ref().display()))?;
        self.execute_secs(engine, &text)
    }
}

pub fn format_metric_line(m: Metric, d: &MetricsData) -> String {
    let name = metric_canonical_name(m);
    let val = match m {
        Metric::M1 => d.m1.map(|v| format!("{v:.4}")),
        Metric::M2 => d.m2.map(|v| format!("{v:.4}")),
        Metric::M3 => d.m3.map(|v| format!("{v:.4}")),
        Metric::M4 => d.m4.map(|v| format!("{v:.4}")),
        Metric::M5 => d.m5.map(|v| format!("{v:.4}")),
        Metric::StabilityMargin => d.stability_margin.map(|v| format!("{v:.4}")),
        Metric::PotentialEnergyKcal => d.potential_energy_kcal.map(|v| format!("{v:.2} kcal/mol")),
        Metric::PotentialEnergyKj => d.potential_energy_kj.map(|v| format!("{v:.2} kJ/mol")),
        Metric::KineticEnergyKcal => d.kinetic_energy_kcal.map(|v| format!("{v:.2} kcal/mol")),
        Metric::TotalEnergyKcal => d.total_energy_kcal.map(|v| format!("{v:.2} kcal/mol")),
        Metric::PotentialEnergyBondedKcal => d
            .potential_energy_bonded_kcal
            .map(|v| format!("{v:.2} kcal/mol")),
        Metric::PotentialEnergyNonbondedKcal => d
            .potential_energy_nonbonded_kcal
            .map(|v| format!("{v:.2} kcal/mol")),
        Metric::PotentialEnergyBetweenMolsKcal => d
            .potential_energy_between_mols_kcal
            .as_ref()
            .map(|v| format!("{} pair terms", v.len())),
        Metric::UHistoryKcal => d
            .u_history_kcal
            .as_ref()
            .map(|v| format!("{} samples", v.len())),
        Metric::DhDl => d.dh_dl.map(|v| format!("{v:.4}")),
        Metric::TemperatureK => d.temperature_k.map(|v| format!("{v:.2} K")),
        Metric::SoluteTemperatureK => d.solute_temperature_k.map(|v| format!("{v:.2} K")),
        Metric::WaterTemperatureK => d.water_temperature_k.map(|v| format!("{v:.2} K")),
        Metric::PressureBar => d.pressure_bar.map(|v| format!("{v:.1} bar")),
        Metric::VirialComponents => d
            .virial_components
            .map(|(b, s, l, c)| format!("bonded={b:.1} short={s:.1} long={l:.1} constr={c:.1}")),
        Metric::BoxExtent => d
            .box_extent
            .map(|e| format!("[{:.2}, {:.2}, {:.2}] Å", e[0], e[1], e[2])),
        Metric::BoxVolume => d.box_volume.map(|v| format!("{v:.1} Å³")),
        Metric::Density => d.density.map(|v| format!("{v:.4} amu/Å³")),
        Metric::NetChargeE => d.net_charge_e.map(|v| format!("{v:+.2} e")),
        Metric::EffectiveIonicStrengthM => {
            d.effective_ionic_strength_m.map(|v| format!("{v:.4} M"))
        }
        Metric::RadiusOfGyration => d.radius_of_gyration.map(|v| format!("{v:.3} Å")),
        Metric::RefRadiusOfGyration => d.ref_radius_of_gyration.map(|v| format!("{v:.3} Å")),
        Metric::SecondaryStructureRefCount => {
            d.secondary_structure_ref_count.map(|v| format!("{v}"))
        }
        Metric::SecondaryStructureKeptCount => {
            d.secondary_structure_kept_count.map(|v| format!("{v}"))
        }
        Metric::SurfaceChargedResidueCount => {
            d.surface_charged_residue_count.map(|v| format!("{v}"))
        }
        Metric::RmsfCa => d.rmsf_ca.map(|v| format!("{v:.3} Å")),
        Metric::PerResidueRmsfCa => d
            .per_residue_rmsf_ca
            .as_ref()
            .map(|v| format!("len={}", v.len())),
        Metric::TimeAveragedCa => d
            .time_averaged_ca
            .as_ref()
            .map(|v| format!("len={}", v.len())),
        Metric::CoordsCa => d.coords_ca.as_ref().map(|v| format!("len={}", v.len())),
        Metric::CoordsAll => d.coords_all.as_ref().map(|v| format!("len={}", v.len())),
        Metric::VelocitiesAll => d
            .velocities_all
            .as_ref()
            .map(|v| format!("len={}", v.len())),
        Metric::ForcesAll => d.forces_all.as_ref().map(|v| format!("len={}", v.len())),
        Metric::PerResidueMaxForce => d
            .per_residue_max_force
            .as_ref()
            .map(|v| format!("len={}", v.len())),
        Metric::WaterCoords => d.water_coords.as_ref().map(|v| format!("len={}", v.len())),
        Metric::WaterVelocities => d
            .water_velocities
            .as_ref()
            .map(|v| format!("len={}", v.len())),
        Metric::AtomSasa => d.atom_sasa.as_ref().map(|v| format!("len={}", v.len())),
        Metric::TotalSasa => d.total_sasa.map(|v| format!("{v:.2} Å²")),
        Metric::HydrogenBonds => d
            .hydrogen_bonds
            .as_ref()
            .map(|v| format!("{} H-bonds", v.len())),
        Metric::HydrogenBondCount => d.hydrogen_bond_count.map(|v| format!("{v}")),
        Metric::Pockets => d.pockets.as_ref().map(|v| {
            if v.is_empty() {
                "0 pockets".into()
            } else {
                format!(
                    "{} pocket(s), top vol={:.1} Å³ druggability={:.2}",
                    v.len(),
                    v[0].volume,
                    v[0].druggability
                )
            }
        }),
        Metric::StepCount => d.step_count.map(|v| format!("{v}")),
        Metric::TimePs => d.time_ps.map(|v| format!("{v:.3} ps")),
        Metric::LastClampedCount => d.last_clamped_count.map(|v| format!("{v}")),
        Metric::LastClampedMag => d.last_clamped_mag.map(|v| format!("{v:.2}")),
    };
    format!("{name}: {}", val.unwrap_or_else(|| "N/A".into()))
}

fn help_lines(topic: Option<&str>) -> Vec<String> {
    if let Some(t) = topic {
        if t.eq_ignore_ascii_case("metrics") {
            let mut out = vec!["Available Metric entities (or short aliases):".to_string()];
            for &(_, name, aliases) in METRIC_CATALOG {
                out.push(format!("  {name:<30} aliases: {}", aliases.join(", ")));
            }
            return out;
        }
    }
    vec![
        "SPICE Engine Commands (.secs):".into(),
        "  open <cif> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15]".into(),
        "  open_pdb <pdb_id> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15]".into(),
        "  equilibrate [ramp=300] [hold=100] [t_start=100] [gamma=10]".into(),
        "  run [steps] | step [n] | pause | resume | reset [velocities|labels]".into(),
        "  set <temp|dt|gamma|pressure|integrator> <val> [solute=K]".into(),
        "  restraint <add i j r0 k | clear>".into(),
        "  plot <add|remove|clear|window|preset> <Metric...|N|thermo|structure|all5>".into(),
        "  watch <Metric...> | measure <Metric...>".into(),
        "  pockets [spacing=1.0] [top=5]".into(),
        "  dock <lig.pdbqt|sdf|mol2> [pocket=1 | center=x,y,z] [size=20|x,y,z] [exhaustiveness=8] [poses=9] [scoring=vina|vinardo|ad4] [seed=0] [vdw_scale=1.0] [gnina=false] [flex=false] [ifd=false] [score_lua=script.lua] [dump=features.jsonl] [out=poses.cif|poses.pdb] [export=dir]".into(),
        "  dock_ppi <lig.cif> [chain=A] [rotations=70000] [clusters=50] [refine=60] [zoom=200] [active=1,2,3] [auto_route=true] [rec_anm_modes=0] [max_conformers=8] [rec_anm_rmsd=1.5] [lig_anm_modes=0] [lig_anm_rmsd=1.0] [adaptive_sampling=true] [score_lua=script.lua] [dump=features.jsonl] [out=ppi.cif] [export=dir]".into(),
        "  ppi_router <show | reset | set key=val ...>".into(),
        "  fep [mode=decouple|restraint] [mol=0] [windows=12] [lambdas=0,0.5,1] [equil=200] [prod=500] [interval=10] [temp=298.15]".into(),
        "  boresch <auto [mol=0] | set r1,r2,r3,l1,l2,l3 | status | clear> [kr=10] [kang=10] [lambda=1.0] [temp=298.15]".into(),
        "  traj <on [memory=10] [xtc=50] [dcd=50] [out=dir] [prefix=name] [water=false] | off | flush | clear>".into(),
        "  save <traj|frame|state> <path> [format=dcd|xtc|trr|pdb] [water=false]".into(),
        "  load state <path.ckpt> | restore <path.ckpt>".into(),
        "  let <name> <value> | vars | status".into(),
        "  script <path.secs> | help [metrics] | quit".into(),
    ]
}

fn execute_ppi_router(
    session: &mut crate::command::CommandSession,
    action: &crate::command::PpiRouterAction,
) -> Result<Vec<String>, String> {
    use crate::command::{PpiRouterAction, PpiRouterParams};
    match action {
        PpiRouterAction::Reset => {
            session.ppi_router = PpiRouterParams::default();
        }
        PpiRouterAction::Set(pairs) => {
            let r = &mut session.ppi_router;
            for (k, v) in pairs {
                match k.as_str() {
                    "cv_local" => r.cv_local = *v,
                    "cv_global" => r.cv_global = *v,
                    "cv_local_thresh" => r.cv_local_thresh = *v,
                    "cv_global_thresh" => r.cv_global_thresh = *v,
                    "pocket_thresh" => r.pocket_thresh = *v,
                    "elec_thresh" => r.elec_thresh = *v,
                    "hydro_thresh" => r.hydro_thresh = *v,
                    "sasa_bal" => r.sasa_bal = *v,
                    "sasa_elec" => r.sasa_elec = *v,
                    "sasa_hydro" => r.sasa_hydro = *v,
                    "cap_bal" => r.cap_bal = *v,
                    "cap_elec" => r.cap_elec = *v,
                    "cap_hydro" => r.cap_hydro = *v,
                    "elec_fft_scale" => r.elec_fft_scale = *v,
                    "hydro_pairwise_scale" => r.hydro_pairwise_scale = *v,
                    other => return Err(format!("unknown ppi_router parameter '{other}'")),
                }
            }
        }
        PpiRouterAction::Show => {}
    }
    let r = &session.ppi_router;
    Ok(vec![
        format!(
            "PPI Router config: cv_local={:.1} Å (thresh={:.2}), cv_global={:.1} Å (thresh={:.2})",
            r.cv_local, r.cv_local_thresh, r.cv_global, r.cv_global_thresh
        ),
        format!(
            "  thresholds: pocket_thresh={:.3}, elec_thresh={:.1}, hydro_thresh={:.3}",
            r.pocket_thresh, r.elec_thresh, r.hydro_thresh
        ),
        format!(
            "  SASA weights: sasa_bal={:.4}, sasa_elec={:.4}, sasa_hydro={:.4}",
            r.sasa_bal, r.sasa_elec, r.sasa_hydro
        ),
        format!(
            "  overburial caps: cap_bal={:.0}, cap_elec={:.0}, cap_hydro={:.0}; FFT scales: elec={:.2}, hydro={:.2}",
            r.cap_bal, r.cap_elec, r.cap_hydro, r.elec_fft_scale, r.hydro_pairwise_scale
        ),
    ])
}
