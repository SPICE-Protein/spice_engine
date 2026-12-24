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
use super::{CallbackAction, CheckpointPolicy, ErrorPolicy, RuntimeEvent, parse_condition};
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
            profiler_report: None,
            analyzer_result: None,
        }
    }

    /// Execute a parsed `EngineCommand` against `engine`, including lifecycle callbacks.
    pub fn execute(
        &mut self,
        engine: &mut SpiceEngine,
        cmd: &EngineCommand,
    ) -> Result<CommandReport, String> {
        self.workflow.commands_seen = self.workflow.commands_seen.saturating_add(1);
        if self.workflow.commands_seen > self.workflow.max_commands {
            return Err(format!(
                "workflow command limit {} exceeded",
                self.workflow.max_commands
            ));
        }
        let command = format!("{cmd:?}");
        match self.callbacks.dispatch(
            &RuntimeEvent::BeforeCommand {
                command: command.clone(),
            },
            engine,
        ) {
            CallbackAction::Continue => {}
            CallbackAction::Stop(reason) => {
                return Err(format!("callback stopped command: {reason}"));
            }
            CallbackAction::Error(error) => return Err(error),
        }
        let result = self.execute_inner(engine, cmd);
        let success = result.is_ok();
        if !success && self.workflow.checkpoint_policy == CheckpointPolicy::OnError {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(path) = self.workflow.checkpoint_path.clone() {
                let _ = crate::checkpoint::save_checkpoint(&path, engine, Some(self));
                let _ = self
                    .callbacks
                    .dispatch(&RuntimeEvent::Checkpoint { path }, engine);
            }
        }
        if let CheckpointPolicy::Every(interval) = self.workflow.checkpoint_policy {
            if interval > 0 && self.workflow.commands_seen % interval == 0 {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(path) = self.workflow.checkpoint_path.clone() {
                    crate::checkpoint::save_checkpoint(&path, engine, Some(self))?;
                    let _ = self
                        .callbacks
                        .dispatch(&RuntimeEvent::Checkpoint { path }, engine);
                }
            }
        }
        match self
            .callbacks
            .dispatch(&RuntimeEvent::AfterCommand { command, success }, engine)
        {
            CallbackAction::Continue => {}
            CallbackAction::Stop(reason) => {
                return Err(format!("callback stopped after command: {reason}"));
            }
            CallbackAction::Error(error) => return Err(error),
        }
        result
    }

    fn execute_inner(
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
            EngineCommand::Repeat { count, command } => {
                let mut logs = vec![format!("repeating {count} time(s): {command}")];
                let mut total_steps = 0usize;
                let mut last = self.report_with_logs(engine, Vec::new());
                for i in 0..*count {
                    let report = self
                        .execute_line(engine, command)
                        .map_err(|e| format!("repeat iteration {}: {e}", i + 1))?;
                    total_steps += report.steps_executed;
                    logs.extend(report.logs.clone());
                    last = report;
                    if last.should_quit {
                        break;
                    }
                }
                last.logs = logs;
                last.steps_executed = total_steps;
                Ok(last)
            }
            EngineCommand::Run { steps: Some(n) } | EngineCommand::Step { count: n } => {
                let mut executed = 0usize;
                let mut crash_msg = None;
                for _ in 0..*n {
                    let next_step = engine.state.step_count + 1;
                    match self
                        .callbacks
                        .dispatch(&RuntimeEvent::BeforeStep { step: next_step }, engine)
                    {
                        CallbackAction::Continue => {}
                        CallbackAction::Stop(reason) => {
                            crash_msg = Some(format!("callback stopped run: {reason}"));
                            break;
                        }
                        CallbackAction::Error(error) => return Err(error),
                    }
                    let sr = engine.step(None);
                    executed += 1;
                    match self.callbacks.dispatch(
                        &RuntimeEvent::AfterStep {
                            step: sr.step_count,
                            crashed: sr.crashed,
                        },
                        engine,
                    ) {
                        CallbackAction::Continue => {}
                        CallbackAction::Stop(reason) => {
                            crash_msg = Some(format!("callback stopped run: {reason}"));
                            break;
                        }
                        CallbackAction::Error(error) => return Err(error),
                    }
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
            EngineCommand::Profiler(args) => execute_profiler(self, engine, args),
            EngineCommand::Benchmark(args) => execute_benchmark(self, engine, args),
            EngineCommand::Analyze {
                name,
                selection,
                arguments,
            } => {
                let pairs: Vec<(&str, &str)> = arguments
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str()))
                    .collect();
                let result = self
                    .analyzers
                    .run(engine, name, selection.as_deref(), &pairs)?;
                let mut logs = vec![format!("analyzer {}:", result.analyzer)];
                for (key, value) in &result.values {
                    logs.push(format!("  {key} = {value:?}"));
                }
                let mut report = self.report_with_logs(engine, logs);
                report.analyzer_result = Some(result);
                Ok(report)
            }
            EngineCommand::Select { expression } => {
                let selection = super::resolve_selection(engine, expression)?;
                Ok(self.report_with_logs(
                    engine,
                    vec![format!(
                        "selection '{}' matched {} atom(s)",
                        selection.expression,
                        selection.len()
                    )],
                ))
            }
            EngineCommand::If { condition, command } => {
                let cond = parse_condition(condition)?;
                if cond.evaluate(&self.vars) {
                    self.execute_line(engine, command)
                } else {
                    Ok(self.report_with_logs(
                        engine,
                        vec![format!("condition '{condition}' was false")],
                    ))
                }
            }
            EngineCommand::Workflow { action, value } => {
                match action.as_str() {
                    "stop" => self.workflow.error_policy = ErrorPolicy::Stop,
                    "continue" => self.workflow.error_policy = ErrorPolicy::Continue,
                    "limit" => {
                        self.workflow.max_commands = value
                            .as_deref()
                            .ok_or("workflow limit requires a value")?
                            .parse()
                            .map_err(|_| "workflow limit must be an integer")?
                    }
                    "checkpoint" => {
                        let raw = value.as_deref().unwrap_or("never");
                        let lower = raw.to_ascii_lowercase();
                        self.workflow.checkpoint_policy = match lower.as_str() {
                            "never" | "off" => CheckpointPolicy::Never,
                            "error" | "on_error" => CheckpointPolicy::OnError,
                            _ => CheckpointPolicy::Every(raw.parse().map_err(
                                |_| "checkpoint expects never, error, or a positive step count",
                            )?),
                        };
                        self.workflow.checkpoint_path = Some("spice-engine-workflow.ckpt".into());
                    }
                    other => {
                        return Err(format!(
                            "unknown workflow action '{other}' (stop | continue | limit | checkpoint)"
                        ));
                    }
                }
                Ok(self.report_with_logs(
                    engine,
                    vec![format!(
                        "workflow {action} {}",
                        value.as_deref().unwrap_or("")
                    )],
                ))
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
                    match self
                        .callbacks
                        .dispatch(&RuntimeEvent::Checkpoint { path: path.clone() }, engine)
                    {
                        CallbackAction::Continue => {}
                        CallbackAction::Stop(reason) => {
                            return Err(format!("checkpoint callback stopped: {reason}"));
                        }
                        CallbackAction::Error(error) => return Err(error),
                    }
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
        let (verb, raw_args) = super::parse_extension_tokens(&expanded)?;
        if self.schema.find(&verb).is_some() {
            self.schema.validate_arguments(&verb, &raw_args)?;
        }
        let cmd = match parse_command(&expanded) {
            Ok(cmd) => cmd,
            Err(builtin_error) => {
                let handler = self.schema.handler(&verb).ok_or(builtin_error)?;
                let handler = handler.clone();
                return self.execute_registered(engine, &expanded, &raw_args, handler);
            }
        };
        self.execute(engine, &cmd)
    }

    fn execute_registered(
        &mut self,
        engine: &mut SpiceEngine,
        command: &str,
        arguments: &[String],
        handler: std::sync::Arc<dyn super::CommandHandler>,
    ) -> Result<CommandReport, String> {
        self.workflow.commands_seen = self.workflow.commands_seen.saturating_add(1);
        if self.workflow.commands_seen > self.workflow.max_commands {
            return Err(format!(
                "workflow command limit {} exceeded",
                self.workflow.max_commands
            ));
        }
        match self.callbacks.dispatch(
            &RuntimeEvent::BeforeCommand {
                command: command.to_string(),
            },
            engine,
        ) {
            CallbackAction::Continue => {}
            CallbackAction::Stop(reason) => {
                return Err(format!("callback stopped command: {reason}"));
            }
            CallbackAction::Error(error) => return Err(error),
        }
        let result = handler.execute(engine, self, arguments);
        let success = result.is_ok();
        match self.callbacks.dispatch(
            &RuntimeEvent::AfterCommand {
                command: command.to_string(),
                success,
            },
            engine,
        ) {
            CallbackAction::Continue => {}
            CallbackAction::Stop(reason) => {
                return Err(format!("callback stopped after command: {reason}"));
            }
            CallbackAction::Error(error) => return Err(error),
        }
        result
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
                let _cmd = match parse_command(&expanded) {
                    Ok(cmd) => cmd,
                    Err(error) if self.workflow.error_policy == ErrorPolicy::Continue => {
                        let _ = self.callbacks.dispatch(
                            &RuntimeEvent::Error {
                                message: format!("line {line_no}: {error}"),
                            },
                            engine,
                        );
                        continue;
                    }
                    Err(error) => return Err(format!("line {line_no}: {error}")),
                };
                let result = self.execute_line(engine, &expanded);
                match result {
                    Ok(report) => {
                        let quit = report.should_quit;
                        reports.push(report);
                        if quit {
                            return Ok(reports);
                        }
                    }
                    Err(error) if self.workflow.error_policy == ErrorPolicy::Continue => {
                        let message = format!("line {line_no}: {error}");
                        let _ = self.callbacks.dispatch(
                            &RuntimeEvent::Error {
                                message: message.clone(),
                            },
                            engine,
                        );
                        reports.push(
                            self.report_with_logs(engine, vec![format!("WARNING: {message}")]),
                        );
                    }
                    Err(error) => return Err(format!("line {line_no}: {error}")),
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

fn execute_benchmark(
    session: &mut CommandSession,
    engine: &mut SpiceEngine,
    args: &crate::command::ProfilerArgs,
) -> Result<CommandReport, String> {
    let candidates = [
        ("auto", "dense"),
        ("off", "dense"),
        ("off", "sparse"),
        ("on", "dense"),
        ("on", "sparse"),
    ];
    let mut best: Option<(&str, &str, f64, crate::profiler::MdProfilerReport)> = None;
    for &(water, accum) in &candidates {
        let mut trial = engine.clone();
        let mut md = args.md.clone();
        md.no_sweep = true;
        md.steps = md.steps.min(40).max(10);
        md.warmup = md.warmup.min(10);
        md.water_simd = water.into();
        md.water_ww_accumulator = accum.into();
        unsafe {
            if water == "off" {
                std::env::set_var("SPICE_DISABLE_WATER_SIMD", "1");
            } else if water == "on" {
                std::env::remove_var("SPICE_DISABLE_WATER_SIMD");
                std::env::set_var("SPICE_FORCE_WATER_SIMD", "1");
            } else {
                std::env::remove_var("SPICE_DISABLE_WATER_SIMD");
                std::env::remove_var("SPICE_FORCE_WATER_SIMD");
            }
            if accum == "sparse" {
                std::env::set_var("SPICE_WATER_WW_SPARSE", "1");
            } else {
                std::env::remove_var("SPICE_WATER_WW_SPARSE");
            }
        }
        let report = crate::profiler::run_md_profiler(&mut trial, &md);
        if report.crashed.is_none() && best.as_ref().map_or(true, |b| report.wall_mean_ms < b.2) {
            best = Some((water, accum, report.wall_mean_ms, report));
        }
    }
    unsafe {
        std::env::remove_var("SPICE_DISABLE_WATER_SIMD");
        std::env::remove_var("SPICE_FORCE_WATER_SIMD");
        std::env::remove_var("SPICE_WATER_WW_SPARSE");
    }
    let Some((water, accum, trial_ms, _)) = best else {
        return Err("all benchmark candidates crashed".into());
    };
    let mut selected = args.clone();
    selected.target = "benchmark".into();
    selected.md.water_simd = water.into();
    selected.md.water_ww_accumulator = accum.into();
    let report = crate::profiler::run_md_profiler(engine, &selected.md);
    let skin = report
        .skin_sweep
        .iter()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|x| x.0)
        .unwrap_or(2.0);
    let pme = report
        .pme_sweep
        .iter()
        .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let (spacing, alpha) = pme.map(|x| (x.0, x.1)).unwrap_or((1.0, 0.26));
    let mut logs: Vec<String> = report.to_text().lines().map(String::from).collect();
    logs.push("=== benchmark recommended .secs ===".into());
    logs.push(format!("# fastest water candidate: {trial_ms:.3} ms/step"));
    logs.push(format!("# selected: skin={skin:.2} pme_spacing={spacing:.2} pme_alpha={alpha:.3} water_simd={water} ww_accumulator={accum}"));
    logs.push(format!("# export: set SPICE_WATER_WW_SPARSE={} ; open <structure.cif> forcefield=amber19 water=opc", if accum == "sparse" { "1" } else { "0" }));
    logs.push(format!(
        "profiler md steps={} warmup={} sweep=none water_simd={water} water_ww_accumulator={accum}",
        selected.md.steps, selected.md.warmup
    ));
    let mut out = session.report_with_logs(engine, logs);
    out.profiler_report = Some(report);
    Ok(out)
}

fn execute_profiler(
    session: &mut CommandSession,
    engine: &mut SpiceEngine,
    args: &crate::command::ProfilerArgs,
) -> Result<CommandReport, String> {
    match args.target.as_str() {
        #[cfg(feature = "dock")]
        "dock" => {
            let runs = crate::profiler::run_dock_profiler(&args.dock)?;
            let mut logs = vec!["=== dock profiler ===".into()];
            for (i, (lines, _)) in runs.iter().enumerate() {
                logs.push(format!("iteration={}", i + 1));
                logs.extend(lines.iter().cloned());
            }
            Ok(session.report_with_logs(engine, logs))
        }
        #[cfg(not(feature = "dock"))]
        "dock" => Err("docking profiler requires the `dock` feature".into()),
        "md" | "benchmark" => {
            let old_ww = std::env::var_os("SPICE_WATER_WW_SPARSE");
            // The command executor is single-threaded with respect to process
            // configuration; restore every temporary benchmark override below.
            unsafe {
                if args.md.water_ww_accumulator == "sparse" {
                    std::env::set_var("SPICE_WATER_WW_SPARSE", "1");
                } else {
                    std::env::remove_var("SPICE_WATER_WW_SPARSE");
                }
                if args.md.water_simd == "off" {
                    std::env::set_var("SPICE_DISABLE_WATER_SIMD", "1");
                } else if args.md.water_simd == "on" {
                    std::env::remove_var("SPICE_DISABLE_WATER_SIMD");
                    std::env::set_var("SPICE_FORCE_WATER_SIMD", "1");
                }
            }
            let report = crate::profiler::run_md_profiler(engine, &args.md);
            unsafe {
                match old_ww {
                    Some(v) => std::env::set_var("SPICE_WATER_WW_SPARSE", v),
                    None => std::env::remove_var("SPICE_WATER_WW_SPARSE"),
                }
            };

            // Pretty human-facing report (machine, host state, system params,
            // usage, timing, phase chart, step classes, layout, sweeps). The
            // machine-readable key=value lines stay available through
            // `CommandReport.profiler.to_lines()` / `to_kv_lines()`.
            let mut logs: Vec<String> = report.to_text().lines().map(String::from).collect();
            if args.target == "benchmark" || args.target == "md" && false {
                let skin = report
                    .skin_sweep
                    .iter()
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|x| x.0)
                    .unwrap_or(2.0);
                let pme = report
                    .pme_sweep
                    .iter()
                    .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
                let (spacing, alpha) = pme.map(|x| (x.0, x.1)).unwrap_or((1.0, 0.26));
                logs.push("=== benchmark recommended .secs ===".into());
                logs.push(format!("# selected by profiler: skin={skin:.2} pme_spacing={spacing:.2} pme_alpha={alpha:.3} water_simd={} ww_accumulator={}", args.md.water_simd, args.md.water_ww_accumulator));
                logs.push(format!("set skin {skin:.3}"));
                logs.push(format!("# Apply these at build time: open <structure.cif> box_pad=10 forcefield=amber19 water=opc"));
                logs.push(format!(
                    "profiler md steps={} warmup={} sweep=none",
                    args.md.steps, args.md.warmup
                ));
                logs.push(
                    "# Optional A/B: water_simd=auto|on|off water_ww_accumulator=dense|sparse"
                        .into(),
                );
            }
            if report.crashed.is_some() {
                logs.push("WARNING: profiler stopped early because the simulation crashed".into());
            }
            let mut r = session.report_with_logs(engine, logs);
            r.profiler_report = Some(report);
            Ok(r)
        }
        other => Err(format!(
            "unknown profiler '{other}' (available: md; ppi/pmi planned)"
        )),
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
        if t.eq_ignore_ascii_case("simulation") {
            return vec![
                "Simulation: run [N], repeat N <command>, step [N], pause, resume".into(),
                "Controls: equilibrate, set temp|dt|gamma|pressure|integrator, reset velocities"
                    .into(),
                "State: save state <file>, load state <file>, status, vars".into(),
            ];
        }
        if t.eq_ignore_ascii_case("analysis") {
            return vec![
                "Analysis: plot, watch, measure, select, analyze, pockets, profiler md, help metrics".into(),
                "Trajectory: traj on|off|flush|clear, save traj, save frame".into(),
                "Common metrics: energy, temp, pressure, rg, rmsf, sasa, hbonds, pockets".into(),
            ];
        }
        if t.eq_ignore_ascii_case("scripting") || t.eq_ignore_ascii_case("workflow") {
            return vec![
                "Scripts: let name value, $name expansion, script file.secs".into(),
                "Control: if <condition> then <command>, repeat N <command>, workflow stop|continue|limit|checkpoint".into(),
                "Selections: all | chain A | res 10-20 | name CA | backbone | sidechain, combined with and/or".into(),
                "Batch: spice-engine --headless --script run.secs".into(),
            ];
        }
        if t.eq_ignore_ascii_case("profiler") || t.eq_ignore_ascii_case("profile") {
            return vec![
                "Profiler: profiler md [steps=100] [warmup=10] [temp=310] [pme_cache=true]".into(),
                "Sweeps:  profiler md sweep=skin|pme|all [structure=path.cif] [skin=1,2,3,4] [pme=1.25:0.22,1.0:0.26] [sweep_steps=<steps>]".into(),
                "Targets: md (available today); ppi / pmi profilers are planned and will reuse this command".into(),
                "Output:  wall mean/p50/p95/p99 ms, engine phase split (bonded, nonbonded short, Ewald long, neighbors, integration, ...), per-step-class breakdown, pair-stream layout, virial finiteness".into(),
                "Note:    profiler md runs warm-up + production steps on the current engine state (it advances the simulation).".into(),
            ];
        }
        if t.eq_ignore_ascii_case("plugins") {
            return vec![
                "Plugin extension points: analysis, force, integrator, scorer, loader, exporter, command, workflow".into(),
                "Current stable extension path: Rust registry traits and command/session callbacks".into(),
                "See docs/plugins.md for the plugin boundary and ABI roadmap".into(),
            ];
        }
    }
    vec![
        "SPICE Engine Commands (.secs):".into(),
        "  select <expression> | analyze <name> [selection=<expression>] [key=value ...]".into(),
        "  if <condition> then <command> | workflow <stop|continue|limit|checkpoint> [value]".into(),
        "  open <pdb|cif> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15] [repair=auto]".into(),
        "  open_pdb <pdb_id> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15]".into(),
        "  equilibrate [ramp=300] [hold=100] [t_start=100] [gamma=10]".into(),
        "  run [steps] | repeat <N> <command> | step [n] | pause | resume | reset [velocities|labels]".into(),
        "  set <temp|dt|gamma|pressure|integrator> <val> [solute=K]".into(),
        "  restraint <add i j r0 k | clear>".into(),
        "  plot <add|remove|clear|window|preset> <Metric...|N|thermo|structure|all5>".into(),
        "  watch <Metric...> | measure <Metric...>".into(),
        "  pockets [spacing=1.0] [top=5]".into(),
        "  profiler md [steps=100] [warmup=10] [temp=310] [sweep=skin|pme|all] [structure=path.cif] [skin=1,2,3,4] [pme=1.25:0.22,1.0:0.26] [sweep_steps=<steps>] [pme_cache=true]".into(),
        "  dock <lig.pdbqt|sdf|mol2> [pocket=1 | center=x,y,z] [size=20|x,y,z] [exhaustiveness=8] [poses=9] [scoring=vina|vinardo|ad4] [seed=0] [vdw_scale=1.0] [gnina=false] [flex=false] [ifd=false] [score_lua=script.lua] [dump=features.jsonl] [out=poses.cif|poses.pdb] [export=dir]".into(),
        "  dock_ppi <lig.cif> [chain=A] [rotations=70000] [clusters=50] [refine=60] [zoom=200] [active=1,2,3] [auto_route=true] [rec_anm_modes=0] [max_conformers=8] [rec_anm_rmsd=1.5] [lig_anm_modes=0] [lig_anm_rmsd=1.0] [adaptive_sampling=true] [score_lua=script.lua] [dump=features.jsonl] [out=ppi.cif] [export=dir]".into(),
        "  ppi_router <show | reset | set key=val ...>".into(),
        "  fep [mode=decouple|restraint] [mol=0] [windows=12] [lambdas=0,0.5,1] [equil=200] [prod=500] [interval=10] [temp=298.15]".into(),
        "  boresch <auto [mol=0] | set r1,r2,r3,l1,l2,l3 | status | clear> [kr=10] [kang=10] [lambda=1.0] [temp=298.15]".into(),
        "  traj <on [memory=10] [xtc=50] [dcd=50] [out=dir] [prefix=name] [water=false] | off | flush | clear>".into(),
        "  save <traj|frame|state> <path> [format=dcd|xtc|trr|pdb] [water=false]".into(),
        "  load state <path.ckpt> | restore <path.ckpt>".into(),
        "  let <name> <value> | vars | status".into(),
        "  script <path.secs> | help [metrics|simulation|analysis|scripting|plugins|profiler] | quit".into(),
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
