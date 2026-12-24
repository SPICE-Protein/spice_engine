use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use spice_engine::checkpoint::load_checkpoint;
use spice_engine::command::{
    CallbackAction, CommandReport, CommandSession, OpenArgs, RuntimeEvent, expand_vars,
    split_semicolons,
};
use spice_engine::engine::SpiceEngine;
use spice_engine::forcefield::parameters::FfParamSet;
use spice_engine::metrics::Metric;

use super::loader::{
    build_engine_from_input, build_engine_from_open, load_rcsb_to_input, make_snapshot,
};

pub(super) enum WorkerCmd {
    ExecuteLine(String),
    ExecuteSecsFile(PathBuf),
    Open(OpenArgs),
    LoadState(PathBuf),
    TogglePause,
    StepOnce,
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum EngineStatus {
    Idle,
    Downloading(String),
    Building,
    Loading,
    Equilibrating,
    Running,
    Paused,
    Saving,
    Docking,
    Crashed(String),
}

#[derive(Clone)]
pub(super) struct UiSnapshot {
    #[allow(dead_code)]
    pub(super) loaded: bool,
    pub(super) structure_name: String,
    pub(super) n_atoms: usize,
    pub(super) n_residues: usize,
    pub(super) step_count: usize,
    pub(super) time_ps: f64,
    #[allow(dead_code)]
    pub(super) running: bool,
    pub(super) engine_status: EngineStatus,
    pub(super) traj_enabled: bool,
    pub(super) snapshot_count: usize,
    #[allow(dead_code)]
    pub(super) crashed: Option<String>,
    pub(super) plot_metrics: Vec<Metric>,
    pub(super) watch_values: Vec<(String, String)>,
    pub(super) new_points: Vec<(Metric, f64, f64)>,
    pub(super) plot_window: usize,
}

pub(super) enum WorkerMsg {
    Log(String),
    EngineStatus(EngineStatus),
    Snapshot(UiSnapshot),
    Quit,
}

pub(super) struct WorkerState {
    pub(super) param_set: Option<FfParamSet>,
    pub(super) engine: Option<SpiceEngine>,
    pub(super) session: CommandSession,
    pub(super) structure_name: String,
    pub(super) running: bool,
    pub(super) crashed: Option<String>,
}

impl WorkerState {
    fn ensure_params(&mut self) -> Result<&FfParamSet, String> {
        if self.param_set.is_none() {
            let ps = FfParamSet::new_amber().map_err(|e| format!("amber params error: {e}"))?;
            self.param_set = Some(ps);
        }
        Ok(self.param_set.as_ref().unwrap())
    }

    fn current_status(&self) -> EngineStatus {
        if let Some(ref err) = self.crashed {
            EngineStatus::Crashed(err.clone())
        } else if self.engine.is_none() {
            EngineStatus::Idle
        } else if self.running {
            EngineStatus::Running
        } else {
            EngineStatus::Paused
        }
    }

    pub(super) fn handle_open(&mut self, args: &OpenArgs, tx: &Sender<WorkerMsg>) {
        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Building));
        let _ = tx.send(WorkerMsg::Log(format!(
            "building system from {}...",
            args.path
        )));
        let res = {
            if let Err(e) = self.ensure_params() {
                Err(e)
            } else {
                let ps = self.param_set.as_ref().unwrap();
                build_engine_from_open(ps, args)
            }
        };
        match res {
            Ok(eng) => {
                self.structure_name = Path::new(&args.path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&args.path)
                    .to_string();
                let n_res = eng.topology.residues.len();
                let n_atoms = eng.state.atoms.len();
                let n_water = eng.state.water.len();
                self.engine = Some(eng);
                self.running = false;
                self.crashed = None;
                let _ = tx.send(WorkerMsg::Log(format!(
                    "loaded {} ({n_res} residues, {n_atoms} solute atoms, {n_water} waters)",
                    self.structure_name
                )));
                let snap = make_snapshot(
                    self.engine.as_ref(),
                    &self.session,
                    &self.structure_name,
                    self.running,
                    self.crashed.clone(),
                    true,
                );
                let _ = tx.send(WorkerMsg::Snapshot(snap));
            }
            Err(e) => {
                let _ = tx.send(WorkerMsg::Log(format!("ERROR open: {e}")));
                let _ = tx.send(WorkerMsg::EngineStatus(self.current_status()));
            }
        }
    }

    pub(super) fn handle_open_pdb(&mut self, args: &OpenArgs, tx: &Sender<WorkerMsg>) {
        let pdb_id = args
            .path
            .trim()
            .trim_end_matches(".cif")
            .trim_end_matches(".pdb")
            .to_ascii_uppercase();
        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Downloading(
            pdb_id.clone(),
        )));
        let _ = tx.send(WorkerMsg::Log(format!(
            "downloading {pdb_id} from RCSB PDB..."
        )));
        let input = match load_rcsb_to_input(&pdb_id) {
            Ok(inp) => inp,
            Err(e) => {
                let _ = tx.send(WorkerMsg::Log(format!("ERROR open_pdb: {e}")));
                let _ = tx.send(WorkerMsg::EngineStatus(self.current_status()));
                return;
            }
        };
        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Building));
        let _ = tx.send(WorkerMsg::Log(format!(
            "building system from PDB {pdb_id}..."
        )));
        let res = {
            if let Err(e) = self.ensure_params() {
                Err(e)
            } else {
                let ps = self.param_set.as_ref().unwrap();
                build_engine_from_input(ps, &input, args)
            }
        };
        match res {
            Ok(eng) => {
                self.structure_name = pdb_id;
                let n_res = eng.topology.residues.len();
                let n_atoms = eng.state.atoms.len();
                let n_water = eng.state.water.len();
                self.engine = Some(eng);
                self.running = false;
                self.crashed = None;
                let _ = tx.send(WorkerMsg::Log(format!(
                    "loaded PDB {} ({n_res} residues, {n_atoms} solute atoms, {n_water} waters)",
                    self.structure_name
                )));
                let snap = make_snapshot(
                    self.engine.as_ref(),
                    &self.session,
                    &self.structure_name,
                    self.running,
                    self.crashed.clone(),
                    true,
                );
                let _ = tx.send(WorkerMsg::Snapshot(snap));
            }
            Err(e) => {
                let _ = tx.send(WorkerMsg::Log(format!("ERROR open_pdb: {e}")));
                let _ = tx.send(WorkerMsg::EngineStatus(self.current_status()));
            }
        }
    }

    pub(super) fn handle_load_state(&mut self, path: &Path, tx: &Sender<WorkerMsg>) {
        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Loading));
        let _ = tx.send(WorkerMsg::Log(format!(
            "loading state from {}...",
            path.display()
        )));
        match load_checkpoint(path) {
            Ok((eng, sess_opt)) => {
                let sess = sess_opt.unwrap_or_default();
                self.structure_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("checkpoint")
                    .to_string();
                let step = eng.state.step_count;
                let time_ps = eng.state.time;
                let n_vars = sess.vars.len();
                self.engine = Some(eng);
                self.session = sess;
                self.running = false;
                self.crashed = None;
                let _ = tx.send(WorkerMsg::Log(format!(
                    "restored state from {} (step={step}, t={time_ps:.3} ps, vars={n_vars})",
                    path.display()
                )));
                let snap = make_snapshot(
                    self.engine.as_ref(),
                    &self.session,
                    &self.structure_name,
                    self.running,
                    self.crashed.clone(),
                    true,
                );
                let _ = tx.send(WorkerMsg::Snapshot(snap));
            }
            Err(e) => {
                let _ = tx.send(WorkerMsg::Log(format!("ERROR load state: {e}")));
                let _ = tx.send(WorkerMsg::EngineStatus(self.current_status()));
            }
        }
    }

    fn apply_report(&mut self, report: CommandReport, tx: &Sender<WorkerMsg>) -> bool {
        for line in report.logs {
            let _ = tx.send(WorkerMsg::Log(line));
        }
        if let Some(p) = report.paused {
            if self.engine.is_some() {
                self.running = !p;
            } else if !p {
                let _ = tx.send(WorkerMsg::Log(
                    "ERROR: no structure loaded (use `open <cif>` or `open_pdb <id>` first)".into(),
                ));
            }
        }
        if let Some(open_args) = report.open_request {
            self.handle_open(&open_args, tx);
        }
        if let Some(pdb_args) = report.open_pdb_request {
            self.handle_open_pdb(&pdb_args, tx);
        }
        if let Some(state_path) = report.load_state_request {
            self.handle_load_state(Path::new(&state_path), tx);
        }
        if let Some(script_path) = report.script_request {
            self.handle_secs_file(Path::new(&script_path), tx);
        }
        if report.should_quit {
            let _ = tx.send(WorkerMsg::Quit);
            return true;
        }
        false
    }

    fn execute_parsed_command(
        &mut self,
        cmd: spice_engine::command::EngineCommand,
        line_no: Option<usize>,
        tx: &Sender<WorkerMsg>,
    ) -> Result<bool, ()> {
        use spice_engine::command::EngineCommand;
        match cmd {
            EngineCommand::Open(args) => {
                self.handle_open(&args, tx);
                Ok(false)
            }
            EngineCommand::OpenPdb(args) => {
                self.handle_open_pdb(&args, tx);
                Ok(false)
            }
            EngineCommand::LoadState { path } => {
                self.handle_load_state(Path::new(&path), tx);
                Ok(false)
            }
            EngineCommand::Script { path } => Ok(self.handle_secs_file(Path::new(&path), tx)),
            EngineCommand::Let { name, value } => {
                let _ = tx.send(WorkerMsg::Log(format!("let {name} = {value}")));
                self.session.vars.insert(name, value);
                Ok(false)
            }
            EngineCommand::Vars => {
                if self.session.vars.is_empty() {
                    let _ = tx.send(WorkerMsg::Log("(no variables set)".into()));
                } else {
                    for (k, v) in &self.session.vars {
                        let _ = tx.send(WorkerMsg::Log(format!("{k} = {v}")));
                    }
                }
                Ok(false)
            }
            EngineCommand::Quit => {
                let _ = tx.send(WorkerMsg::Quit);
                Ok(true)
            }
            EngineCommand::Help { topic } => {
                let mut handled = false;
                if let Some(ref mut eng) = self.engine {
                    if let Ok(rep) = self.session.execute(eng, &EngineCommand::Help { topic }) {
                        let quit = self.apply_report(rep, tx);
                        if quit {
                            return Ok(true);
                        }
                        handled = true;
                    }
                }
                if !handled {
                    let _ = tx.send(WorkerMsg::Log(
                        "Commands: open <cif> | open_pdb <pdb_id> | load state <ckpt> | save state <ckpt> | equilibrate | run [N] | step [N] | pause | resume | set <temp|dt|gamma|pressure|integrator> | let <k> <v> | vars | status | plot ... | watch ... | measure ... | pockets [spacing=1.0] | profiler md [steps=100] [sweep=all] | dock <lig> | traj ... | save ... | script <file.secs> | help [metrics] | quit".into(),
                    ));
                }
                Ok(false)
            }
            other => {
                let Some(ref mut eng) = self.engine else {
                    let prefix = line_no
                        .map(|n| format!("ERROR line {n}"))
                        .unwrap_or_else(|| "ERROR".into());
                    let _ = tx.send(WorkerMsg::Log(format!(
                        "{prefix}: no structure loaded (run `open <path.cif>`, `open_pdb <pdb_id>`, or `load state <path.ckpt>` first)"
                    )));
                    return Err(());
                };
                match &other {
                    EngineCommand::Equilibrate(_) => {
                        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Equilibrating));
                    }
                    EngineCommand::Run { steps: Some(_) } | EngineCommand::Step { .. } => {
                        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Running));
                    }
                    EngineCommand::SaveTraj { .. }
                    | EngineCommand::SaveFrame { .. }
                    | EngineCommand::SaveState { .. } => {
                        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Saving));
                    }
                    EngineCommand::Dock(_) | EngineCommand::DockPpi(_) => {
                        let _ = tx.send(WorkerMsg::EngineStatus(EngineStatus::Docking));
                    }
                    _ => {}
                }
                match self.session.execute(eng, &other) {
                    Ok(rep) => {
                        let include_pts = rep.steps_executed > 0;
                        let quit = self.apply_report(rep, tx);
                        if !quit {
                            let snap = make_snapshot(
                                self.engine.as_ref(),
                                &self.session,
                                &self.structure_name,
                                self.running,
                                self.crashed.clone(),
                                include_pts,
                            );
                            let _ = tx.send(WorkerMsg::Snapshot(snap));
                        }
                        Ok(quit)
                    }
                    Err(e) => {
                        let prefix = line_no
                            .map(|n| format!("ERROR line {n}"))
                            .unwrap_or_else(|| "ERROR".into());
                        let _ = tx.send(WorkerMsg::Log(format!("{prefix}: {e}")));
                        let _ = tx.send(WorkerMsg::EngineStatus(self.current_status()));
                        Err(())
                    }
                }
            }
        }
    }

    fn step_with_callbacks(&mut self) -> Option<spice_engine::engine::StepResult> {
        let engine = self.engine.as_mut()?;
        let next_step = engine.state.step_count + 1;
        match self
            .session
            .callbacks
            .dispatch(&RuntimeEvent::BeforeStep { step: next_step }, engine)
        {
            CallbackAction::Continue => {}
            CallbackAction::Stop(reason) => {
                self.crashed = Some(format!("callback stopped run: {reason}"));
                return None;
            }
            CallbackAction::Error(error) => {
                self.crashed = Some(error);
                return None;
            }
        }
        let result = engine.step(None);
        match self.session.callbacks.dispatch(
            &RuntimeEvent::AfterStep {
                step: result.step_count,
                crashed: result.crashed,
            },
            engine,
        ) {
            CallbackAction::Continue => Some(result),
            CallbackAction::Stop(reason) => {
                self.crashed = Some(format!("callback stopped run: {reason}"));
                Some(result)
            }
            CallbackAction::Error(error) => {
                self.crashed = Some(error);
                Some(result)
            }
        }
    }

    pub(super) fn handle_line(&mut self, line: &str, tx: &Sender<WorkerMsg>) -> bool {
        for part in split_semicolons(line) {
            let expanded = expand_vars(&part, &self.session.vars);
            let cmd = match spice_engine::command::parse_command(&expanded) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(WorkerMsg::Log(format!("ERROR: {e}")));
                    return false;
                }
            };
            match self.execute_parsed_command(cmd, None, tx) {
                Ok(true) => return true,
                Ok(false) => {}
                Err(()) => return false,
            }
        }
        false
    }

    pub(super) fn handle_secs_file(&mut self, path: &Path, tx: &Sender<WorkerMsg>) -> bool {
        let _ = tx.send(WorkerMsg::Log(format!(
            "running script {}...",
            path.display()
        )));
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                let _ = tx.send(WorkerMsg::Log(format!(
                    "ERROR reading '{}': {e}",
                    path.display()
                )));
                return false;
            }
        };
        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            for part in split_semicolons(raw_line) {
                let expanded = expand_vars(&part, &self.session.vars);
                let cmd = match spice_engine::command::parse_command(&expanded) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Log(format!("ERROR line {line_no}: {e}")));
                        return false;
                    }
                };
                match self.execute_parsed_command(cmd, Some(line_no), tx) {
                    Ok(true) => return true,
                    Ok(false) => {}
                    Err(()) => return false,
                }
            }
        }
        let _ = tx.send(WorkerMsg::Log(format!(
            "finished script {}",
            path.display()
        )));
        false
    }
}

pub(super) fn spawn_worker(
    rx: Receiver<WorkerCmd>,
    tx: Sender<WorkerMsg>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut state = WorkerState {
            param_set: None,
            engine: None,
            session: CommandSession::default(),
            structure_name: String::from("(none)"),
            running: false,
            crashed: None,
        };

        loop {
            let cmd = if state.running {
                match rx.try_recv() {
                    Ok(c) => Some(c),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            } else {
                match rx.recv() {
                    Ok(c) => Some(c),
                    Err(_) => break,
                }
            };

            if let Some(c) = cmd {
                match c {
                    WorkerCmd::ExecuteLine(line) => {
                        if state.handle_line(&line, &tx) {
                            break;
                        }
                    }
                    WorkerCmd::ExecuteSecsFile(path) => {
                        if state.handle_secs_file(&path, &tx) {
                            break;
                        }
                    }
                    WorkerCmd::Open(args) => state.handle_open(&args, &tx),
                    WorkerCmd::LoadState(path) => state.handle_load_state(&path, &tx),
                    WorkerCmd::TogglePause => {
                        if state.engine.is_some() {
                            state.running = !state.running;
                            let msg = if state.running {
                                "simulation resumed"
                            } else {
                                "simulation paused"
                            };
                            let _ = tx.send(WorkerMsg::Log(msg.into()));
                            let snap = make_snapshot(
                                state.engine.as_ref(),
                                &state.session,
                                &state.structure_name,
                                state.running,
                                state.crashed.clone(),
                                false,
                            );
                            let _ = tx.send(WorkerMsg::Snapshot(snap));
                        }
                    }
                    WorkerCmd::StepOnce => {
                        if state.engine.is_some() {
                            let Some(sr) = state.step_with_callbacks() else {
                                state.running = false;
                                continue;
                            };
                            if sr.crashed {
                                state.running = false;
                                state.crashed = sr.crash_reason.clone();
                                let _ = tx.send(WorkerMsg::Log(format!(
                                    "CRASHED: {}",
                                    sr.crash_reason.as_deref().unwrap_or("unknown")
                                )));
                            }
                            let snap = make_snapshot(
                                state.engine.as_ref(),
                                &state.session,
                                &state.structure_name,
                                state.running,
                                state.crashed.clone(),
                                true,
                            );
                            let _ = tx.send(WorkerMsg::Snapshot(snap));
                        }
                    }
                    WorkerCmd::Shutdown => break,
                }
            } else if state.running {
                if state.engine.is_some() {
                    let Some(sr) = state.step_with_callbacks() else {
                        state.running = false;
                        continue;
                    };
                    if sr.crashed {
                        state.running = false;
                        state.crashed = sr.crash_reason.clone();
                        let _ = tx.send(WorkerMsg::Log(format!(
                            "CRASHED: {}",
                            sr.crash_reason.as_deref().unwrap_or("unknown")
                        )));
                    }
                    if sr.crashed
                        || state
                            .engine
                            .as_ref()
                            .is_some_and(|eng| eng.state.step_count % 5 == 0)
                    {
                        let snap = make_snapshot(
                            state.engine.as_ref(),
                            &state.session,
                            &state.structure_name,
                            state.running,
                            state.crashed.clone(),
                            true,
                        );
                        let _ = tx.send(WorkerMsg::Snapshot(snap));
                    }
                } else {
                    state.running = false;
                }
            }
        }
    })
}
