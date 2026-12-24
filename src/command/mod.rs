//! SPICE Engine Command & `.secs` (SPICE Engine Command Script) parser/executor.
//!
//! Pure-Rust, zero-UI module shared across:
//! - Rust crate (`spice_engine::command`)
//! - Python FFI (`Engine.run_command`, `Engine.run_secs`, `Engine.run_secs_file`)
//! - WebAssembly (`spice_run_command`, `spice_run_secs`, `spice_complete_command`)
//! - TUI (`spice-engine` binary)
//!
//! Syntax is ChimeraX-inspired: `<verb> [positional...] [key=value...]`.

mod alchemical;
mod analyzer;
mod callbacks;
mod dock;
mod exec;
mod parse;
mod schema;
mod selection;
mod workflow;

pub use analyzer::{
    Analyzer, AnalyzerContext, AnalyzerRegistry, AnalyzerResult, AnalyzerValue,
    builtin_analyzer_registry,
};
pub use callbacks::{CallbackAction, CallbackRegistry, RuntimeCallback, RuntimeEvent};
pub use exec::format_metric_line;
pub use parse::{
    complete_command, expand_vars, metric_canonical_name, parse_command, parse_extension_tokens,
    parse_format_name, parse_metric_name, parse_secs, split_semicolons,
};
pub use schema::{
    CommandArgument, CommandHandler, CommandSchema, CommandSpec, CommandValueType,
    builtin_command_schema, metric_choices,
};
pub use selection::{Selection, SelectionExpr, parse_selection, resolve_selection};
pub use workflow::{
    CheckpointPolicy, Condition, ErrorPolicy, WorkflowConfig, WorkflowReport, parse_condition,
};

use std::collections::BTreeMap;

use crate::engine::TrajectoryFormat;
use crate::equilibrate::EquilConfig;
use crate::metrics::{Metric, MetricsData, MetricsOptions};

/// Arguments for `open <path.pdb|path.cif> [ph=...] [temp=...] [pressure=...] [ionic=...] [repair=auto]`.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenArgs {
    pub path: String,
    pub ph: f32,
    pub temp_k: f32,
    pub pressure_bar: f32,
    pub ionic_strength_m: f32,
    pub box_pad_a: f32,
    pub relax_iters: usize,
    pub tolerance: f32,
    pub strict_incomplete: bool,
    /// Reconstruct supported missing heavy sidechain atoms before strict validation.
    pub repair_missing_sidechains: bool,
    pub force_field: String,
    pub water_model: String,
}

impl Default for OpenArgs {
    fn default() -> Self {
        Self {
            path: String::new(),
            ph: 7.0,
            temp_k: 310.0,
            pressure_bar: 0.0,
            ionic_strength_m: 0.15,
            box_pad_a: 0.0,
            relax_iters: 2000,
            tolerance: 2.0,
            strict_incomplete: true,
            repair_missing_sidechains: false,
            force_field: "amber19".into(),
            water_model: "opc".into(),
        }
    }
}

/// Arguments for `equilibrate [ramp=300] [hold=100] [t_start=100] [gamma=10] [k_restraint=0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct EquilArgs {
    pub ramp_steps: usize,
    pub hold_steps: usize,
    pub t_start_k: f32,
    pub friction_gamma: f32,
    pub k_restraint: f32,
    pub restrain_hydrogens: bool,
}

impl Default for EquilArgs {
    fn default() -> Self {
        let d = EquilConfig::default();
        Self {
            ramp_steps: d.ramp_steps,
            hold_steps: d.hold_steps,
            t_start_k: d.t_start_k,
            friction_gamma: d.friction_gamma,
            k_restraint: d.k_restraint,
            restrain_hydrogens: d.restrain_hydrogens,
        }
    }
}

/// Arguments for `traj on [...]`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajOnArgs {
    pub memory_every: Option<usize>,
    pub dcd_every: Option<usize>,
    pub trr_every: Option<usize>,
    pub xtc_every: Option<usize>,
    pub out_dir: Option<String>,
    pub file_prefix: Option<String>,
    pub flush_interval: Option<usize>,
    pub include_water: bool,
}

impl Default for TrajOnArgs {
    fn default() -> Self {
        Self {
            memory_every: None,
            dcd_every: None,
            trr_every: None,
            xtc_every: None,
            out_dir: None,
            file_prefix: None,
            flush_interval: None,
            include_water: true,
        }
    }
}

/// Sub-actions for `plot ...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlotAction {
    Add(Vec<Metric>),
    Remove(Vec<Metric>),
    Clear,
    Window(usize),
    Preset(String),
}

/// Arguments for `pockets [spacing=1.0] [top=5]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PocketsArgs {
    pub grid_spacing: f32,
    pub top: usize,
}

impl Default for PocketsArgs {
    fn default() -> Self {
        Self {
            grid_spacing: 1.0,
            top: 5,
        }
    }
}

/// Arguments for `dock <ligand> [pocket=1 | center=x,y,z] [size=20|x,y,z] ...`.
#[derive(Debug, Clone, PartialEq)]
pub struct DockArgs {
    pub ligand_path: String,
    pub pocket_index: Option<usize>,
    pub center: Option<[f64; 3]>,
    pub size: Option<[f64; 3]>,
    pub exhaustiveness: usize,
    pub num_poses: usize,
    pub scoring: String,
    pub seed: u64,
    pub vdw_scale: f64,
    pub gnina: bool,
    pub flex: bool,
    pub ifd: bool,
    pub out_path: Option<String>,
    pub export_dir: Option<String>,
    pub score_lua: Option<String>,
    pub dump_features: Option<String>,
    pub pocket_volume: f64,
    pub pocket_druggability: f64,
}

impl Default for DockArgs {
    fn default() -> Self {
        Self {
            ligand_path: String::new(),
            pocket_index: None,
            center: None,
            size: None,
            exhaustiveness: 8,
            num_poses: 9,
            scoring: "vina".to_string(),
            seed: 0,
            vdw_scale: 1.0,
            gnina: false,
            flex: false,
            ifd: false,
            out_path: None,
            export_dir: None,
            score_lua: None,
            dump_features: None,
            pocket_volume: 0.0,
            pocket_druggability: 0.0,
        }
    }
}

/// Arguments for `dock_ppi <ligand.cif> [chain=A] [rotations=70000] ...`.
#[derive(Debug, Clone, PartialEq)]
pub struct DockPpiArgs {
    pub ligand_path: String,
    pub chain: Option<String>,
    pub num_rotations: usize,
    pub max_clusters: usize,
    pub refine_steps: usize,
    pub zoom_top_k: usize,
    pub active_rec_residues: Vec<usize>,
    pub out_path: Option<String>,
    pub export_dir: Option<String>,
    pub score_lua: Option<String>,
    pub dump_features: Option<String>,
    pub rec_anm_modes: usize,
    pub max_conformers: usize,
    pub rec_anm_rmsd: f64,
    pub lig_anm_modes: usize,
    pub lig_anm_rmsd: f64,
    pub adaptive_sampling: bool,
    pub auto_route: bool,
}

impl Default for DockPpiArgs {
    fn default() -> Self {
        Self {
            ligand_path: String::new(),
            chain: None,
            num_rotations: 70_000,
            max_clusters: 50,
            refine_steps: 60,
            zoom_top_k: 200,
            active_rec_residues: Vec::new(),
            out_path: None,
            export_dir: None,
            score_lua: None,
            dump_features: None,
            rec_anm_modes: 0,
            max_conformers: 8,
            rec_anm_rmsd: 1.5,
            lig_anm_modes: 0,
            lig_anm_rmsd: 1.0,
            adaptive_sampling: true,
            auto_route: true,
        }
    }
}

/// Feature-agnostic surface-chemistry & PPI router parameters stored in `CommandSession`.
#[derive(Debug, Clone, PartialEq)]
pub struct PpiRouterParams {
    pub cv_local: f64,
    pub cv_global: f64,
    pub cv_local_thresh: f64,
    pub cv_global_thresh: f64,
    pub pocket_thresh: f64,
    pub elec_thresh: f64,
    pub hydro_thresh: f64,
    pub sasa_bal: f64,
    pub sasa_elec: f64,
    pub sasa_hydro: f64,
    pub cap_bal: f64,
    pub cap_elec: f64,
    pub cap_hydro: f64,
    pub elec_fft_scale: f64,
    pub hydro_pairwise_scale: f64,
}

impl Default for PpiRouterParams {
    fn default() -> Self {
        Self {
            cv_local: 6.0,
            cv_global: 20.0,
            cv_local_thresh: 0.40,
            cv_global_thresh: 0.60,
            pocket_thresh: 0.06,
            elec_thresh: 22.0,
            hydro_thresh: 0.35,
            sasa_bal: 0.0040,
            sasa_elec: 0.0010,
            sasa_hydro: 0.0015,
            cap_bal: 2800.0,
            cap_elec: 2200.0,
            cap_hydro: 2400.0,
            elec_fft_scale: 1.30,
            hydro_pairwise_scale: 1.35,
        }
    }
}

/// Subcommands for `ppi_router <show | reset | set key=val ...>`.
#[derive(Debug, Clone, PartialEq)]
pub enum PpiRouterAction {
    Show,
    Reset,
    Set(Vec<(String, f64)>),
}

/// Arguments for `fep [mode=decouple|restraint] [mol=0] [windows=12] [lambdas=...] [equil=200] [prod=500] [interval=10] [temp=298.15]`.
#[derive(Debug, Clone, PartialEq)]
pub struct FepArgs {
    pub mode: String,
    pub mol_idx: usize,
    pub windows: usize,
    pub lambdas: Option<Vec<f64>>,
    pub equil_steps: usize,
    pub prod_steps: usize,
    pub sample_interval: usize,
    pub temp_k: f64,
}

impl Default for FepArgs {
    fn default() -> Self {
        Self {
            mode: "decouple".to_string(),
            mol_idx: 0,
            windows: 12,
            lambdas: None,
            equil_steps: 200,
            prod_steps: 500,
            sample_interval: 10,
            temp_k: 298.15,
        }
    }
}

/// Subcommands for `boresch <auto|set|status|clear> ...`.
#[derive(Debug, Clone, PartialEq)]
pub enum BoreschAction {
    Auto {
        mol_idx: usize,
        k_r: f64,
        k_ang: f64,
        lambda: f64,
        temp_k: f64,
    },
    Set {
        anchors: [usize; 6],
        k_r: f64,
        k_ang: f64,
        lambda: f64,
        temp_k: f64,
    },
    Status {
        temp_k: f64,
    },
    Clear,
}

/// Summary of a single docked ligand pose.
#[derive(Debug, Clone, PartialEq)]
pub struct DockPoseSummary {
    pub rank: usize,
    pub affinity: f64,
    pub inter: f64,
    pub intra: f64,
    pub cnn_score: Option<f32>,
    pub cnn_affinity: Option<f32>,
}

/// Subcommands for `profiler <md|...> [key=value ...]`.
///
/// Today only `md` exists; `ppi` / `pmi` profilers are planned and will be
/// added as new `ProfilerTarget` variants.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfilerArgs {
    /// Target profiler name, lower-cased (`md` or `dock`).
    pub target: String,
    pub md: crate::profiler::MdProfilerArgs,
    pub dock: crate::profiler::DockProfilerArgs,
}

impl Default for ProfilerArgs {
    fn default() -> Self {
        Self {
            target: "md".to_string(),
            md: crate::profiler::MdProfilerArgs::default(),
            dock: crate::profiler::DockProfilerArgs::default(),
        }
    }
}

/// Strongly-typed SPICE Engine Command AST.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineCommand {
    Open(OpenArgs),
    OpenPdb(OpenArgs),
    Equilibrate(EquilArgs),
    Run {
        steps: Option<usize>,
    },
    Repeat {
        count: usize,
        command: String,
    },
    Step {
        count: usize,
    },
    Pause,
    Resume,
    ResetVelocities,
    ResetLabels,
    SetTemp {
        temp_k: f32,
        solute_k: Option<f32>,
    },
    SetTimestep {
        dt_ps: f32,
    },
    SetGamma {
        gamma: f32,
    },
    SetPressure {
        pressure_bar: f32,
    },
    SetIntegrator {
        mode: String,
    },
    RestraintAdd {
        i: usize,
        j: usize,
        r0: f32,
        k: f32,
    },
    RestraintClear,
    Plot(PlotAction),
    Watch(Vec<Metric>),
    Measure(Vec<Metric>),
    Pockets(PocketsArgs),
    Profiler(ProfilerArgs),
    Benchmark(ProfilerArgs),
    Dock(DockArgs),
    DockPpi(DockPpiArgs),
    Fep(FepArgs),
    Boresch(BoreschAction),
    PpiRouter(PpiRouterAction),
    TrajOn(TrajOnArgs),
    TrajOff,
    TrajFlush,
    TrajClear,
    SaveTraj {
        path: String,
        format: TrajectoryFormat,
        include_water: bool,
    },
    SaveFrame {
        path: String,
        format: TrajectoryFormat,
        include_water: bool,
    },
    SaveState {
        path: String,
    },
    LoadState {
        path: String,
    },
    Let {
        name: String,
        value: String,
    },
    Vars,
    Status,
    Script {
        path: String,
    },
    Help {
        topic: Option<String>,
    },
    Analyze {
        name: String,
        selection: Option<String>,
        arguments: Vec<(String, String)>,
    },
    Select {
        expression: String,
    },
    If {
        condition: String,
        command: String,
    },
    Workflow {
        action: String,
        value: Option<String>,
    },
    Quit,
}

pub struct CommandReport {
    pub logs: Vec<String>,
    pub metrics: Option<MetricsData>,
    pub plot_metrics: Vec<Metric>,
    pub watch_metrics: Vec<Metric>,
    pub plot_window: usize,
    pub steps_executed: usize,
    pub traj_enabled: bool,
    pub paused: Option<bool>,
    pub should_quit: bool,
    pub open_request: Option<OpenArgs>,
    pub open_pdb_request: Option<OpenArgs>,
    pub script_request: Option<String>,
    pub load_state_request: Option<String>,
    pub dock_poses: Option<Vec<DockPoseSummary>>,
    /// Structured MD profiler report when the command was `profiler md`.
    pub profiler_report: Option<crate::profiler::MdProfilerReport>,
    pub analyzer_result: Option<AnalyzerResult>,
}

impl CommandReport {
    /// Convert to a `serde_json::Value` for Wasm / JSON consumers.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        let metrics_json = self.metrics.as_ref().map(|m| {
            let mut map = serde_json::Map::new();
            macro_rules! put {
                ($field:ident) => {
                    if let Some(ref v) = m.$field {
                        map.insert(stringify!($field).to_string(), json!(v));
                    }
                };
            }
            put!(m1);
            put!(m2);
            put!(m3);
            put!(m4);
            put!(m5);
            put!(stability_margin);
            put!(potential_energy_kcal);
            put!(potential_energy_kj);
            put!(kinetic_energy_kcal);
            put!(total_energy_kcal);
            put!(potential_energy_bonded_kcal);
            put!(potential_energy_nonbonded_kcal);
            put!(potential_energy_between_mols_kcal);
            put!(u_history_kcal);
            put!(dh_dl);
            put!(temperature_k);
            put!(solute_temperature_k);
            put!(water_temperature_k);
            put!(pressure_bar);
            put!(virial_components);
            put!(box_extent);
            put!(box_volume);
            put!(density);
            put!(net_charge_e);
            put!(effective_ionic_strength_m);
            put!(radius_of_gyration);
            put!(ref_radius_of_gyration);
            put!(secondary_structure_ref_count);
            put!(secondary_structure_kept_count);
            put!(surface_charged_residue_count);
            put!(rmsf_ca);
            put!(per_residue_rmsf_ca);
            put!(atom_sasa);
            put!(total_sasa);
            put!(hydrogen_bond_count);
            put!(step_count);
            put!(time_ps);
            put!(last_clamped_count);
            put!(last_clamped_mag);
            if let Some(ref hbs) = m.hydrogen_bonds {
                map.insert("hydrogen_bond_count".to_string(), json!(hbs.len()));
            }
            if let Some(ref pkts) = m.pockets {
                let arr: Vec<_> = pkts
                    .iter()
                    .map(|p| {
                        json!({
                            "id": p.id,
                            "center": p.center,
                            "volume": p.volume,
                            "druggability": p.druggability,
                            "surface_residues": p.surface_residues,
                        })
                    })
                    .collect();
                map.insert("pockets".to_string(), serde_json::Value::Array(arr));
            }
            serde_json::Value::Object(map)
        });

        json!({
            "logs": self.logs,
            "metrics": metrics_json,
            "plot_metrics": self.plot_metrics.iter().map(|m| metric_canonical_name(*m)).collect::<Vec<_>>(),
            "watch_metrics": self.watch_metrics.iter().map(|m| metric_canonical_name(*m)).collect::<Vec<_>>(),
            "plot_window": self.plot_window,
            "steps_executed": self.steps_executed,
            "traj_enabled": self.traj_enabled,
            "paused": self.paused,
            "should_quit": self.should_quit,
            "load_state_request": self.load_state_request,
            "profiler": self.profiler_report.as_ref().map(|r| r.to_json()),
            "analyzer": self.analyzer_result.as_ref().map(|r| r.to_json()),
            "dock_poses": self.dock_poses.as_ref().map(|poses| {
                poses
                    .iter()
                    .map(|p| {
                        json!({
                            "rank": p.rank,
                            "affinity": p.affinity,
                            "inter": p.inter,
                            "intra": p.intra,
                        })
                    })
                    .collect::<Vec<_>>()
            }),
        })
    }

    /// Merge multiple per-command reports (e.g. from `.secs` batch execution) into a single summary report.
    pub fn merge(reports: Vec<Self>) -> Self {
        let mut out = Self {
            logs: Vec::new(),
            metrics: None,
            plot_metrics: Vec::new(),
            watch_metrics: Vec::new(),
            plot_window: 300,
            steps_executed: 0,
            traj_enabled: false,
            paused: None,
            should_quit: false,
            open_request: None,
            open_pdb_request: None,
            script_request: None,
            load_state_request: None,
            dock_poses: None,
            profiler_report: None,
            analyzer_result: None,
        };
        for r in reports {
            out.logs.extend(r.logs);
            if r.metrics.is_some() {
                out.metrics = r.metrics;
            }
            out.plot_metrics = r.plot_metrics;
            out.watch_metrics = r.watch_metrics;
            out.plot_window = r.plot_window;
            out.steps_executed += r.steps_executed;
            out.traj_enabled = r.traj_enabled;
            if r.paused.is_some() {
                out.paused = r.paused;
            }
            if r.should_quit {
                out.should_quit = true;
            }
            if r.open_request.is_some() {
                out.open_request = r.open_request;
            }
            if r.open_pdb_request.is_some() {
                out.open_pdb_request = r.open_pdb_request;
            }
            if r.script_request.is_some() {
                out.script_request = r.script_request;
            }
            if r.load_state_request.is_some() {
                out.load_state_request = r.load_state_request;
            }
            if r.dock_poses.is_some() {
                out.dock_poses = r.dock_poses;
            }
            if r.profiler_report.is_some() {
                out.profiler_report = r.profiler_report;
            }
            if r.analyzer_result.is_some() {
                out.analyzer_result = r.analyzer_result;
            }
        }
        out
    }
}

/// Stateful SPICE Engine Command session (tracks plot/watch subscriptions & interpreter variables).
#[derive(Debug, Clone)]
pub struct CommandSession {
    pub plot_metrics: Vec<Metric>,
    pub watch_metrics: Vec<Metric>,
    pub plot_window: usize,
    pub metrics_options: MetricsOptions,
    pub vars: BTreeMap<String, String>,
    pub ppi_router: PpiRouterParams,
    pub callbacks: CallbackRegistry,
    pub analyzers: AnalyzerRegistry,
    pub workflow: WorkflowConfig,
    pub schema: CommandSchema,
}

impl Default for CommandSession {
    fn default() -> Self {
        Self {
            plot_metrics: vec![Metric::PotentialEnergyKcal, Metric::SoluteTemperatureK],
            watch_metrics: vec![
                Metric::PotentialEnergyKcal,
                Metric::TemperatureK,
                Metric::SoluteTemperatureK,
                Metric::PressureBar,
                Metric::RadiusOfGyration,
                Metric::HydrogenBondCount,
                Metric::LastClampedCount,
            ],
            plot_window: 300,
            metrics_options: MetricsOptions::default(),
            vars: BTreeMap::new(),
            ppi_router: PpiRouterParams::default(),
            callbacks: CallbackRegistry::default(),
            analyzers: builtin_analyzer_registry(),
            workflow: WorkflowConfig::default(),
            schema: builtin_command_schema(),
        }
    }
}

impl CommandSession {
    pub fn command_schema(&self) -> &CommandSchema {
        &self.schema
    }

    pub fn register_command_spec(&mut self, spec: CommandSpec) -> Result<(), String> {
        self.schema.register(spec)
    }

    pub fn register_command_handler(
        &mut self,
        spec: CommandSpec,
        handler: std::sync::Arc<dyn CommandHandler>,
    ) -> Result<(), String> {
        self.schema.register_handler(spec, handler)
    }
}
