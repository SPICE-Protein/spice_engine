//! MD runtime profilers.
//!
//! `profiler md` is the pure-Rust port of the detailed MD step benchmark that
//! used to live only in `tests/benchmark_md.rs` (`benchmark_production_steps_detailed`
//! plus the PME cache regression, the neighbor-skin sweep and the PME
//! parameter sweep). It is a real command: usable from the TUI / REPL /
//! `.secs` scripts (`profiler md ...`) and from the headless CLI
//! (`spice-engine --headless --cmd 'profiler md steps=200'`), and the same
//! code is what the integration test runs so the two can never drift apart.
//!
//! Future profilers (`profiler ppi`, `profiler pmi`, ...) live in their own
//! submodules and register in the same command family.

pub mod context;
pub mod dock;
pub mod md;
pub mod report;

pub use context::{HostState, MachineInfo, RunSettings, SystemParams};
pub use dock::DockProfilerArgs;
#[cfg(feature = "dock")]
pub use dock::run_dock_profiler;
pub use md::{
    MdProfilerArgs, MdProfilerReport, PhaseSample, StepClassSummary, run_md_profiler,
    run_md_profiler_engine,
};
