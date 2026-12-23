//! Standalone interactive TUI & `.secs` runner for `spice_engine`.
//!
//! Launch with `spice-engine` (built via `cargo build --release --features tui --bin spice-engine`).

mod loader;
mod tui;
mod worker;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::thread;

use clap::Parser;
use spice_engine::command::{OpenArgs, split_semicolons};

use tui::init_worker_state_from_cli;
#[cfg(not(unix))]
use tui::run_tui_loop;
#[cfg(unix)]
use tui::run_tui_with_redirect;
use worker::{WorkerCmd, WorkerMsg, spawn_worker};

#[derive(Parser, Debug)]
#[command(
    name = "spice-engine",
    version,
    about = "SPICE Engine TUI & .secs batch runner"
)]
pub(crate) struct Cli {
    /// Optional mmCIF structure file to load on startup
    cif: Option<PathBuf>,

    /// Optional .secs (SPICE Engine Command Script) file to execute on startup
    #[arg(short, long)]
    script: Option<PathBuf>,

    /// Initial pH
    #[arg(long, default_value_t = 7.0)]
    ph: f32,

    /// Initial temperature (K)
    #[arg(long, default_value_t = 310.0)]
    temp: f32,

    /// Initial pressure (bar; 0 = NVT)
    #[arg(long, default_value_t = 0.0)]
    pressure: f32,

    /// Initial NaCl ionic strength (M)
    #[arg(long, default_value_t = 0.15)]
    ionic: f32,

    /// Solvent box padding (Å; 0 = engine default 10 Å)
    #[arg(long, default_value_t = 0.0)]
    box_pad: f32,

    /// Optional checkpoint state (.ckpt) to restore on startup
    #[arg(long)]
    state: Option<PathBuf>,

    /// Run --script headlessly without launching the interactive TUI
    #[arg(long)]
    headless: bool,

    /// Execute a single command (or semicolon-separated commands) on startup
    #[arg(long)]
    cmd: Option<String>,

    /// Run as a plain-text interactive interpreter REPL (spice> ) instead of TUI
    #[arg(long)]
    repl: bool,

    /// After running --script, stay in interactive mode (REPL if --headless, else TUI)
    #[arg(short, long)]
    interactive: bool,
}

fn run_headless(cli: &Cli) -> Result<(), String> {
    if cli.script.is_none() && cli.cmd.is_none() {
        return Err(
            "--headless requires --script <file.secs> or --cmd <command> (or use --repl / -i)"
                .into(),
        );
    }
    let (tx, rx) = mpsc::channel();
    let printer = thread::spawn(move || {
        while let Ok(msg) = rx.recv() {
            if let WorkerMsg::Log(line) = msg {
                println!("{line}");
            }
        }
    });

    let mut state = init_worker_state_from_cli(cli, &tx);
    // `--cmd` first (e.g. `open file.cif`), then `--script` (same order as
    // the TUI startup path), so scripts can rely on a structure loaded by
    // the command line.
    if let Some(ref cmd_str) = cli.cmd {
        for sub in split_semicolons(cmd_str) {
            state.handle_line(&sub, &tx);
        }
    }
    if let Some(ref script_path) = cli.script {
        state.handle_secs_file(script_path, &tx);
    }
    drop(tx);
    let _ = printer.join();
    Ok(())
}

fn run_repl(cli: &Cli) -> Result<(), String> {
    let (tx, rx) = mpsc::channel();
    let printer = thread::spawn(move || {
        while let Ok(msg) = rx.recv() {
            if let WorkerMsg::Log(line) = msg {
                println!("{line}");
            }
        }
    });

    let mut state = init_worker_state_from_cli(cli, &tx);
    // Same startup order as the TUI and headless paths: `--cmd` first, then
    // `--script`, so interactive mode sees a structure opened from the CLI.
    if let Some(ref cmd_str) = cli.cmd {
        for sub in split_semicolons(cmd_str) {
            if state.handle_line(&sub, &tx) {
                drop(tx);
                let _ = printer.join();
                return Ok(());
            }
        }
    }
    if let Some(ref script_path) = cli.script {
        if state.handle_secs_file(script_path, &tx) {
            drop(tx);
            let _ = printer.join();
            return Ok(());
        }
    }

    println!(
        "SPICE Engine v{} interactive interpreter (type 'help' or 'quit').",
        env!("CARGO_PKG_VERSION")
    );
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("spice> ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                if state.handle_line(&line, &tx) {
                    break;
                }
            }
        }
    }
    drop(tx);
    let _ = printer.join();
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    if cli.repl || (cli.headless && cli.interactive) {
        if let Err(e) = run_repl(&cli) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }

    if cli.headless {
        if let Err(e) = run_headless(&cli) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let (cmd_tx, cmd_rx) = mpsc::channel();
    let (msg_tx, msg_rx) = mpsc::channel();
    let worker = spawn_worker(cmd_rx, msg_tx.clone());

    if let Some(state_path) = cli.state {
        let _ = cmd_tx.send(WorkerCmd::LoadState(state_path));
    } else if let Some(cif) = cli.cif {
        let _ = cmd_tx.send(WorkerCmd::Open(OpenArgs {
            path: cif.display().to_string(),
            ph: cli.ph,
            temp_k: cli.temp,
            pressure_bar: cli.pressure,
            ionic_strength_m: cli.ionic,
            box_pad_a: cli.box_pad,
            ..Default::default()
        }));
    }
    if let Some(script) = cli.script {
        let _ = cmd_tx.send(WorkerCmd::ExecuteSecsFile(script));
    }
    if let Some(cmd_str) = cli.cmd {
        for sub in split_semicolons(&cmd_str) {
            let _ = cmd_tx.send(WorkerCmd::ExecuteLine(sub));
        }
    }

    #[cfg(unix)]
    let res = run_tui_with_redirect(cmd_tx.clone(), msg_tx, msg_rx);
    #[cfg(not(unix))]
    let res = {
        drop(msg_tx);
        ratatui::run(|terminal| run_tui_loop(terminal, cmd_tx.clone(), msg_rx))
    };
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    let _ = worker.join();
    res?;
    Ok(())
}

#[cfg(unix)]
unsafe extern "C" {
    pub(crate) fn dup(oldfd: i32) -> i32;
    pub(crate) fn dup2(oldfd: i32, newfd: i32) -> i32;
    pub(crate) fn pipe(fds: *mut i32) -> i32;
    pub(crate) fn close(fd: i32) -> i32;
}

#[cfg(unix)]
pub(crate) struct TuiTerminalGuard<W: io::Write> {
    terminal: ratatui::Terminal<ratatui::backend::CrosstermBackend<W>>,
    saved_stdout: i32,
    saved_stderr: i32,
}

#[cfg(unix)]
impl<W: io::Write> Drop for TuiTerminalGuard<W> {
    fn drop(&mut self) {
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(
            self.terminal.backend_mut(),
            crossterm::terminal::LeaveAlternateScreen
        );
        let _ = self.terminal.show_cursor();
        unsafe {
            dup2(self.saved_stdout, 1);
            dup2(self.saved_stderr, 2);
            close(self.saved_stdout);
            close(self.saved_stderr);
        }
    }
}
