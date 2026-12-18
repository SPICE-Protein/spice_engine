# SPICE Engine TUI & `.secs` Command Script Guide

`spice-engine` is the standalone Terminal User Interface (TUI), interactive interpreter REPL, and `.secs` (SPICE Engine Command Script) batch runner for `spice_engine`. It maintains both engine physics state and interpreter context across interactive commands and persistent `.ckpt` checkpoints.

---

## 1. Building & Installation

The TUI binary requires the `tui` feature (which also enables `dock` by default for molecular docking). Online PDB fetching via `open_pdb` uses the `network` feature (enabled by default):

```bash
# Install to ~/.cargo/bin/spice-engine
cargo install --path . --features tui --bin spice-engine

# Or build a release binary in target/release/
cargo build --release --features tui --bin spice-engine
```

---

## 2. Launch Modes & CLI Flags

`spice-engine` supports four main workflows:

```bash
# 1. Interactive TUI (empty session; load a structure later with `open` or `open_pdb`)
spice-engine

# 2. TUI pre-loaded with a local mmCIF file or a .secs script
spice-engine data/test/2LYZ.cif
spice-engine -s examples/lysozyme_demo.secs

# 3. Restore a saved checkpoint (engine state + interpreter variables + plot/watch subscriptions)
spice-engine --state lyz_100.ckpt

# 4. Plain-text interactive interpreter REPL (spice> prompt)
spice-engine --repl
spice-engine --state lyz_100.ckpt --repl

# 5. Headless batch execution for .secs scripts
spice-engine --headless -s examples/lysozyme_demo.secs

# 6. Run a .secs script headlessly, then drop into an interactive REPL
spice-engine --headless -s examples/lysozyme_demo.secs -i
```

### CLI Options

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `[CIF]` | None | Optional local `.cif` structure file to load on startup |
| `-s, --script <FILE>` | None | Optional `.secs` script to execute on startup |
| `--state <CKPT>` | None | Optional `.ckpt` checkpoint file to restore on startup |
| `--ph <PH>` | `7.0` | Initial system pH |
| `--temp <K>` | `310.0` | Initial temperature (K) |
| `--pressure <BAR>` | `0.0` | Initial pressure (bar; `0` = NVT) |
| `--ionic <M>` | `0.15` | Initial NaCl ionic strength (M) |
| `--box-pad <Å>` | `0.0` | Solvent box padding (Å; `0` uses the engine default of `10 Å`) |
| `--headless` | `false` | Execute `--script` without launching the TUI |
| `--repl` | `false` | Launch as a plain-text `spice>` interpreter REPL |
| `-i, --interactive` | `false` | Stay in interactive mode after `--script` finishes |

---

## 3. TUI Layout, Status Indicator & Shortcuts

The TUI consists of five panels:
- **Status Header**: Displays crate version, loaded structure name (residues / solute atoms), current step count and simulation time (ps), **Engine status badge**, and trajectory recording status (`TRAJ ON (N)` / `TRAJ OFF`).
- **Live Plot (Left)**: Real-time time-series chart of `plot_metrics` vs. simulation time (ps).
- **Watch Metrics (Top Right)**: Live table of subscribed `watch_metrics`.
- **Log (Bottom Right)**: Command echoes, measurement outputs, and captured engine stdout/stderr logs.
- **Command Bar (Bottom)**: Interactive prompt with `Tab` autocompletion and command history.

### Engine Status Indicator

The header badge reflects the worker thread's real-time state, including during blocking operations:

| Badge | Meaning |
| --- | --- |
| `Engine: IDLE` | No structure loaded |
| `Engine: DOWNLOADING <ID>` | Fetching mmCIF from RCSB PDB |
| `Engine: BUILDING` | Building topology, hydrogens, solvent box, ions, and energy minimization |
| `Engine: LOADING` | Restoring engine and session state from a `.ckpt` file |
| `Engine: EQUILIBRATING` | Running `equilibrate` temperature ramp and hold |
| `Engine: RUNNING` | Running continuous integration or `run <N>` / `step` |
| `Engine: PAUSED` | Structure loaded and paused, waiting for commands |
| `Engine: SAVING` | Writing trajectory, frame, or `.ckpt` checkpoint to disk |
| `Engine: DOCKING` | Running ligand docking (`dock`) |
| `Engine: CRASHED: <reason>` | Simulation halted due to numerical instability |

### Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `Enter` | Execute the current command |
| `Tab` | Autocomplete verbs, subcommands, option keys, or `Metric` names |
| `↑` / `↓` | Navigate command history |
| `Space` (when input is empty) or `Ctrl+P` | Toggle continuous simulation (Run / Pause) |
| `Ctrl+N` | Advance by 1 integration step |
| `Ctrl+C` | Quit the TUI |
| `Esc` | Dismiss completion hints |

---

## 4. `.secs` Script Syntax

`.secs` (SPICE Engine Command Script) uses a ChimeraX-inspired `<verb> [positional...] [key=value...]` syntax:

- **Comments**: `#` or `//` starts an end-of-line comment.
- **Multiple commands per line**: Separate commands with `;`, e.g. `set temp 310; plot preset thermo`.
- **Quoting**: Wrap paths or values containing spaces in `'...'` or `"..."`.
- **Variables**: Define variables with `let <name> <value>` and expand them with `$name` or `${name}` (variable expansion is skipped inside single quotes `'...'`).

---

## 5. Command Reference

### 5.1 Structure Loading & State Persistence

- `open <path.cif> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15] [box_pad=0] [relax=2000] [tolerance=2.0] [strict=true]`
  Load a local mmCIF file and build a solvated MD system.
- `open_pdb <pdb_id> [ph=7.0] [temp=310] [pressure=0] [ionic=0.15] [box_pad=0] [relax=2000] [tolerance=2.0] [strict=true]`
  Download an mmCIF structure directly from RCSB PDB by ID (e.g. `open_pdb 2LYZ`) and build the system (requires the `network` feature).
- `load state <path.ckpt>` / `restore <path.ckpt>`
  Restore a saved `SpiceEngine` and `CommandSession` (including `let` variables and `plot`/`watch` subscriptions).
- `save state <path.ckpt>`
  Save the full engine state and interpreter session to a `.ckpt` file.

### 5.2 Simulation Control & Parameters

- `equilibrate [ramp=300] [hold=100] [t_start=100] [gamma=10] [k_restraint=0] [restrain_h=false]` (alias `equil`)
  Run NVT equilibration (temperature ramp followed by hold).
- `run [steps]`
  Without an argument, starts continuous background integration (until `pause` or `Space`); with `run N`, runs `N` steps synchronously.
- `step [n]`
  Advance `n` steps (default `1`).
- `pause` / `resume`
  Pause or resume continuous integration.
- `reset [velocities|labels]`
  Zero atomic velocities (`vel`) or reset pseudo-label accumulators (`pseudo_labels`).
- `set temp <K> [solute=<K>]`
  Set bath temperature (and optionally solute target temperature).
- `set dt <ps>` / `set gamma <val>` / `set pressure <bar>`
  Set integration timestep (ps), Langevin friction coefficient, or target pressure (`0` disables the barostat for NVT).
- `set integrator <langevin_middle|langevin_strong|nve>`
  Switch the MD integrator.
- `restraint add <atom_i> <atom_j> <r0> <k>` / `restraint clear`
  Add or clear harmonic distance restraints.

### 5.3 Plotting, Watching & Measurements

- `plot add <Metric...>` / `plot remove <Metric...>` / `plot clear`
  Add, remove, or clear live plot series.
- `plot window <N>`
  Set the rolling plot window size (minimum `10`, default `300`).
- `plot preset <thermo|structure|all5>`
  Apply a built-in plot preset:
  - `thermo`: `PotentialEnergyKcal`, `SoluteTemperatureK`, `WaterTemperatureK`
  - `structure`: `RadiusOfGyration`, `HydrogenBondCount`, `RmsfCa`
  - `all5`: `M1`..`M5`
- `watch <Metric...>`
  Configure the **Watch Metrics** table on the right panel.
- `measure <Metric...>`
  Evaluate and log the specified metrics immediately.

### 5.4 Pocket Detection & Molecular Docking

- `pockets [spacing=1.0]`
  Detect solvent-accessible binding pockets on the current solute structure and log the top pockets with center coordinates, volume (Å³), and surface area (Å²).
- `dock <ligand.(pdbqt|sdf|mol2)> [pocket=1 | center=x,y,z] [size=20 | size=sx,sy,sz] [exhaustiveness=8] [poses=9] [scoring=vina|vinardo|ad4] [seed=N] [out=poses.pdb]`
  Dock a small-molecule ligand into the current receptor structure (requires the `dock` feature, enabled by default with `tui`). Specify either `pocket=<1-based>` to center the search box on a detected pocket or `center=x,y,z`, and optionally export docked poses as a multi-`MODEL` PDB file via `out=`.

### 5.5 Trajectory Recording & Export

- `traj on [memory=10] [xtc=50] [dcd=50] [trr=50] [out=dir] [prefix=name] [flush=N] [water=true]`
  Enable in-memory and/or streaming disk trajectory recording (defaults to `memory=10` if no interval is specified).
- `traj off` / `traj flush` / `traj clear`
  Disable recording, flush pending disk queues, or clear in-memory snapshots.
- `save traj <path> [format=dcd|xtc|trr|pdb] [water=true]`
  Write in-memory trajectory snapshots to disk.
- `save frame <path> [format=pdb|dcd|xtc|trr] [water=true]`
  Save the current coordinates to disk (defaults to `pdb`).

### 5.6 Interpreter & Script Utilities

- `let <name> <value>` (or `let name=value`): Set an interpreter variable.
- `vars` (alias `env`): List all defined variables.
- `status` (alias `info`): Print step count, time, potential energy, temperature, box dimensions, trajectory count, and variable count.
- `script <path.secs>` (alias `source`): Execute another `.secs` script file.
- `help [metrics]` (alias `?`): Show command summary or all 49 `Metric` names and aliases.
- `quit` (aliases `exit`, `q`): Exit `spice-engine`.

---

## 6. Common `Metric` Names & Aliases

Metric names in `plot`, `watch`, and `measure` are case-insensitive and support short aliases (run `help metrics` in-app for the complete list of 49 metrics):

| Canonical Name | Short Aliases | Description |
| --- | --- | --- |
| `PotentialEnergyKcal` | `u`, `energy`, `pe`, `u_kcal` | Potential energy (kcal/mol) |
| `KineticEnergyKcal` | `ke`, `ke_kcal` | Kinetic energy (kcal/mol) |
| `TotalEnergyKcal` | `etot`, `total_energy` | Total energy (kcal/mol) |
| `TemperatureK` | `temp`, `t`, `t_kin` | Instantaneous system temperature (K) |
| `SoluteTemperatureK` | `tsol`, `solute_t` | Solute temperature (K) |
| `WaterTemperatureK` | `twat`, `water_t` | Solvent temperature (K) |
| `PressureBar` | `pressure`, `p`, `p_bar` | Instantaneous pressure (bar) |
| `BoxVolume` | `vol`, `volume` | Simulation cell volume (Å³) |
| `Density` | `density`, `rho` | System density (amu/Å³) |
| `RadiusOfGyration` | `rg` | Radius of gyration (Å) |
| `RmsfCa` | `rmsf` | Cα root-mean-square fluctuation (Å) |
| `TotalSasa` | `sasa`, `total_sasa` | Total solvent-accessible surface area (Å²) |
| `HydrogenBondCount` | `hbonds`, `hbond_count` | Hydrogen bond count |
| `Pockets` | `pockets` | Detected binding pockets (top pocket volume in TUI plots) |
| `LastClampedCount` | `clamped`, `n_clamped` | Atoms clamped in the previous step |
| `StepCount` / `TimePs` | `step` / `time`, `t_ps` | Current step count / simulation time (ps) |

---

## 7. Example Workflows

### Importing from RCSB PDB and Resuming from a Checkpoint

```text
open_pdb 2LYZ ph=7.0 temp=310
plot preset thermo
equilibrate ramp=100 hold=50
run 100
save state lyz_step100.ckpt
```

Resume later from the exact same engine and interpreter state:

```bash
spice-engine --state lyz_step100.ckpt
```

### Running the Included Demo Script

`examples/lysozyme_demo.secs` demonstrates loading `data/test/2LYZ.cif`, configuring plots and watched metrics, equilibrating, recording an XTC trajectory, and saving both a PDB frame and a `.ckpt` checkpoint:

```bash
spice-engine -s examples/lysozyme_demo.secs
```

### Pocket Detection, Docking & Alchemical Free Energy

```text
open_pdb 2LYZ ph=7.0 temp=310
equilibrate ramp=100 hold=50
pockets spacing=1.0
dock ligands/ibuprofen.sdf pocket=1 scoring=vinardo exhaustiveness=8 poses=5 gnina=true export=out_dir
```

Protein–protein blind/guided docking (`dock_ppi`):

```text
dock_ppi partner.cif chain=D rotations=70000 clusters=50 refine=60 zoom=200 export=ppi_out
```

Alchemical free energy (`fep` + `boresch` ABFE restraints):

```text
# Solvation / decoupling leg (TI, FEP fwd/bwd, BAR, MBAR + overlap)
fep mode=decouple mol=0 windows=12 equil=200 prod=500 interval=10 temp=298.15

# Complex Boresch 6-DOF restraint setup + restraint leg
boresch auto mol=0 kr=10 kang=10 lambda=1.0 temp=298.15
fep mode=restraint mol=0 lambdas=0.0,0.1,0.2,0.4,0.6,0.8,1.0 equil=200 prod=500
boresch status temp=298.15
boresch clear
```
