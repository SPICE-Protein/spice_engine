# TUI and `.secs` command reference

`spice-engine` is the terminal frontend for SPICE Engine. It provides:

- an interactive ratatui TUI;
- a plain text `spice>` REPL;
- `.secs` scripts for repeatable runs;
- headless batch execution for CI and HPC jobs;
- checkpoint save/restore for engine state and interpreter state.

The binary is enabled by the `tui` feature, which also enables molecular docking:

```bash
cargo build --release --features tui --bin spice-engine
cargo install --path . --features tui --bin spice-engine
```

## 1. Launch modes

```bash
# Interactive TUI
spice-engine

# Open a structure immediately
spice-engine data/test/2LYZ.cif

# Run a script, then open the TUI
spice-engine --script examples/lysozyme_demo.secs

# Plain text REPL
spice-engine --repl

# Run a script without a TUI
spice-engine --headless --script examples/lysozyme_demo.secs

# Run one command headlessly
spice-engine --headless --cmd 'open data/test/2LYZ.cif; step 10; status'

# Run a script and continue in the REPL
spice-engine --headless --script run.secs --interactive

# Restore a complete checkpoint
spice-engine --state lyz_step100.ckpt
spice-engine --state lyz_step100.ckpt --repl
```

### CLI options

| Option | Default | Meaning |
| --- | --- | --- |
| `[CIF]` | none | Local mmCIF file to open when the TUI starts |
| `-s, --script FILE` | none | `.secs` file to execute at startup |
| `--cmd COMMAND` | none | One command string; semicolon-separated commands are accepted |
| `--state FILE` | none | Restore an engine/session checkpoint |
| `--ph PH` | `7.0` | Initial pH for a startup CIF |
| `--temp K` | `310.0` | Initial temperature |
| `--pressure BAR` | `0.0` | Initial pressure; zero uses NVT |
| `--ionic M` | `0.15` | Initial NaCl ionic strength |
| `--box-pad ANGSTROM` | `0.0` | Solvent box padding; zero uses the engine default |
| `--headless` | off | Run `--script`/`--cmd` without opening the TUI |
| `--repl` | off | Use the text `spice>` interpreter |
| `-i, --interactive` | off | Enter the REPL after a headless script, or keep the interactive frontend after startup commands |

`--headless` requires `--script` or `--cmd`. A script error is printed with its line number and stops that script.

## 2. TUI controls

The TUI has a status header, live plot, watch table, log panel, and command bar.

| Key | Action |
| --- | --- |
| `Enter` | Execute the command bar |
| `Tab` | Complete commands, option keys, and metric names |
| `Up` / `Down` | Navigate command history |
| `Left` / `Right` | Move the command cursor |
| `Backspace` | Delete before the cursor |
| `Space` on an empty command bar | Toggle run/pause |
| `Ctrl+P` | Toggle run/pause |
| `Ctrl+N` | Execute one integration step |
| `Ctrl+L` | Clear the log panel |
| `F1` | Show keyboard help in the log panel |
| `Esc` | Close completion suggestions |
| `Ctrl+C` | Shut down the TUI |

The status badge reports `IDLE`, `DOWNLOADING`, `BUILDING`, `LOADING`, `EQUILIBRATING`, `RUNNING`, `PAUSED`, `SAVING`, `DOCKING`, or `CRASHED`.

## 3. Script syntax

A `.secs` file is a sequence of commands using:

```text
verb positional arguments key=value options
```

Comments and command separators:

```text
# Full-line or trailing comment
// Also supported
open data/test/2LYZ.cif; plot preset thermo; run 100
```

Values can be quoted with single or double quotes. Variable expansion uses `$name` or `${name}`:

```text
let input data/test/2LYZ.cif
let steps 500
open $input ph=7.0
run $steps
save state "results/step_${steps}.ckpt"
```

Variables are expanded by the worker before parsing. Expansion is skipped inside single quotes; double-quoted values still expand. `let name=value` and `let name value` are both accepted.

Repeat a command without adding a loop construct:

```text
repeat 10 step 25
repeat 5 measure rg
```

Scripts do not contain loops or conditionals. Compose larger workflows by calling `script other.secs`.

## 4. Loading and checkpoints

```text
open data/test/2LYZ.cif ph=7.0 temp=310 pressure=0 ionic=0.15 box_pad=10 relax=2000 tolerance=2.0 strict=true repair=auto
open_pdb 2LYZ ph=7.0 temp=310 pressure=0 ionic=0.15 repair=auto
load state results/step100.ckpt
restore results/step100.ckpt
save state results/step100.ckpt
```

`open` accepts:

| Key | Meaning |
| --- | --- |
| `ph` | Protonation pH |
| `temp` / `temp_k` | Temperature |
| `pressure` / `pressure_bar` | Pressure |
| `ionic` / `ionic_strength_m` | Ionic strength |
| `box_pad` / `box_pad_a` | Solvent box padding |
| `relax` / `relax_iters` | Build relaxation iterations |
| `tolerance` | Build/structure tolerance |
| `strict` / `strict_incomplete` | Reject incomplete structures when true |
| `repair` / `repair_missing_sidechains` | Reconstruct supported missing heavy sidechains with `auto` |

`open_pdb` uses the network-enabled build to fetch an RCSB structure. Checkpoint files include the engine state, command variables, plot/watch selections, and router settings.

## 5. Simulation control

```text
equilibrate ramp=300 hold=100 t_start=100 gamma=10 k_restraint=0 restrain_h=false
equil ramp=300 hold=100
run             # continuous background integration in the TUI
run 1000        # synchronous fixed-step run
repeat 10 step 25
step            # one step
step 25
pause
resume
reset velocities
reset labels
```

Runtime parameters:

```text
set temp 300
set temp 310 solute=300
set dt 0.002
set gamma 1.0
set pressure 1.0
set integrator langevin_middle
set integrator langevin_strong
set integrator nve
```

`set pressure 0` disables the barostat. `run N` and `step N` execute synchronously; plain `run` is the continuous TUI worker mode.

Distance restraints:

```text
restraint add 12 48 8.0 25.0
restraint clear
```

Atom indices are zero-based. The restraint is a harmonic distance target `r0` with force constant `k`.

## 6. Plots, watches, measurements, and status

```text
plot add PotentialEnergyKcal SoluteTemperatureK
plot remove PotentialEnergyKcal
plot clear
plot window 500
plot preset thermo
plot preset structure
plot preset all5
watch PotentialEnergyKcal TemperatureK PressureBar RadiusOfGyration
measure PotentialEnergyKcal RadiusOfGyration TotalSasa
status
info
vars
env
help
help metrics
help simulation
help analysis
help scripting
help plugins
```

Presets:

- `thermo`: potential energy, solute temperature, water temperature;
- `structure`: radius of gyration, hydrogen bonds, Cα RMSF;
- `all5`: M1 through M5.

Metric names are case-insensitive. The current catalog includes M1–M5, energy terms, temperatures, pressure, virial, box/density/charge, ionic strength, structural metrics, coordinates/velocities/forces, SASA, hydrogen bonds, pockets, step/time, and clamp diagnostics. Use `help metrics` or Tab completion for the complete catalog.

Common aliases:

| Canonical | Aliases |
| --- | --- |
| `PotentialEnergyKcal` | `u`, `energy`, `pe` |
| `TemperatureK` | `temp`, `t`, `t_kin` |
| `SoluteTemperatureK` | `tsol`, `solute_t` |
| `WaterTemperatureK` | `twat`, `water_t` |
| `PressureBar` | `pressure`, `p`, `p_bar` |
| `RadiusOfGyration` | `rg` |
| `RmsfCa` | `rmsf` |
| `TotalSasa` | `sasa` |
| `HydrogenBondCount` | `hbonds`, `hbond_count` |
| `StepCount` | `step`, `steps` |
| `TimePs` | `time`, `t_ps` |

## 7. Trajectory recording and export

Enable recording:

```text
traj on memory=10 xtc=50 dcd=0 trr=0 out=results/traj prefix=prod flush=100 water=true
```

Options:

| Key | Meaning |
| --- | --- |
| `memory` | Keep every Nth frame in memory |
| `xtc` | Write XTC every N steps; zero disables it |
| `dcd` | Write DCD every N steps; zero disables it |
| `trr` | Write TRR every N steps; zero disables it |
| `out` | Output directory |
| `prefix` | Output filename prefix |
| `flush` | Disk queue flush interval |
| `water` | Include water molecules |

Control recording:

```text
traj off
traj flush
traj clear
```

Export in-memory frames:

```text
save traj results/trajectory.xtc format=xtc water=false
save traj results/trajectory.dcd format=dcd water=true
save frame results/final.pdb format=pdb water=false
save frame results/final.xtc format=xtc water=false
```

Supported formats are `pdb`, `dcd`, `xtc`, and `trr`. `save frame` defaults to PDB when no format is given.

## 8. Pockets and small-molecule docking

```text
pockets spacing=1.0 top=5

dock ligands/ibuprofen.sdf \
  pocket=1 \
  scoring=vinardo \
  exhaustiveness=8 \
  poses=5 \
  seed=0 \
  vdw_scale=1.0 \
  flex=false \
  ifd=false \
  gnina=false \
  export=results/ibuprofen \
  out=results/ibuprofen.cif
```

Instead of a pocket, use an explicit box center:

```text
dock ligand.pdbqt center=12.0,-4.0,8.5 size=24,24,24 scoring=vina poses=20
```

Supported `dock` keys include:

| Key | Meaning |
| --- | --- |
| `pocket` / `pocket_index` | One-based detected pocket |
| `center` | `x,y,z` box center |
| `size` | One number or `x,y,z` box dimensions |
| `exhaustiveness` / `exh` | Search budget |
| `poses` / `num_poses` | Pose count |
| `scoring` / `score` | `vina`, `vinardo`, or `ad4` |
| `seed` | Random seed |
| `vdw_scale` / `soft` | vdW scaling |
| `gnina` | CNN rescoring; needs inference support |
| `flex` | Flexible docking |
| `ifd` | Induced-fit docking |
| `out` | Pose output path |
| `export` | Docking bundle directory |
| `score_lua` | Custom ligand scorer where supported |
| `dump` | Feature dump path |

## 9. Protein-protein docking

```text
dock_ppi partner.cif \
  chain=D \
  rotations=54000 \
  clusters=50 \
  refine=60 \
  zoom=200 \
  active=10,11,12,25 \
  rec_anm_modes=2 \
  max_conformers=2 \
  rec_anm_rmsd=1.2 \
  lig_anm_modes=0 \
  lig_anm_rmsd=1.0 \
  adaptive_sampling=true \
  auto_route=true \
  score_lua=examples/ppi_score_tuned.lua \
  dump=results/ppi_features.jsonl \
  export=results/ppi \
  out=results/ppi.cif
```

The current command accepts one ligand structure plus an optional `chain`; the current receptor is taken from the loaded engine structure. Important keys:

- `rotations`: SO(3) sample budget;
- `clusters`: maximum output/refinement clusters;
- `refine`: 6-DOF refinement steps;
- `zoom`: local SO(3) zoom seeds;
- `active`: zero-based active residue indices;
- `rec_anm_modes`, `max_conformers`, `rec_anm_rmsd`: unbound receptor ensemble;
- `lig_anm_modes`, `lig_anm_rmsd`: ligand flexibility;
- `adaptive_sampling`: enable adaptive FFT budgets;
- `auto_route`: enable PocketBalanced/SurfaceChem routing;
- `score_lua`: external Lua ranker;
- `dump`: JSONL feature dump;
- `out`: mmCIF output;
- `export`: mmCIF + ChimeraX bundle directory.

For unbound docking, compare the same run with `rec_anm_modes=0` before increasing the ensemble size. See [`docking.md`](docking.md) for the ensemble strategy and [`custom_scoring.md`](custom_scoring.md) for Lua fields.

## 10. PPI router controls

Inspect or change router thresholds:

```text
ppi_router show
ppi_router reset
ppi_router set cv_global=22.0 sasa_elec=0.0008
```

The accepted keys are the router configuration names exposed by the parser. Use `ppi_router show` first, then change one threshold at a time and record the resulting route (`Bal`, `Elec`, or `Hyd`).

## 11. Alchemical workflows

FEP/TI/BAR/MBAR control:

```text
fep mode=decouple mol=0 windows=12 equil=200 prod=500 interval=10 temp=298.15
fep mode=restraint mol=0 lambdas=0.0,0.1,0.2,0.4,0.6,0.8,1.0 equil=200 prod=500 temp=298.15
```

Supported `fep` keys include `mode`, `mol`/`mol_idx`, `windows`, `lambdas`, `equil`/`equil_steps`, `prod`/`prod_steps`, `interval`/`sample_interval`, and `temp`/`temp_k`.

Boresch restraints:

```text
boresch auto mol=0 kr=10 kang=10 lambda=1.0 temp=298.15
boresch set anchors=0,1,2,10,11,12 kr=12 kang=8 lambda=1.0 temp=298.15
boresch status temp=298.15
boresch clear
```

`boresch set` requires six zero-based anchors: three receptor atoms followed by three ligand atoms. Use `boresch auto` when the automatic anchor selection is appropriate.

## 12. Scripts and reusable workflows

A complete script can combine all command families:

```text
# run.secs
let input data/test/2LYZ.cif
let output results/lyz

open $input ph=7.0 temp=310 ionic=0.15 relax=2000
plot preset thermo
watch u temp tsol pressure rg

equilibrate ramp=300 hold=100
traj on xtc=100 out=$output prefix=production water=false
run 5000
traj flush
save frame ${output}/final.pdb format=pdb water=false
save state ${output}/final.ckpt
status
```

Run it in the TUI:

```bash
spice-engine --script run.secs
```

Run it in CI/HPC mode:

```bash
spice-engine --headless --script run.secs > run.log 2>&1
```

Call another script from a script:

```text
script equilibration.secs
script production.secs
```

A parse or execution error prints `ERROR line N: ...` and stops the current script. Commands before the error may already have changed the engine, so save checkpoints at meaningful boundaries.

## 12.1 MD profiler (`profiler md`)

`profiler md` is the engine-side version of the detailed MD benchmark that
used to exist only as `tests/benchmark_md.rs`. It is a normal command: it works
in the TUI, the REPL, `.secs` scripts, `--cmd` and JSON consumers
(`CommandReport.profiler` / `CommandReport::to_json()`).

```text
# in the TUI / REPL, with a structure already loaded:
profiler md                                  # 10 warm-up + 100 measured steps, 310 K
profiler md steps=200 warmup=10 temp=310     # custom run length
profiler md pme_cache=true                   # reciprocal-space cache regression probe
profiler md sweep=all                        # + neighbor-skin and PME sweeps (rebuilds systems)
profiler md sweep=skin structure=model.cif skin=1,2,3,4 sweep_steps=50
profiler md sweep=pme pme=1.25:0.22,1.0:0.26,0.8:0.30
```

From the shell (headless, no TUI):

```bash
spice-engine --headless --cmd 'open data/test/2LYZ.cif; profiler md steps=100'
```

Options (all `key=value`):

| Key | Default | Meaning |
| --- | --- | --- |
| `steps` | `100` | Measured production steps (after warm-up) |
| `warmup` | `10` | Warm-up steps excluded from statistics |
| `temp` | `310` | Temperature (K) used to re-seed velocities after warm-up |
| `sweep` | `none` | `none`, `skin`, `pme`, or `all` |
| `structure` | `data/test/2LYZ.cif` (sweeps) | Structure used by the sweep sub-profiles |
| `skin` | `1,2,3,4` | Neighbor-skin values (Å) for the skin sweep |
| `pme` | `1.25:0.22,1.0:0.26,0.8:0.30` | `mesh_spacing:alpha` points for the PME sweep |
| `sweep_steps` | `steps` | Measured steps per sweep point after a 3-step warm-up (defaults to the same `steps` as the production profile) |
| `pme_cache` | `false` | Run the PME cache regression (fresh reciprocal forces every step) |

`profiler md` profiles the **current engine state in place**: it does not
rebuild or re-solvate, and it advances the simulation by `warmup + steps`
steps (same as `benchmark_md.rs`). The sweeps change build-time parameters, so
they build separate throw-away systems from the structure. `profile md` is
accepted as an alias. `profiler ppi` / `profiler pmi` are intentionally
rejected for now (`available: md`); they will be added as new targets in the
same command family.

The printed report is human-facing and organised in sections:

1. **Machine / platform** — OS, arch/target, CPU model, physical/logical cores,
   CPU frequency, total RAM, build profile + engine version, SIMD set, device,
   rayon thread count, pointer width.
2. **Host state before run** — load average (1/5/15 min), available/in-use
   memory, swap, CPU utilisation over a short sample (Linux also shows PSI), the
   process's own RSS, macOS thermal throttle state, capture timestamp. Captured
   *before* the warm-up steps start.
3. **System parameters** — residues/chains/solute atoms/waters/ions, box
   extent + volume + density, net charge + effective ionic strength, target
   temperature/pressure, `dt`, integrator + thermostat, force field + content,
   hydrogen constraint, pH, cutoffs + SPME mesh spacing/alpha, trajectory state.
4. **Usage** — the `profiler md ...` command that produced this report plus the
   full option list.
5. **Production timing** — steps measured / warm-up / temperature, wall mean
   (min, max), p50/p95/p99, throughput (steps/s and ns/day at the run's `dt`).
6. **Engine phase split** — mean µs/step per phase with a percentage share and
   a small ASCII bar chart (`bonded`, `nonbonded short`, `Ewald long (PME)`,
   `neighbor check`, `neighbor rebuild`, `integration`, `ambient`, `thermostat`,
   `barostat`, `snapshot`, `other/residual`), plus the total. Phase timers are
   accumulated on every step during the profile (the engine's normal sampling
   cadence is restored afterwards), so short runs still get a real split.
7. **Step classes** — per class (`ordinary`, `pme`, `rebuild`, `pme+rebuild`):
   count, mean/max wall ms, share, mean bonded/short/long/constraint virial,
   non-finite count; plus `neighbor_rebuild_count`, `pme_ratio` and
   `virial_nonfinite_steps`.
8. **Pair-stream layout** — atoms/waters, total pairs, SIMD / scalar /
   water-SIMD / water-water-SIMD / scalar-tail counts.
9. Optional **neighbor-skin sweep**, **PME parameter sweep**, **PME cache
   regression** tables when requested.

The same content is available in machine-readable form:
`CommandReport.profiler.to_kv_lines()` / `to_lines()` (stable `key=value`
lines) and `to_json()` (`CommandReport::to_json()["profiler"]`, including the
`context` object with `machine` / `host` / `system` / `settings`).

If the simulation crashes during the profile, `CRASHED: ...` is printed and the
statistics cover the steps completed before the crash.

## 13. Help and completion

The command parser itself is the source of truth for syntax. In the TUI or REPL:

```text
help
help metrics
```

Use Tab after a verb or option key. If a command is rejected, copy the `usage:` line from the error output; it reflects the accepted parser form for the installed binary.

## 14. Troubleshooting

- **`--headless requires ...`**: provide `--script FILE` or `--cmd COMMAND`.
- **`unknown Metric`**: use the canonical metric name or an alias shown by `help metrics`.
- **`open_pdb` cannot fetch**: build with the default `network` feature and check network access.
- **Docking says feature required**: rebuild with `--features tui` or `--features dock`.
- **GNINA says inference required**: rebuild with the `inference` feature.
- **Script stops at a line**: inspect `ERROR line N`; quote paths containing spaces.
- **TUI does not respond during build/docking**: check the status badge; those operations run in the worker and may take time.
- **Numerical crash**: inspect the log, lower timestep/gamma aggressiveness, restore the last checkpoint, and use `reset velocities` before retrying.
