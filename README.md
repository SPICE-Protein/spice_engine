# spice_engine 

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/SPICE-Protein/spice_engine)


> A **general-purpose all-atom MD engine**: ff19SB protein · OPC water (rigid) · monovalent **and divalent** ions (12-6 / 12-6-4) · GAFF2 small molecules · OL24 nucleic acids · SPME/PME electrostatics · Langevin + velocity-rescale thermostats + optional Monte-Carlo barostat (NVT/NPT) · a **conditional-environment** knob set (pH / ionic strength / divalent / redox / external electric field / cosolvents) · an RL-action (bias-force) interface · an observability suite · mutation with solvent-reuse · **PyO3 Python bindings** · and a **WebAssembly build that runs MD in the browser tab**.
>
> Protein adaptive evolution was the application that drove development; the engine itself is general-purpose and stands on its own — integrator, force-field plumbing, environment physics, browser port. **It is not a structure predictor**: no ML runs inside this crate.

The engine core lives in `src/engine/` (the migrated `md_core` dynamics engine), with a newer SE-owned force-field tree in `src/forcefield/`. It takes atoms in, builds a fully solvated, charge- and protonation-consistent system, integrates it, and streams structure / energy / health signals out.

## Core concepts

- **Conditional environment** (`EnvParams`): drives build-time protonation (pH), thermostat/barostat setpoints, background NaCl ionic strength, **divalent salts** (Mg²⁺/Ca²⁺/Sr²⁺/Ba²⁺, 12-6-4), **redox** (disulfide reduction), **external electric field** (static or oscillating), and **cosolvents** (urea / TMAO / GdmCl). ΔT / Δγ / ΔT(dual-bath) / pressure hot-switch mid-run.
- **Observability** (`analysis.rs`): probe **electrostatic potential** and its analytic **field**, per-atom **SASA**, PDB-name atom selection, contact counts and channel **bottleneck clearance**, per-term energies + virial buckets, species (solute vs water) temperatures, Rg, net charge, effective ionic strength, and a sliding-window **trend detector** for RL fail-fast.
- **Three frontiers, one core**: the same engine compiles to a **PyO3 extension** (`python` feature), an **rlib** for Rust consumers (`EnginePool`), and a **WebAssembly** module (`web` feature) driven by a hand-rolled `extern "C"` ABI — full PME MD in the browser, no server.
- **RL actions** (`actions.rs`): `a ∈ R¹⁶` × low-rank basis `W[L,3]×16` → per-residue Cα bias forces (tanh-clamped to ±0.5 kcal/(mol·Å)); `ActionMask` re-randomises a residue subset every 20 steps; `EnvDelta{ΔT, ΔpH}`.
- **Stability-domain search** (`domain.rs`): scans a (T, pH) grid, using M to judge whether the protein keeps its native fold at each environmental point, and outputs the stability domain.

## Repository layout

```
spice_engine/  (crate: spice_engine)
├── src/
│   ├── env.rs        EnvParams: pH / T / P / ionic / divalent / redox / efield / cosolvent
│   ├── topology.rs   protein topology (sequence, Cα/backbone/heavy indices, residue→atom map)
│   ├── builder.rs    system build (pH protonation → H placement → solvation → salt → L-BFGS relax; + mutant solvent-reuse)
│   ├── engine/       ★ the MD hot path (migrated `md_core`: integrator / nonbonded+SPME /
│   │                   constraints / solvent / analysis / utility shims; #[path] chain
│   │                   under engine/core/mod.rs) + SpiceEngine facade (engine.rs)
│   ├── forcefield/   SE-owned force-field tree (SIMD backend, Amber/CHARMM/Martini types)
│   ├── metrics.rs    five physical metrics M (+ Rg / backbone-H-bond proxies)
│   ├── actions.rs    RL actions (force basis + ActionMask + EnvDelta)
│   ├── structure.rs  external structure ingestion (Python in-memory atoms → build)
│   ├── mutate.rs     sequence validation / point mutations
│   ├── pool.rs       EnginePool (parallel workers, MdState is Send)
│   ├── domain.rs     stability-domain grid scan (+ radial scans)
│   ├── progress.rs   indicatif shim: real bars native / no-op on wasm
│   ├── web/          WebAssembly extern-"C" API (feature `web`, wasm32 only)
│   └── ffi/          Python bindings (feature `python`)
├── docs/
│   ├── guide.md      User guide (Python usage, common workflows)
│   ├── tui_and_secs.md  TUI & `.secs` command script reference
│   ├── docking.md    Molecular docking workflows (small-molecule & PPI)
│   └── custom_scoring.md  Custom scoring functions for docking (Lua)
├── examples/         `.secs` script examples (lysozyme_demo.secs)
├── web/              browser demo — api.mjs (Web API) + api.d.ts · loader.mjs · index.html
├── tests/            Rust integration tests (md_smoke / npt_virial / dual_bath / ...)
├── pyproject.toml    maturin packaging config
├── Makefile          native + wasm targets (RUSTFLAGS stays per-recipe)
└── Cargo.toml        cdylib + rlib; features python / dock / inference / network / heavy-forcefields / web
```

## Quick start

```bash
# Rust engine + tests (release — MD must run in release)
cargo test --release

# Python bindings (conda env spice)
CONDA_PREFIX=/path/to/envs/spice VIRTUAL_ENV=/path/to/envs/spice \
  python -m maturin develop --release

# Browser (WebAssembly)
make wasm        # → .../wasm32-unknown-unknown/release/spice_engine.wasm (~1.8 MB gz)
make web-dist    # stage web/dist/ for the demo
make web-serve   # serve web/ → http://localhost:8080
```

### Prebuilt wheels

CI builds wheels on every push to `main` and attaches them to GitHub Releases. Linux x86_64 wheels target x86-64-v3 (AVX2 + FMA, Haswell 2013 and newer).

### Python usage

```python
import spice_engine as se
import numpy as np

# 1) Structure
struct = se.Structure.from_mmcif("data/test/2LYZ.cif")

# 2) Build the engine
eng = se.Engine.build(struct, ph=7.0, temp=310.0, pressure=1.0,
                      ionic_strength_m=0.15, relax_iters=2000)

# 3) Step once (optional action vector [16])
out = eng.step(None)          # dict: u_t_kcal, coords_ca, step_count, m1..m5, crashed, ...
out = eng.step(np.zeros(16))  # with bias action

# 4) State
print(eng.metrics())                    # five metrics
print(np.asarray(eng.pseudo_labels()))  # time-averaged Cα
print(np.asarray(eng.coords_ca()))      # current Cα
eng.set_temperature(320.0)              # hot-switch
```

### Browser JS API

```js
import { Sim } from "./web/api.mjs";

const sim = await Sim.load(cifText, {
  env: { tempK: 300, soluteK: 300, ionicStrengthM: 0.15, boxPadA: 6 },
  wasm: "dist/spice_engine.wasm.gz",
});
console.log(sim.info);  // { nAtoms, nSites, nWater, netChargeE, ... }

const stop = sim.animate((s, m) => {
  const { coords, roles } = s.snapshot();
  draw(coords, roles);
  label.textContent = `${m.u_total_kcal.toFixed(1)} kcal/mol`;
}, { stepsPerFrame: 2 });

sim.set({ tempK: 320, soluteK: 320 });
stop(); sim.dispose();
```

Runs in browsers and node ≥ 18, no server. Full API parity with Python (ESP/field/SASA/metrics/restraints/trend/equilibrate).

### TUI & `.secs` script

```bash
# Interactive TUI
spice-engine data/test/2LYZ.cif

# Run a .secs script
spice-engine --script examples/lysozyme_demo.secs

# Headless batch execution
spice-engine --script batch.secs --headless
```

See `docs/tui_and_secs.md` for the full command reference.

## Molecular docking

Small-molecule docking (AutoDock Vina/Vinardo/AD4.2) and protein-protein docking (SO(3) sampling, PIPER, ZRANK2) are available via the `dock` feature (enabled with `tui`):

```python
# Small-molecule docking
poses = eng.dock_ligand("ligand.pdbqt", center=[10,20,30], size=[20,20,20],
                        scoring="vinardo", exhaustiveness=8, num_poses=9)

# Protein-protein docking
result = se.dock_ppi(partner_a, partner_b, rotations=70000, clusters=50, refine=60)
```

See `docs/docking.md` for comprehensive docking workflows.

## Custom scoring functions

Lua-based custom scoring is available for protein-protein docking (`lua-scoring` feature):

```lua
-- score.lua
function score(p, ctx)
  local vina_inter = ctx.vina_inter
  local elec_kcal = ctx.elec_kcal
  local gbsa_pol = ctx.gbsa_pol
  -- ... 17 more features
  return -0.5 * vina_inter - 0.3 * elec_kcal + 0.2 * gbsa_pol
end
```

See `docs/custom_scoring.md` for the full API.

## Current status (v1.4.0)

| feature | status |
| --- | --- |
| All-atom MD with ff19SB, OPC, GAFF2, OL24 | ✅ |
| PME/SPME electrostatics | ✅ |
| NVT/NPT ensembles (barostat) | ✅ |
| Conditional environment (pH, T, P, ionic, divalent, redox, efield, cosolvents) | ✅ |
| Five physical metrics (M1-M5) | ✅ |
| RL actions (bias forces) | ✅ |
| Stability-domain search | ✅ |
| PyO3 Python bindings | ✅ |
| WebAssembly browser port | ✅ |
| TUI & `.secs` scripting | ✅ |
| Small-molecule docking (Vina/Vinardo/AD4.2) | ✅ |
| Protein-protein docking | ✅ |
| Custom Lua scoring for PPI | ✅ |
| Alchemical free energy (TI, FEP, BAR, MBAR, Boresch) | ✅ |

## Documentation

| Document | Description |
| --- | --- |
| `docs/guide.md` | User guide: Python quick start, common workflows, environment parameters |
| `docs/tui_and_secs.md` | TUI interface and `.secs` command script reference |
| `docs/docking.md` | Molecular docking workflows (small-molecule & protein-protein) |
| `docs/custom_scoring.md` | Custom scoring functions for docking (Lua API) |

## Building

```bash
# Default (full capability)
cargo build --release

# Python extension
cargo build --release --features python

# WebAssembly (browser)
cargo build --release --target wasm32-unknown-unknown --no-default-features --features web

# TUI binary (includes dock feature)
cargo build --release --features tui --bin spice-engine
```

## License

SPDX-License-Identifier: Apache-2.0
