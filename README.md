# SPICE Engine

[![CI](https://github.com/SPICE-Protein/spice_engine/actions/workflows/build-wheels.yml/badge.svg)](https://github.com/SPICE-Protein/spice_engine/actions/workflows/build-wheels.yml)
[![WASM](https://github.com/SPICE-Protein/spice_engine/actions/workflows/web-wasm.yml/badge.svg)](https://github.com/SPICE-Protein/spice_engine/actions/workflows/web-wasm.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

SPICE Engine is an all-atom molecular-dynamics engine with Rust, Python, terminal, and browser frontends. It combines ff19SB protein parameters, OPC water, GAFF2 small molecules, OL24 nucleic acids, PME/SPME electrostatics, NVT/NPT integration, conditional environment controls, observability tools, and molecular docking.

The project is designed around one Rust engine core:

```text
Rust library
├── Python extension       PyO3 + NumPy
├── TUI binary             ratatui + .secs scripts
├── WebAssembly module     raw extern-C browser ABI
└── Rust API               EnginePool and direct engine types
```

## What it includes

- All-atom MD for proteins, nucleic acids, water, ions, and small molecules.
- ff19SB, OPC, GAFF2, OL24, CHARMM36m, and Martini3 support where compiled.
- PME/SPME electrostatics, Langevin and velocity-rescale thermostats, and optional Monte Carlo NPT.
- Environment controls for pH, temperature, pressure, ionic strength, divalent ions, redox, electric fields, and cosolvents.
- Five physical metrics, SASA, electrostatic probes, contact analysis, energy/virial reporting, trend detection, and stability-domain scans.
- Small-molecule docking with Vina, Vinardo, AD4.2, flexible ligand refinement, and export.
- Protein-protein docking with SO(3) FFT search, adaptive PocketBalanced sampling, SurfaceChem routing, interface scoring, and unbound receptor ensembles.
- Lua scoring for PPI docking.
- A browser build that runs the engine in a tab without a server-side simulation service.

SPICE Engine is a simulation and docking engine. It does not run a structure-prediction model inside this crate.

## Install a release

### Python

Python wheels are attached to tagged GitHub Releases for Linux x86_64, macOS arm64, and Windows x86_64.

```bash
python -m pip install spice-engine
```

Linux wheels target x86-64-v3 (AVX2/FMA, Haswell or newer). Build from source on older x86 machines.

### TUI

Download the archive for your platform from the GitHub Release page, extract it, and run:

```bash
./spice-engine --help
./spice-engine data/test/2LYZ.cif
./spice-engine --script examples/lysozyme_demo.secs --headless
```

The release matrix currently includes Linux x86_64, macOS arm64, macOS x86_64, and Windows x86_64.

## Python quick start

```python
import numpy as np
import spice_engine as se

structure = se.Structure.from_mmcif("data/test/2LYZ.cif")
engine = se.Engine.build(
    structure,
    ph=7.0,
    temp=310.0,
    pressure=1.0,
    ionic_strength_m=0.15,
    relax_iters=2000,
)

state = engine.step(None)
print(state["u_total_kcal"], state["step_count"])
print(engine.metrics())
print(np.asarray(engine.coords_ca()))
```

For the full Python API, environment controls, stability scans, restraints, trajectories, and free-energy workflows, see [`docs/guide.md`](docs/guide.md).

## Rust build

The default native build includes inference, network helpers, and heavy force fields:

```bash
cargo build --release
cargo test --release
```

Useful feature combinations:

```bash
# TUI and docking
cargo build --release --features tui --bin spice-engine

# Python extension checks
cargo check --features python

# Lua PPI scoring
cargo build --release --features lua-scoring

# Browser type check and release artifacts
make web-check
make web-verify
```

`make release-check` runs the native TUI check and the wasm type check used by the release preflight.

## Browser / WebAssembly

The browser build uses a small raw extern-C ABI rather than wasm-bindgen. The demo and loader are in [`web/`](web/).

```bash
make web-dist
make web-serve
# open http://localhost:8080
```

The workflow builds scalar and `simd128` wasm variants, runs the Node smoke test, checks the dependency graph, and publishes the files as a workflow artifact. See [`docs/web_demo.md`](docs/web_demo.md).

## Docking

Small-molecule docking is available from the TUI and Python interfaces. PPI docking supports rigid and unbound workflows:

```python
poses = se.dock_ppi(
    receptor,
    ligand,
    rotations=54000,
    clusters=50,
    refine=60,
    rec_anm_modes=2,
    max_conformers=2,
    rec_anm_rmsd=1.2,
)
```

The PPI pipeline keeps a rigid baseline, uses interface-relevant ANM modes for unbound receptors, allocates ensemble budget with a pilot search, and merges receptor branches without allowing flexible branches to erase the rigid control. See [`docs/docking.md`](docs/docking.md).

Lua scoring is documented in [`docs/custom_scoring.md`](docs/custom_scoring.md).

## Repository map

```text
src/engine/       MD integrator, force fields, solvents, constraints, analysis
src/forcefield/   Native force-field implementations and SIMD kernels
src/ffi/          Python-facing bindings
src/web/          Browser-facing raw wasm ABI
src/command/      Command parser and headless/TUI session API
src/dock/         Small-molecule and protein-protein docking
web/              Browser loader, API facade, demo, and smoke tests
tests/            Rust integration tests and regression fixtures
docs/             User, docking, TUI, browser, scoring, and release docs
.github/          CI, browser checks, wheel builds, and tag release workflow
```

## Documentation

| Topic | Document |
| --- | --- |
| Python and engine workflows | [`docs/guide.md`](docs/guide.md) |
| TUI and `.secs` scripts | [`docs/tui_and_secs.md`](docs/tui_and_secs.md) |
| Small-molecule and PPI docking | [`docs/docking.md`](docs/docking.md) |
| Alchemical FEP and ABFE | [`docs/alchemical_fep.md`](docs/alchemical_fep.md) |
| Lua scoring | [`docs/custom_scoring.md`](docs/custom_scoring.md) |
| Browser ABI and demo | [`docs/web_demo.md`](docs/web_demo.md) |
| Release process | [`docs/releasing.md`](docs/releasing.md) |
| Documentation index | [`docs/README.md`](docs/README.md) |

## Release process

Releases are tag-driven. Pushing a tag matching `v*` builds Python wheels, source distributions, and platform TUI archives, computes SHA256 checksums, and attaches everything to one GitHub Release.

```bash
git tag v1.4.1
git push origin v1.4.1
```

See [`docs/releasing.md`](docs/releasing.md) for the preflight commands and platform details.

## License

SPICE Engine is licensed under Apache-2.0. See [`LICENSE`](LICENSE).
