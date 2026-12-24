# spice_engine documentation

`spice_engine` (v1.4.1) is a general-purpose all-atom molecular-dynamics engine — a Rust core that compiles to a PyO3 Python extension, an rlib for Rust consumers, and a WebAssembly module that runs PME MD in a browser tab.

## Reading paths

| Who you are | Read in this order |
| --- | --- |
| **Python user** | `docs/guide.md` (quick start, common workflows) |
| **TUI user** | `docs/tui_and_secs.md` (command reference, `.secs` scripting) |
| **Docking user** | `docs/docking.md` (small-molecule & PPI workflows) |
| **Free-energy user** | `docs/alchemical_fep.md` (FEP, TI, BAR, MBAR, Boresch, ABFE) |
| **Custom scoring** | `docs/custom_scoring.md` (Lua API for docking scores) |
| **Rust contributor** | Code comments + `tests/` integration tests |
| **Release maintainer** | `docs/releasing.md` (tag workflow, wheels, TUI archives, checksums) |

## Pages

| Document | Contents |
| --- | --- |
| `docs/guide.md` | **User guide**: Python API quick start, environment parameters, common workflows, stability scans, docking overview, free energy |
| `docs/tui_and_secs.md` | **TUI & `.secs` reference**: CLI modes, keyboard shortcuts, all 40+ commands, metric names, example scripts |
| `docs/docking.md` | **Molecular docking**: small-molecule docking with Vina/Vinardo/AD4.2, protein-protein blind/guided docking, GNINA CNN rescoring |
| `docs/alchemical_fep.md` | **Alchemical free energy**: decoupling, TI/FEP/BAR/MBAR, Boresch restraints, ABFE, convergence checks, and benchmarks |
| `docs/custom_scoring.md` | **Custom scoring**: Lua-based scoring functions for PPI docking, 20+ scoring features, export/import API |
| `docs/web_demo.md` | **Browser build**: raw wasm ABI, loader contract, smoke tests, scalar/SIMD artifacts |
| `docs/releasing.md` | **Release engineering**: tag-triggered Python packages, TUI archives, checksums, and preflight |

## Quick reference

### Core features

- **Force fields**: ff19SB (protein), OPC (water), GAFF2 (small molecules), OL24 (nucleic acids)
- **Electrostatics**: SPME/PME with molecular exclusions
- **Ensembles**: NVT (Langevin) and NPT (Monte-Carlo barostat)
- **Environment knobs**: pH, temperature, pressure, ionic strength, divalent salts, redox, electric field, cosolvents
- **Five metrics**: M1-M5 (potential, Rg, secondary structure, clashes, surface charge)
- **Alchemical free energy**: staged decoupling, TI/FEP/BAR/MBAR, Boresch restraints, and ABFE

### APIs

- **Python**: PyO3 extension (`spice_engine` package)
- **Rust**: `EnginePool` for parallel workers, `domain::scan_stability` for grid scans
- **WebAssembly**: Zero-dependency ESM facade (`web/api.mjs`) in browser tab

### Build features

| Feature | Description |
| --- | --- |
| `python` | PyO3 bindings (maturin) |
| `dock` | Small-molecule & protein-protein docking |
| `lua-scoring` | Lua-based custom scoring for PPI |
| `tui` | Terminal UI + `.secs` runner (enables dock) |
| `web` | WebAssembly build (wasm32-unknown-unknown) |
| `heavy-forcefields` | CHARMM36m, Martini3 parameters (omit for wasm) |
| `inference` | geostd charge inference (candle GNN) |
| `network` | Online PDB download via bio_apis |

## Version history

- **v1.4.1** (current): unbound receptor ensembles, adaptive PPI sampling, Lua scoring, tag-based releases, and refreshed documentation
- **v1.3.x**: Stable release series (see CHANGELOG for details)
