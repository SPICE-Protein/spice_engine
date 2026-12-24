# SPICE Engine User Guide

SPICE Engine is a general-purpose all-atom molecular dynamics engine with Python, Rust, and WebAssembly interfaces. This guide covers common workflows and the full API.

---

## Table of Contents

- [Installation](#installation)
- [Core Concepts](#core-concepts)
- [Python Quick Start](#python-quick-start)
- [Environment Parameters](#environment-parameters)
- [Trajectory Recording](#trajectory-recording)
- [Stability Scanning](#stability-scanning)
- [Molecular Docking](#molecular-docking)
- [Alchemical Free Energy](#alchemical-free-energy)
- [Browser WebAssembly](#browser-webassembly)
- [Troubleshooting](#troubleshooting)

---

## Installation

### Python (pip)

```bash
pip install spice-engine
```

The Linux wheel targets x86-64-v3 (AVX2+FMA, Haswell 2013 and newer). Python ≥ 3.9 required.

### Python (build from source)

```bash
cargo install maturin
maturin build --release
pip install target/wheels/spice_engine-*.whl
```

### Rust

```toml
[dependencies]
spice_engine = { git = "https://github.com/SPICE-Protein/spice_engine" }
```

### WebAssembly (browser)

No install needed. Import the ESM bundle:

```html
<script type="module">
  import { Sim } from "./web/api.mjs";
</script>
```

---

## Core Concepts

### Five Physical Metrics (M1-M5)

The engine continuously monitors five structural health metrics that are used as the RL state vector and stability scan signals:

| Metric | Meaning |
| --- | --- |
| M1 | Var(U)/(k_B·T) — potential-energy fluctuation (normalised to thermal noise) |
| M2 | \|Rg - Rg_ref\|/Rg_ref — radius-of-gyration drift |
| M3 | 1 - SS_kept/SS_ref — secondary-structure loss (DSSP-lite) |
| M4 | Fraction of heavy-atom pairs with d/(vdW sum) < 0.6 — clash score |
| M5 | Surface ionizable residue actual charge vs pH-ideal — surface charge mismatch |

### Environment Parameters

| Parameter | Description | Typical Range |
| --- | --- | --- |
| `ph` | Protonation state at build time | 4.0 – 10.0 |
| `temp_k` | Thermostat setpoint (K) | 250 – 400 |
| `pressure_bar` | Barostat target (bar; 0 = NVT) | 0 or 1 |
| `ionic_strength_m` | Background NaCl concentration (M) | 0 – 1.0 |
| `mg_cl2_m` / `ca_cl2_m` | Divalent salt (MgCl2 / CaCl2) using 12-6-4 potential | 0 – 10 mM |
| `redox_reducing` | Disulfide reduction fraction (0 = all oxidized, 1 = all reduced) | 0 – 1 |
| `cosolvents_json` | Cosolvents: urea / TMAO / GdmCl (CHARMM 2020) | JSON string |

### Simulation Pipeline

```
Input structure (mmCIF)
    → Remove alternate conformations
    → Place hydrogens from charge library
    → Set protonation states (pH)
    → Place in periodic box with OPC water
    → Insert NaCl / divalent ions
    → L-BFGS energy minimization
    → NVT / NPT integration (2 fs timestep)
    → Output: energy, Cα coords, temperature, crashed flag, M1-M5 metrics
```

---

## Python Quick Start

```python
import spice_engine as se
import numpy as np

# 1. Load structure
struct = se.Structure.from_mmcif("data/test/2LYZ.cif")

# 2. Build engine
eng = se.Engine.build(
    struct,
    ph=7.0,
    temp=310.0,
    pressure=0.0,          # 0 = NVT
    ionic_strength_m=0.15,
    relax_iters=2000,
)

# 3. Single step (with or without RL action)
out = eng.step(None)
print(f"Energy: {out['u_t_kcal']:.2f} kcal/mol")
print(f"Temperature: {out['t_kin']:.1f} K")
print(f"Metrics: M1={out['m1']:.3f}, M2={out['m2']:.3f}")

# 4. Run steps without per-step metric computation (faster)
for _ in range(1000):
    eng.step_md()

# 5. Read metrics on demand
m = eng.metrics()
print(f"Rg: {m['rg']:.2f} Å")

# 6. Checkpoint save/restore
eng.save_state("checkpoint.ckpt")
eng2 = se.Engine.load_state("checkpoint.ckpt")
```

### RL Action Interface

```python
# 16-dimensional action vector → per-residue Cα bias forces
action = np.zeros(16, dtype=np.float32)
out = eng.step(action)
# out dict: u_t_kcal, t_kin, m1-m5, coords_ca, crashed, trend_alarm, ...
```

---

## Environment Parameters

### Env Object

```python
e = se.Env(
    ph=7.0,
    temp_k=310.0,
    pressure_bar=1.0,
    ionic_strength_m=0.15,
    mg_cl2_m=0.001,          # 1 mM MgCl2 (12-6-4 potential)
    ca_cl2_m=0.0,
    redox_reducing=0.0,      # 0 = fully oxidized (preserve S-S bonds)
    cosolvents_json="",
    relax_iters=2000,
    box_pad_a=0.0,            # 0 = engine default 10 Å
)
eng = se.Engine.build(struct, env=e)
```

### Common Condition Recipes

**Physiological conditions:**
```python
se.Env(ph=7.4, temp_k=310.0, ionic_strength_m=0.15)
```

**Thermal denaturation:**
```python
se.Env(ph=7.0, temp_k=370.0, ionic_strength_m=0.15)
```

**Reductive environment (break disulfides):**
```python
se.Env(ph=7.0, temp_k=310.0, redox_reducing=1.0)
```

**Urea denaturation:**
```python
se.Env(
    ph=7.0,
    temp_k=350.0,
    cosolvents_json='{"urea": {"molarity": 8.0}}'
)
```

**High salt:**
```python
se.Env(ph=7.0, temp_k=298.0, ionic_strength_m=0.5)
```

### Hot-Switch Mid-Run

```python
eng.set_temperature(320.0)      # ΔT
eng.set_pressure(1.0)           # NPT
# pH change requires rebuild (affects protonation)
```

---

## Trajectory Recording

### Enable and Record

```python
# Record every 10 steps to memory
eng.enable_trajectory(se.TrajectoryConfig(memory_every=10, include_water=False))

for _ in range(5000):
    eng.step_md()

# Save to DCD
eng.save_trajectory("production.dcd", format=se.TrajectoryFormat.Dcd, include_water=False)
```

### Single Frame Export

```python
eng.save_frame("frame.pdb", format=se.TrajectoryFormat.Pdb, include_water=False)
```

### Supported Formats

| Format | Extension | Notes |
| --- | --- | --- |
| DCD | `.dcd` | CHARMM/NAMD |
| PDB | `.pdb` | Multi-MODEL PDB |

---

## Stability Scanning

### Grid Scan (T × pH)

```python
struct = se.Structure.from_mmcif("protein.cif")

points = se.scan_stability(
    struct,
    temps=[280, 300, 320, 340, 360],
    phs=[5.0, 6.0, 7.0, 8.0, 9.0],
    pressure=1.0,
    ionic=0.15,
    n_steps=100,
    equil_steps=100,
)

for p in points:
    if p.stable:
        print(f"Stable: T={p.temp} K, pH={p.ph}")
```

### Radial Scan

```python
# Scan outward from anchor point to find stability boundary
rays = se.scan_radial(
    struct,
    anchor_temp=310.0,
    anchor_ph=7.0,
    delta_temp=120.0,
    delta_ph=3.0,
    n_points=50,
)
```

### Scan with Ionic Strength Ranges

```python
points = se.scan_stability_ranges(
    struct,
    temp_range=(280.0, 370.0),
    ph_range=(5.0, 9.5),
    ionic_range=(0.05, 0.5),
    n_steps=80,
    equil_steps=80,
)
```

---

## Molecular Docking

Requires the `dock` feature (enabled with `tui`).

### Small-Molecule Docking

```python
struct = se.Structure.from_mmcif("receptor.cif")
eng = se.Engine.build(struct, ph=7.4)

# Detect pockets first
pockets = eng.pockets(spacing=1.0)

# Dock into top pocket
poses = eng.dock_ligand(
    "ligand.pdbqt",         # or .sdf, .mol2
    pocket_index=1,
    scoring="vinardo",      # vina | vinardo | ad4
    exhaustiveness=8,
    num_poses=9,
)
print(f"Best: {poses[0].affinity:.2f} kcal/mol")
```

### Protein-Protein Docking

```python
poses = se.dock_protein_protein(
    "partner_a.cif",
    "A",                    # receptor chain
    "partner_b.cif",
    "B",                    # ligand chain
    num_rotations=70000,
    max_clusters=50,
    refine_steps=60,
)
```

See `docs/docking.md` for comprehensive docking workflows and all parameters.

---

## Alchemical Free Energy

### Decoupling Leg (TI + FEP + BAR + MBAR)

```python
struct = se.Structure.from_mmcif("complex.cif")
eng = se.Engine.build(struct, ph=7.0, temp=298.15)

# Run alchemical decoupling
result = eng.run_alchemical_decoupling(
    mol_idx=0,
    lambdas=[0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
    equil_steps=200,
    prod_steps=500,
    sample_interval=10,
    temp_k=298.15,
)

print(f"TI:   {result['ti']:.2f} ± {result['ti_err']:.2f} kcal/mol")
print(f"BAR:  {result['bar']:.2f} ± {result['bar_err']:.2f} kcal/mol")
print(f"MBAR: {result['mbar']:.2f} ± {result['mbar_err']:.2f} kcal/mol")
print(f"Min overlap: {result['min_adjacent_overlap']:.3f}")
```

### Complete ABFE Cycle

Build the ligand-in-solvent and receptor-ligand complex systems separately, then call
`run_abfe` on the complex engine. The method runs solvent decoupling, complex
decoupling, Boresch restraint turn-on, the analytical standard-state correction,
and returns the combined TI/BAR/MBAR binding free energies.

```python
solvent = se.Engine.build(ligand_structure, env=env)
complex = se.Engine.build(complex_structure, env=env)

abfe = complex.run_abfe(
    solvent,
    complex_mol_idx=0,
    solvent_mol_idx=0,
    # Optional: six zero-based anchors [r1, r2, r3, l1, l2, l3].
    # Omit this argument to use automatic selection.
    anchors=[120, 121, 122, 0, 1, 2],
    lambdas=[0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
    equil_steps=200,
    prod_steps=500,
    sample_interval=10,
)

print(f"ΔG_bind (MBAR): {abfe['dg_bind_mbar']:.2f} ± {abfe['dg_bind_mbar_err']:.2f} kcal/mol")
print(f"anchors: {abfe['anchors']}")
```

The returned dictionary also contains `dg_bind_ti`, `dg_bind_bar`, all three leg
free energies, the analytical Boresch correction, and minimum adjacent overlap for
each leg.

### Standalone Free Energy Estimators

```python
# FEP (forward/backward)
df_fwd, se_fwd = se.free_energy_fep(delta_u_kcal=u_fwd, temp_k=298.15, backward=False)
df_rev, se_rev = se.free_energy_fep(delta_u_kcal=u_rev, temp_k=298.15, backward=True)

# BAR
df_bar, se_bar = se.free_energy_bar(w_f_kcal=u_fwd, w_r_kcal=u_rev, temp_k=298.15)

# MBAR (multi-state)
result = se.free_energy_mbar(
    e_kn_kcal=[[...], [...], ...],  # K×N energy matrix
    n_k=[N0, N1, ...],              # samples per state
    temp_k=298.15,
)
print(f"MBAR ΔF: {result['delta_f']:.2f} kcal/mol")
print(f"Overlap: {result['min_adjacent_overlap']:.3f}")

# Boresch restraint analytical correction
correction = se.boresch_analytical_correction(
    r0=4.5,
    theta_a0_rad=1.57,
    theta_b0_rad=1.57,
    k_r=10.0,
    k_ang=10.0,
    temp_k=298.15,
)
```

---

## Browser WebAssembly

The same engine runs in a browser tab via a WebAssembly build.

### Basic Simulation Loop

```js
import { Sim } from "./web/api.mjs";

const sim = await Sim.load(cifText, {
  env: {
    tempK: 300,
    soluteK: 300,          // pair with tempK for dual-bath
    ionicStrengthM: 0.15,
    boxPadA: 6,
  },
  wasm: "dist/spice_engine.wasm.gz",
});

console.log(sim.info);    // { nAtoms, nSites, nWater, netChargeE, ... }

// Animation loop
const stop = sim.animate((state, metrics) => {
  const { coords, roles } = state.snapshot();
  draw(coords, roles);
  document.getElementById("energy").textContent =
    metrics.u_total_kcal.toFixed(1) + " kcal/mol";
}, { stepsPerFrame: 2 });

// Hot-switch parameters
sim.set({ tempK: 320, soluteK: 320 });
sim.setForcesOff({ longRange: true });   // toy/educational force experiments

stop();
sim.dispose();
```

### Analysis Probes (browser)

```js
// Metrics
const m = await sim.readMetrics([
    "PotentialEnergyKcal",
    "SoluteTemperatureK",
    "RadiusOfGyration",
    "TotalSasa",
]);

// Electrostatic potential
const points = [[0,0,0], [5,0,0], [10,0,0]];
const esp = await sim.electrostaticPotential(points);

// Per-atom SASA
const sasa = await sim.atomSasa({ probeRadius: 1.4 });
```

See `docs/web_demo.md` for the full wasm API and build steps.

---

## Troubleshooting

### Simulation Crashes

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `u_t_kcal > 1e8` | vdW clash, overlapping atoms | Increase `relax_iters` or `tolerance` |
| `max_accel_clamped` count rising | Force clamp repeated, check bad bonds | Export PDB and inspect geometry |
| NaN coordinates | Numerical overflow | Reduce timestep: `eng.set_dt(0.001)` |

### Diagnostic Utilities

```python
# Force report
report = eng.force_report(min_force=100)
print(report)

# Clash report
clashes = eng.clash_report(min_force=100)
print(clashes)

# Check rigid water state
info = eng.water_rigid_split()
print(info)

# Override forces (debugging only)
eng.set_force_overrides(bonded=True, coulomb=True, lj=True, long_range=True)
```

### Performance

| Optimization | How |
| --- | --- |
| Skip per-step metrics | Use `eng.step_md()` instead of `eng.step()` |
| Skip water thermostat | `eng.set_skip_water_thermostat(True)` |
| Use EnginePool for parallel scans | `se.EnginePool(n_workers=4)` |
| Reduce trajectory interval | `memory_every=50` instead of `10` |
