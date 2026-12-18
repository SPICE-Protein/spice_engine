# Molecular Docking Guide

This guide covers SPICE Engine's molecular docking capabilities:

- **Small-molecule docking**: AutoDock Vina/Vinardo/AD4.2 scoring
- **Protein-protein docking**: 3D FFT + SO(3) sampling + PIPER + ZRANK2 + BFGS refinement
- **Custom scoring**: Lua-based scoring functions for PPI

Build with `--features dock` (enabled by default with `tui`).

---

## 1. Small-Molecule Docking

### 1.1 Scoring Functions

| Scoring | Description |
| --- | --- |
| `vina` | Vina (1.2) original scoring function |
| `vinardo` | Vinardo (Vina 1.2 light), faster for large libraries |
| `ad4` | AutoDock 4.2 scoring with AMBER force field |

### 1.2 Python API

```python
import spice_engine as se

# Load receptor and build engine
struct = se.Structure.from_mmcif("receptor.cif")
eng = se.Engine.build(struct, ph=7.0)

# Run docking with automatic pocket detection
poses = eng.dock_ligand(
    ligand_path="ligand.pdbqt",
    pocket_index=1,              # Use first detected pocket
    center=None,                 # None = auto from pocket
    size=[20.0, 20.0, 20.0],     # Search box size (Å)
    scoring="vinardo",           # vina | vinardo | ad4
    exhaustiveness=8,            # Search budget
    num_poses=9,                 # Number of poses to return
    seed=0,                      # Random seed
    vdw_scale=1.0,               # vdW radius scaling
    gnina=False,                 # GNINA CNN rescoring
    flex=False,                  # Flexible side chains
    ifd=False,                   # Induced fit docking
)

print(f"Best affinity: {poses[0].affinity:.2f} kcal/mol")
```

### 1.3 Input Formats

Ligand formats: `.pdbqt`, `.sdf`, `.mol2`

Receptor formats: `.pdbqt` (recommended for Vina family), `.pdb`

### 1.4 Example Workflow

```python
import spice_engine as se

# 1. Load structure
struct = se.Structure.from_mmcif("3pbl.cif")
eng = se.Engine.build(struct, ph=7.4)

# 2. Detect pockets
eng.pockets(spacing=1.0)
# Output: 5 pockets detected, top 3:
#   Pocket 1: center [23.1, -12.4, 8.7], volume 324 Å³, area 412 Å²
#   Pocket 2: center [15.2, 5.3, 12.1], volume 187 Å³, area 298 Å²
#   Pocket 3: center [31.8, 2.1, -3.4], volume 142 Å³, area 245 Å²

# 3. Dock into top pocket
poses = eng.dock_ligand(
    "drug_library.sdf",
    pocket_index=1,
    size=[25.0, 25.0, 25.0],
    scoring="vina",
    exhaustiveness=16,
    num_poses=20,
)

# 4. Examine results
for i, p in enumerate(poses[:5]):
    print(f"{i+1}. {p.affinity:.2f} kcal/mol, CNN: {p.cnn_score}")

# 5. Export to PDB (multi-model)
poses[0].write("docked_ligand.pdb")
```

### 1.5 Flexible Docking

```python
# Dock with flexible side chains
poses = eng.dock_ligand(
    "ligand.pdbqt",
    pocket_index=1,
    scoring="vinardo",
    flex=True,  # Enable side-chain flexibility
)
```

### 1.6 Induced Fit Docking (IFD)

```python
# IFD: iterative side-chain and ligand optimization
poses = eng.dock_ligand(
    "ligand.pdbqt",
    pocket_index=1,
    ifd=True,   # Induced fit docking
    exhaustiveness=24,  # Higher budget for IFD
)
```

### 1.7 GNINA CNN Rescoring

```python
# Requires --features inference (candle GNN)
poses = eng.dock_ligand(
    "ligand.pdbqt",
    scoring="vina",
    gnina=True,  # Run GNINA CNN ensemble rescoring
)
# Each pose gains: cnn_score, cnn_affinity, cnn_vs
```

---

## 2. Protein-Protein Docking

### 2.1 Overview

SPICE Engine uses a **dual-track** approach:

1. **Pocket-based track** (3D FFT + SO(3) sampling): For complexes with defined binding pockets
2. **Surface-chemistry track** (PatchDock-style): For flat/non-pocket interfaces

Automatically routes based on surface chemistry analysis.

### 2.2 Python API

```python
import spice_engine as se

# Load two protein chains
partner_a = se.Structure.from_mmcif("partner_a.cif")
partner_b = se.Structure.from_mmcif("partner_b.cif")

# Run blind global docking
result = se.dock_protein_protein(
    partner_a,
    partner_b,
    receptor_chain="A",          # Chain ID for partner A
    ligand_chain="B",            # Chain ID for partner B
    num_rotations=70000,         # SO(3) rotation samples
    max_clusters=50,             # Maximum clusters to refine
    refine_steps=60,             # BFGS refinement steps
    compute_sasa=True,           # Compute buried surface area
    export_dir="ppi_results",    # Export directory
)

# Results ordered by composite score (lower = better)
for i, pose in enumerate(result[:10]):
    print(f"{i+1}. cluster={pose.cluster_size}, "
          f"vina={pose.vina_inter:.1f}, "
          f"ace={pose.ace_desolv:.1f}, "
          f"sasa={pose.buried_sasa:.0f}")
```

### 2.3 Guided Docking with HADDOCK-styleRestraints

```python
# Specify active residues for one or both partners
active_rec = [10, 11, 12, 25, 26, 27, 40, 41]  # Residue indices (0-based)
active_lig = [5, 6, 7, 8, 9]

result = se.dock_protein_protein(
    partner_a,
    partner_b,
    receptor_chain="A",
    ligand_chain="B",
    active_rec_residues=active_rec,
    active_lig_residues=active_lig,
)
```

### 2.4 Antibody-Antigen Docking

```python
# Auto-detect CDR paratope and Fab asymmetry
result = se.dock_protein_protein(
    antibody,      # Heavy+Light chain complex
    antigen,
    compute_sasa=True,
)
# Auto-detects H+L chains and CDR residues automatically
```

### 2.5 Evaluating DockQ Score

```python
# Compare predicted complex to native structure
dockq = se.evaluate_ppi_dockq(
    native_receptor_cif="rec_native.cif",
    native_ligand_cif="lig_native.cif",
    ligand_chain="B",
    predicted_coords=pose.coords,
)

print(f"DockQ: {dockq.dockq:.3f}")
print(f"Class: {dockq.capri_class}")  # High | Medium | Acceptable | Incorrect
print(f"Fnat: {dockq.fnat:.3f}")      # Fraction of native contacts
print(f"iRMSD: {dockq.irmsd:.2f}")    # Interface RMSD
print(f"LRMSD: {dockq.lrmsd:.2f}")    # Ligand RMSD
```

---

## 3. Export & Visualization

### 3.1 ChimeraX Bundle

```python
# Export all poses + receptor for ChimeraX visualization
se.write_ppi_dock_bundle(
    result,
    "ppi_docking.cxc",           # Output script path
    receptor=partner_a,
    ligand=partner_b,
    max_poses=10,
)
```

Open in ChimeraX:
```
open ppi_docking.cxc
```

### 3.2 PDB Multi-Model Export

```python
# Write docked complexes as multi-MODEL PDB
for i, pose in enumerate(result[:5]):
    coords = pose.coords  # [N_atoms, 3]
    # Write to separate files or combine
```

---

## 4. Custom Scoring Functions

See `docs/custom_scoring.md` for Lua-based custom scoring API.

### 4.1 Using a Custom Lua Scorer

```python
# Requires --features lua-scoring
result = se.dock_protein_protein(
    partner_a,
    partner_b,
    custom_score_lua="custom_score.lua",  # Your Lua script
)
```

### 4.2 Example Custom Score

```lua
-- custom_score.lua
function score(p, ctx)
    local base = 0.80 * p.vina_inter
             + 0.15 * p.elec_kcal
             + 0.20 * p.mj_energy
             - 0.35 * p.polar_contacts
             - 1.20 * p.hotspot_score
    
    -- Custom adjustments for your system
    if ctx.regime == "Elec" then
        return base + 0.10 * p.sota_pair - 1.50 * p.packing_density
    else
        return base + 0.08 * p.sota_pair - 1.00 * p.packing_density
    end
end
```

---

## 5. Performance Tips

| Tip | Impact |
| --- | --- |
| Use `vinardo` for large libraries | 2-3× faster than `vina` |
| Reduce `num_poses` for screening | Lower memory, faster ranking |
| Lower `exhaustiveness` (4-8) for quick scans | Trade accuracy for speed |
| Use `gnina=False` during screening | Run GNINA only on top poses |
| Enable `dynamic_so3=true` | Automatically adapt to protein size |

---

## 6. Command-Line TUI

```bash
# Interactive TUI
spice-engine --repl

# Dock a ligand in TUI
spice> open 2LYZ.cif ph=7.0
spice> pockets spacing=1.0
spice> dock ligands/ibuprofen.sdf pocket=1 scoring=vinardo exhaustiveness=8 poses=5

# Protein-protein docking
spice> dock_ppi partner_a.cif chain=A partner_b.cif chain=B rotations=70000 clusters=50 refine=60
```

See `docs/tui_and_secs.md` for full TUI reference.

---

## 7. Benchmark Datasets

- **BM5.5**: Benchmark 5.5 (unbound/flex targets)
- **PDBbind**: General set for scoring/validation
- **Capri**: Critical Assessment of Predicted Interactions

Example benchmarks in `examples/bench_*.rs`.
