# Docking

SPICE Engine provides two docking tracks behind the `dock` feature:

- **Small molecule docking**: Vina, Vinardo, and AutoDock4.2 style scoring, optional ligand flexibility, IFD, GNINA rescoring, and export.
- **Protein-protein docking**: global FFT/SO(3) search, adaptive PocketBalanced sampling, SurfaceChem routing for flat interfaces, physical refinement, optional Lua ranking, and unbound receptor ensembles.

Build the Rust/TUI interface with:

```bash
cargo build --release --features tui
```

Build Python docking bindings with:

```bash
cargo build --release --features python
```

Lua PPI scoring requires the additional `lua-scoring` feature:

```bash
cargo build --release --features lua-scoring
```

## Small-molecule docking

### Scoring modes

| Mode | Use |
| --- | --- |
| `vina` | Vina-style intermolecular scoring |
| `vinardo` | Vinardo scoring, useful for general screening |
| `ad4` | AutoDock4.2 style scoring |

### Python

```python
import spice_engine as se

receptor = se.Structure.from_mmcif("receptor.cif")
engine = se.Engine.build(receptor, ph=7.0, temp=300.0)

poses = engine.dock_ligand(
    "ligand.pdbqt",
    pocket_index=1,
    size=[20.0, 20.0, 20.0],
    scoring="vinardo",
    exhaustiveness=8,
    num_poses=9,
    seed=0,
    flex=False,
    ifd=False,
    gnina=False,
    export_dir="dock_output",
    export_stem="ligand",
)

for pose in poses[:5]:
    print(pose.affinity)
```

`pocket_index` is one-based. Pass an explicit `center=[x, y, z]` instead when the search box should not be centered on a detected pocket. Supported ligand inputs are PDBQT, SDF, and MOL2 where supported by the selected loader.

### Flexible ligand and IFD

```python
poses = engine.dock_ligand(
    "ligand.pdbqt",
    center=[10.0, -4.0, 8.0],
    size=[24.0, 24.0, 24.0],
    scoring="vina",
    exhaustiveness=16,
    num_poses=20,
    flex=True,
    ifd=True,
)
```

Use `flex=True` for flexible ligand/side-chain handling. `ifd=True` enables the more expensive induced-fit path. Increase `exhaustiveness` only after checking that the search box and input protonation are correct.

### GNINA rescoring

```python
poses = engine.dock_ligand(
    "ligand.pdbqt",
    pocket_index=1,
    scoring="vina",
    gnina=True,
)
```

GNINA/CNN rescoring requires the `inference` feature. It is best applied to a narrowed pose set rather than to every member of a large library.

### TUI

```text
open receptor.cif ph=7.0
pockets spacing=1.0 top=5
dock ligand.pdbqt pocket=1 scoring=vinardo exhaustiveness=8 poses=9 export=dock_out
```

The complete command syntax is in [`tui_and_secs.md`](tui_and_secs.md).

## Protein-protein docking

### Pipeline

PPI docking follows this flow:

```text
input chains
  -> surface/pocket route decision
  -> FFT receptor spectra + SO(3) rotations
  -> translation peaks and local SO(3) zoom
  -> ClusPro-style pose clustering
  -> 6-DOF physical refinement
  -> SASA / electrostatics / MJ / ACE / SOTA / CH-pi features
  -> optional Lua rescoring
  -> final funnel ranking and export
```

The automatic router keeps two responsibilities separate:

- `PocketBalanced`: pure pocket FFT docking with adaptive sampling.
- `ElectrostaticFavored` and `HydrophobicPatch`: SurfaceChem patch-seed docking.

### Python API

```python
result = se.dock_protein_protein(
    partner_a,
    partner_b,
    receptor_chain="A",
    ligand_chain="B",
    num_rotations=54000,
    max_clusters=50,
    refine_steps=60,
    compute_sasa=True,
    export_dir="ppi_output",
    export_stem="complex",
)

for rank, pose in enumerate(result[:10], 1):
    print(rank, pose.cluster_size, pose.vina_inter, pose.buried_sasa)
```

The result list is ranked by the final composite/funnel score. Lower `rank_score` is better; DockQ is an evaluation metric and is not available during blind docking.

### Guided docking

If active residues are known, provide them as zero-based residue indices:

```python
result = se.dock_protein_protein(
    partner_a,
    partner_b,
    active_rec_residues=[10, 11, 12, 25],
    active_lig_residues=[5, 6, 7],
    num_rotations=20000,
    max_clusters=30,
)
```

When no active mask is supplied, antibody CDR detection can be enabled by the default router for suitable Fab-like inputs.

### Unbound receptor flexibility

For unbound-unbound docking, enable a small receptor ensemble:

```python
result = se.dock_protein_protein(
    partner_a,
    partner_b,
    num_rotations=54000,
    max_clusters=50,
    refine_steps=60,
    rec_anm_modes=2,
    max_conformers=2,
    rec_anm_rmsd=1.2,
    lig_anm_modes=0,
)
```

The current unbound path uses:

1. the original receptor as a rigid control;
2. interface-relevant ANM modes rather than only global lowest-frequency modes;
3. bounded single-mode and pair-mode receptor conformers;
4. a low-budget pilot to select useful conformers;
5. local receptor induced-fit on top PocketBalanced candidates;
6. branch-aware merging so flexible conformers cannot erase the rigid baseline.

Recommended starting values are `rec_anm_modes=2`, `max_conformers=2`, and `rec_anm_rmsd=1.0–1.5`. More conformers increase runtime sharply because every retained receptor branch performs another FFT search.

For bound or rigid inputs, leave `rec_anm_modes=0` unless there is evidence that the input structure needs local adaptation.

### Sampling controls

The main PPI controls are:

| Parameter | Meaning |
| --- | --- |
| `num_rotations` | Global SO(3) sample budget |
| `dynamic_so3` | Adapt rotation count to ligand radius |
| `adaptive_sampling` | Enable complexity/profile-aware FFT budgets |
| `top_per_rotation` | Primary translation peaks per rotation |
| `secondary_peaks` | Additional spatially separated peaks |
| `max_hits` | Raw FFT hit cap |
| `zoom_top_k` | Rotations receiving local SO(3) zoom |
| `cluster_rmsd` | Ligand Cα RMSD cluster radius |
| `max_clusters` | Output/refinement cluster cap |
| `refine_steps` | 6-DOF physical refinement steps |
| `compute_sasa` | Compute buried SASA |
| `rec_anm_modes` | Receptor ANM mode count for unbound docking |
| `max_conformers` | Maximum selected receptor branches |
| `rec_anm_rmsd` | Target receptor conformer RMSD in Å |
| `lig_anm_modes` | Optional ligand ANM modes during refinement |
| `lig_anm_rmsd` | Target ligand ANM RMSD in Å |

A practical escalation order is: fix input chains and search geometry, increase rotations, increase translation peaks, then add a small receptor ensemble. Do not enable every flexibility option at once because it becomes difficult to identify which stage helped.

### TUI

```text
dock_ppi partner_a.cif chain=A partner_b.cif chain=B rotations=54000 clusters=50 refine=60 export=ppi_out
```

The command accepts `rec_anm_modes`, `max_conformers`, `rec_anm_rmsd`, `lig_anm_modes`, `lig_anm_rmsd`, `score_lua`, and `dump` options. See [`tui_and_secs.md`](tui_and_secs.md).

## DockQ evaluation

DockQ is an external evaluation against a native/reference complex:

```python
metrics = se.evaluate_ppi_dockq(
    native_receptor_cif="native_receptor.cif",
    native_ligand_cif="native_ligand.cif",
    ligand_chain="B",
    predicted_coords=result[0].coords,
)

print(metrics.dockq, metrics.fnat, metrics.irmsd, metrics.lrmsd)
```

Interpretation follows CAPRI-style thresholds exposed by the API. Do not use native coordinates, native contacts, or DockQ values as inputs to a blind search.

## Export and diagnostics

Python docking calls can write an export bundle:

```python
se.write_ppi_dock_bundle(
    result,
    "ppi_output",
    receptor=partner_a,
    ligand=partner_b,
    max_poses=20,
)
```

For ranking analysis, pass `dump_features="features.jsonl"` to PPI docking. The dump contains a context record and the retained pose features. It is intended for offline analysis and Lua weight development.

The raw FFT pool can be inspected from the benchmark harness with `--audit-sampling`. This is a diagnostic mode; native/reference structures are used only for post-run evaluation.

## Common failure modes

- **No useful poses**: verify chain IDs, atom naming, protonation, and whether the receptor/ligand roles were accidentally swapped.
- **All poses clash**: increase grid resolution/box margin, check alternate locations, and do not start with aggressive ANM amplitudes.
- **Good raw FFT candidates disappear**: inspect clustering and final ranking; raw FFT score alone is not the final physical score.
- **Unbound docking regresses**: keep the rigid control, start with two receptor modes, and compare the ensemble result with `rec_anm_modes=0` at the same rotation budget.
- **Lua scores do not change ranking**: check that the script returns one finite number and that lower values represent better poses.
