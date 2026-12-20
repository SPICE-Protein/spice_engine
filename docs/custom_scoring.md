# Custom PPI scoring with Lua

SPICE Engine can replace the built-in protein-protein docking ranking score with a Lua function. Lua runs after FFT search, clustering, physical refinement, and interface feature calculation.

Build the feature with:

```bash
cargo build --release --features lua-scoring
```

The Python docking bindings still require the Python feature as well:

```bash
cargo build --release --features python,lua-scoring
```

## Where Lua runs

```text
FFT / SO(3)
  -> translation peaks
  -> clustering
  -> 6-DOF refinement
  -> SASA / electrostatics / MJ / ACE / SOTA / CH-pi
  -> score(p, ctx)        # Lua runs here
  -> final ranking
```

Lua changes ranking only. It does not create new docking poses or change the FFT search. The function must be named `score`, accept `(p, ctx)`, and return one finite number. Lower values rank earlier.

```lua
function score(p, ctx)
    return 0.80 * p.vina_inter + 0.20 * p.mj_energy
end
```

## Pose fields: `p`

| Field | Type | Meaning |
| --- | --- | --- |
| `vina_inter` | number | Vina intermolecular energy, kcal/mol |
| `elec_kcal` | number | Screened electrostatic interface energy |
| `gbsa_pol` | number | GB-OBC2 polar binding term |
| `vdw_rep` | number | Soft repulsive vdW overlap term |
| `ace_desolv` | number | ACE desolvation score |
| `mj_energy` | number | Miyazawa-Jernigan residue-pair energy |
| `sota_pair` | number | SOTA pairwise interface energy |
| `lk_desolv` | number | Lazaridis-Karplus desolvation |
| `unsat_polar` | integer | Unsatisfied polar interface atoms |
| `packing_density` | number | Interface packing density |
| `ch_pi` | number | CH-pi interaction score |
| `arom_pro` | integer | Aromatic-proline contact count |
| `buried_sasa` | number | Buried SASA in Å² |
| `interface_contacts` | integer | Heavy-atom interface contacts |
| `polar_contacts` | integer | Favorable polar contacts |
| `clashes` | integer | Severe steric clashes |
| `hotspot_score` | number | Hotspot interface score |
| `cluster_size` | integer | FFT/ClusPro cluster population |
| `ab_asym` | number | Antibody CDR asymmetry score |
| `fft_score` | number | Raw FFT complementarity score |
| `rec_interface_residues` | integer | Receptor interface residue count |
| `lig_interface_residues` | integer | Ligand interface residue count |
| `rec_interface_coverage` | number | Receptor interface coverage |
| `lig_interface_coverage` | number | Ligand interface coverage |
| `interface_compactness` | number | Interface compactness |
| `polar_fraction` | number | Polar contacts divided by interface contacts |
| `clash_fraction` | number | Clash fraction |
| `interface_centroid_dist` | number | Interface centroid distance |
| `interface_reorg_proxy` | number | Local interface reorganization proxy |

Typical direction conventions:

- Energies such as `vina_inter`, `elec_kcal`, `gbsa_pol`, `mj_energy`, `ace_desolv`, and `sota_pair` are commonly favorable when more negative.
- `buried_sasa`, `polar_contacts`, `hotspot_score`, and `cluster_size` may be useful when larger, but should be balanced against clashes and overburial.
- `clashes`, `clash_fraction`, and `unsat_polar` should normally be penalized.
- `fft_score` is a search-stage complementarity score, not a calibrated binding free energy.

## Context fields: `ctx`

| Field | Type | Meaning |
| --- | --- | --- |
| `regime` | string | Routing regime: `Elec`, `Hyd`, or `Bal` |
| `rec_n` | integer | Receptor atom count |
| `lig_n` | integer | Ligand atom count |
| `is_small_lig` | boolean | Whether the ligand has fewer than 500 atoms |
| `elec_complementarity` | number | Surface electrostatic complementarity |
| `hydro_synergy` | number | Surface hydrophobic complementarity |
| `pocket_dominance` | number | Pocket dominance from the router |
| `rec_anm_modes` | integer | Receptor ANM mode count |
| `max_conformers` | integer | Maximum receptor conformer count |
| `rec_anm_rmsd` | number | Target receptor ANM RMSD in Å |
| `lig_anm_modes` | integer | Ligand ANM mode count |
| `lig_anm_rmsd` | number | Target ligand ANM RMSD in Å |

The route values mean:

- `Elec`: electrostatic-favored interface.
- `Hyd`: hydrophobic-patch interface.
- `Bal`: PocketBalanced or balanced interface.

## Example: robust balanced score

```lua
local function clamp(x, lo, hi)
    if x < lo then return lo end
    if x > hi then return hi end
    return x
end

function score(p, ctx)
    if p.clashes > 5 then
        return 1.0e9
    end

    local sasa = math.min(p.buried_sasa, 2200.0)
    local underburial = 0.0
    if p.buried_sasa < 350.0 then
        underburial = 0.02 * (350.0 - p.buried_sasa)
    end

    local base = 0.80 * p.vina_inter
               + 0.05 * clamp(p.gbsa_pol, -60.0, 60.0)
               + 0.15 * clamp(p.elec_kcal, -40.0, 40.0)
               + 0.20 * p.mj_energy
               + 0.05 * p.ace_desolv
               + 0.20 * p.vdw_rep
               - 0.35 * p.polar_contacts
               - 0.04 * p.interface_contacts
               - 1.20 * p.hotspot_score
               - 0.004 * sasa
               - 0.80 * p.interface_compactness
               - 0.10 * p.polar_fraction
               + 4.0 * p.clash_fraction
               + underburial

    if ctx.regime == "Elec" then
        return base + 0.10 * p.sota_pair - 1.50 * p.packing_density
    elseif ctx.regime == "Hyd" then
        return base + 0.10 * p.sota_pair - 2.00 * p.packing_density + 0.50 * p.ch_pi
    else
        return base + 0.08 * p.sota_pair
                    - 1.00 * p.packing_density
                    - 0.03 * math.min(p.cluster_size, 30)
                    + p.ab_asym
    end
end
```

## Example: unbound-aware scoring

For unbound docking, avoid rewarding a flexible branch only because it has a lower raw energy. Use interface quality and a mild reorganization penalty:

```lua
function score(p, ctx)
    local deformation = 0.0
    if ctx.rec_anm_modes > 0 then
        deformation = 0.15 * math.max(p.interface_reorg_proxy, 0.0)
    end

    local clash_penalty = 3.0 * p.clash_fraction + 0.5 * p.unsat_polar
    local contact_bonus = -0.03 * p.interface_contacts
    local burial_bonus = -0.004 * math.min(p.buried_sasa, 2200.0)

    return 0.80 * p.vina_inter
         + 0.20 * p.mj_energy
         + 0.15 * p.elec_kcal
         + 0.05 * p.gbsa_pol
         + contact_bonus
         + burial_bonus
         + clash_penalty
         + deformation
end
```

Keep the rigid baseline in the docking configuration. Lua should rank the candidate pool; it should not be used to hide a weak search or compensate for a missing receptor conformer.

## Use from Python

```python
result = se.dock_protein_protein(
    partner_a,
    partner_b,
    receptor_chain="A",
    ligand_chain="B",
    num_rotations=54000,
    max_clusters=50,
    refine_steps=60,
    score_lua="examples/ppi_score_tuned.lua",
    dump_features="run_features.jsonl",
)
```

The exact Python keyword is `score_lua`. The feature file is optional and is useful for offline analysis.

## Use from the TUI

```text
dock_ppi partner_a.cif chain=A partner_b.cif chain=B \
  rotations=54000 clusters=50 refine=60 \
  score_lua=examples/ppi_score_tuned.lua \
  dump=run_features.jsonl
```

## Use from Rust

```rust
use std::path::PathBuf;
use spice_engine::dock::ppi::{PpiDockConfig, dock_protein_protein};

let mut cfg = PpiDockConfig::default();
cfg.custom_score_lua = Some(PathBuf::from("score.lua"));
cfg.dump_features = Some(PathBuf::from("features.jsonl"));
let poses = dock_protein_protein(&receptor, &ligand, &cfg);
```

## Feature dump and offline analysis

When `dump_features` is set, SPICE writes JSONL records containing:

- one `context` record with routing and flexibility metadata;
- one `pose` record per retained pose;
- the complete Lua-visible feature table;
- pose coordinates and ranking metadata.

This makes it possible to compare weight changes without rerunning FFT search. A feature dump is a record of the retained candidate pool; it is not a replacement for evaluating new search or refinement settings.

## Failure handling

- Missing `score` function: the run fails with a script-load error.
- Lua runtime error: the run fails with the script error and pose context.
- Non-finite or invalid returned values: do not use them as a ranking signal; validate your script with a small test run first.
- Misspelled fields: Lua receives `nil`, which commonly causes an arithmetic error. Check the field tables above.

A minimal validation script is:

```lua
function score(p, ctx)
    assert(p.vina_inter ~= nil)
    assert(ctx.regime ~= nil)
    return p.vina_inter
end
```

## Shipped examples

- [`examples/ppi_score_tuned.lua`](../examples/ppi_score_tuned.lua): empirical PPI score with regime-specific terms and interface geometry.
- [`examples/pmi_score_example.lua`](../examples/pmi_score_example.lua): Lua scoring example for the installed scoring interface.

Use the tuned script as a starting point, then validate changes against a held-out benchmark. Do not tune weights and evaluate on the same native complexes without keeping a separate validation set.
