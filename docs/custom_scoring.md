# Custom Scoring Functions for Docking

SPICE Engine supports Lua-based custom scoring functions for protein-protein docking. This lets you override or extend the built-in composite scoring without recompiling the engine.

Requires the `lua-scoring` feature:
```bash
cargo build --release --features lua-scoring
```

---

## 1. How It Works

After the built-in refinement pipeline produces poses and computes 20 physics features per pose, your Lua script's `score(p, ctx)` function is called once per pose. Its return value replaces the built-in ranking score. Lower scores rank higher (better binding predicted).

The pipeline:
```
SO(3) rotation sampling
    → 3D FFT translation scan
    → ClusPro clustering
    → 6-DOF BFGS refinement
    → GB-OBC2 / CH-pi / SASA computation
    → score(p, ctx)   ← your function called here
    → ranked output
```

---

## 2. The Scoring Function Contract

Your script must define a function named `score` that accepts two Lua table arguments and returns a single number:

```lua
function score(p, ctx)
    -- p: pose features (20 physics fields)
    -- ctx: complex-level context (7 fields)
    -- return: a scalar (lower = better rank)
    return 0.80 * p.vina_inter + 0.20 * p.mj_energy
end
```

The script is loaded once per docking run, then `score` is called once per pose.

---

## 3. Pose Features (`p`)

All fields are numbers (`f64`) except `unsat_polar`, `arom_pro`, `interface_contacts`, `polar_contacts`, `clashes`, and `cluster_size`, which are integers.

| Field | Type | Description |
| --- | --- | --- |
| `p.vina_inter` | float | Vina inter-molecular component (kcal/mol) |
| `p.elec_kcal` | float | Electrostatic binding energy (kcal/mol) |
| `p.gbsa_pol` | float | GB-OBC2 polar solvation term (kcal/mol) |
| `p.vdw_rep` | float | vdW repulsion term |
| `p.ace_desolv` | float | ACE atomic contact energy desolvation |
| `p.mj_energy` | float | Miyazawa-Jernigan pairwise statistical energy |
| `p.sota_pair` | float | SOTA pairwise interface energy |
| `p.lk_desolv` | float | Lazaridis-Karplus desolvation |
| `p.unsat_polar` | int | Number of unsatisfied polar atoms at interface |
| `p.packing_density` | float | Interface packing density |
| `p.ch_pi` | float | CH-pi interaction score |
| `p.arom_pro` | int | Aromatic-proline contact count |
| `p.buried_sasa` | float | Buried solvent-accessible surface area (Å²) |
| `p.interface_contacts` | int | Total heavy-atom contacts across interface |
| `p.polar_contacts` | int | Polar (H-bond donor/acceptor) contacts |
| `p.clashes` | int | Steric clashes at interface |
| `p.hotspot_score` | float | Computed hotspot contribution |
| `p.cluster_size` | int | ClusPro cluster size (larger = wider funnel) |
| `p.ab_asym` | float | Antibody CDR asymmetry score (0 for non-antibody) |
| `p.fft_score` | float | Raw FFT translation scan score |

---

## 4. Complex Context (`ctx`)

| Field | Type | Description |
| --- | --- | --- |
| `ctx.regime` | string | Routing regime: `"Elec"`, `"Hyd"`, or `"Bal"` |
| `ctx.rec_n` | int | Receptor atom count |
| `ctx.lig_n` | int | Ligand atom count |
| `ctx.is_small_lig` | bool | Ligand has fewer than 500 atoms |
| `ctx.elec_complementarity` | float | Surface electrostatic complementarity score |
| `ctx.hydro_synergy` | float | Surface hydrophobic complementarity score |
| `ctx.pocket_dominance` | float | Fraction of interface near receptor pocket |

Regimes:
- `"Elec"`: Electrostatic-favored interface (charge-charge driven)
- `"Hyd"`: Hydrophobic-patch interface
- `"Bal"`: Balanced (pocket-dominant or antibody-antigen)

---

## 5. Example Scripts

### 5.1 Simple Linear Combination

```lua
-- simple.lua: basic linear combination
function score(p, ctx)
    return 0.80 * p.vina_inter
         + 0.20 * p.mj_energy
         + 0.15 * p.elec_kcal
         - 0.004 * p.buried_sasa
         - 1.20 * p.hotspot_score
end
```

### 5.2 Regime-Aware Scoring

This mirrors the built-in scoring but with custom weights:

```lua
-- regime_aware.lua
local function clamp(x, lo, hi)
    if x < lo then return lo end
    if x > hi then return hi end
    return x
end

function score(p, ctx)
    local sasa_eff = math.min(p.buried_sasa, 2200.0)
    local underburial = (p.buried_sasa < 350.0)
                        and 0.02 * (350.0 - p.buried_sasa)
                        or 0.0

    local base = 0.80 * p.vina_inter
               + 0.05 * clamp(p.gbsa_pol, -60.0, 60.0)
               + 0.15 * clamp(p.elec_kcal, -40.0, 40.0)
               + 0.20 * p.mj_energy
               + 0.20 * p.vdw_rep
               - 0.35 * p.polar_contacts
               - 0.04 * p.interface_contacts
               - 1.20 * p.hotspot_score
               - 0.004 * sasa_eff
               + underburial

    if ctx.regime == "Elec" then
        return base + 0.10 * p.sota_pair - 1.50 * p.packing_density
    elseif ctx.regime == "Hyd" then
        return base + 0.10 * p.sota_pair - 2.00 * p.packing_density + 0.50 * p.ch_pi
    else  -- Bal
        return base + 0.08 * p.sota_pair - 1.00 * p.packing_density
                    - 0.03 * math.min(p.cluster_size, 30)
                    + p.ab_asym
    end
end
```

### 5.3 Hotspot-Penalty Script

For targets where known hotspot residues should anchor the prediction:

```lua
-- hotspot_focus.lua: penalize poses not covering known hotspots
function score(p, ctx)
    -- Heavy penalty for missed hotspots
    local hotspot_pen = (p.hotspot_score < 0.3) and 5.0 or 0.0

    return 0.80 * p.vina_inter
         + 0.20 * p.mj_energy
         - 1.50 * p.hotspot_score
         - 0.004 * p.buried_sasa
         + hotspot_pen
end
```

### 5.4 Clash-Filtered Scoring

Discard poses with severe clashes:

```lua
-- clash_free.lua: assign a large penalty to clashing poses
function score(p, ctx)
    if p.clashes > 5 then
        return 1e9  -- Push to end of ranking
    end
    return 0.80 * p.vina_inter
         + 0.20 * p.mj_energy
         - 0.004 * p.buried_sasa
end
```

The example scripts shipped with the engine are in `examples/ppi_score_example.lua` and `examples/ppi_score_tuned.lua`.

---

## 6. Using a Custom Script

### Python

```python
import spice_engine as se

result = se.dock_protein_protein(
    "receptor.cif",
    "receptor_chain",
    "ligand.cif",
    "ligand_chain",
    custom_score_lua="custom_score.lua",   # path to your Lua file
)
```

### TUI / .secs

```text
dock_ppi partner.cif chain=B rotations=70000 score_lua=custom_score.lua
```

### Rust

```rust
let mut cfg = PpiDockConfig::default();
cfg.custom_score_lua = Some(PathBuf::from("custom_score.lua"));
let poses = dock_protein_protein(&rec, &lig, &cfg);
```

---

## 7. Debugging Scripts

Errors from Lua appear as panics in release, or as Python `ValueError` from the Python API. Test your script with a minimal case first:

```lua
-- test.lua: print all features for the first pose
function score(p, ctx)
    -- Uncomment to dump features (only practical in headless/REPL mode)
    -- print("vina="..p.vina_inter.." elec="..p.elec_kcal.." sasa="..p.buried_sasa)
    return p.vina_inter
end
```

Common mistakes:
- Misspelling a feature name: Lua returns `nil`, arithmetic with `nil` returns `NaN`, which sorts to the end of the pose list rather than erroring
- Missing `function score(p, ctx)` definition: the engine raises an error on script load
- Returning `nil` instead of a number: becomes a Lua runtime error mid-run

---

## 8. Feature Quick Reference

Lower values of these features generally indicate better binding:

| Feature | Favorable direction | Note |
| --- | --- | --- |
| `vina_inter` | Negative | Main binding energy term |
| `elec_kcal` | Negative | Favorable for charge complementarity |
| `gbsa_pol` | Negative | Polar solvation; often penalizes burial |
| `mj_energy` | Negative | Statistical residue-residue preference |
| `ace_desolv` | Negative | Atomic desolvation |
| `buried_sasa` | Large (Å²) | More burial = tighter interface |
| `hotspot_score` | Large | Weight on predicted hotspot residues |
| `clashes` | 0 | Steric violations |
| `polar_contacts` | Moderate | H-bonds at interface |
| `cluster_size` | Large | Broad funnel = more robust prediction |
