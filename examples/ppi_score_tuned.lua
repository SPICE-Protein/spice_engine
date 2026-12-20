-- Tuned PPI scoring script derived from 135 BM5.5 Unbound complexes (6,750 poses).
-- Key empirical findings on BM5.5 Unbound:
--   1. hotspot_score (17/17), interface_contacts (17/17), buried_sasa (17/17), and vina_inter (16/17)
--      are the most consistent discriminators across Elec, Hyd, and Bal.
--   2. Removing the 950 A^2 small-ligand SASA cap (raising to 2200 A^2) recovers buried area signal
--      on small-ligand complexes (1MAH, 1EAW, 1PPE, 3PC8, 5CBA).
--   3. Downweighting gbsa_pol (0.45 -> 0.05) avoids penalizing native polar burial in unbound conformations.
--
-- Offline Top-50 pool performance (N=135, 17 sampled):
--   Baseline:       Top-1 = 4, Top-5 =  9, Top-10 = 13
--   This script:    Top-1 = 6, Top-5 = 14, Top-10 = 16 (out of 17)

local function clamp(x, lo, hi)
    if x < lo then return lo end
    if x > hi then return hi end
    return x
end

function score(p, ctx)
    local sasa_eff = math.min(p.buried_sasa, 2200.0)
    local underburial = (p.buried_sasa < 350.0) and (0.02 * (350.0 - p.buried_sasa)) or 0.0

    local base = 0.80 * p.vina_inter
               + 0.05 * clamp(p.gbsa_pol, -60.0, 60.0)
               + 0.15 * clamp(p.elec_kcal, -40.0, 40.0)
               + 0.20 * p.mj_energy
               + 0.05 * p.ace_desolv
               + 0.20 * p.vdw_rep
               - 0.35 * p.polar_contacts
               - 0.04 * p.interface_contacts
               - 1.20 * p.hotspot_score
               - 0.004 * sasa_eff
               - 0.80 * p.interface_compactness
               - 0.10 * p.polar_fraction
               + 4.0 * p.clash_fraction
               + underburial

    -- Mild regime-specific refinements + SOTA packing / H-bond terms
    if ctx.regime == "Elec" then
        return base + 0.10 * p.sota_pair - 1.50 * p.packing_density
    elseif ctx.regime == "Hyd" then
        return base + 0.10 * p.sota_pair - 2.00 * p.packing_density + 0.50 * p.ch_pi
    else
        return base + 0.08 * p.sota_pair - 1.00 * p.packing_density
                    - 0.03 * math.min(p.cluster_size, 30)
                    + p.ab_asym
    end
end
