-- Example external PPI scoring script for SPICE Engine (`--features lua-scoring --score-lua ...`).
-- Input:
--   p: pose features (vina_inter, elec_kcal, gbsa_pol, vdw_rep, ace_desolv, mj_energy,
--      sota_pair, lk_desolv, unsat_polar, packing_density, ch_pi, arom_pro,
--      buried_sasa, interface_contacts, polar_contacts, clashes, hotspot_score,
--      cluster_size, ab_asym, fft_score)
--   ctx: complex context (regime, rec_n, lig_n, is_small_lig,
--        elec_complementarity, hydro_synergy, pocket_dominance)
-- Output:
--   scalar energy score (lower = better rank)

local function clamp(x, lo, hi)
    if x < lo then return lo end
    if x > hi then return hi end
    return x
end

function score(p, ctx)
    local sasa_eff = ctx.is_small_lig and math.min(p.buried_sasa, 950.0) or p.buried_sasa
    local contacts = math.max(p.interface_contacts, 1)
    local polar_frac = p.polar_contacts / contacts
    local density_term = 2.0 * (p.vina_inter / math.max(p.interface_contacts, 20))
    local underburial = (p.buried_sasa < 350.0) and (0.02 * (350.0 - p.buried_sasa)) or 0.0

    if ctx.regime == "Elec" then
        local overburial = (p.buried_sasa > 2200.0 and polar_frac < 0.08)
            and (0.008 * (p.buried_sasa - 2200.0)) or 0.0
        local pol_term = 0.45 * clamp(p.gbsa_pol, -60.0, 60.0)
                       + 0.30 * clamp(p.elec_kcal, -40.0, 40.0)
        return 0.70 * p.vina_inter
             + density_term
             + 0.22 * p.sota_pair
             + 0.12 * p.lk_desolv
             + 0.25 * p.unsat_polar
             - 2.50 * p.packing_density
             + 0.50 * p.ch_pi
             + pol_term
             + 0.12 * p.vdw_rep
             - 0.65 * p.polar_contacts
             - 0.35 * p.hotspot_score
             - 0.0010 * sasa_eff
             + overburial + underburial
    elseif ctx.regime == "Hyd" then
        local cap = ctx.is_small_lig and 1050.0 or 2400.0
        local overburial = (p.buried_sasa > cap and polar_frac < 0.08)
            and (0.008 * (p.buried_sasa - cap)) or 0.0
        local is_hybrid = (p.arom_pro >= 4 and p.polar_contacts >= 6)
        local w_gb = is_hybrid and 0.50 or 0.35
        local w_el = is_hybrid and 0.25 or 0.0
        local w_pol = is_hybrid and 0.52 or 0.38
        local pol_term = w_gb * clamp(p.gbsa_pol, -55.0, 55.0)
                       + w_el * clamp(p.elec_kcal, -45.0, 45.0)
        return 0.80 * p.vina_inter
             + density_term
             + 0.22 * p.sota_pair
             + 0.20 * p.lk_desolv
             + 0.20 * p.ace_desolv
             + 0.25 * p.unsat_polar
             - 3.00 * p.packing_density
             + p.ch_pi
             + pol_term
             + 0.12 * p.vdw_rep
             - w_pol * p.polar_contacts
             - 0.55 * p.hotspot_score
             - 0.0015 * sasa_eff
             + overburial + underburial
    else
        local overburial = (p.buried_sasa > 2800.0 and polar_frac < 0.08)
            and (0.008 * (p.buried_sasa - 2800.0)) or 0.0
        local pol_term = 0.40 * clamp(p.gbsa_pol, -60.0, 60.0)
                       + 0.15 * clamp(p.elec_kcal, -40.0, 40.0)
        return 0.80 * p.vina_inter
             + density_term
             + 0.25 * p.mj_energy
             + 0.25 * p.ace_desolv
             + 0.15 * p.sota_pair
             + 0.08 * p.lk_desolv
             + 0.08 * p.unsat_polar
             - 1.50 * p.packing_density
             + 0.60 * p.ch_pi
             + pol_term
             + 0.12 * p.vdw_rep
             + p.ab_asym
             - 0.35 * p.polar_contacts
             - 0.35 * p.hotspot_score
             - 0.0040 * sasa_eff
             + overburial
             - 0.03 * math.min(p.cluster_size, 15)
    end
end
