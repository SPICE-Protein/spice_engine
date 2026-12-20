-- Example external PMI (protein–small-molecule) scoring script for SPICE Engine.
-- Usage: build with `--features lua-scoring` and pass `--score-lua pmi_score_example.lua`
-- Input:
--   p: pose features (vina_inter, vina_intra, affinity, inter, intra,
--      num_ligand_atoms, num_rotatable_bonds, torsdof, num_heavy_atoms,
--      num_h_bond_donors, num_h_bond_acceptors, hydrophobic_contacts,
--      polar_contacts, clashes, min_contact_dist, vdw_rep_total)
--   ctx: complex context (rec_n, lig_n, pocket_volume, pocket_druggability, scoring)
-- Output:
--   scalar energy score (lower = better rank, like Vina affinity)

local function clamp(x, lo, hi)
    if x < lo then return lo end
    if x > hi then return hi end
    return x
end

function score(p, ctx)
    -- Penalty for steric clashes and vdW repulsion
    local clash_pen = 0.5 * p.clashes + 0.01 * clamp(p.vdw_rep_total, 0.0, 100.0)

    -- Pocket size scaling: slightly penalize very large open pockets (less selectivity)
    local pocket_pen = 0.0
    if ctx.pocket_volume > 800.0 then
        pocket_pen = 0.3
    end

    if ctx.scoring == "vina" or ctx.scoring == "vinardo" then
        return 0.80 * p.vina_inter
             - 0.20 * p.polar_contacts
             - 0.08 * math.min(p.hydrophobic_contacts, 20)
             + clash_pen
             + pocket_pen
    else
        -- AutoDock 4.2: use raw inter directly
        return 0.90 * p.inter
             - 0.15 * p.polar_contacts
             - 0.05 * math.min(p.hydrophobic_contacts, 20)
             + clash_pen
    end
end
