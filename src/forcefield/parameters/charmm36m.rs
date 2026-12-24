//! CHARMM36m all-atom force-field adapter.
//!
//! The parameter assets are supplied by the CHARMM distribution. This adapter
//! exposes the protein, nucleic-acid, lipid, carbohydrate, and CGenFF files
//! without treating them as an Amber-format force field.

use crate::forcefield::{
    nonbonded::evaluate::evaluate_half_pairs,
    traits::{ForceField, PreparedForceField},
    types::{EnergyVirial, ForceBuffer, ForceFieldError, ForceFieldSystem, Resolution},
};
use bio_files::md_params::{
    AngleBendingParams, BondStretchingParams, DihedralParams, ForceFieldParams, LjParams,
};

#[derive(Clone, Debug, Default)]
pub struct Charmm36m;

/// Convert CHARMM36 parameter records into the engine's common parameter table.
/// CHARMM uses Rmin/2 for LJ radii; `ForceFieldParams` stores sigma.
pub fn parse_charmm_parameters(text: &str) -> Result<ForceFieldParams, ForceFieldError> {
    let mut out = ForceFieldParams::default();
    let mut section = "";
    for raw in text.lines() {
        let line = raw.split('!').next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with('*') {
            continue;
        }
        let upper = line.to_ascii_uppercase();
        if upper.starts_with("BONDS") {
            section = "BONDS";
            continue;
        }
        if upper.starts_with("ANGLES") {
            section = "ANGLES";
            continue;
        }
        if upper.starts_with("DIHEDRALS") {
            section = "DIHEDRALS";
            continue;
        }
        if upper.starts_with("IMPROPER") {
            section = "IMPROPER";
            continue;
        }
        if upper.starts_with("NONBONDED") {
            section = "NONBONDED";
            continue;
        }
        if upper.starts_with("END") || upper.starts_with("HBOND") || upper.starts_with("NBFIX") {
            continue;
        }
        let f: Vec<_> = line.split_whitespace().collect();
        if f.iter().any(|x| x == &"!" || x.starts_with('!')) {}
        let key = |n: usize| {
            f[..n]
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join("-")
        };
        let parse = |s: &str| {
            s.parse::<f32>()
                .map_err(|_| ForceFieldError(format!("invalid CHARMM value '{s}'")))
        };
        let result = match section {
            "BONDS" if f.len() >= 4 && f[2].parse::<f32>().is_ok() => {
                out.bond.insert(
                    (f[0].into(), f[1].into()),
                    BondStretchingParams {
                        atom_types: (f[0].into(), f[1].into()),
                        k_b: parse(f[2])?,
                        r_0: parse(f[3])?,
                        comment: None,
                    },
                );
                true
            }
            "ANGLES" if f.len() >= 5 && f[3].parse::<f32>().is_ok() => {
                out.angle.insert(
                    (f[0].into(), f[1].into(), f[2].into()),
                    AngleBendingParams {
                        atom_types: (f[0].into(), f[1].into(), f[2].into()),
                        k: parse(f[3])?,
                        theta_0: parse(f[4])?.to_radians(),
                        comment: None,
                    },
                );
                true
            }
            "DIHEDRALS" | "IMPROPER" if f.len() >= 7 && f[4].parse::<f32>().is_ok() => {
                let p = DihedralParams {
                    atom_types: (f[0].into(), f[1].into(), f[2].into(), f[3].into()),
                    barrier_height: parse(f[4])?,
                    periodicity: parse(f[5])?.abs() as u8,
                    phase: parse(f[6])?.to_radians(),
                    divider: 1,
                    comment: None,
                };
                if section == "DIHEDRALS" {
                    out.dihedral
                        .entry((f[0].into(), f[1].into(), f[2].into(), f[3].into()))
                        .or_default()
                        .push(p);
                } else {
                    out.improper
                        .entry((f[0].into(), f[1].into(), f[2].into(), f[3].into()))
                        .or_default()
                        .push(p);
                }
                true
            }
            "NONBONDED"
                if f.len() >= 3 && f[1].parse::<f32>().is_ok() && f[2].parse::<f32>().is_ok() =>
            {
                let eps = parse(f[1])?.abs();
                let rmin_half = parse(f[2])?;
                out.lennard_jones.insert(
                    f[0].into(),
                    LjParams {
                        atom_type: f[0].into(),
                        sigma: rmin_half * 2.0 / 1.12246205,
                        eps,
                    },
                );
                true
            }
            _ => false,
        };
        let _ = (result, key);
    }
    if out.lennard_jones.is_empty() {
        return Err(ForceFieldError(
            "CHARMM parameter file contained no NONBONDED records".into(),
        ));
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct Charmm36mPrepared {
    pub protein_topology: &'static str,
    pub protein_parameters: &'static str,
    pub nucleic_topology: &'static str,
    pub nucleic_parameters: &'static str,
    pub lipid_topology: &'static str,
    pub lipid_parameters: &'static str,
    pub cgenff_topology: &'static str,
    pub cgenff_parameters: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn converts_charmm_parameter_sections_to_common_tables() {
        let p = parse_charmm_parameters("BONDS\nCT1 CT2 300.0 1.5\nANGLES\nCT1 CT2 CT3 40.0 109.5\nDIHEDRALS\nCT1 CT2 CT3 CT4 0.2 2 180.0\nNONBONDED\nCT1 -0.12 1.9\n").unwrap();
        assert!(p.bond.contains_key(&("CT1".into(), "CT2".into())));
        assert!(
            p.angle
                .contains_key(&("CT1".into(), "CT2".into(), "CT3".into()))
        );
        assert!(
            p.dihedral
                .contains_key(&("CT1".into(), "CT2".into(), "CT3".into(), "CT4".into()))
        );
        assert!((p.lennard_jones["CT1"].eps - 0.12).abs() < 1e-6);
    }
}

impl ForceField for Charmm36m {
    type Prepared = Charmm36mPrepared;

    fn name(&self) -> &'static str {
        "charmm36m"
    }

    fn resolution(&self) -> Resolution {
        Resolution::ALL_ATOM
    }

    fn prepare(&self) -> Result<Self::Prepared, ForceFieldError> {
        // v1.3.9 web: the ~12 MB CHARMM `.rtf`/`.prm` blobs are `include_str!`
        // only under `heavy-forcefields` (default ON = bit-identical to 1.3.8).
        // The browser build turns the feature off so they never land in the
        // wasm Data section; asking for CHARMM there is a clean, honest error.
        #[cfg(feature = "heavy-forcefields")]
        {
            Ok(Charmm36mPrepared {
                protein_topology: include_str!("data/charmm/top_all36_prot.rtf"),
                protein_parameters: include_str!("data/charmm/par_all36m_prot.prm"),
                nucleic_topology: include_str!("data/charmm/top_all36_na.rtf"),
                nucleic_parameters: include_str!("data/charmm/par_all36_na.prm"),
                lipid_topology: include_str!("data/charmm/top_all36_lipid.rtf"),
                lipid_parameters: include_str!("data/charmm/par_all36_lipid.prm"),
                cgenff_topology: include_str!("data/charmm/top_all36_cgenff.rtf"),
                cgenff_parameters: include_str!("data/charmm/par_all36_cgenff.prm"),
            })
        }
        #[cfg(not(feature = "heavy-forcefields"))]
        Err(ForceFieldError(
            "charmm36m parameters are not compiled into this build (enable the `heavy-forcefields` feature)".to_string(),
        ))
    }
}

impl PreparedForceField for Charmm36mPrepared {
    fn name(&self) -> &'static str {
        "charmm36m"
    }

    fn resolution(&self) -> Resolution {
        Resolution::ALL_ATOM
    }

    fn evaluate(
        &self,
        system: &ForceFieldSystem<'_>,
        forces: &mut ForceBuffer,
    ) -> Result<EnergyVirial, ForceFieldError> {
        if forces.forces.len() != system.atoms.len() {
            return Err(ForceFieldError(format!(
                "force buffer length {} does not match atom count {}",
                forces.forces.len(),
                system.atoms.len()
            )));
        }
        evaluate_half_pairs(system, forces, 332.0522)
    }
}
