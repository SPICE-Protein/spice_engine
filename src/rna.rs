//! RNA structure input for the SPICE Engine.
//!
//! Folding and conformation generation belong to SPICE Model (for example
//! S4RNA). The Engine receives an already generated/selected 3D RNA structure
//! and prepares it for physical evaluation; it does not predict folding.

use std::str::FromStr;

use crate::engine::md_core::{FfMolType, MolDynamics};
use crate::forcefield::parameters::FfParamSet;
use crate::structure::{StructureInput, atoms_to_mmcif};
use crate::system::{ComponentKind, PreparedComponent};
use bio_files::md_params::NucleotideTemplate;

/// RNA uses the same atom-level transport contract as protein input. The type
/// alias keeps the S4RNA/Engine API explicitly aligned without introducing a
/// second wire format.
pub type RnaStructureInput = StructureInput;

pub fn validate_rna_input(input: &RnaStructureInput) -> Result<(), String> {
    if input.atoms.is_empty() {
        return Err("RnaStructureInput has no atoms".into());
    }
    if input
        .atoms
        .iter()
        .any(|atom| atom.res_name.trim().is_empty())
    {
        return Err("RnaStructureInput contains an atom with an empty residue name".into());
    }
    Ok(())
}

/// Build an Engine from an existing RNA 3D structure.
///
/// RNA topology and nucleic-acid parameter preparation are intentionally kept
/// separate from the protein builder and will be connected to the Amber/CHARMM
/// RNA adapters by the S4RNA integration work.
/// Prepare an explicit, already hydrogenated RNA structure as a universal MD component.
/// The current input contract requires all atoms to be present; folding and missing-atom
/// reconstruction remain upstream responsibilities.
pub fn prepare_rna_component(
    id: impl Into<String>,
    input: &RnaStructureInput,
    params: &FfParamSet,
) -> Result<PreparedComponent, String> {
    validate_rna_input(input)?;
    let mut cif = atoms_to_mmcif(input)?;
    let map = params
        .rna_ff_q_map
        .as_ref()
        .ok_or("FfParamSet has no RNA charge map")?;
    for residue in &cif.residues {
        let name = match &residue.res_type {
            bio_files::ResidueType::Other(name) => name.to_ascii_uppercase(),
            _ => {
                return Err(format!(
                    "RNA residue {} is not a nucleotide template",
                    residue.serial_number
                ));
            }
        };
        let base = name.trim_start_matches(['R', 'D']);
        let suffix = match residue.end {
            bio_files::ResidueEnd::NTerminus => "5",
            bio_files::ResidueEnd::CTerminus => "3",
            _ => "",
        };
        let template = NucleotideTemplate::from_str(&format!("{base}{suffix}"))
            .or_else(|_| NucleotideTemplate::from_str(base))
            .map_err(|_| format!("unsupported RNA residue '{name}'"))?;
        let charges = map
            .get(&template)
            .ok_or_else(|| format!("missing RNA library template for '{name}'"))?;
        for sn in &residue.atom_sns {
            let atom = cif
                .atoms
                .iter_mut()
                .find(|a| a.serial_number == *sn)
                .ok_or("RNA atom serial missing")?;
            let atom_name = atom.type_in_res_general.clone().unwrap_or_default();
            let charge = charges
                .iter()
                .find(|c| c.type_in_res == atom_name)
                .ok_or_else(|| {
                    format!("RNA atom '{atom_name}' in '{name}' has no RNA library mapping")
                })?;
            atom.force_field_type = Some(charge.ff_type.clone());
            atom.partial_charge = Some(charge.charge);
        }
    }
    let bonds = bio_files::create_bonds(&cif.atoms);
    if bonds.is_empty() {
        return Err(
            "RNA covalent bonds could not be inferred from the supplied coordinates".into(),
        );
    }
    Ok(PreparedComponent {
        id: id.into(),
        kind: ComponentKind::Rna,
        molecule: MolDynamics {
            ff_mol_type: FfMolType::Rna,
            atoms: cif.atoms,
            bonds,
            ..Default::default()
        },
        protein_topology: None,
    })
}

pub fn build_rna_from_input(
    dev: &crate::engine::md_core::ComputationDevice,
    param_set: &FfParamSet,
    input: &RnaStructureInput,
    opts: &crate::builder::BuildOptions,
) -> Result<crate::engine::SpiceEngine, String> {
    if opts.computation_content != crate::forcefield::ComputationContent::Rna {
        return Err("build_rna_from_input requires ComputationContent::Rna".into());
    }
    let component = prepare_rna_component("rna", input, param_set)?;
    let system = crate::system::SystemInput::new(vec![component])?;
    crate::builder::build_system_from_components(dev, param_set, &system, opts)
}
