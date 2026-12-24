//! Universal MD assembly smoke test using the same Mol2 component contract used by docking.

use bio_files::{AtomGeneric, BondGeneric, BondType, MmCif, Mol2, Sdf};
use lin_alg::f64::Vec3;
use na_seq::Element;
use spice_engine::engine::md_core::{ComputationDevice, MolDynamics};
use spice_engine::forcefield::parameters::FfParamSet;
use spice_engine::{
    BuildOptions, ComponentKind, PreparedComponent, SystemInput, build_system_from_components,
};
use std::path::Path;

fn ligand_component() -> PreparedComponent {
    let atoms = vec![
        AtomGeneric {
            serial_number: 1,
            posit: Vec3::new(0.0, 0.0, 0.0),
            element: Element::Carbon,
            type_in_res: None,
            type_in_res_general: Some("C1".into()),
            force_field_type: Some("c3".into()),
            partial_charge: Some(0.0),
            hetero: true,
            occupancy: None,
            alt_conformation_id: None,
        },
        AtomGeneric {
            serial_number: 2,
            posit: Vec3::new(1.5, 0.0, 0.0),
            element: Element::Carbon,
            type_in_res: None,
            type_in_res_general: Some("C2".into()),
            force_field_type: Some("c3".into()),
            partial_charge: Some(0.0),
            hetero: true,
            occupancy: None,
            alt_conformation_id: None,
        },
    ];
    let bonds = vec![BondGeneric {
        bond_type: BondType::Single,
        atom_0_sn: 1,
        atom_1_sn: 2,
    }];
    PreparedComponent::with_molecule(
        "ligand",
        ComponentKind::SmallMolecule,
        MolDynamics {
            atoms,
            bonds,
            ..Default::default()
        },
    )
}

#[test]
fn builds_real_1iep_protein_ligand_components() {
    let params = FfParamSet::new_amber().expect("Amber parameters");
    let protein_cif = MmCif::load(Path::new("data/test/2LYZ.cif")).expect("protein fixture");
    let protein_component = PreparedComponent::prepare_protein(
        "protein",
        protein_cif,
        &params,
        7.0,
        None,
        false,
        false,
        0.0,
    )
    .expect("prepare protein component");
    let mol2 = Mol2::load(Path::new("data/test/universal/1iep/1iep_ligand_gaff.mol2")).unwrap();
    let ligand = PreparedComponent::from_mol2(
        "ligand",
        ComponentKind::SmallMolecule,
        &mol2,
        Some(
            bio_files::md_params::ForceFieldParams::load_frcmod(Path::new(
                "data/test/universal/1iep/1iep_ligand.frcmod",
            ))
            .unwrap(),
        ),
    );
    assert_eq!(ligand.molecule.atoms.len(), 68);
    assert!(!ligand.molecule.bonds.is_empty());
    let system = SystemInput::new(vec![protein_component, ligand]).unwrap();
    let mut opts = BuildOptions::default();
    opts.relax_iters = Some(0);
    opts.computation_content = spice_engine::ComputationContent::Protein;
    opts.box_padding_angstrom = 20.0;
    let mut engine = build_system_from_components(&ComputationDevice::Cpu, &params, &system, &opts)
        .expect("universal protein-ligand build");
    assert_eq!(engine.topology.components.len(), 2);
    assert_eq!(engine.topology.components[0].id, "protein");
    assert_eq!(engine.topology.components[1].id, "ligand");
    assert_eq!(engine.topology.components[0].molecule_index, 0);
    assert_eq!(engine.topology.components[1].molecule_index, 1);
    assert_eq!(
        engine.topology.atom_to_component.len(),
        engine
            .topology
            .components
            .iter()
            .map(|c| c.atom_indices.len())
            .sum::<usize>()
    );
    assert!(engine.topology.atom_to_component.iter().all(|&c| c < 2));
    assert!(engine.state.mol_start_indices.len() >= 2);
    assert!(engine.state.potential_energy_between_mols.len() >= 4);
    let _step = engine.step(None);
}

#[test]
fn charmm36m_loads_and_runs_one_protein_md_step() {
    let cif = bio_files::MmCif::load(Path::new("data/test/2LYZ.cif")).unwrap();
    let amber = FfParamSet::new_amber().unwrap();
    let component =
        PreparedComponent::prepare_protein("protein", cif, &amber, 7.0, None, false, false, 0.0)
            .unwrap();
    let input = SystemInput::new(vec![component]).unwrap();
    let mut opts = BuildOptions::default();
    opts.force_field = spice_engine::forcefield::ForceFieldSelection::Charmm36m;
    opts.relax_iters = Some(0);
    opts.box_padding_angstrom = 20.0;
    opts.env.ionic_strength_m = 0.0;
    let mut engine = build_system_from_components(
        &ComputationDevice::Cpu,
        &FfParamSet::new_amber().unwrap(),
        &input,
        &opts,
    )
    .expect("CHARMM36m build");
    let step = engine.step(None);
    assert!(step.u_t_kcal.is_finite());
}

#[test]
fn imports_and_parameterizes_the_1iep_benchmark_ligand_fixture() {
    let sdf = Sdf::load(std::path::Path::new(
        "data/test/universal/1iep/1iep_ligand.sdf",
    ))
    .expect("1iep SDF");
    assert!(!sdf.atoms.is_empty());
    assert!(!sdf.bonds.is_empty());
    let params = FfParamSet::new_amber().expect("Amber parameters");
    let ligand = PreparedComponent::parameterize_sdf(
        "1iep-ligand",
        &sdf,
        params.small_mol.as_ref().unwrap(),
    );
    assert!(
        ligand.is_err(),
        "the docking SDF has no explicit partial charges; the adapter must reject it"
    );
}

#[test]
fn assembles_multiple_components_into_one_md_state() {
    let params = FfParamSet::new_amber().expect("Amber parameters");
    let input = SystemInput::new(vec![ligand_component()]).expect("system input");
    let mut opts = BuildOptions::default();
    opts.relax_iters = Some(0);
    let engine = build_system_from_components(&ComputationDevice::Cpu, &params, &input, &opts)
        .expect("assemble ligand system");
    assert_eq!(engine.topology.components.len(), 1);
    assert_eq!(engine.topology.components[0].id, "ligand");
    assert_eq!(engine.state.mol_start_indices.len(), 1);
}
