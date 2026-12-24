//! Universal simulation-system descriptors.

use crate::engine::md_core::MolDynamics;
use crate::engine::md_core::param_inference::update_small_mol_params;
use crate::forcefield::parameters::{CoarseGrainedTopology, prepare_peptide_mmcif};
use crate::topology::ProteinTopology;
use bio_files::{
    AtomGeneric, BondGeneric, MmCif, md_params::ForceFieldParams, mol2::Mol2, sdf::Sdf,
};
use na_seq::Element;

fn kind_name(kind: ComponentKind) -> &'static str {
    match kind {
        ComponentKind::Protein => "protein",
        ComponentKind::Rna => "RNA",
        ComponentKind::Dna => "DNA",
        ComponentKind::SmallMolecule => "small molecule",
        ComponentKind::Lipid => "lipid",
        ComponentKind::Carbohydrate => "carbohydrate",
        ComponentKind::CoarseGrained => "coarse grained",
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComponentKind {
    Protein,
    Rna,
    Dna,
    SmallMolecule,
    Lipid,
    Carbohydrate,
    CoarseGrained,
}

impl ComponentKind {
    pub const fn ff_mol_type(self) -> crate::engine::md_core::FfMolType {
        match self {
            Self::Protein => crate::engine::md_core::FfMolType::Peptide,
            Self::Rna => crate::engine::md_core::FfMolType::Rna,
            Self::Dna => crate::engine::md_core::FfMolType::Dna,
            Self::SmallMolecule => crate::engine::md_core::FfMolType::SmallOrganic,
            Self::Lipid => crate::engine::md_core::FfMolType::Lipid,
            Self::Carbohydrate => crate::engine::md_core::FfMolType::Carbohydrate,
            Self::CoarseGrained => crate::engine::md_core::FfMolType::SmallOrganic,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PreparedComponent {
    pub id: String,
    pub kind: ComponentKind,
    pub molecule: MolDynamics,
    pub protein_topology: Option<ProteinTopology>,
}

impl PreparedComponent {
    pub fn small_molecule_from_mol2(
        id: impl Into<String>,
        mol: &Mol2,
        specific_params: Option<ForceFieldParams>,
    ) -> Self {
        Self::from_mol2(id, ComponentKind::SmallMolecule, mol, specific_params)
    }

    pub fn small_molecule_from_sdf(
        id: impl Into<String>,
        mol: &Sdf,
        specific_params: Option<ForceFieldParams>,
    ) -> Result<Self, String> {
        if mol.atoms.iter().any(|a| a.partial_charge.is_none()) {
            return Err("small-molecule SDF requires explicit partial charges; use prepare_small_molecule_from_sdf after supplying charges".into());
        }
        if mol.atoms.iter().any(|a| a.force_field_type.is_none()) {
            return Err("small-molecule SDF requires explicit GAFF atom types; use prepare_small_molecule_from_sdf for GAFF typing".into());
        }
        Ok(Self {
            id: id.into(),
            kind: ComponentKind::SmallMolecule,
            molecule: MolDynamics::from_sdf(mol, specific_params),
            protein_topology: None,
        })
    }

    /// Build a prepared component from a Mol2 whose atom types and charges are
    /// already assigned. This is the common adapter for ligand, lipid and
    /// carbohydrate files; missing charges are rejected by MdState at assembly.
    pub fn from_mol2(
        id: impl Into<String>,
        kind: ComponentKind,
        mol: &Mol2,
        specific_params: Option<ForceFieldParams>,
    ) -> Self {
        let mut molecule = MolDynamics::from_mol2(mol, specific_params);
        molecule.ff_mol_type = kind.ff_mol_type();
        Self {
            id: id.into(),
            kind,
            molecule,
            protein_topology: None,
        }
    }

    pub fn from_sdf(
        id: impl Into<String>,
        kind: ComponentKind,
        mol: &Sdf,
        specific_params: Option<ForceFieldParams>,
    ) -> Result<Self, String> {
        if mol.atoms.iter().any(|a| a.partial_charge.is_none()) {
            return Err(format!(
                "{} SDF requires explicit partial charges",
                kind_name(kind)
            ));
        }
        if mol.atoms.iter().any(|a| a.force_field_type.is_none()) {
            return Err(format!(
                "{} SDF requires explicit force-field atom types",
                kind_name(kind)
            ));
        }
        let mut molecule = MolDynamics::from_sdf(mol, specific_params);
        molecule.ff_mol_type = kind.ff_mol_type();
        Ok(Self {
            id: id.into(),
            kind,
            molecule,
            protein_topology: None,
        })
    }

    /// Parameterize a small molecule from a parsed SDF using the rule-based
    /// GAFF2/Antechamber adapter. Charges must already be present in the file.
    pub fn prepare_small_molecule_from_sdf(
        id: impl Into<String>,
        mol: &Sdf,
        params: &ForceFieldParams,
    ) -> Result<Self, String> {
        let mut atoms = mol.atoms.clone();
        let specific = update_small_mol_params(&mut atoms, &mol.bonds, None, params)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            id: id.into(),
            kind: ComponentKind::SmallMolecule,
            molecule: MolDynamics {
                ff_mol_type: ComponentKind::SmallMolecule.ff_mol_type(),
                atoms,
                bonds: mol.bonds.clone(),
                mol_specific_params: Some(specific),
                ..Default::default()
            },
            protein_topology: None,
        })
    }

    pub fn parameterize_sdf(
        id: impl Into<String>,
        mol: &Sdf,
        params: &ForceFieldParams,
    ) -> Result<Self, String> {
        Self::prepare_small_molecule_from_sdf(id, mol, params)
    }

    pub fn prepare_protein(
        id: impl Into<String>,
        mut protein: MmCif,
        params: &crate::forcefield::parameters::FfParamSet,
        ph: f32,
        custom_protonation: Option<
            &std::collections::HashMap<usize, na_seq::AminoAcidProtenationVariant>,
        >,
        strict_incomplete_residues: bool,
        repair_missing_sidechains: bool,
        redox_reducing: f32,
    ) -> Result<Self, String> {
        let ff_map = params
            .peptide_ff_q_map
            .as_ref()
            .ok_or("FfParamSet has no peptide charge map")?;
        let (bonds, _) = prepare_peptide_mmcif(
            &mut protein,
            ff_map,
            ph,
            custom_protonation,
            strict_incomplete_residues,
            repair_missing_sidechains,
            redox_reducing,
        )
        .map_err(|e| e.to_string())?;
        let topology = ProteinTopology::from_prepared(&protein)?;
        Ok(Self {
            id: id.into(),
            kind: ComponentKind::Protein,
            molecule: MolDynamics {
                ff_mol_type: ComponentKind::Protein.ff_mol_type(),
                atoms: protein.atoms,
                bonds,
                ..Default::default()
            },
            protein_topology: Some(topology),
        })
    }

    pub fn from_coarse_grained_topology(
        id: impl Into<String>,
        topology: &CoarseGrainedTopology,
    ) -> Result<Self, String> {
        if topology.beads.is_empty() {
            return Err("coarse-grained topology has no beads".into());
        }
        let atoms = topology
            .beads
            .iter()
            .enumerate()
            .map(|(i, bead)| AtomGeneric {
                serial_number: (i + 1) as u32,
                posit: lin_alg::f64::Vec3::new(
                    bead.position.x as f64,
                    bead.position.y as f64,
                    bead.position.z as f64,
                ),
                element: Element::Carbon,
                type_in_res: None,
                type_in_res_general: Some(bead.name.clone()),
                force_field_type: Some(bead.name.clone()),
                partial_charge: Some(0.0),
                hetero: true,
                occupancy: None,
                alt_conformation_id: None,
            })
            .collect();
        let bonds = topology
            .bonds
            .iter()
            .map(|&(a, b)| BondGeneric {
                bond_type: bio_files::BondType::Single,
                atom_0_sn: (a + 1) as u32,
                atom_1_sn: (b + 1) as u32,
            })
            .collect();
        Ok(Self::with_molecule(
            id,
            ComponentKind::CoarseGrained,
            MolDynamics {
                atoms,
                bonds,
                ff_mol_type: ComponentKind::CoarseGrained.ff_mol_type(),
                ..Default::default()
            },
        ))
    }

    pub fn with_molecule(
        id: impl Into<String>,
        kind: ComponentKind,
        molecule: MolDynamics,
    ) -> Self {
        Self {
            id: id.into(),
            kind,
            molecule,
            protein_topology: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SystemInput {
    pub components: Vec<PreparedComponent>,
}

impl SystemInput {
    pub fn new(components: Vec<PreparedComponent>) -> Result<Self, String> {
        if components.is_empty() {
            return Err("SystemInput has no components".into());
        }
        let mut ids = std::collections::HashSet::new();
        for c in &components {
            if c.id.trim().is_empty() {
                return Err("system component has an empty id".into());
            }
            if !ids.insert(c.id.clone()) {
                return Err(format!("duplicate component id '{}'", c.id));
            }
        }
        Ok(Self { components })
    }
}

#[derive(Clone, Debug)]
pub struct ComponentTopology {
    pub id: String,
    pub kind: ComponentKind,
    pub molecule_index: usize,
    pub atom_indices: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct SystemTopology {
    pub components: Vec<ComponentTopology>,
    pub atom_to_component: Vec<usize>,
    pub protein: Option<ProteinTopology>,
}

impl SystemTopology {
    pub fn component(&self, id: &str) -> Option<&ComponentTopology> {
        self.components.iter().find(|c| c.id == id)
    }
    pub fn interactions(&self, matrix: &[f64]) -> Vec<ComponentInteraction> {
        let n = self.components.len();
        if matrix.len() != n * n {
            return Vec::new();
        }
        (0..n)
            .flat_map(|i| {
                ((i + 1)..n).map(move |j| ComponentInteraction {
                    component_a: self.components[i].id.clone(),
                    component_b: self.components[j].id.clone(),
                    energy_kcal: matrix[i * n + j],
                })
            })
            .collect()
    }
}

impl SystemTopology {
    pub fn protein_topology(&self) -> Option<&ProteinTopology> {
        self.protein.as_ref()
    }
}

// Existing protein metrics and mutation code still use the historical topology
// view. Keep that view available while universal callers use `protein_topology()`.
impl std::ops::Deref for SystemTopology {
    type Target = ProteinTopology;
    fn deref(&self) -> &Self::Target {
        self.protein
            .as_ref()
            .expect("protein topology requested for a non-protein system")
    }
}

#[derive(Clone, Debug)]
pub struct ComponentInteraction {
    pub component_a: String,
    pub component_b: String,
    pub energy_kcal: f64,
}
