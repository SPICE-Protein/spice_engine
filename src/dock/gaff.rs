//! Build docking inputs straight from engine data instead of PDBQT files:
//! small-molecule ligands from GAFF2-typed atoms + bonds (`bio_files::AtomGeneric`,
//! the same data `MolDynamics` carries) and receptors from a built [`SpiceEngine`].
//!
//! Atom typing and the torsion tree follow what Meeko/AutoDockTools write into PDBQT:
//! AutoDock atom types from element + hybridisation (GAFF2 type / bond orders),
//! non-polar hydrogens merged into their carbon, rotatable bonds = acyclic single
//! bonds between non-terminal heavy atoms (amides excluded), root = largest rigid group.

use std::collections::{HashMap, HashSet, VecDeque};

use bio_files::{AtomGeneric, BondGeneric, BondType};

use super::atom::*;
use super::ligand::Ligand;
use super::pdbqt::{PChild, PNode, PTree, ParseError, Receptor, err};
use crate::engine::SpiceEngine;
use crate::pocket::CHARGE_UNIT_SCALER;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    Single,
    Double,
    Triple,
    Aromatic,
    /// Partial double bond (amide); treated as rigid.
    Amide,
}

/// A ligand atom as the engine holds it.
#[derive(Clone, Debug)]
pub struct MolAtom {
    /// Element symbol, e.g. `"C"`, `"Cl"`.
    pub symbol: String,
    /// GAFF/GAFF2 type (`"ca"`, `"n3"`, ...), if known.
    pub ff_type: Option<String>,
    pub pos: [f64; 3],
    /// Partial charge in elementary charge units.
    pub charge: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MolBond {
    pub a: usize,
    pub b: usize,
    pub order: Order,
}

fn ad_for_metal(sym: &str) -> Option<u8> {
    Some(match sym {
        "Mg" => AD_MG,
        "Mn" => AD_MN,
        "Zn" => AD_ZN,
        "Ca" => AD_CA,
        "Fe" => AD_FE,
        _ => return None,
    })
}

/// AutoDock type for one atom, from the molecular graph.
fn ligand_ad_type(
    i: usize,
    atoms: &[MolAtom],
    nb: &[Vec<(usize, Order)>],
) -> Result<u8, ParseError> {
    let a = &atoms[i];
    let ff = a.ff_type.as_deref().unwrap_or("");
    let has_h = nb[i].iter().any(|(j, _)| atoms[*j].symbol == "H");
    let heavy = nb[i]
        .iter()
        .filter(|(j, _)| atoms[*j].symbol != "H")
        .count();
    let multiple = nb[i]
        .iter()
        .any(|(_, o)| matches!(o, Order::Double | Order::Triple | Order::Aromatic));
    Ok(match a.symbol.as_str() {
        "H" => {
            let polar = nb[i]
                .iter()
                .any(|(j, _)| matches!(atoms[*j].symbol.as_str(), "N" | "O" | "S"));
            if polar { AD_HD } else { AD_H }
        }
        "C" => {
            let arom = nb[i].iter().any(|(_, o)| *o == Order::Aromatic)
                || matches!(ff, "ca" | "cp" | "cq" | "c6");
            if arom { AD_A } else { AD_C }
        }
        "N" => {
            let ff_acceptor = matches!(ff, "nb" | "nc" | "nd" | "ne" | "nf" | "n2" | "n1");
            let generic = ff.is_empty() && multiple && heavy <= 2;
            if !has_h && (ff_acceptor || generic) {
                AD_NA
            } else {
                AD_N
            }
        }
        "O" => AD_OA,
        "S" => {
            if !has_h && heavy <= 2 {
                AD_SA
            } else {
                AD_S
            }
        }
        "P" => AD_P,
        "F" => AD_F,
        "Cl" => AD_CL,
        "Br" => AD_BR,
        "I" => AD_I,
        "Si" => AD_SI,
        s => match ad_for_metal(s) {
            Some(t) => t,
            None => return err(format!("no AutoDock atom type for element {s}")),
        },
    })
}

/// Build a torsion tree (`PTree`) from engine atoms and bonds.
pub fn tree_from_mol(atoms: &[MolAtom], bonds: &[MolBond]) -> Result<PTree, ParseError> {
    let n = atoms.len();
    if n == 0 {
        return err("empty molecule");
    }
    let mut nb: Vec<Vec<(usize, Order)>> = vec![Vec::new(); n];
    for b in bonds {
        if b.a >= n || b.b >= n || b.a == b.b {
            return err("bond refers to a missing atom");
        }
        nb[b.a].push((b.b, b.order));
        nb[b.b].push((b.a, b.order));
    }
    let ad: Vec<u8> = (0..n)
        .map(|i| ligand_ad_type(i, atoms, &nb))
        .collect::<Result<_, _>>()?;

    // charges: merge non-polar hydrogens into their heavy neighbour (AutoDock convention)
    let mut charge: Vec<f64> = atoms.iter().map(|a| a.charge).collect();
    for i in 0..n {
        if ad[i] == AD_H {
            if let Some(&(j, _)) = nb[i].first() {
                charge[j] += charge[i];
                charge[i] = 0.0;
            }
        }
    }

    // ring bonds: a bond is in a ring iff its endpoints stay connected without it
    let connected_without = |u: usize, v: usize| -> bool {
        let mut seen = vec![false; n];
        let mut q = VecDeque::from([u]);
        seen[u] = true;
        while let Some(x) = q.pop_front() {
            for &(y, _) in &nb[x] {
                if (x == u && y == v) || (x == v && y == u) {
                    continue;
                }
                if !seen[y] {
                    if y == v {
                        return true;
                    }
                    seen[y] = true;
                    q.push_back(y);
                }
            }
        }
        false
    };
    let heavy_deg = |i: usize| {
        nb[i]
            .iter()
            .filter(|(j, _)| atoms[*j].symbol != "H")
            .count()
    };
    let has_triple = |i: usize| nb[i].iter().any(|(_, o)| *o == Order::Triple);
    let is_carbonyl_c = |i: usize| {
        atoms[i].symbol == "C"
            && nb[i]
                .iter()
                .any(|&(k, o)| o == Order::Double && matches!(atoms[k].symbol.as_str(), "O" | "S"))
    };
    let is_amide_pair = |i: usize, j: usize| {
        let (fi, fj) = (atoms[i].ff_type.as_deref(), atoms[j].ff_type.as_deref());
        matches!((fi, fj), (Some("c"), Some("n")) | (Some("n"), Some("c")))
            || matches!((fi, fj), (Some("c"), Some("ns")) | (Some("ns"), Some("c")))
            || (is_carbonyl_c(i) && atoms[j].symbol == "N")
            || (is_carbonyl_c(j) && atoms[i].symbol == "N")
    };
    let mut rotatable: HashSet<(usize, usize)> = HashSet::new();
    for b in bonds {
        let (u, v) = (b.a.min(b.b), b.a.max(b.b));
        if b.order != Order::Single || atoms[u].symbol == "H" || atoms[v].symbol == "H" {
            continue;
        }
        if heavy_deg(u) < 2
            || heavy_deg(v) < 2
            || has_triple(u)
            || has_triple(v)
            || is_amide_pair(u, v)
        {
            continue;
        }
        if connected_without(u, v) {
            continue; // ring bond
        }
        rotatable.insert((u, v));
    }

    // rigid groups
    let mut group = vec![usize::MAX; n];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for s in 0..n {
        if group[s] != usize::MAX {
            continue;
        }
        let g = groups.len();
        let mut members = Vec::new();
        let mut q = VecDeque::from([s]);
        group[s] = g;
        while let Some(x) = q.pop_front() {
            members.push(x);
            for &(y, _) in &nb[x] {
                if rotatable.contains(&(x.min(y), x.max(y))) {
                    continue;
                }
                if group[y] == usize::MAX {
                    group[y] = g;
                    q.push_back(y);
                }
            }
        }
        members.sort_unstable();
        groups.push(members);
    }
    if groups.len() != rotatable.len() + 1 {
        return err("molecule is not a single connected component");
    }
    let root = (0..groups.len())
        .max_by_key(|&g| (groups[g].len(), usize::MAX - groups[g][0]))
        .unwrap();

    let atom_of = |i: usize| -> Atom {
        Atom {
            ad: ad[i],
            xs: XS_NONE,
            charge: charge[i],
            coords: atoms[i].pos,
            non_ad_metal: false,
        }
    };
    // build the PTree by walking rotatable bonds away from the root group
    fn build(
        g: usize,
        from_atom: Option<usize>,
        groups: &[Vec<usize>],
        group: &[usize],
        nb: &[Vec<(usize, Order)>],
        rotatable: &HashSet<(usize, usize)>,
        atom_of: &dyn Fn(usize) -> Atom,
        visited: &mut HashSet<usize>,
    ) -> PNode {
        visited.insert(g);
        let mut node = PNode {
            atoms: Vec::new(),
            children: Vec::new(),
        };
        for &i in &groups[g] {
            node.atoms.push((i as u32 + 1, atom_of(i)));
        }
        let _ = from_atom;
        for &i in &groups[g] {
            for &(j, _) in &nb[i] {
                if rotatable.contains(&(i.min(j), i.max(j))) && !visited.contains(&group[j]) {
                    let child = build(
                        group[j],
                        Some(i),
                        groups,
                        group,
                        nb,
                        rotatable,
                        atom_of,
                        visited,
                    );
                    node.children.push(PChild {
                        from: i as u32 + 1,
                        to: j as u32 + 1,
                        node: child,
                    });
                }
            }
        }
        node
    }
    let mut visited = HashSet::new();
    let root_node = build(
        root,
        None,
        &groups,
        &group,
        &nb,
        &rotatable,
        &atom_of,
        &mut visited,
    );
    Ok(PTree {
        root: root_node,
        torsdof: Some(rotatable.len() as u32),
    })
}

/// Build a ligand with torsion tree from engine atoms and bonds.
pub fn ligand_from_mol(atoms: &[MolAtom], bonds: &[MolBond]) -> Result<Ligand, ParseError> {
    Ligand::from_tree(tree_from_mol(atoms, bonds)?)
}

fn order_of(b: &BondType) -> Order {
    match b {
        BondType::Double => Order::Double,
        BondType::Triple => Order::Triple,
        BondType::Aromatic => Order::Aromatic,
        BondType::Amide => Order::Amide,
        _ => Order::Single,
    }
}

/// Torsion tree from `bio_files` atoms + bonds (the data held by `MolDynamics`, Mol2 and SDF).
pub fn tree_from_generic(
    atoms: &[AtomGeneric],
    bonds: &[BondGeneric],
) -> Result<PTree, ParseError> {
    let idx: HashMap<u32, usize> = atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.serial_number, i))
        .collect();
    let mol_atoms: Vec<MolAtom> = atoms
        .iter()
        .map(|a| MolAtom {
            symbol: a.element.to_letter(),
            ff_type: a.force_field_type.clone(),
            pos: [a.posit.x, a.posit.y, a.posit.z],
            charge: a.partial_charge.unwrap_or(0.0) as f64,
        })
        .collect();
    let mut mol_bonds = Vec::new();
    for b in bonds {
        let (Some(&u), Some(&v)) = (idx.get(&b.atom_0_sn), idx.get(&b.atom_1_sn)) else {
            return err("bond refers to an unknown atom serial");
        };
        mol_bonds.push(MolBond {
            a: u,
            b: v,
            order: order_of(&b.bond_type),
        });
    }
    tree_from_mol(&mol_atoms, &mol_bonds)
}

/// Ligand from `bio_files` atoms + bonds (the data held by `MolDynamics`, Mol2 and SDF).
/// `partial_charge` is read in elementary charge units.
pub fn ligand_from_generic(
    atoms: &[AtomGeneric],
    bonds: &[BondGeneric],
) -> Result<Ligand, ParseError> {
    Ligand::from_tree(tree_from_generic(atoms, bonds)?)
}

/// Extract typed protein atoms (parallel to `keep: Vec<usize>` indices into `engine.state.atoms`)
/// and their covalent bond graph, with non-polar H charges merged into parent heavy atoms.
pub(crate) fn engine_protein_atoms(
    engine: &SpiceEngine,
) -> Result<(Vec<usize>, Vec<Atom>, Vec<Vec<usize>>), ParseError> {
    let state_atoms = &engine.state.atoms;
    let mut keep: Vec<usize> = engine
        .topology
        .residues
        .iter()
        .flat_map(|r| r.atom_indices.iter().copied())
        .filter(|&i| i < state_atoms.len())
        .collect();
    keep.sort_unstable();
    keep.dedup();
    let raw: Vec<Atom> = keep
        .iter()
        .map(|&i| {
            let a = &state_atoms[i];
            Atom {
                ad: AD_C,
                xs: XS_NONE,
                charge: 0.0,
                coords: [a.posit.x as f64, a.posit.y as f64, a.posit.z as f64],
                non_ad_metal: false,
            }
        })
        .collect();
    let mut probe = raw.clone();
    for (k, &i) in keep.iter().enumerate() {
        probe[k].ad = match state_atoms[i].element.to_letter().as_str() {
            "H" => AD_H,
            "N" => AD_N,
            "O" => AD_O,
            "S" => AD_S,
            "P" => AD_P,
            _ => AD_C,
        };
    }
    let bonds = assign_bonds(&probe);
    let mut atoms = Vec::with_capacity(keep.len());
    for (k, &i) in keep.iter().enumerate() {
        let a = &state_atoms[i];
        let sym = a.element.to_letter();
        let ff = a.force_field_type.as_str();
        let has_h = bonds[k]
            .iter()
            .any(|&j| state_atoms[keep[j]].element.to_letter() == "H");
        let ad = match sym.as_str() {
            "H" => {
                let polar = bonds[k].iter().any(|&j| {
                    matches!(
                        state_atoms[keep[j]].element.to_letter().as_str(),
                        "N" | "O" | "S"
                    )
                });
                if polar { AD_HD } else { AD_H }
            }
            "C" => {
                if matches!(
                    ff,
                    "CA" | "CB" | "CC" | "CN" | "CR" | "CV" | "CW" | "C*" | "CQ" | "CK" | "CP"
                ) {
                    AD_A
                } else {
                    AD_C
                }
            }
            "N" => {
                if !has_h && matches!(ff, "NB" | "NC" | "N2") {
                    AD_NA
                } else {
                    AD_N
                }
            }
            "O" => AD_OA,
            "S" => AD_S,
            "P" => AD_P,
            "F" => AD_F,
            "Cl" => AD_CL,
            "Br" => AD_BR,
            "I" => AD_I,
            s => match ad_for_metal(s) {
                Some(t) => t,
                None => return err(format!("no AutoDock atom type for element {s}")),
            },
        };
        atoms.push(Atom {
            ad,
            xs: XS_NONE,
            charge: (a.partial_charge / CHARGE_UNIT_SCALER) as f64,
            coords: raw[k].coords,
            non_ad_metal: false,
        });
    }
    for k in 0..atoms.len() {
        if atoms[k].ad == AD_H {
            if let Some(&j) = bonds[k].first() {
                let q = atoms[k].charge;
                atoms[j].charge += q;
                atoms[k].charge = 0.0;
            }
        }
    }
    Ok((keep, atoms, bonds))
}

/// Receptor from the protein atoms of a built engine (water, ions and other non-protein
/// residues excluded). Charges come from the engine's force field (Amber units ÷ 18.2223).
pub fn receptor_from_engine(engine: &SpiceEngine) -> Result<Receptor, ParseError> {
    let (keep, atoms, _) = engine_protein_atoms(engine)?;
    let mut rec = Receptor::from_atoms(atoms);
    let mut state_meta: HashMap<usize, super::pdbqt::AtomMeta> = HashMap::with_capacity(keep.len());
    for (res_idx, res) in engine.topology.residues.iter().enumerate() {
        let res_name = match res.one_letter.to_ascii_uppercase() {
            'A' => "ALA",
            'C' => "CYS",
            'D' => "ASP",
            'E' => "GLU",
            'F' => "PHE",
            'G' => "GLY",
            'H' => "HIS",
            'I' => "ILE",
            'K' => "LYS",
            'L' => "LEU",
            'M' => "MET",
            'N' => "ASN",
            'P' => "PRO",
            'Q' => "GLN",
            'R' => "ARG",
            'S' => "SER",
            'T' => "THR",
            'V' => "VAL",
            'W' => "TRP",
            'Y' => "TYR",
            _ => "UNK",
        };
        for (&ai, name) in res.atom_indices.iter().zip(&res.atom_names) {
            state_meta.insert(
                ai,
                super::pdbqt::AtomMeta {
                    name: name.clone(),
                    res_name: res_name.to_string(),
                    chain: "A".to_string(),
                    res_seq: (res_idx + 1) as i32,
                    is_het: false,
                },
            );
        }
    }
    rec.meta = keep
        .iter()
        .map(|si| {
            state_meta
                .get(si)
                .cloned()
                .unwrap_or(super::pdbqt::AtomMeta {
                    name: "X".into(),
                    res_name: "UNK".into(),
                    chain: "A".into(),
                    res_seq: 1,
                    is_het: false,
                })
        })
        .collect();
    Ok(rec)
}
