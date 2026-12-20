//! Protein representation for protein–protein docking (from mmCIF chains or [`SpiceEngine`]).

use std::collections::HashMap;

use bio_files::{MmCif, ResidueType};
use na_seq::{AminoAcid, Element};

use super::super::atom::*;
use super::super::gaff::engine_protein_atoms;
use super::super::math::{Vec3, dist_sqr};
use super::super::pdbqt::{ParseError, err};
use crate::engine::SpiceEngine;

/// Map 1-letter amino acid code to canonical index `0..20`
/// (`A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y`), or `20` if unknown.
pub fn char_to_aa_idx(c: char) -> u8 {
    match c.to_ascii_uppercase() {
        'A' => 0,
        'C' => 1,
        'D' => 2,
        'E' => 3,
        'F' => 4,
        'G' => 5,
        'H' => 6,
        'I' => 7,
        'K' => 8,
        'L' => 9,
        'M' => 10,
        'N' => 11,
        'P' => 12,
        'Q' => 13,
        'R' => 14,
        'S' => 15,
        'T' => 16,
        'V' => 17,
        'W' => 18,
        'Y' => 19,
        _ => 20,
    }
}

/// Map `na_seq::AminoAcid` to canonical index `0..20`, or `20` if non-standard.
pub fn aa_to_idx(aa: AminoAcid) -> u8 {
    match aa {
        AminoAcid::Ala => 0,
        AminoAcid::Cys => 1,
        AminoAcid::Asp => 2,
        AminoAcid::Glu => 3,
        AminoAcid::Phe => 4,
        AminoAcid::Gly => 5,
        AminoAcid::His => 6,
        AminoAcid::Ile => 7,
        AminoAcid::Lys => 8,
        AminoAcid::Leu => 9,
        AminoAcid::Met => 10,
        AminoAcid::Asn => 11,
        AminoAcid::Pro => 12,
        AminoAcid::Gln => 13,
        AminoAcid::Arg => 14,
        AminoAcid::Ser => 15,
        AminoAcid::Thr => 16,
        AminoAcid::Val => 17,
        AminoAcid::Trp => 18,
        AminoAcid::Tyr => 19,
        _ => 20,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BackboneRole {
    Other,
    N,
    Ca,
    C,
    O,
    Cb,
}

impl BackboneRole {
    pub fn from_atom_name(name: &str) -> Self {
        match name.trim() {
            "N" => Self::N,
            "CA" => Self::Ca,
            "C" => Self::C,
            "O" => Self::O,
            "CB" => Self::Cb,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PpiAtom {
    pub pos: Vec3,
    pub radius: f64,
    /// Partial charge in elementary charge units (e).
    pub charge: f64,
    /// X-Score atom type (`< XS_COUNT`), used for all-atom refinement and desolvation.
    pub xs: u8,
    pub atom_name: String,
    pub is_ca: bool,
    pub backbone: BackboneRole,
    pub chain_idx: u16,
    pub residue_idx: usize,
    /// Canonical amino acid index `0..20` (`20` = unknown), for MJ96 pairwise potential.
    pub aa_idx: u8,
}

#[derive(Clone, Debug)]
pub struct PpiProtein {
    pub atoms: Vec<PpiAtom>,
    /// Indices into `atoms` of Cα atoms (used for fast LRMSD / iRMSD clustering).
    pub ca_indices: Vec<usize>,
    /// Geometric centroid of all atoms (Å).
    pub centroid: Vec3,
    /// Maximum distance from `centroid` to any atom + its vdW radius (Å).
    pub max_radius: f64,
    /// Optional per-atom interface mask for information-driven (HADDOCK-style) docking:
    /// when `Some`, only masked atoms contribute positive surface complementarity weight.
    pub interface_mask: Option<Vec<bool>>,
}

impl PpiProtein {
    pub fn from_atoms(atoms: Vec<PpiAtom>) -> Result<Self, ParseError> {
        if atoms.is_empty() {
            return err("protein has no heavy atoms");
        }
        let n = atoms.len() as f64;
        let mut c = [0.0; 3];
        for a in &atoms {
            c[0] += a.pos[0];
            c[1] += a.pos[1];
            c[2] += a.pos[2];
        }
        let centroid = [c[0] / n, c[1] / n, c[2] / n];
        let max_radius = atoms
            .iter()
            .map(|a| dist_sqr(a.pos, centroid).sqrt() + a.radius)
            .fold(0.0f64, f64::max);
        let ca_indices = atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.is_ca.then_some(i))
            .collect();
        Ok(PpiProtein {
            atoms,
            ca_indices,
            centroid,
            max_radius,
            interface_mask: None,
        })
    }

    /// Number of distinct protein chains in this structure.
    pub fn chain_count(&self) -> usize {
        self.atoms
            .iter()
            .map(|a| a.chain_idx as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// Restrict positive surface complementarity to a specific set of residue indices
    /// (information-driven docking, analogous to HADDOCK active residues).
    pub fn with_active_residues(mut self, active_residues: &[usize]) -> Self {
        let mask: Vec<bool> = self
            .atoms
            .iter()
            .map(|a| active_residues.contains(&a.residue_idx))
            .collect();
        self.interface_mask = Some(mask);
        self
    }

    /// Build from a single chain of an [`MmCif`] structure (heavy atoms only).
    /// Assigns standard residue partial charges (backbone dipoles + ionizable side chains at pH 7)
    /// and X-Score types.
    pub fn from_mmcif_chain(cif: &MmCif, chain_id: &str) -> Result<Self, ParseError> {
        let chain = cif
            .chains
            .iter()
            .find(|c| c.id == chain_id)
            .ok_or_else(|| ParseError(format!("chain {chain_id:?} not found in mmCIF")))?;

        let chain_atoms: std::collections::HashSet<u32> = chain.atom_sns.iter().copied().collect();
        let atom_by_sn: HashMap<u32, &bio_files::AtomGeneric> =
            cif.atoms.iter().map(|a| (a.serial_number, a)).collect();

        let mut ad_atoms: Vec<Atom> = Vec::new();
        let mut meta: Vec<(String, bool, BackboneRole, usize, f64, u8)> = Vec::new(); // (atom_name, is_ca, backbone, res_idx, charge, aa_idx)
        let mut local_res = 0usize;

        for res in &cif.residues {
            let ResidueType::AminoAcid(aa) = res.res_type else {
                continue;
            };
            if !res.atom_sns.iter().any(|sn| chain_atoms.contains(sn)) {
                continue;
            }
            let aa_idx = aa_to_idx(aa);
            for &sn in &res.atom_sns {
                if !chain_atoms.contains(&sn) {
                    continue;
                }
                let Some(a) = atom_by_sn.get(&sn) else {
                    continue;
                };
                if a.hetero || a.element == Element::Hydrogen {
                    continue;
                }
                let name = a
                    .type_in_res
                    .as_ref()
                    .map(|t| t.to_string())
                    .or_else(|| a.type_in_res_general.clone())
                    .unwrap_or_else(|| a.element.to_letter());
                let backbone = BackboneRole::from_atom_name(&name);
                let is_ca = backbone == BackboneRole::Ca;
                let (ad, charge) = mmcif_atom_ad_and_charge(aa, &name, a.element);
                ad_atoms.push(Atom {
                    ad,
                    xs: XS_NONE,
                    charge,
                    coords: [a.posit.x, a.posit.y, a.posit.z],
                    non_ad_metal: false,
                });
                meta.push((name, is_ca, backbone, local_res, charge, aa_idx));
            }
            local_res += 1;
        }
        if ad_atoms.is_empty() {
            return err(format!(
                "no protein heavy atoms found in chain {chain_id:?}"
            ));
        }
        let bonds = assign_bonds(&ad_atoms);
        assign_xs_types(&mut ad_atoms, &bonds);

        let atoms: Vec<PpiAtom> = ad_atoms
            .into_iter()
            .zip(meta)
            .map(
                |(a, (atom_name, is_ca, backbone, residue_idx, charge, aa_idx))| {
                    let xs = xs_grid_type(a.xs).unwrap_or(XS_C_H);
                    PpiAtom {
                        pos: a.coords,
                        radius: xs_radius(xs),
                        charge,
                        xs,
                        atom_name,
                        is_ca,
                        backbone,
                        chain_idx: 0,
                        residue_idx,
                        aa_idx,
                    }
                },
            )
            .collect();
        Self::from_atoms(atoms)
    }

    /// Build directly from a [`SpiceEngine`] (uses its ff19SB partial charges and live coordinates).
    pub fn from_engine(engine: &SpiceEngine) -> Result<Self, ParseError> {
        let (keep, mut typed, bonds) = engine_protein_atoms(engine)?;
        assign_xs_types(&mut typed, &bonds);
        let state_to_local: HashMap<usize, usize> =
            keep.iter().enumerate().map(|(l, &s)| (s, l)).collect();

        let mut atoms = Vec::new();
        for (res_idx, res) in engine.topology.residues.iter().enumerate() {
            let aa_idx = char_to_aa_idx(res.one_letter);
            for (&ai, name) in res.atom_indices.iter().zip(&res.atom_names) {
                let Some(&loc) = state_to_local.get(&ai) else {
                    continue;
                };
                let a = &typed[loc];
                if a.is_hydrogen() {
                    continue;
                }
                let xs = xs_grid_type(a.xs).unwrap_or(XS_C_H);
                let backbone = BackboneRole::from_atom_name(name);
                atoms.push(PpiAtom {
                    pos: a.coords,
                    radius: xs_radius(xs),
                    charge: a.charge,
                    xs,
                    atom_name: name.clone(),
                    is_ca: backbone == BackboneRole::Ca,
                    backbone,
                    chain_idx: 0,
                    residue_idx: res_idx,
                    aa_idx,
                });
            }
        }
        Self::from_atoms(atoms)
    }
}

/// Approximate Amber-like partial charges (pH 7) and AD4 types for heavy atoms of an mmCIF residue
/// when no force-field topology has been built yet.
fn mmcif_atom_ad_and_charge(aa: AminoAcid, name: &str, el: Element) -> (u8, f64) {
    let ad = match el {
        Element::Carbon => {
            if matches!(
                aa,
                AminoAcid::Phe | AminoAcid::Tyr | AminoAcid::Trp | AminoAcid::His
            ) && !matches!(name, "CA" | "CB" | "C")
            {
                AD_A
            } else {
                AD_C
            }
        }
        Element::Nitrogen => {
            if matches!(name, "ND1" | "NE2") && aa == AminoAcid::His {
                AD_NA
            } else {
                AD_N
            }
        }
        Element::Oxygen => AD_OA,
        Element::Sulfur => AD_S,
        Element::Phosphorus => AD_P,
        _ => AD_C,
    };

    let q = match (aa, name) {
        // United-atom backbone (N+HN = 0.00; C+O = 0.00; net 0.00 per residue)
        (_, "C") => 0.55,
        (_, "O") => -0.55,
        // Positively charged side chains (pH 7, net +1.00)
        (AminoAcid::Lys, "NZ") => 0.85,
        (AminoAcid::Lys, "CE") => 0.15,
        (AminoAcid::Arg, "NH1" | "NH2") => 0.40,
        (AminoAcid::Arg, "CZ" | "NE") => 0.10,
        // Negatively charged side chains (pH 7, net -1.00)
        (AminoAcid::Asp, "OD1" | "OD2") => -0.60,
        (AminoAcid::Asp, "CG") => 0.20,
        (AminoAcid::Glu, "OE1" | "OE2") => -0.60,
        (AminoAcid::Glu, "CD") => 0.20,
        // Polar neutral side chains (united-atom dipoles, net 0.00)
        (AminoAcid::Ser, "OG") | (AminoAcid::Thr, "OG1") | (AminoAcid::Tyr, "OH") => -0.25,
        (AminoAcid::Ser, "CB") | (AminoAcid::Thr, "CB") | (AminoAcid::Tyr, "CZ") => 0.25,
        (AminoAcid::Asn, "OD1") | (AminoAcid::Gln, "OE1") => -0.35,
        (AminoAcid::Asn, "CG") | (AminoAcid::Gln, "CD") => 0.35,
        _ => 0.0,
    };
    (ad, q)
}

fn map_modified_resname(res: &str) -> &str {
    match res {
        "MSE" => "MET",
        "SEP" => "SER",
        "TPO" => "THR",
        "PTR" => "TYR",
        "CSD" | "CSO" => "CYS",
        "HID" | "HIE" | "HIP" => "HIS",
        _ => res,
    }
}

fn resname_to_aa(res: &str) -> Option<AminoAcid> {
    match map_modified_resname(res) {
        "ALA" => Some(AminoAcid::Ala),
        "CYS" => Some(AminoAcid::Cys),
        "ASP" => Some(AminoAcid::Asp),
        "GLU" => Some(AminoAcid::Glu),
        "PHE" => Some(AminoAcid::Phe),
        "GLY" => Some(AminoAcid::Gly),
        "HIS" => Some(AminoAcid::His),
        "ILE" => Some(AminoAcid::Ile),
        "LYS" => Some(AminoAcid::Lys),
        "LEU" => Some(AminoAcid::Leu),
        "MET" => Some(AminoAcid::Met),
        "ASN" => Some(AminoAcid::Asn),
        "PRO" => Some(AminoAcid::Pro),
        "GLN" => Some(AminoAcid::Gln),
        "ARG" => Some(AminoAcid::Arg),
        "SER" => Some(AminoAcid::Ser),
        "THR" => Some(AminoAcid::Thr),
        "VAL" => Some(AminoAcid::Val),
        "TRP" => Some(AminoAcid::Trp),
        "TYR" => Some(AminoAcid::Tyr),
        _ => None,
    }
}

fn symbol_to_element(sym: &str) -> Element {
    match sym.to_ascii_uppercase().as_str() {
        "C" => Element::Carbon,
        "N" => Element::Nitrogen,
        "O" => Element::Oxygen,
        "S" => Element::Sulfur,
        "P" => Element::Phosphorus,
        "H" | "D" => Element::Hydrogen,
        "SE" => Element::Selenium,
        _ => Element::Carbon,
    }
}

fn tokenize_cif_row(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    let n = bytes.len();
    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        if bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            let start = i;
            while i < n
                && !(bytes[i] == quote && (i + 1 == n || bytes[i + 1].is_ascii_whitespace()))
            {
                i += 1;
            }
            out.push(&line[start..i]);
            if i < n {
                i += 1;
            }
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(&line[start..i]);
        }
    }
    out
}

/// Load protein chains (`>= 20` Cα atoms) from an mmCIF file, falling back to a resilient
/// `_atom_site` parser when `bio_files::MmCif::load` fails on altlocs or modified residues.
pub fn load_mmcif_chains_resilient(
    path: &std::path::Path,
) -> Result<Vec<(String, PpiProtein)>, ParseError> {
    if let Ok(cif) = MmCif::load(path) {
        let mut chains = Vec::new();
        for ch in &cif.chains {
            if let Ok(p) = PpiProtein::from_mmcif_chain(&cif, &ch.id) {
                if p.ca_indices.len() >= 20 {
                    chains.push((ch.id.clone(), p));
                }
            }
        }
        if !chains.is_empty() {
            return Ok(chains);
        }
    }

    let text = std::fs::read_to_string(path)
        .map_err(|e| ParseError(format!("failed to read {}: {e}", path.display())))?;
    let lines: Vec<&str> = text.lines().collect();
    let mut idx = 0;

    // Locate `_atom_site.` loop.
    let mut cols: Vec<String> = Vec::new();
    let mut data_start = 0;
    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        if trimmed == "loop_" {
            let mut j = idx + 1;
            let mut local_cols = Vec::new();
            while j < lines.len() {
                let t = lines[j].trim();
                if t.starts_with('_') {
                    local_cols.push(t.to_string());
                    j += 1;
                } else {
                    break;
                }
            }
            if local_cols.iter().any(|c| c.starts_with("_atom_site.")) {
                cols = local_cols;
                data_start = j;
                break;
            }
            idx = j;
        } else {
            idx += 1;
        }
    }

    if cols.is_empty() {
        return err(format!("no _atom_site loop found in {}", path.display()));
    }

    let col_idx = |name: &str| cols.iter().position(|c| c == name);
    let i_group = col_idx("_atom_site.group_PDB");
    let i_sym = col_idx("_atom_site.type_symbol");
    let i_atom = col_idx("_atom_site.auth_atom_id").or_else(|| col_idx("_atom_site.label_atom_id"));
    let i_alt = col_idx("_atom_site.label_alt_id");
    let i_comp = col_idx("_atom_site.auth_comp_id").or_else(|| col_idx("_atom_site.label_comp_id"));
    let i_asym = col_idx("_atom_site.auth_asym_id").or_else(|| col_idx("_atom_site.label_asym_id"));
    let i_seq = col_idx("_atom_site.auth_seq_id").or_else(|| col_idx("_atom_site.label_seq_id"));
    let i_x = col_idx("_atom_site.Cartn_x");
    let i_y = col_idx("_atom_site.Cartn_y");
    let i_z = col_idx("_atom_site.Cartn_z");
    let i_occ = col_idx("_atom_site.occupancy");
    let i_model = col_idx("_atom_site.pdbx_PDB_model_num");

    let (Some(i_atom), Some(i_comp), Some(i_asym), Some(i_seq), Some(i_x), Some(i_y), Some(i_z)) =
        (i_atom, i_comp, i_asym, i_seq, i_x, i_y, i_z)
    else {
        return err(format!(
            "missing required _atom_site columns in {}",
            path.display()
        ));
    };

    #[derive(Clone)]
    struct RawAtom {
        chain_id: String,
        seq_id: String,
        aa: AminoAcid,
        atom_name: String,
        el: Element,
        pos: Vec3,
        occ: f64,
        alt: String,
    }

    let mut dedup: HashMap<(String, String, String), RawAtom> = HashMap::new();
    let mut order: Vec<(String, String, String)> = Vec::new();
    let mut chain_order: Vec<String> = Vec::new();

    for &line in &lines[data_start..] {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            if t == "#" && !order.is_empty() {
                break;
            }
            continue;
        }
        if t == "loop_" || t.starts_with("data_") || t.starts_with('_') {
            break;
        }
        let fields = tokenize_cif_row(t);
        if fields.len() < cols.len() {
            continue;
        }
        if let Some(im) = i_model {
            let m = fields[im];
            if m != "1" && m != "." && m != "?" {
                continue;
            }
        }
        let comp = fields[i_comp];
        if let Some(ig) = i_group {
            let grp = fields[ig];
            if grp != "ATOM"
                && !matches!(
                    comp,
                    "MSE" | "SEP" | "TPO" | "PTR" | "CSD" | "CSO" | "HID" | "HIE" | "HIP"
                )
            {
                continue;
            }
        }
        let Some(aa) = resname_to_aa(comp) else {
            continue;
        };
        let sym = i_sym.map_or("C", |i| fields[i]);
        let el = symbol_to_element(sym);
        if el == Element::Hydrogen {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (
            fields[i_x].parse::<f64>(),
            fields[i_y].parse::<f64>(),
            fields[i_z].parse::<f64>(),
        ) else {
            continue;
        };
        let occ = i_occ
            .and_then(|i| fields[i].parse::<f64>().ok())
            .unwrap_or(1.0);
        let alt = i_alt.map_or(".", |i| fields[i]).to_string();
        let chain_id = fields[i_asym].to_string();
        let seq_id = fields[i_seq].to_string();
        let atom_name = fields[i_atom].to_string();

        if !chain_order.contains(&chain_id) {
            chain_order.push(chain_id.clone());
        }
        let key = (chain_id.clone(), seq_id.clone(), atom_name.clone());
        let cand = RawAtom {
            chain_id,
            seq_id,
            aa,
            atom_name,
            el,
            pos: [x, y, z],
            occ,
            alt,
        };
        match dedup.get_mut(&key) {
            None => {
                order.push(key.clone());
                dedup.insert(key, cand);
            }
            Some(prev) => {
                let replace = cand.occ > prev.occ + 1e-6
                    || ((cand.occ - prev.occ).abs() <= 1e-6
                        && (cand.alt == "." || cand.alt == "A")
                        && prev.alt != "."
                        && prev.alt != "A");
                if replace {
                    *prev = cand;
                }
            }
        }
    }

    let mut per_chain: HashMap<String, Vec<RawAtom>> = HashMap::new();
    for key in order {
        if let Some(a) = dedup.remove(&key) {
            per_chain.entry(a.chain_id.clone()).or_default().push(a);
        }
    }

    let mut out = Vec::new();
    for cid in chain_order {
        let Some(raws) = per_chain.remove(&cid) else {
            continue;
        };
        let mut res_map: HashMap<String, usize> = HashMap::new();
        let mut ad_atoms = Vec::with_capacity(raws.len());
        let mut meta = Vec::with_capacity(raws.len());
        for a in raws {
            let next_res = res_map.len();
            let res_idx = *res_map.entry(a.seq_id).or_insert(next_res);
            let (ad, charge) = mmcif_atom_ad_and_charge(a.aa, &a.atom_name, a.el);
            let backbone = BackboneRole::from_atom_name(&a.atom_name);
            let is_ca = backbone == BackboneRole::Ca;
            ad_atoms.push(Atom {
                ad,
                xs: XS_NONE,
                charge,
                coords: a.pos,
                non_ad_metal: false,
            });
            meta.push((
                a.atom_name,
                is_ca,
                backbone,
                res_idx,
                charge,
                aa_to_idx(a.aa),
            ));
        }
        if ad_atoms.is_empty() {
            continue;
        }
        let bonds = assign_bonds(&ad_atoms);
        assign_xs_types(&mut ad_atoms, &bonds);
        let atoms: Vec<PpiAtom> = ad_atoms
            .into_iter()
            .zip(meta)
            .map(
                |(a, (atom_name, is_ca, backbone, residue_idx, charge, aa_idx))| {
                    let xs = xs_grid_type(a.xs).unwrap_or(XS_C_H);
                    PpiAtom {
                        pos: a.coords,
                        radius: xs_radius(xs),
                        charge,
                        xs,
                        atom_name,
                        is_ca,
                        backbone,
                        chain_idx: 0,
                        residue_idx,
                        aa_idx,
                    }
                },
            )
            .collect();
        if let Ok(prot) = PpiProtein::from_atoms(atoms) {
            if prot.ca_indices.len() >= 20 {
                out.push((cid, prot));
            }
        }
    }

    if out.is_empty() {
        return err(format!(
            "no valid protein chains parsed from {}",
            path.display()
        ));
    }
    Ok(out)
}

/// Load a multi-chain PDB file (`ATOM  ` + modified `HETATM` amino acids) into a [`PpiProtein`]
/// alongside per-residue `(chain_id, resseq)` keys for Unbound-vs-Bound CAPRI/DockQ evaluation.
pub fn load_pdb_with_res_keys(
    path: &std::path::Path,
) -> Result<(PpiProtein, Vec<(char, i32)>), ParseError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| ParseError(format!("read {}: {e}", path.display())))?;

    let mut res_map: HashMap<(char, i32, char), usize> = HashMap::new();
    let mut chain_map: HashMap<char, u16> = HashMap::new();
    let mut res_keys: Vec<(char, i32)> = Vec::new();
    let mut ad_atoms: Vec<Atom> = Vec::new();
    let mut meta: Vec<(String, bool, BackboneRole, usize, f64, u8, u16)> = Vec::new();

    for line in text.lines() {
        if line.len() < 54 {
            continue;
        }
        let rec_type = &line[0..6];
        if rec_type != "ATOM  " && rec_type != "HETATM" {
            continue;
        }
        let altloc = line.as_bytes().get(16).copied().unwrap_or(b' ') as char;
        if altloc != ' ' && altloc != 'A' {
            continue;
        }
        let resname = line[17..20].trim();
        let Some(aa) = resname_to_aa(resname) else {
            continue;
        };
        let atom_name = line[12..16].trim().to_string();
        if atom_name.is_empty() {
            continue;
        }
        let chain_ch = line.as_bytes().get(21).copied().unwrap_or(b' ') as char;
        let resseq: i32 = line[22..26].trim().parse().unwrap_or(0);
        let icode = line.as_bytes().get(26).copied().unwrap_or(b' ') as char;

        let Ok(x) = line[30..38].trim().parse::<f64>() else {
            continue;
        };
        let Ok(y) = line[38..46].trim().parse::<f64>() else {
            continue;
        };
        let Ok(z) = line[46..54].trim().parse::<f64>() else {
            continue;
        };

        let el_str = if line.len() >= 78 {
            line[76..78].trim()
        } else {
            ""
        };
        let el = if !el_str.is_empty() {
            symbol_to_element(el_str)
        } else {
            let b0 = atom_name.as_bytes()[0];
            let b1 = atom_name.as_bytes().get(1).copied().unwrap_or(b' ');
            if b0 == b'H' || b0 == b'D' || (b0.is_ascii_digit() && b1 == b'H') {
                Element::Hydrogen
            } else {
                match b0 {
                    b'C' => Element::Carbon,
                    b'N' => Element::Nitrogen,
                    b'O' => Element::Oxygen,
                    b'S' => Element::Sulfur,
                    b'P' => Element::Phosphorus,
                    _ => Element::Carbon,
                }
            }
        };
        if el == Element::Hydrogen {
            continue;
        }

        let next_chain = chain_map.len().min(u16::MAX as usize) as u16;
        let chain_idx = *chain_map.entry(chain_ch).or_insert(next_chain);
        let res_idx = *res_map.entry((chain_ch, resseq, icode)).or_insert_with(|| {
            let idx = res_keys.len();
            res_keys.push((chain_ch, resseq));
            idx
        });

        let (ad, charge) = mmcif_atom_ad_and_charge(aa, &atom_name, el);
        let backbone = BackboneRole::from_atom_name(&atom_name);
        let is_ca = backbone == BackboneRole::Ca;
        ad_atoms.push(Atom {
            ad,
            xs: XS_NONE,
            charge,
            coords: [x, y, z],
            non_ad_metal: false,
        });
        meta.push((
            atom_name,
            is_ca,
            backbone,
            res_idx,
            charge,
            aa_to_idx(aa),
            chain_idx,
        ));
    }

    if ad_atoms.is_empty() {
        return err(format!(
            "no protein heavy atoms parsed from {}",
            path.display()
        ));
    }
    let bonds = assign_bonds(&ad_atoms);
    assign_xs_types(&mut ad_atoms, &bonds);

    let atoms: Vec<PpiAtom> = ad_atoms
        .into_iter()
        .zip(meta)
        .map(
            |(a, (atom_name, is_ca, backbone, residue_idx, charge, aa_idx, chain_idx))| {
                let xs = xs_grid_type(a.xs).unwrap_or(XS_C_H);
                PpiAtom {
                    pos: a.coords,
                    radius: xs_radius(xs),
                    charge,
                    xs,
                    atom_name,
                    is_ca,
                    backbone,
                    chain_idx,
                    residue_idx,
                    aa_idx,
                }
            },
        )
        .collect();
    let prot = PpiProtein::from_atoms(atoms)?;
    Ok((prot, res_keys))
}

/// Load a multi-chain PDB file into a [`PpiProtein`].
pub fn from_pdb_file(path: &std::path::Path) -> Result<PpiProtein, ParseError> {
    load_pdb_with_res_keys(path).map(|(p, _)| p)
}
