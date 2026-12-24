//! PDBQT parsing (port of `parse_pdbqt.cpp`, column layout and ROOT/BRANCH tree semantics),
//! for rigid receptors, ligands and flexible-residue files.

use super::atom::*;

#[derive(Debug)]
pub struct ParseError(pub String);

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pdbqt: {}", self.0)
    }
}
impl std::error::Error for ParseError {}

pub(crate) fn err<T>(m: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError(m.into()))
}

/// One ATOM/HETATM record: (serial, atom).
pub(crate) fn parse_atom_line(line: &str) -> Result<(u32, Atom), ParseError> {
    let col = |a: usize, b: usize| -> &str {
        // 1-based inclusive columns, as in Vina's `checked_convert_substring`.
        let b = b.min(line.len());
        if a > b { "" } else { line[a - 1..b].trim() }
    };
    if line.len() < 54 {
        return err(format!("line too short: {line:?}"));
    }
    let serial: u32 = col(7, 11)
        .parse()
        .map_err(|_| ParseError(format!("bad atom number in {line:?}")))?;
    let coord = |a, b| -> Result<f64, ParseError> {
        col(a, b)
            .parse()
            .map_err(|_| ParseError(format!("bad coordinate in {line:?}")))
    };
    let coords = [coord(31, 38)?, coord(39, 46)?, coord(47, 54)?];
    let charge_s = col(69, 76);
    let charge = if charge_s.is_empty() {
        0.0
    } else {
        charge_s.parse().unwrap_or(0.0)
    };
    // Vina's `omit_whitespace(str, 78, 79)` extends `j` to `str.size()`, so 3-char types like `CG0` work.
    let name = col(78, line.len());
    let Some((ad, metal)) = parse_ad_type(name) else {
        return err(format!("atom type {name:?} is not a valid AutoDock type"));
    };
    Ok((
        serial,
        Atom {
            ad,
            xs: XS_NONE,
            charge,
            coords,
            non_ad_metal: metal,
        },
    ))
}

/// Optional PDB/mmCIF residue & atom metadata for visualization export.
#[derive(Clone, Debug)]
pub struct AtomMeta {
    pub name: String,
    pub res_name: String,
    pub chain: String,
    pub res_seq: i32,
    pub is_het: bool,
}

/// Rigid receptor: typed atoms (hydrogens kept for bond perception only).
pub struct Receptor {
    pub atoms: Vec<Atom>,
    pub meta: Vec<AtomMeta>,
}

fn parse_pdb_meta(line: &str) -> AtomMeta {
    let col = |a: usize, b: usize| -> &str {
        let b = b.min(line.len());
        if a > b { "" } else { line[a - 1..b].trim() }
    };
    let name = col(13, 16).to_string();
    let res_name = col(18, 20).to_string();
    let chain = col(22, 22).to_string();
    let res_seq = col(23, 26).parse::<i32>().unwrap_or(1);
    let is_het = line.starts_with("HETATM");
    AtomMeta {
        name: if name.is_empty() { "X".into() } else { name },
        res_name: if res_name.is_empty() {
            "UNK".into()
        } else {
            res_name
        },
        chain: if chain.is_empty() { "A".into() } else { chain },
        res_seq,
        is_het,
    }
}

impl Receptor {
    pub fn from_pdbqt(text: &str) -> Result<Self, ParseError> {
        let mut atoms = Vec::new();
        let mut meta = Vec::new();
        for line in text.lines() {
            if line.starts_with("ATOM") || line.starts_with("HETATM") {
                atoms.push(parse_atom_line(line)?.1);
                meta.push(parse_pdb_meta(line));
            }
        }
        let mut rec = Self::from_atoms(atoms);
        rec.meta = meta;
        Ok(rec)
    }

    /// Build from a standard PDB file (protein `ATOM` records plus common metal ions; waters skipped).
    /// Handles both explicit-hydrogen and hydrogen-free PDB files by inferring standard
    /// amino-acid H-bond donor types when hydrogens are absent.
    pub fn from_pdb(text: &str) -> Result<Self, ParseError> {
        let mut atoms = Vec::new();
        let mut meta: Vec<AtomMeta> = Vec::new();
        let mut n_h = 0usize;

        for line in text.lines() {
            let is_atom = line.starts_with("ATOM  ");
            let is_het = line.starts_with("HETATM");
            if (!is_atom && !is_het) || line.len() < 54 {
                continue;
            }
            let col = |a: usize, b: usize| -> &str {
                let b = b.min(line.len());
                if a > b { "" } else { line[a - 1..b].trim() }
            };
            let res_name = col(18, 20).to_ascii_uppercase();
            if matches!(
                res_name.as_str(),
                "HOH"
                    | "WAT"
                    | "DOD"
                    | "SO4"
                    | "PO4"
                    | "GOL"
                    | "EDO"
                    | "DMS"
                    | "ACT"
                    | "CL"
                    | "NA"
                    | "K"
                    | "BR"
                    | "IOD"
                    | "PEG"
                    | "MPD"
                    | "MES"
                    | "TRS"
            ) {
                continue;
            }
            let atom_name = col(13, 16).to_ascii_uppercase();
            let elem_raw = col(77, 78).to_ascii_uppercase();
            let elem = if !elem_raw.is_empty() {
                elem_raw
            } else {
                let trimmed = atom_name.trim_start_matches(|c: char| c.is_ascii_digit());
                trimmed
                    .chars()
                    .next()
                    .map(|c| c.to_string())
                    .unwrap_or_default()
            };

            let _ = is_het; // keep biological cofactor HETATMs and catalytic metals; buffer/water already skipped

            let coord = |a, b| -> Result<f64, ParseError> {
                col(a, b)
                    .parse()
                    .map_err(|_| ParseError(format!("bad PDB coordinate in {line:?}")))
            };
            let coords = [coord(31, 38)?, coord(39, 46)?, coord(47, 54)?];

            let ad = match elem.as_str() {
                "H" | "D" => {
                    n_h += 1;
                    // Polar H if attached to N/O/S (or standard H names like H, HN, H1..3, HG, HH, HE, HD2.., NZ/NH)
                    let polar = atom_name.starts_with("HN")
                        || atom_name == "H"
                        || atom_name.starts_with("HO")
                        || atom_name.starts_with("HS")
                        || matches!(
                            (res_name.as_str(), atom_name.as_str()),
                            ("ARG", "HE" | "HH11" | "HH12" | "HH21" | "HH22")
                                | ("LYS", "HZ1" | "HZ2" | "HZ3")
                                | ("HIS" | "HID" | "HIE" | "HIP", "HD1" | "HE2")
                                | ("ASN", "HD21" | "HD22")
                                | ("GLN", "HE21" | "HE22")
                                | ("TRP", "HE1")
                                | ("SER", "HG")
                                | ("THR", "HG1")
                                | ("TYR", "HH")
                        );
                    if polar { AD_HD } else { AD_H }
                }
                "C" => {
                    let arom = matches!(
                        res_name.as_str(),
                        "PHE" | "TYR" | "TRP" | "HIS" | "HID" | "HIE" | "HIP"
                    ) && !matches!(atom_name.as_str(), "CA" | "CB" | "C");
                    if arom { AD_A } else { AD_C }
                }
                "N" => {
                    if matches!(res_name.as_str(), "HIS" | "HID" | "HIE" | "HIP")
                        && matches!(atom_name.as_str(), "ND1" | "NE2")
                    {
                        AD_NA
                    } else {
                        AD_N
                    }
                }
                "O" => AD_OA,
                "S" => AD_S,
                "P" => AD_P,
                "F" => AD_F,
                "CL" => AD_CL,
                "BR" => AD_BR,
                "I" => AD_I,
                "MG" => AD_MG,
                "MN" => AD_MN,
                "ZN" => AD_ZN,
                "CA" => AD_CA,
                "FE" => AD_FE,
                "CU" => {
                    atoms.push(Atom {
                        ad: AD_NONE,
                        xs: XS_NONE,
                        charge: 0.0,
                        coords,
                        non_ad_metal: true,
                    });
                    meta.push(parse_pdb_meta(line));
                    continue;
                }
                _ => continue,
            };

            atoms.push(Atom {
                ad,
                xs: XS_NONE,
                charge: 0.0,
                coords,
                non_ad_metal: false,
            });
            meta.push(parse_pdb_meta(line));
        }

        if atoms.is_empty() {
            return err("no protein atoms found in PDB");
        }
        let mut rec = Self::from_atoms(atoms);

        // If PDB has no explicit hydrogens (< 10% H), infer H-bond donor status for standard protein donors.
        if n_h * 10 < rec.atoms.len() {
            for (atom, m) in rec.atoms.iter_mut().zip(&meta) {
                let res = m.res_name.to_ascii_uppercase();
                let name = m.name.to_ascii_uppercase();
                let is_donor = (name == "N" && res != "PRO")
                    || matches!(
                        (res.as_str(), name.as_str()),
                        ("ARG", "NE" | "NH1" | "NH2")
                            | ("LYS", "NZ")
                            | ("HIS" | "HID" | "HIE" | "HIP", "ND1" | "NE2")
                            | ("ASN", "ND2")
                            | ("GLN", "NE2")
                            | ("TRP", "NE1")
                            | ("SER", "OG")
                            | ("THR", "OG1")
                            | ("TYR", "OH")
                    );
                if is_donor {
                    atom.xs = match atom.xs {
                        XS_N_P => XS_N_D,
                        XS_N_A => XS_N_DA,
                        XS_O_A => XS_O_DA,
                        XS_O_P => XS_O_D,
                        other => other,
                    };
                }
            }
        }
        rec.meta = meta;
        Ok(rec)
    }

    /// Build a receptor directly from a `bio_files::Mol2` structure (e.g. LIT-PCBA / Cross-Docking).
    pub fn from_mol2(mol2: &bio_files::Mol2) -> Result<Self, ParseError> {
        use na_seq::Element;
        let mut atoms = Vec::with_capacity(mol2.atoms.len());
        let mut meta = Vec::with_capacity(mol2.atoms.len());
        for a in &mol2.atoms {
            let res_name = a
                .type_in_res_general
                .as_deref()
                .unwrap_or("")
                .to_ascii_uppercase();
            if res_name == "HOH" || res_name == "WAT" {
                continue;
            }
            let ff = a.force_field_type.as_deref().unwrap_or("");
            let ff_l = ff.to_ascii_lowercase();
            let coords = [a.posit.x, a.posit.y, a.posit.z];
            let charge = a.partial_charge.unwrap_or(0.0) as f64;
            let (ad, non_ad_metal) = match a.element {
                Element::Hydrogen => (AD_H, false),
                Element::Carbon => {
                    if ff_l.contains(".ar") {
                        (AD_A, false)
                    } else {
                        (AD_C, false)
                    }
                }
                Element::Nitrogen => {
                    if ff_l.contains(".ar") || ff_l.contains(".2") {
                        (AD_NA, false)
                    } else {
                        (AD_N, false)
                    }
                }
                Element::Oxygen => (AD_OA, false),
                Element::Sulfur => (AD_S, false),
                Element::Phosphorus => (AD_P, false),
                Element::Fluorine => (AD_F, false),
                Element::Chlorine => (AD_CL, false),
                Element::Bromine => (AD_BR, false),
                Element::Iodine => (AD_I, false),
                Element::Magnesium => (AD_MG, false),
                Element::Manganese => (AD_MN, false),
                Element::Zinc => (AD_ZN, false),
                Element::Calcium => (AD_CA, false),
                Element::Iron => (AD_FE, false),
                Element::Copper => (AD_NONE, true),
                _ => continue,
            };
            atoms.push(Atom {
                ad,
                xs: XS_NONE,
                charge,
                coords,
                non_ad_metal,
            });
            let name = a
                .type_in_res
                .as_ref()
                .map(|t| t.to_string())
                .unwrap_or_else(|| a.element.to_letter());
            meta.push(AtomMeta {
                name,
                res_name,
                chain: "A".to_string(),
                res_seq: 1,
                is_het: false,
            });
        }
        if atoms.is_empty() {
            return err("no receptor atoms found in Mol2");
        }
        let mut rec = Self::from_atoms(atoms);
        rec.meta = meta;
        Ok(rec)
    }

    /// Build from atoms with `ad`/`coords`/`charge` filled; assigns XS types from bonds.
    pub fn from_atoms(mut atoms: Vec<Atom>) -> Self {
        let bonds = assign_bonds(&atoms);
        assign_xs_types(&mut atoms, &bonds);
        Receptor {
            atoms,
            meta: Vec::new(),
        }
    }

    /// Atoms that take part in scoring (base XS typed).
    pub fn scoring_atoms(&self) -> impl Iterator<Item = &Atom> {
        self.atoms.iter().filter(|a| (a.xs as usize) < XS_COUNT)
    }
}

/// A rigid group of atoms with the branches hanging off it.
pub struct PNode {
    pub atoms: Vec<(u32, Atom)>,
    pub children: Vec<PChild>,
}

pub struct PChild {
    /// Serial of the axis-begin atom (lives in the parent node).
    pub from: u32,
    /// Serial of the branch's first atom: its origin, on the rotation axis.
    pub to: u32,
    pub node: PNode,
}

/// A parsed ROOT/BRANCH tree (ligand, or one flexible residue).
pub struct PTree {
    pub root: PNode,
    pub torsdof: Option<u32>,
}

struct Lines<'a> {
    v: Vec<&'a str>,
    i: usize,
}

impl<'a> Lines<'a> {
    fn new(text: &'a str) -> Self {
        Lines {
            v: text.lines().collect(),
            i: 0,
        }
    }
    fn next(&mut self) -> Option<&'a str> {
        let l = self.v.get(self.i).copied();
        self.i += 1;
        l
    }
}

fn two_numbers(line: &str) -> Result<(u32, u32), ParseError> {
    let mut it = line.split_whitespace().skip(1).map(|x| x.parse::<u32>());
    match (it.next(), it.next()) {
        (Some(Ok(a)), Some(Ok(b))) => Ok((a, b)),
        _ => err(format!("malformed branch line: {line:?}")),
    }
}

fn parse_branch(ls: &mut Lines, from: u32, to: u32) -> Result<PChild, ParseError> {
    let mut node = PNode {
        atoms: Vec::new(),
        children: Vec::new(),
    };
    loop {
        let Some(line) = ls.next() else {
            return err("unterminated BRANCH");
        };
        let tag = line.split_whitespace().next().unwrap_or("");
        match tag {
            "BRANCH" => {
                let (a, b) = two_numbers(line)?;
                if !node.atoms.iter().any(|(s, _)| *s == a) {
                    return err(format!("atom number {a} is missing in this branch"));
                }
                let c = parse_branch(ls, a, b)?;
                node.children.push(c);
            }
            "ENDBRANCH" => {
                let (a, b) = two_numbers(line)?;
                if a != from || b != to {
                    return err("inconsistent branch numbers");
                }
                if !node.atoms.iter().any(|(s, _)| *s == to) {
                    return err(format!("atom {to} has not been found in this branch"));
                }
                return Ok(PChild { from, to, node });
            }
            "ATOM" | "HETATM" => node.atoms.push(parse_atom_line(line)?),
            "REMARK" | "" | "WARNING" => {}
            "MODEL" | "ENDMDL" => return err("multi-MODEL files are not supported"),
            other => return err(format!("unknown tag {other:?} inside BRANCH")),
        }
    }
}

/// Parse one tree starting at the next ROOT; stops after TORSDOF/END_RES/EOF.
fn parse_tree(ls: &mut Lines, residue: bool) -> Result<PTree, ParseError> {
    let mut root = PNode {
        atoms: Vec::new(),
        children: Vec::new(),
    };
    let mut torsdof = None;
    let mut seen_root = false;
    while let Some(line) = ls.next() {
        let tag = line.split_whitespace().next().unwrap_or("");
        match tag {
            "ROOT" => {
                seen_root = true;
                loop {
                    let Some(l) = ls.next() else {
                        return err("unterminated ROOT");
                    };
                    let t = l.split_whitespace().next().unwrap_or("");
                    match t {
                        "ENDROOT" => break,
                        "ATOM" | "HETATM" => root.atoms.push(parse_atom_line(l)?),
                        "REMARK" | "" | "WARNING" => {}
                        other => return err(format!("unknown tag {other:?} inside ROOT")),
                    }
                }
            }
            "BRANCH" => {
                if !seen_root {
                    return err("BRANCH before ROOT");
                }
                let (a, b) = two_numbers(line)?;
                if !root.atoms.iter().any(|(s, _)| *s == a) {
                    return err(format!("atom number {a} is missing in this branch"));
                }
                let c = parse_branch(ls, a, b)?;
                root.children.push(c);
            }
            "TORSDOF" if !residue => {
                torsdof = line.split_whitespace().nth(1).and_then(|x| x.parse().ok());
            }
            "END_RES" if residue => break,
            "REMARK" | "" | "WARNING" | "END" => {}
            "MODEL" | "ENDMDL" => return err("multi-MODEL files are not supported"),
            other => return err(format!("unknown tag {other:?}")),
        }
    }
    if !seen_root {
        return err("no ROOT found");
    }
    Ok(PTree { root, torsdof })
}

/// Ligand PDBQT → tree (`parse_pdbqt_ligand`).
pub fn parse_ligand_tree(text: &str) -> Result<PTree, ParseError> {
    let mut ls = Lines::new(text);
    let t = parse_tree(&mut ls, false)?;
    if t.root.atoms.is_empty() {
        return err("no atoms in this ligand");
    }
    Ok(t)
}

/// Flexible-residue PDBQT → one tree per BEGIN_RES/END_RES block (`parse_pdbqt_flex`).
pub fn parse_flex_trees(text: &str) -> Result<Vec<PTree>, ParseError> {
    let mut ls = Lines::new(text);
    let mut out = Vec::new();
    while let Some(line) = ls.next() {
        let tag = line.split_whitespace().next().unwrap_or("");
        match tag {
            "BEGIN_RES" => out.push(parse_tree(&mut ls, true)?),
            "REMARK" | "" | "WARNING" => {}
            "MODEL" => return err("multi-MODEL flex files are not supported"),
            other => return err(format!("unknown tag {other:?} in flex file")),
        }
    }
    Ok(out)
}
