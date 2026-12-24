//! Small, deterministic selection language for analyzers and workflows.

use crate::engine::SpiceEngine;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionExpr {
    All,
    Chain(String),
    Residue(i32),
    ResidueRange(i32, i32),
    Name(String),
    Backbone,
    Sidechain,
    And(Box<SelectionExpr>, Box<SelectionExpr>),
    Or(Box<SelectionExpr>, Box<SelectionExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub expression: String,
    pub atom_indices: Vec<usize>,
}

impl Selection {
    pub fn len(&self) -> usize {
        self.atom_indices.len()
    }
    pub fn is_empty(&self) -> bool {
        self.atom_indices.is_empty()
    }
}

fn split_top_level<'a>(input: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let mut depth = 0usize;
    let lower = input.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let opb = op.as_bytes();
    let mut i = 0;
    while i + opb.len() <= bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth == 0
            && &bytes[i..i + opb.len()] == opb
            && (i == 0 || bytes[i - 1].is_ascii_whitespace())
            && (i + opb.len() == bytes.len() || bytes[i + opb.len()].is_ascii_whitespace())
        {
            return Some((input[..i].trim(), input[i + opb.len()..].trim()));
        }
        i += 1;
    }
    None
}

pub fn parse_selection(input: &str) -> Result<SelectionExpr, String> {
    let input = input.trim();
    if input.is_empty() {
        return Err("empty selection expression".into());
    }
    if let Some((a, b)) = split_top_level(input, "or") {
        return Ok(SelectionExpr::Or(
            Box::new(parse_selection(a)?),
            Box::new(parse_selection(b)?),
        ));
    }
    if let Some((a, b)) = split_top_level(input, "and") {
        return Ok(SelectionExpr::And(
            Box::new(parse_selection(a)?),
            Box::new(parse_selection(b)?),
        ));
    }
    let trimmed = input.trim_matches(|c| c == '(' || c == ')').trim();
    let mut parts = trimmed.split_whitespace();
    let keyword = parts.next().unwrap_or("").to_ascii_lowercase();
    let value = parts.next();
    if parts.next().is_some() {
        return Err(format!("unexpected tokens in selection '{input}'"));
    }
    match keyword.as_str() {
        "all" | "*" => Ok(SelectionExpr::All),
        "backbone" | "bb" => Ok(SelectionExpr::Backbone),
        "sidechain" | "sc" => Ok(SelectionExpr::Sidechain),
        "chain" => Ok(SelectionExpr::Chain(
            value.ok_or("chain requires an identifier")?.to_string(),
        )),
        "name" | "atom" => Ok(SelectionExpr::Name(
            value.ok_or("name requires an atom name")?.to_string(),
        )),
        "res" | "residue" => {
            let v = value.ok_or("res requires an integer or range")?;
            if let Some((a, b)) = v.split_once('-') {
                Ok(SelectionExpr::ResidueRange(
                    a.parse().map_err(|_| format!("bad residue '{a}'"))?,
                    b.parse().map_err(|_| format!("bad residue '{b}'"))?,
                ))
            } else {
                Ok(SelectionExpr::Residue(
                    v.parse().map_err(|_| format!("bad residue '{v}'"))?,
                ))
            }
        }
        _ => Err(format!(
            "unknown selection term '{keyword}' (all, chain, res, name, backbone, sidechain)"
        )),
    }
}

impl SelectionExpr {
    fn resolve_set(&self, engine: &SpiceEngine) -> std::collections::HashSet<usize> {
        let names = engine.atom_names();
        match self {
            Self::All => (0..engine.state.atoms.len()).collect(),
            Self::Chain(chain) => engine
                .topology
                .residues
                .iter()
                .filter(|r| r.chain_id.eq_ignore_ascii_case(chain))
                .flat_map(|r| r.atom_indices.iter().copied())
                .collect(),
            Self::Residue(seq) => engine
                .topology
                .residues
                .iter()
                .filter(|r| r.seq_id == *seq)
                .flat_map(|r| r.atom_indices.iter().copied())
                .collect(),
            Self::ResidueRange(lo, hi) => engine
                .topology
                .residues
                .iter()
                .filter(|r| r.seq_id >= (*lo).min(*hi) && r.seq_id <= (*lo).max(*hi))
                .flat_map(|r| r.atom_indices.iter().copied())
                .collect(),
            Self::Name(name) => names
                .iter()
                .enumerate()
                .filter(|(_, n)| n.eq_ignore_ascii_case(name))
                .map(|(i, _)| i)
                .collect(),
            Self::Backbone => engine
                .topology
                .residues
                .iter()
                .flat_map(|r| {
                    r.atom_names
                        .iter()
                        .zip(&r.atom_indices)
                        .filter(|(name, _)| matches!(name.as_str(), "N" | "CA" | "C" | "O" | "OXT"))
                        .map(|(_, &i)| i)
                })
                .collect(),
            Self::Sidechain => engine
                .topology
                .residues
                .iter()
                .flat_map(|r| {
                    r.atom_names
                        .iter()
                        .zip(&r.atom_indices)
                        .filter(|(name, i)| {
                            !matches!(name.as_str(), "N" | "CA" | "C" | "O" | "OXT")
                                && engine
                                    .state
                                    .atoms
                                    .get(**i)
                                    .is_some_and(|a| a.element != na_seq::Element::Hydrogen)
                        })
                        .map(|(_, &i)| i)
                })
                .collect(),
            Self::And(a, b) => {
                let left = a.resolve_set(engine);
                let right = b.resolve_set(engine);
                left.intersection(&right).copied().collect()
            }
            Self::Or(a, b) => {
                let mut out = a.resolve_set(engine);
                out.extend(b.resolve_set(engine));
                out
            }
        }
    }

    pub fn resolve(&self, engine: &SpiceEngine) -> Vec<usize> {
        let mut out: Vec<_> = self.resolve_set(engine).into_iter().collect();
        out.sort_unstable();
        out
    }
}

pub fn resolve_selection(engine: &SpiceEngine, expression: &str) -> Result<Selection, String> {
    let ast = parse_selection(expression)?;
    let atom_indices = ast.resolve(engine);
    if atom_indices.is_empty() {
        return Err(format!("selection '{expression}' matched no atoms"));
    }
    Ok(Selection {
        expression: expression.trim().to_string(),
        atom_indices,
    })
}
