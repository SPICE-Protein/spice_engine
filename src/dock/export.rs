//! Publication-grade mmCIF and UCSF ChimeraX (`.cxc`) visualization export
//! for protein–small-molecule and protein–protein docking results.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::Pose;
use super::atom::*;
use super::ligand::Ligand;
use super::math::Vec3;
use super::pdbqt::Receptor;
use super::ppi::{PpiProtein, RefinedPpiPose};

const AA_3: [&str; 21] = [
    "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN", "PRO",
    "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR", "UNK",
];

fn aa3(aa_idx: u8) -> &'static str {
    AA_3.get(aa_idx as usize).copied().unwrap_or("UNK")
}

fn ad_element(ad: u8) -> &'static str {
    match ad {
        AD_C | AD_A | AD_CG0..=AD_CG3 => "C",
        AD_N | AD_NA => "N",
        AD_O | AD_OA => "O",
        AD_P => "P",
        AD_S | AD_SA => "S",
        AD_H | AD_HD => "H",
        AD_F => "F",
        AD_I => "I",
        AD_MG => "Mg",
        AD_MN => "Mn",
        AD_ZN => "Zn",
        AD_CA => "Ca",
        AD_FE => "Fe",
        AD_CL => "Cl",
        AD_BR => "Br",
        AD_SI => "Si",
        AD_AT => "At",
        _ => "C",
    }
}

fn xs_element(xs: u8) -> &'static str {
    match xs {
        XS_C_H | XS_C_P => "C",
        XS_N_P | XS_N_D | XS_N_A | XS_N_DA => "N",
        XS_O_P | XS_O_D | XS_O_A | XS_O_DA => "O",
        XS_S_P => "S",
        XS_P_P => "P",
        XS_F_H => "F",
        XS_CL_H => "Cl",
        XS_BR_H => "Br",
        XS_I_H => "I",
        XS_SI => "Si",
        XS_AT => "At",
        XS_MET_D => "Zn",
        _ => "C",
    }
}

fn cif_token(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() {
        return ".".to_string();
    }
    if t.contains(char::is_whitespace) || t.contains('\'') || t.contains('"') || t.starts_with('_')
    {
        format!("'{}'", t.replace('\'', ""))
    } else {
        t.to_string()
    }
}

fn write_atom_site_header(out: &mut String) {
    out.push_str(
        "loop_\n\
         _atom_site.group_PDB\n\
         _atom_site.id\n\
         _atom_site.type_symbol\n\
         _atom_site.label_atom_id\n\
         _atom_site.label_alt_id\n\
         _atom_site.label_comp_id\n\
         _atom_site.label_asym_id\n\
         _atom_site.label_entity_id\n\
         _atom_site.label_seq_id\n\
         _atom_site.pdbx_PDB_ins_code\n\
         _atom_site.Cartn_x\n\
         _atom_site.Cartn_y\n\
         _atom_site.Cartn_z\n\
         _atom_site.occupancy\n\
         _atom_site.B_iso_or_equiv\n\
         _atom_site.pdbx_formal_charge\n\
         _atom_site.auth_seq_id\n\
         _atom_site.auth_comp_id\n\
         _atom_site.auth_asym_id\n\
         _atom_site.auth_atom_id\n\
         _atom_site.pdbx_PDB_model_num\n",
    );
}

#[allow(clippy::too_many_arguments)]
fn push_atom_site(
    out: &mut String,
    group: &str,
    id: usize,
    elem: &str,
    atom_name: &str,
    res_name: &str,
    chain: &str,
    entity_id: usize,
    seq_id: i32,
    pos: Vec3,
    b_factor: f64,
    model_num: usize,
) {
    let aname = cif_token(atom_name);
    let rname = cif_token(res_name);
    let ch = cif_token(chain);
    let _ = writeln!(
        out,
        "{group} {id} {elem} {aname} . {rname} {ch} {entity_id} {seq_id} ? {:.3} {:.3} {:.3} 1.00 {:.2} ? {seq_id} {rname} {ch} {aname} {model_num}",
        pos[0], pos[1], pos[2], b_factor
    );
}

/// Export protein–small-molecule docking poses to a multi-model mmCIF string.
/// Receptor atoms use preserved PDB/engine metadata when available; ligand poses
/// are written on chain `L` (`comp_id = LIG`, `B_iso_or_equiv = |affinity|`).
pub fn mol_dock_to_mmcif(
    entry_id: &str,
    rec: &Receptor,
    lig: &Ligand,
    poses: &[Pose],
    max_poses: usize,
) -> String {
    let n_models = poses.len().min(max_poses.max(1));
    let clean_id: String = entry_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut out = format!(
        "data_{}\n#\n",
        if clean_id.is_empty() {
            "spice_dock"
        } else {
            &clean_id
        }
    );

    out.push_str(
        "loop_\n\
         _entity.id\n\
         _entity.type\n\
         _entity.pdbx_description\n\
         1 polymer 'Receptor protein'\n\
         2 non-polymer 'Docked small-molecule ligand (chain L)'\n\
         #\n\
         loop_\n\
         _struct_asym.id\n\
         _struct_asym.entity_id\n\
         A 1\n\
         L 2\n\
         #\n",
    );

    if n_models > 0 {
        out.push_str(
            "loop_\n\
             _spice_dock_pose.model_num\n\
             _spice_dock_pose.affinity_kcal_mol\n\
             _spice_dock_pose.inter_kcal_mol\n\
             _spice_dock_pose.intra_kcal_mol\n",
        );
        for (idx, p) in poses.iter().take(n_models).enumerate() {
            let _ = writeln!(
                out,
                "{} {:.3} {:.3} {:.3}",
                idx + 1,
                p.affinity,
                p.inter,
                p.intra
            );
        }
        out.push_str("#\n");
    }

    write_atom_site_header(&mut out);
    let mut serial = 1usize;

    for (m_idx, pose) in poses.iter().take(n_models).enumerate() {
        let model_num = m_idx + 1;
        for (ai, a) in rec.atoms.iter().enumerate() {
            let elem = ad_element(a.ad);
            if let Some(m) = rec.meta.get(ai) {
                let grp = if m.is_het { "HETATM" } else { "ATOM" };
                push_atom_site(
                    &mut out,
                    grp,
                    serial,
                    elem,
                    &m.name,
                    &m.res_name,
                    &m.chain,
                    1,
                    m.res_seq,
                    a.coords,
                    0.0,
                    model_num,
                );
            } else {
                let aname = format!("{elem}{}", ai + 1);
                push_atom_site(
                    &mut out, "ATOM", serial, elem, &aname, "REC", "A", 1, 1, a.coords, 0.0,
                    model_num,
                );
            }
            serial += 1;
        }

        let b_aff = pose.affinity.abs();
        for (li, a) in lig.atoms[..lig.n_ligand].iter().enumerate() {
            if ad_is_glue_dummy(a.ad) {
                continue;
            }
            let pos = pose.coords.get(li).copied().unwrap_or(a.coords);
            let elem = ad_element(a.ad);
            let aname = format!("{elem}{}", li + 1);
            push_atom_site(
                &mut out, "HETATM", serial, elem, &aname, "LIG", "L", 2, 1, pos, b_aff, model_num,
            );
            serial += 1;
        }
    }

    out.push_str("#\n");
    out
}

/// Generate a publication-ready UCSF ChimeraX (`.cxc`) script for visualizing
/// protein–small-molecule docking poses exported by [`mol_dock_to_mmcif`].
pub fn mol_dock_chimerax_script(cif_filename: &str, title: &str, multi_model: bool) -> String {
    let png_name = cif_filename.trim_end_matches(".cif");
    let mut s = format!(
        "# UCSF ChimeraX Nature-style visualization script generated by SPICE Engine\n\
         # Title: {title}\n\
         # Chains: A = Receptor protein | L = Docked small-molecule ligand\n\
         open {cif_filename}\n\
         set bgColor white\n\
         lighting full\n\
         lighting shadows true intensity 0.5\n\
         graphics silhouettes true width 1.2 color #1e293b\n\
         hide atoms\n\
         cartoon\n\
         cartoon style width 1.1 thickness 0.3\n\
         color #1 & ~ :/L #d8dee9\n\
         # Pocket side-chains within 5.0 Å of the docked ligand\n\
         show (#1 & :/L :< 5.0) & ~ :/L & ~ backbone atoms\n\
         style (#1 & :/L :< 5.0) & ~ :/L stick\n\
         size (#1 & :/L :< 5.0) & ~ :/L stickRadius 0.16\n\
         color (#1 & :/L :< 5.0) & ~ :/L & C #64748b\n\
         color (#1 & :/L :< 5.0) & ~ :/L & ~C byhetero\n\
         # Docked ligand styling (Nature teal)\n\
         show :/L atoms\n\
         style :/L stick\n\
         size :/L stickRadius 0.22\n\
         color :/L & C #2a9d8f\n\
         color :/L & ~C byhetero\n\
         # Receptor-ligand hydrogen bonds\n\
         hbonds :/L restrict (~ :/L) reveal true color #b45309 dashes 5 radius 0.045\n\
         # Show only Top-1 pose by default and label models\n\
         hide #1.2-999 models\n\
         rename #1.1 \"{title}_Top1\"\n\
         view :/L pad 0.55\n"
    );
    if multi_model {
        s.push_str("# Uncomment to play through all docked poses:\n# coordset #1 1,\n");
    }
    let _ = writeln!(
        s,
        "# Uncomment to render a 300-DPI Nature-style figure:\n# save {png_name}.png width 2400 height 1800 supersample 4 transparentBackground false"
    );
    s
}

/// Write `<stem>.cif` and `<stem>.cxc` for protein–small-molecule docking into `out_dir`.
pub fn write_mol_dock_bundle(
    out_dir: &Path,
    stem: &str,
    rec: &Receptor,
    lig: &Ligand,
    poses: &[Pose],
    max_poses: usize,
) -> std::io::Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(out_dir)?;
    let cif_name = format!("{stem}.cif");
    let cif_path = out_dir.join(&cif_name);
    let cxc_path = out_dir.join(format!("{stem}.cxc"));
    let cif = mol_dock_to_mmcif(stem, rec, lig, poses, max_poses);
    let cxc = mol_dock_chimerax_script(&cif_name, stem, poses.len().min(max_poses.max(1)) > 1);
    std::fs::write(&cif_path, cif)?;
    std::fs::write(&cxc_path, cxc)?;
    Ok((cif_path, cxc_path))
}

/// Export protein–protein docking poses to a multi-model mmCIF string.
/// Receptor is written on chain `A`, docked ligand on chain `B`, and optional
/// crystal reference ligand (`native_lig_coords`) on chain `C` in model 1.
pub fn ppi_dock_to_mmcif(
    entry_id: &str,
    rec: &PpiProtein,
    lig: &PpiProtein,
    poses: &[RefinedPpiPose],
    max_poses: usize,
    native_lig_coords: Option<&[Vec3]>,
) -> String {
    let n_models = poses.len().min(max_poses.max(1));
    let clean_id: String = entry_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut out = format!(
        "data_{}\n#\n",
        if clean_id.is_empty() {
            "spice_ppi"
        } else {
            &clean_id
        }
    );

    out.push_str(
        "loop_\n\
         _entity.id\n\
         _entity.type\n\
         _entity.pdbx_description\n\
         1 polymer 'Receptor protein (chain A)'\n\
         2 polymer 'Docked ligand protein (chain B)'\n",
    );
    if native_lig_coords.is_some() {
        out.push_str("3 polymer 'Crystal reference ligand (chain C)'\n");
    }
    out.push_str(
        "#\n\
         loop_\n\
         _struct_asym.id\n\
         _struct_asym.entity_id\n\
         A 1\n\
         B 2\n",
    );
    if native_lig_coords.is_some() {
        out.push_str("C 3\n");
    }
    out.push_str("#\n");

    if n_models > 0 {
        out.push_str(
            "loop_\n\
             _spice_ppi_pose.model_num\n\
             _spice_ppi_pose.cluster_size\n\
             _spice_ppi_pose.fft_score\n\
             _spice_ppi_pose.vina_inter\n\
             _spice_ppi_pose.mj_energy\n\
             _spice_ppi_pose.ace_desolv\n\
             _spice_ppi_pose.elec_kcal\n\
             _spice_ppi_pose.buried_sasa\n\
             _spice_ppi_pose.interface_contacts\n\
             _spice_ppi_pose.clashes\n",
        );
        for (idx, p) in poses.iter().take(n_models).enumerate() {
            let _ = writeln!(
                out,
                "{} {} {:.2} {:.3} {:.3} {:.3} {:.3} {:.1} {} {}",
                idx + 1,
                p.cluster_size,
                p.fft_score,
                p.vina_inter,
                p.mj_energy,
                p.ace_desolv,
                p.elec_kcal,
                p.buried_sasa,
                p.interface_contacts,
                p.clashes
            );
        }
        out.push_str("#\n");
    }

    write_atom_site_header(&mut out);
    let mut serial = 1usize;

    for (m_idx, pose) in poses.iter().take(n_models).enumerate() {
        let model_num = m_idx + 1;
        for (ai, a) in rec.atoms.iter().enumerate() {
            let elem = xs_element(a.xs);
            let aname = if a.atom_name.is_empty() {
                format!("{elem}{}", ai + 1)
            } else {
                a.atom_name.clone()
            };
            push_atom_site(
                &mut out,
                "ATOM",
                serial,
                elem,
                &aname,
                aa3(a.aa_idx),
                "A",
                1,
                (a.residue_idx + 1) as i32,
                a.pos,
                0.0,
                model_num,
            );
            serial += 1;
        }
        for (li, a) in lig.atoms.iter().enumerate() {
            let elem = xs_element(a.xs);
            let aname = if a.atom_name.is_empty() {
                format!("{elem}{}", li + 1)
            } else {
                a.atom_name.clone()
            };
            let pos = pose.coords.get(li).copied().unwrap_or(a.pos);
            push_atom_site(
                &mut out,
                "ATOM",
                serial,
                elem,
                &aname,
                aa3(a.aa_idx),
                "B",
                2,
                (a.residue_idx + 1) as i32,
                pos,
                0.0,
                model_num,
            );
            serial += 1;
        }
        if m_idx == 0 {
            if let Some(nat_coords) = native_lig_coords {
                for (li, a) in lig.atoms.iter().enumerate() {
                    let elem = xs_element(a.xs);
                    let aname = if a.atom_name.is_empty() {
                        format!("{elem}{}", li + 1)
                    } else {
                        a.atom_name.clone()
                    };
                    let pos = nat_coords.get(li).copied().unwrap_or(a.pos);
                    push_atom_site(
                        &mut out,
                        "ATOM",
                        serial,
                        elem,
                        &aname,
                        aa3(a.aa_idx),
                        "C",
                        3,
                        (a.residue_idx + 1) as i32,
                        pos,
                        0.0,
                        model_num,
                    );
                    serial += 1;
                }
            }
        }
    }

    out.push_str("#\n");
    out
}

/// Generate a publication-ready UCSF ChimeraX (`.cxc`) script for visualizing
/// protein–protein docking poses exported by [`ppi_dock_to_mmcif`].
pub fn ppi_dock_chimerax_script(cif_filename: &str, title: &str, has_native: bool) -> String {
    let png_name = cif_filename.trim_end_matches(".cif");
    let mut s = format!(
        "# UCSF ChimeraX Nature-style PPI visualization script generated by SPICE Engine\n\
         # Title: {title}\n\
         # Chains: A = Receptor protein | B = Docked ligand protein{}\n\
         open {cif_filename}\n\
         set bgColor white\n\
         lighting full\n\
         lighting shadows true intensity 0.5\n\
         graphics silhouettes true width 1.2 color #1e293b\n\
         hide atoms\n\
         cartoon\n\
         cartoon style width 1.15 thickness 0.32\n\
         # Receptor (slate-blue) & Docked ligand (terracotta-coral)\n\
         color /A #6b8cae\n\
         color /B #d95f43\n\
         # Interface side-chains within 4.5 Å (clean stick, no backbone clutter)\n\
         show ((/A & (/B :< 4.5)) | (/B & (/A :< 4.5))) & ~ backbone atoms\n\
         style ((/A & (/B :< 4.5)) | (/B & (/A :< 4.5))) & ~ backbone stick\n\
         size ((/A & (/B :< 4.5)) | (/B & (/A :< 4.5))) & ~ backbone stickRadius 0.16\n\
         color (/A & (/B :< 4.5)) & C #476685\n\
         color (/B & (/A :< 4.5)) & C #b84a32\n\
         color ((/A & (/B :< 4.5)) | (/B & (/A :< 4.5))) & ~C byhetero\n\
         # Inter-chain hydrogen bonds\n\
         hbonds /A restrict /B reveal true color #0f766e dashes 5 radius 0.05\n",
        if has_native {
            " | C = Crystal reference ligand"
        } else {
            ""
        }
    );
    if has_native {
        s.push_str(
            "# Crystal reference ligand (chain C)\n\
             color /C #cbd5e1\n\
             transparency /C 65 cartoon\n",
        );
    }
    let _ = writeln!(
        s,
        "# Show only Top-1 pose by default and label models\n\
         hide #1.2-999 models\n\
         rename #1.1 \"{title}_Top1\"\n\
         view\n\
         # Uncomment to render a 300-DPI Nature-style figure:\n\
         # save {png_name}.png width 2400 height 1800 supersample 4 transparentBackground false"
    );
    s
}

/// Write `<stem>.cif` and `<stem>.cxc` for protein–protein docking into `out_dir`.
pub fn write_ppi_dock_bundle(
    out_dir: &Path,
    stem: &str,
    rec: &PpiProtein,
    lig: &PpiProtein,
    poses: &[RefinedPpiPose],
    max_poses: usize,
    native_lig_coords: Option<&[Vec3]>,
) -> std::io::Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(out_dir)?;
    let cif_name = format!("{stem}.cif");
    let cif_path = out_dir.join(&cif_name);
    let cxc_path = out_dir.join(format!("{stem}.cxc"));
    let cif = ppi_dock_to_mmcif(stem, rec, lig, poses, max_poses, native_lig_coords);
    let cxc = ppi_dock_chimerax_script(&cif_name, stem, native_lig_coords.is_some());
    std::fs::write(&cif_path, cif)?;
    std::fs::write(&cxc_path, cxc)?;
    Ok((cif_path, cxc_path))
}
