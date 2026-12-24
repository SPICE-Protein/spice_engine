use std::path::Path;

use bio_files::Mol2;
use spice_engine::engine::md_core::ComputationDevice;
use spice_engine::engine::md_core::alchemical::{AlchemicalLegConfig, run_decoupling_leg};
use spice_engine::forcefield::parameters::FfParamSet;
use spice_engine::{
    BuildOptions, ComponentKind, PreparedComponent, SystemInput, build_system_from_components,
};

#[test]
#[ignore = "real MD benchmark; run explicitly with --ignored --nocapture"]
fn real_1iep_ligand_solvent_decoupling_short_benchmark() {
    let params = FfParamSet::new_amber().expect("Amber parameters");
    let mol2 = Mol2::load(Path::new("data/test/universal/1iep/1iep_ligand_gaff.mol2"))
        .expect("1IEP ligand MOL2");
    let frcmod = bio_files::md_params::ForceFieldParams::load_frcmod(Path::new(
        "data/test/universal/1iep/1iep_ligand.frcmod",
    ))
    .expect("1IEP ligand frcmod");
    let protein_cif =
        bio_files::MmCif::load(Path::new("data/test/2LYZ.cif")).expect("2LYZ protein");
    let protein = PreparedComponent::prepare_protein(
        "protein",
        protein_cif,
        &params,
        7.0,
        None,
        false,
        false,
        0.0,
    )
    .expect("prepare protein");
    let ligand = PreparedComponent::from_mol2(
        "imatinib",
        ComponentKind::SmallMolecule,
        &mol2,
        Some(frcmod),
    );
    let system = SystemInput::new(vec![protein, ligand]).expect("system input");

    let mut opts = BuildOptions::default();
    opts.relax_iters = Some(0);
    opts.box_padding_angstrom = 20.0;
    opts.env.ionic_strength_m = 0.0;
    let mut engine = build_system_from_components(&ComputationDevice::Cpu, &params, &system, &opts)
        .expect("build solvated ligand system");

    let cfg = AlchemicalLegConfig {
        lambdas: vec![0.0, 0.25, 0.5, 0.75, 1.0],
        equil_steps: 20,
        prod_steps: 60,
        sample_interval: 5,
        dt_ps: 0.001,
        temp_k: 298.15,
    };
    let result = run_decoupling_leg(&mut engine.state, &engine.dev, 1, &cfg)
        .expect("real 1IEP ligand decoupling");

    println!("1IEP ligand short solvent decoupling benchmark");
    println!(
        "  TI   = {:+.4} +/- {:.4} kcal/mol",
        result.ti.free_energy, result.ti.standard_error
    );
    println!(
        "  FEP  = {:+.4} / {:+.4} kcal/mol",
        result.fep_forward, result.fep_backward
    );
    println!(
        "  BAR  = {:+.4} +/- {:.4} kcal/mol",
        result.bar_total, result.bar_err
    );
    println!(
        "  MBAR = {:+.4} +/- {:.4} kcal/mol",
        result.mbar.delta_f, result.mbar.delta_f_err
    );
    println!(
        "  min adjacent overlap = {:.4}",
        result.mbar.min_adjacent_overlap
    );
    println!("  per-window g = {:?}", result.per_window_g);

    assert!(result.ti.free_energy.is_finite());
    assert!(result.bar_total.is_finite());
    assert!(result.mbar.delta_f.is_finite());
    assert!(result.mbar.min_adjacent_overlap.is_finite());
}
