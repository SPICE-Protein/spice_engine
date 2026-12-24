//! Cross-process stateful interpreter checkpointing for `SpiceEngine` and `CommandSession`.
//!
//! Uses pure-Rust mirror structs with `bincode` 2.0 (`Encode` / `Decode`) so
//! checkpointing works in every build configuration (including default builds
//! without the `encode` feature and `wasm32` in-memory byte round-trips).
//!
//! Disk I/O (`save_checkpoint`, `load_checkpoint`) is available on native targets
//! (`#[cfg(not(target_arch = "wasm32"))]`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use bincode::{Decode, Encode};
use bio_files::md_params::{
    AngleBendingParams, BondStretchingParams, DihedralParams, ForceFieldParamsIndexed, LjParams,
    MassParams,
};
use lin_alg::f32::Vec3;
use na_seq::Element;

use crate::command::{CommandSession, metric_canonical_name, parse_metric_name};
use crate::engine::SpiceEngine;
use crate::engine::md_core::snapshot::SnapshotHandlers;
use crate::engine::md_core::{
    AtomDynamics, BarostatCfg, ComMotionRemoval, ComputationDevice, DistanceRestraint,
    DivalentSalt, HydrogenConstraint, Integrator, MdConfig, MdOverrides, MdState, SimBox,
    SimBoxInit, Solvent, WaterMolOpc,
};
use crate::env::EnvParams;
use crate::forcefield::{ComputationContent, ForceFieldSelection};
use crate::metrics::MetricsOptions;
use crate::topology::{ProteinTopology, ResidueInfo};

const MAGIC: &[u8; 8] = b"SPICECK1";

#[derive(Encode, Decode)]
struct Vec3Ser([f32; 3]);

impl From<Vec3> for Vec3Ser {
    fn from(v: Vec3) -> Self {
        Self([v.x, v.y, v.z])
    }
}

impl From<Vec3Ser> for Vec3 {
    fn from(v: Vec3Ser) -> Self {
        Vec3::new(v.0[0], v.0[1], v.0[2])
    }
}

#[derive(Encode, Decode)]
struct EnvSer {
    ph: f32,
    temp_k: f32,
    pressure_bar: f32,
    ionic_strength_m: f32,
    mg_cl2_m: f32,
    ca_cl2_m: f32,
    sr_cl2_m: f32,
    ba_cl2_m: f32,
    redox_reducing: f32,
    efield: [f32; 3],
    efield_omega: f32,
}

#[derive(Encode, Decode)]
struct ResidueSer {
    seq_id: i32,
    one_letter: char,
    atom_indices: Vec<usize>,
    atom_names: Vec<String>,
    chain_id: String,
    is_nterm: bool,
    is_cterm: bool,
}

#[derive(Encode, Decode)]
struct TopologySer {
    sequence: String,
    residues: Vec<ResidueSer>,
    ca_indices: Vec<usize>,
    n_indices: Vec<usize>,
    c_indices: Vec<usize>,
    o_indices: Vec<usize>,
    heavy_indices: Vec<usize>,
}

#[derive(Encode, Decode)]
struct AtomSer {
    serial_number: u32,
    static_: bool,
    bonded_only: bool,
    force_field_type: String,
    element_letter: String,
    posit: Vec3Ser,
    vel: Vec3Ser,
    accel: Vec3Ser,
    force: Vec3Ser,
    mass: f32,
    partial_charge: f32,
    lj_sigma: f32,
    lj_eps: f32,
    lj_c4: f32,
}

#[derive(Encode, Decode)]
struct WaterSer {
    o_pos: Vec3Ser,
    o_vel: Vec3Ser,
    h0_pos: Vec3Ser,
    h0_vel: Vec3Ser,
    h1_pos: Vec3Ser,
    h1_vel: Vec3Ser,
}

#[derive(Encode, Decode)]
struct RestraintSer {
    atom_0_idx: usize,
    atom_1_idx: usize,
    r0: f32,
    k: f32,
}

#[derive(Encode, Decode)]
struct FfParamsSer {
    bond_stretching: Vec<((usize, usize), f32, f32)>,
    angle: Vec<((usize, usize, usize), f32, f32)>,
    dihedral: Vec<((usize, usize, usize, usize), Vec<(f32, u8, f32)>)>,
    improper: Vec<((usize, usize, usize, usize), Vec<(f32, u8, f32)>)>,
    lennard_jones: Vec<(usize, String, f32, f32)>,
    mass: Vec<(usize, String, f32, Option<String>)>,
    bond_rigid_constraints: Vec<((usize, usize), (f32, f32))>,
    bonds_topology: Vec<(usize, usize)>,
}

#[derive(Encode, Decode)]
enum IntegratorSer {
    Leapfrog { thermostat: Option<f64> },
    VerletVelocity { thermostat: Option<f64> },
    LangevinMiddle { gamma: f32 },
}

#[derive(Encode, Decode)]
enum ComMotionSer {
    Linear,
    Angular,
    LinearAccelerationCorrection,
    None,
}

#[derive(Encode, Decode)]
enum HydrogenConstraintSer {
    Linear { order: u8, iter: u8 },
    Shake { shake_tolerance: f32 },
    Flexible,
}

#[derive(Encode, Decode)]
enum SimBoxInitSer {
    Pad(f32),
    Fixed((Vec3Ser, Vec3Ser)),
}

#[derive(Encode, Decode)]
enum DivalentSaltSer {
    Mg,
    Ca,
    Sr,
    Ba,
}

#[derive(Encode, Decode)]
struct MdConfigSer {
    integrator: IntegratorSer,
    zero_com_drift: bool,
    com_motion_removal: ComMotionSer,
    com_removal_interval: usize,
    temp_target: f32,
    temp_target_solute: Option<f32>,
    barostat_cfg: Option<(f32, f32, f64)>,
    hydrogen_constraint: HydrogenConstraintSer,
    sim_box: SimBoxInitSer,
    has_water: bool,
    max_init_relaxation_iters: Option<usize>,
    energy_minimization_tolerance: f32,
    neighbor_skin: f32,
    skip_water_pbc_filter: bool,
    spme_mesh_spacing: f32,
    spme_alpha: f32,
    coulomb_cutoff: f32,
    lj_cutoff: f32,
    recenter_sim_box: bool,
    salt_concentration_m: Option<f32>,
    divalent_salts: Vec<(DivalentSaltSer, f32)>,
    efield: [f32; 3],
    efield_omega: f32,
    overrides_bools: [bool; 9],
}

#[derive(Encode, Decode)]
struct SessionSer {
    plot_metrics: Vec<String>,
    watch_metrics: Vec<String>,
    plot_window: usize,
    vars: BTreeMap<String, String>,
}

#[derive(Encode, Decode)]
struct CheckpointPayload {
    dt_ps: f32,
    computation_content: u8,
    force_field: u8,
    env: EnvSer,
    topology: TopologySer,
    cfg: MdConfigSer,
    atoms: Vec<AtomSer>,
    water: Vec<WaterSer>,
    adjacency_list: Vec<Vec<usize>>,
    ff_params: FfParamsSer,
    distance_restraints: Vec<RestraintSer>,
    time: f64,
    step_count: usize,
    box_low: Vec3Ser,
    box_high: Vec3Ser,
    kinetic_energy: f64,
    potential_energy: f64,
    potential_energy_nonbonded: f64,
    potential_energy_bonded: f64,
    last_clamped_count: usize,
    last_clamped_mag: f32,
    last_temperature_k: f32,
    last_pressure_bar: f64,
    solute_atom_count: usize,
    mol_start_indices: Vec<usize>,
    run_index: Option<usize>,
    traj_out_dir: Option<String>,
    traj_file_prefix: Option<String>,
    traj_flush_interval: Option<usize>,
    traj_include_water: Option<bool>,
    u_history: Vec<f64>,
    ca_acc: Vec<[f64; 3]>,
    ca_n: usize,
    session: Option<SessionSer>,
}

fn encode_content(c: ComputationContent) -> u8 {
    match c {
        ComputationContent::Protein => 0,
        ComputationContent::Rna => 1,
        ComputationContent::Dna => 2,
        ComputationContent::Ligand => 3,
        ComputationContent::Lipid => 4,
        ComputationContent::CoarseGrainedProtein => 5,
    }
}

fn decode_content(v: u8) -> ComputationContent {
    match v {
        1 => ComputationContent::Rna,
        2 => ComputationContent::Dna,
        3 => ComputationContent::Ligand,
        4 => ComputationContent::Lipid,
        5 => ComputationContent::CoarseGrainedProtein,
        _ => ComputationContent::Protein,
    }
}

fn encode_ff(f: ForceFieldSelection) -> u8 {
    match f {
        ForceFieldSelection::Amber19 => 0,
        ForceFieldSelection::Charmm36m => 1,
        ForceFieldSelection::Martini3 => 2,
    }
}

fn decode_ff(v: u8) -> ForceFieldSelection {
    match v {
        1 => ForceFieldSelection::Charmm36m,
        2 => ForceFieldSelection::Martini3,
        _ => ForceFieldSelection::Amber19,
    }
}

fn parse_element(letter: &str) -> Element {
    let t = letter.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("other") || t == "?" {
        return Element::Other;
    }
    Element::from_letter(t).unwrap_or(Element::Other)
}

fn snapshot_from_engine(
    engine: &SpiceEngine,
    session: Option<&CommandSession>,
) -> CheckpointPayload {
    let s = &engine.state;
    let c = &s.cfg;

    let env = EnvSer {
        ph: engine.env.ph,
        temp_k: engine.env.temp_k,
        pressure_bar: engine.env.pressure_bar,
        ionic_strength_m: engine.env.ionic_strength_m,
        mg_cl2_m: engine.env.mg_cl2_m,
        ca_cl2_m: engine.env.ca_cl2_m,
        sr_cl2_m: engine.env.sr_cl2_m,
        ba_cl2_m: engine.env.ba_cl2_m,
        redox_reducing: engine.env.redox_reducing,
        efield: engine.env.efield,
        efield_omega: engine.env.efield_omega,
    };

    let topology = TopologySer {
        sequence: engine.topology.sequence.clone(),
        residues: engine
            .topology
            .residues
            .iter()
            .map(|r| ResidueSer {
                seq_id: r.seq_id,
                one_letter: r.one_letter,
                atom_indices: r.atom_indices.clone(),
                atom_names: r.atom_names.clone(),
                chain_id: r.chain_id.clone(),
                is_nterm: r.is_nterm,
                is_cterm: r.is_cterm,
            })
            .collect(),
        ca_indices: engine.topology.ca_indices.clone(),
        n_indices: engine.topology.n_indices.clone(),
        c_indices: engine.topology.c_indices.clone(),
        o_indices: engine.topology.o_indices.clone(),
        heavy_indices: engine.topology.heavy_indices.clone(),
    };

    let cfg = MdConfigSer {
        integrator: match c.integrator {
            Integrator::Leapfrog { thermostat } => IntegratorSer::Leapfrog { thermostat },
            Integrator::VerletVelocity { thermostat } => {
                IntegratorSer::VerletVelocity { thermostat }
            }
            Integrator::LangevinMiddle { gamma } => IntegratorSer::LangevinMiddle { gamma },
        },
        zero_com_drift: c.zero_com_drift,
        com_motion_removal: match c.com_motion_removal {
            ComMotionRemoval::Linear => ComMotionSer::Linear,
            ComMotionRemoval::Angular => ComMotionSer::Angular,
            ComMotionRemoval::LinearAccelerationCorrection => {
                ComMotionSer::LinearAccelerationCorrection
            }
            ComMotionRemoval::None => ComMotionSer::None,
        },
        com_removal_interval: c.com_removal_interval,
        temp_target: c.temp_target,
        temp_target_solute: c.temp_target_solute,
        barostat_cfg: c
            .barostat_cfg
            .as_ref()
            .map(|b| (b.pressure_target, b.tau, b.solvent_compressibility)),
        hydrogen_constraint: match c.hydrogen_constraint {
            HydrogenConstraint::Linear { order, iter } => {
                HydrogenConstraintSer::Linear { order, iter }
            }
            HydrogenConstraint::Shake { shake_tolerance } => {
                HydrogenConstraintSer::Shake { shake_tolerance }
            }
            HydrogenConstraint::Flexible => HydrogenConstraintSer::Flexible,
        },
        sim_box: match &c.sim_box {
            SimBoxInit::Pad(p) => SimBoxInitSer::Pad(*p),
            SimBoxInit::Fixed((lo, hi)) => SimBoxInitSer::Fixed(((*lo).into(), (*hi).into())),
        },
        has_water: !s.water.is_empty(),
        max_init_relaxation_iters: c.max_init_relaxation_iters,
        energy_minimization_tolerance: c.energy_minimization_tolerance,
        neighbor_skin: c.neighbor_skin,
        skip_water_pbc_filter: c.skip_water_pbc_filter,
        spme_mesh_spacing: c.spme_mesh_spacing,
        spme_alpha: c.spme_alpha,
        coulomb_cutoff: c.coulomb_cutoff,
        lj_cutoff: c.lj_cutoff,
        recenter_sim_box: c.recenter_sim_box,
        salt_concentration_m: c.salt_concentration_m,
        divalent_salts: c
            .divalent_salts
            .iter()
            .map(|(ds, m)| {
                let ds_ser = match ds {
                    DivalentSalt::Mg => DivalentSaltSer::Mg,
                    DivalentSalt::Ca => DivalentSaltSer::Ca,
                    DivalentSalt::Sr => DivalentSaltSer::Sr,
                    DivalentSalt::Ba => DivalentSaltSer::Ba,
                };
                (ds_ser, *m)
            })
            .collect(),
        efield: c.efield,
        efield_omega: c.efield_omega,
        overrides_bools: [
            c.overrides.skip_water_relaxation,
            c.overrides.skip_counterion_insertion,
            c.overrides.bonded_disabled,
            c.overrides.coulomb_disabled,
            c.overrides.lj_disabled,
            c.overrides.long_range_recip_disabled,
            c.overrides.skip_water_thermostat,
            c.overrides.snapshots_during_equilibration,
            c.overrides.snapshots_during_energy_min,
        ],
    };

    let atoms = s
        .atoms
        .iter()
        .map(|a| AtomSer {
            serial_number: a.serial_number,
            static_: a.static_,
            bonded_only: a.bonded_only,
            force_field_type: a.force_field_type.clone(),
            element_letter: a.element.to_letter().to_string(),
            posit: a.posit.into(),
            vel: a.vel.into(),
            accel: a.accel.into(),
            force: a.force.into(),
            mass: a.mass,
            partial_charge: a.partial_charge,
            lj_sigma: a.lj_sigma,
            lj_eps: a.lj_eps,
            lj_c4: a.lj_c4,
        })
        .collect();

    let water = s
        .water
        .iter()
        .map(|w| WaterSer {
            o_pos: w.o.posit.into(),
            o_vel: w.o.vel.into(),
            h0_pos: w.h0.posit.into(),
            h0_vel: w.h0.vel.into(),
            h1_pos: w.h1.posit.into(),
            h1_vel: w.h1.vel.into(),
        })
        .collect();

    let ffp = &s.force_field_params;
    let ff_params = FfParamsSer {
        bond_stretching: ffp
            .bond_stretching
            .iter()
            .map(|(&k, v)| (k, v.k_b, v.r_0))
            .collect(),
        angle: ffp
            .angle
            .iter()
            .map(|(&k, v)| (k, v.k, v.theta_0))
            .collect(),
        dihedral: ffp
            .dihedral
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    v.iter()
                        .map(|d| (d.barrier_height, d.periodicity, d.phase))
                        .collect(),
                )
            })
            .collect(),
        improper: ffp
            .improper
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    v.iter()
                        .map(|d| (d.barrier_height, d.periodicity, d.phase))
                        .collect(),
                )
            })
            .collect(),
        lennard_jones: ffp
            .lennard_jones
            .iter()
            .map(|(&k, v)| (k, v.atom_type.clone(), v.sigma, v.eps))
            .collect(),
        mass: ffp
            .mass
            .iter()
            .map(|(&k, v)| (k, v.atom_type.clone(), v.mass, v.comment.clone()))
            .collect(),
        bond_rigid_constraints: ffp
            .bond_rigid_constraints
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect(),
        bonds_topology: ffp.bonds_topology.iter().copied().collect(),
    };

    let distance_restraints = s
        .distance_restraints
        .iter()
        .map(|r| RestraintSer {
            atom_0_idx: r.atom_0_idx,
            atom_1_idx: r.atom_1_idx,
            r0: r.r0,
            k: r.k,
        })
        .collect();

    let session_ser = session.map(|sess| SessionSer {
        plot_metrics: sess
            .plot_metrics
            .iter()
            .map(|m| metric_canonical_name(*m).to_string())
            .collect(),
        watch_metrics: sess
            .watch_metrics
            .iter()
            .map(|m| metric_canonical_name(*m).to_string())
            .collect(),
        plot_window: sess.plot_window,
        vars: sess.vars.clone(),
    });

    CheckpointPayload {
        dt_ps: engine.dt_ps,
        computation_content: encode_content(engine.computation_content),
        force_field: encode_ff(engine.force_field),
        env,
        topology,
        cfg,
        atoms,
        water,
        adjacency_list: s.adjacency_list.clone(),
        ff_params,
        distance_restraints,
        time: s.time,
        step_count: s.step_count,
        box_low: s.cell.bounds_low.into(),
        box_high: s.cell.bounds_high.into(),
        kinetic_energy: s.kinetic_energy,
        potential_energy: s.potential_energy,
        potential_energy_nonbonded: s.potential_energy_nonbonded,
        potential_energy_bonded: s.potential_energy_bonded,
        last_clamped_count: s.last_clamped_count,
        last_clamped_mag: s.last_clamped_mag,
        last_temperature_k: s.last_temperature_k,
        last_pressure_bar: s.last_pressure_bar,
        solute_atom_count: s.solute_atom_count,
        mol_start_indices: s.mol_start_indices.clone(),
        run_index: s.run_index,
        traj_out_dir: s
            .traj_out_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        traj_file_prefix: s.traj_file_prefix.clone(),
        traj_flush_interval: s.traj_flush_interval,
        traj_include_water: s.traj_include_water,
        u_history: engine.u_history.iter().copied().collect(),
        ca_acc: engine.ca_acc.clone(),
        ca_n: engine.ca_n,
        session: session_ser,
    }
}

fn restore_engine_and_session(
    p: CheckpointPayload,
) -> Result<(SpiceEngine, Option<CommandSession>), String> {
    let env = EnvParams {
        ph: p.env.ph,
        temp_k: p.env.temp_k,
        pressure_bar: p.env.pressure_bar,
        ionic_strength_m: p.env.ionic_strength_m,
        mg_cl2_m: p.env.mg_cl2_m,
        ca_cl2_m: p.env.ca_cl2_m,
        sr_cl2_m: p.env.sr_cl2_m,
        ba_cl2_m: p.env.ba_cl2_m,
        redox_reducing: p.env.redox_reducing,
        efield: p.env.efield,
        efield_omega: p.env.efield_omega,
    };

    let topology = ProteinTopology {
        sequence: p.topology.sequence,
        residues: p
            .topology
            .residues
            .into_iter()
            .map(|r| ResidueInfo {
                seq_id: r.seq_id,
                one_letter: r.one_letter,
                atom_indices: r.atom_indices,
                atom_names: r.atom_names,
                chain_id: r.chain_id,
                is_nterm: r.is_nterm,
                is_cterm: r.is_cterm,
            })
            .collect(),
        ca_indices: p.topology.ca_indices,
        n_indices: p.topology.n_indices,
        c_indices: p.topology.c_indices,
        o_indices: p.topology.o_indices,
        heavy_indices: p.topology.heavy_indices,
    };

    let ob = p.cfg.overrides_bools;
    let cfg =
        MdConfig {
            integrator: match p.cfg.integrator {
                IntegratorSer::Leapfrog { thermostat } => Integrator::Leapfrog { thermostat },
                IntegratorSer::VerletVelocity { thermostat } => {
                    Integrator::VerletVelocity { thermostat }
                }
                IntegratorSer::LangevinMiddle { gamma } => Integrator::LangevinMiddle { gamma },
            },
            zero_com_drift: p.cfg.zero_com_drift,
            com_motion_removal: match p.cfg.com_motion_removal {
                ComMotionSer::Linear => ComMotionRemoval::Linear,
                ComMotionSer::Angular => ComMotionRemoval::Angular,
                ComMotionSer::LinearAccelerationCorrection => {
                    ComMotionRemoval::LinearAccelerationCorrection
                }
                ComMotionSer::None => ComMotionRemoval::None,
            },
            com_removal_interval: p.cfg.com_removal_interval,
            temp_target: p.cfg.temp_target,
            temp_target_solute: p.cfg.temp_target_solute,
            barostat_cfg: p.cfg.barostat_cfg.map(
                |(pressure_target, tau, solvent_compressibility)| BarostatCfg {
                    pressure_target,
                    tau,
                    solvent_compressibility,
                },
            ),
            hydrogen_constraint: match p.cfg.hydrogen_constraint {
                HydrogenConstraintSer::Linear { order, iter } => {
                    HydrogenConstraint::Linear { order, iter }
                }
                HydrogenConstraintSer::Shake { shake_tolerance } => {
                    HydrogenConstraint::Shake { shake_tolerance }
                }
                HydrogenConstraintSer::Flexible => HydrogenConstraint::Flexible,
            },
            snapshot_handlers: SnapshotHandlers::none(),
            sim_box: match p.cfg.sim_box {
                SimBoxInitSer::Pad(pad) => SimBoxInit::Pad(pad),
                SimBoxInitSer::Fixed((lo, hi)) => SimBoxInit::Fixed((lo.into(), hi.into())),
            },
            solvent: if p.cfg.has_water {
                Solvent::WaterOpc
            } else {
                Solvent::None
            },
            max_init_relaxation_iters: p.cfg.max_init_relaxation_iters,
            energy_minimization_tolerance: p.cfg.energy_minimization_tolerance,
            neighbor_skin: p.cfg.neighbor_skin,
            skip_water_pbc_filter: p.cfg.skip_water_pbc_filter,
            spme_mesh_spacing: p.cfg.spme_mesh_spacing,
            spme_alpha: p.cfg.spme_alpha,
            coulomb_cutoff: p.cfg.coulomb_cutoff,
            lj_cutoff: p.cfg.lj_cutoff,
            recenter_sim_box: p.cfg.recenter_sim_box,
            salt_concentration_m: p.cfg.salt_concentration_m,
            divalent_salts: p
                .cfg
                .divalent_salts
                .into_iter()
                .map(|(ds, m)| {
                    let d = match ds {
                        DivalentSaltSer::Mg => DivalentSalt::Mg,
                        DivalentSaltSer::Ca => DivalentSalt::Ca,
                        DivalentSaltSer::Sr => DivalentSalt::Sr,
                        DivalentSaltSer::Ba => DivalentSalt::Ba,
                    };
                    (d, m)
                })
                .collect(),
            efield: p.cfg.efield,
            efield_omega: p.cfg.efield_omega,
            overrides: MdOverrides {
                skip_water_relaxation: ob[0],
                skip_counterion_insertion: ob[1],
                bonded_disabled: ob[2],
                coulomb_disabled: ob[3],
                lj_disabled: ob[4],
                long_range_recip_disabled: ob[5],
                skip_water_thermostat: ob[6],
                snapshots_during_equilibration: ob[7],
                snapshots_during_energy_min: ob[8],
                // Timing-only diagnostic; never persisted, off on restore.
                dense_phase_timing: false,
                water_simd: None,
                water_ww_simd: None,
                water_ww_sparse: false,
            },
            ..Default::default()
        };

    let atoms: Vec<AtomDynamics> = p
        .atoms
        .into_iter()
        .map(|a| AtomDynamics {
            serial_number: a.serial_number,
            static_: a.static_,
            bonded_only: a.bonded_only,
            force_field_type: a.force_field_type,
            element: parse_element(&a.element_letter),
            posit: a.posit.into(),
            vel: a.vel.into(),
            accel: a.accel.into(),
            force: a.force.into(),
            mass: a.mass,
            partial_charge: a.partial_charge,
            lj_sigma: a.lj_sigma,
            lj_eps: a.lj_eps,
            lj_c4: a.lj_c4,
        })
        .collect();

    let water: Vec<WaterMolOpc> = p
        .water
        .into_iter()
        .map(|w| {
            let o_pos: Vec3 = w.o_pos.into();
            let o_vel: Vec3 = w.o_vel.into();
            let h0_pos: Vec3 = w.h0_pos.into();
            let h0_vel: Vec3 = w.h0_vel.into();
            let h1_pos: Vec3 = w.h1_pos.into();
            let h1_vel: Vec3 = w.h1_vel.into();
            let mut mol = WaterMolOpc::from_axes(
                o_pos,
                o_vel,
                (h0_pos - o_pos) + (h1_pos - o_pos),
                h0_pos - o_pos,
            );
            mol.o.posit = o_pos;
            mol.o.vel = o_vel;
            mol.h0.posit = h0_pos;
            mol.h0.vel = h0_vel;
            mol.h1.posit = h1_pos;
            mol.h1.vel = h1_vel;
            mol.update_virtual_site();
            mol
        })
        .collect();

    let mut bond_stretching: HashMap<(usize, usize), BondStretchingParams> =
        HashMap::with_capacity(p.ff_params.bond_stretching.len());
    for (k, k_b, r_0) in p.ff_params.bond_stretching {
        bond_stretching.insert(
            k,
            BondStretchingParams {
                atom_types: Default::default(),
                k_b,
                r_0,
                comment: None,
            },
        );
    }

    let mut angle: HashMap<(usize, usize, usize), AngleBendingParams> =
        HashMap::with_capacity(p.ff_params.angle.len());
    for (k, k_a, theta_0) in p.ff_params.angle {
        angle.insert(
            k,
            AngleBendingParams {
                atom_types: Default::default(),
                k: k_a,
                theta_0,
                comment: None,
            },
        );
    }

    let mut dihedral: HashMap<(usize, usize, usize, usize), Vec<DihedralParams>> =
        HashMap::with_capacity(p.ff_params.dihedral.len());
    for (k, list) in p.ff_params.dihedral {
        dihedral.insert(
            k,
            list.into_iter()
                .map(|(barrier_height, periodicity, phase)| DihedralParams {
                    atom_types: Default::default(),
                    divider: 1,
                    barrier_height,
                    periodicity,
                    phase,
                    comment: None,
                })
                .collect(),
        );
    }

    let mut improper: HashMap<(usize, usize, usize, usize), Vec<DihedralParams>> =
        HashMap::with_capacity(p.ff_params.improper.len());
    for (k, list) in p.ff_params.improper {
        improper.insert(
            k,
            list.into_iter()
                .map(|(barrier_height, periodicity, phase)| DihedralParams {
                    atom_types: Default::default(),
                    divider: 1,
                    barrier_height,
                    periodicity,
                    phase,
                    comment: None,
                })
                .collect(),
        );
    }

    let mut lennard_jones: HashMap<usize, LjParams> =
        HashMap::with_capacity(p.ff_params.lennard_jones.len());
    for (k, atom_type, sigma, eps) in p.ff_params.lennard_jones {
        lennard_jones.insert(
            k,
            LjParams {
                atom_type,
                sigma,
                eps,
            },
        );
    }

    let mut mass: HashMap<usize, MassParams> = HashMap::with_capacity(p.ff_params.mass.len());
    for (k, atom_type, m, comment) in p.ff_params.mass {
        mass.insert(
            k,
            MassParams {
                atom_type,
                mass: m,
                comment,
            },
        );
    }

    let bond_rigid_constraints: HashMap<(usize, usize), (f32, f32)> =
        p.ff_params.bond_rigid_constraints.into_iter().collect();
    let bonds_topology: HashSet<(usize, usize)> = p.ff_params.bonds_topology.into_iter().collect();

    let force_field_params = ForceFieldParamsIndexed {
        bond_stretching,
        angle,
        dihedral,
        improper,
        lennard_jones,
        mass,
        bond_rigid_constraints,
        bonds_topology,
    };

    let distance_restraints: Vec<DistanceRestraint> = p
        .distance_restraints
        .into_iter()
        .map(|r| DistanceRestraint {
            atom_0_idx: r.atom_0_idx,
            atom_1_idx: r.atom_1_idx,
            r0: r.r0,
            k: r.k,
        })
        .collect();

    let dev = ComputationDevice::Cpu;
    let mut state = MdState::default();
    state.cfg = cfg;
    state.atoms = atoms;
    state.water = water;
    state.adjacency_list = p.adjacency_list;
    state.force_field_params = force_field_params;
    state.distance_restraints = distance_restraints;
    state.time = p.time;
    state.step_count = p.step_count;
    state.cell = SimBox::new(p.box_low.into(), p.box_high.into());
    state.kinetic_energy = p.kinetic_energy;
    state.potential_energy = p.potential_energy;
    state.potential_energy_nonbonded = p.potential_energy_nonbonded;
    state.potential_energy_bonded = p.potential_energy_bonded;
    state.last_clamped_count = p.last_clamped_count;
    state.last_clamped_mag = p.last_clamped_mag;
    state.last_temperature_k = p.last_temperature_k;
    state.last_pressure_bar = p.last_pressure_bar;
    state.solute_atom_count = p.solute_atom_count;
    state.mol_start_indices = p.mol_start_indices;
    state.run_index = p.run_index;
    state.traj_out_dir = p.traj_out_dir.map(std::path::PathBuf::from);
    state.traj_file_prefix = p.traj_file_prefix;
    state.traj_flush_interval = p.traj_flush_interval;
    state.traj_include_water = p.traj_include_water;

    state.rebuild_runtime_caches(&dev);

    let topology = crate::system::SystemTopology {
        components: vec![crate::system::ComponentTopology {
            id: "protein".into(),
            kind: crate::system::ComponentKind::Protein,
            molecule_index: 0,
            atom_indices: (0..state.solute_atom_count).collect(),
        }],
        atom_to_component: vec![0; state.solute_atom_count],
        protein: Some(topology),
    };
    let engine = SpiceEngine {
        state,
        topology,
        env,
        dev,
        dt_ps: p.dt_ps,
        computation_content: decode_content(p.computation_content),
        force_field: decode_ff(p.force_field),
        u_history: VecDeque::from(p.u_history),
        trend: None,
        ca_acc: p.ca_acc,
        ca_n: p.ca_n,
    };

    let session = p.session.map(|ss| CommandSession {
        plot_metrics: ss
            .plot_metrics
            .iter()
            .filter_map(|s| parse_metric_name(s))
            .collect(),
        watch_metrics: ss
            .watch_metrics
            .iter()
            .filter_map(|s| parse_metric_name(s))
            .collect(),
        plot_window: ss.plot_window.max(10),
        metrics_options: MetricsOptions::default(),
        vars: ss.vars,
        ppi_router: Default::default(),
        callbacks: Default::default(),
        analyzers: crate::command::builtin_analyzer_registry(),
        workflow: Default::default(),
        schema: crate::command::builtin_command_schema(),
    });

    Ok((engine, session))
}

/// Serialize `SpiceEngine` (and optional `CommandSession` interpreter context) into bytes.
pub fn save_to_bytes(
    engine: &SpiceEngine,
    session: Option<&CommandSession>,
) -> Result<Vec<u8>, String> {
    let payload = snapshot_from_engine(engine, session);
    let encoded = bincode::encode_to_vec(&payload, bincode::config::standard())
        .map_err(|e| format!("failed to encode checkpoint: {e}"))?;
    let mut out = Vec::with_capacity(MAGIC.len() + encoded.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&encoded);
    Ok(out)
}

/// Deserialize `SpiceEngine` (and optional `CommandSession`) from bytes and rebuild runtime caches.
pub fn load_from_bytes(bytes: &[u8]) -> Result<(SpiceEngine, Option<CommandSession>), String> {
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err("invalid checkpoint file (missing SPICECK1 header)".into());
    }
    let (payload, _): (CheckpointPayload, usize) =
        bincode::decode_from_slice(&bytes[MAGIC.len()..], bincode::config::standard())
            .map_err(|e| format!("failed to decode checkpoint: {e}"))?;
    restore_engine_and_session(payload)
}

/// Save `SpiceEngine` + `CommandSession` checkpoint to a `.ckpt` file on disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_checkpoint(
    path: impl AsRef<std::path::Path>,
    engine: &SpiceEngine,
    session: Option<&CommandSession>,
) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("failed to create parent dir: {e}"))?;
    }
    let bytes = save_to_bytes(engine, session)?;
    std::fs::write(path, bytes)
        .map_err(|e| format!("failed to write checkpoint '{}': {e}", path.display()))
}

/// Load `SpiceEngine` + `CommandSession` checkpoint from a `.ckpt` file on disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_checkpoint(
    path: impl AsRef<std::path::Path>,
) -> Result<(SpiceEngine, Option<CommandSession>), String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read checkpoint '{}': {e}", path.display()))?;
    load_from_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Metric;

    fn dummy_engine() -> SpiceEngine {
        let mut atoms = Vec::new();
        atoms.push(AtomDynamics {
            serial_number: 1,
            force_field_type: "CT".into(),
            element: Element::Carbon,
            posit: Vec3::new(0.0, 0.0, 0.0),
            vel: Vec3::new(0.1, -0.2, 0.3),
            mass: 12.01,
            partial_charge: 0.0,
            lj_sigma: 3.4,
            lj_eps: 0.1,
            ..Default::default()
        });
        atoms.push(AtomDynamics {
            serial_number: 2,
            force_field_type: "CT".into(),
            element: Element::Carbon,
            posit: Vec3::new(1.5, 0.0, 0.0),
            vel: Vec3::new(-0.1, 0.2, -0.3),
            mass: 12.01,
            partial_charge: 0.0,
            lj_sigma: 3.4,
            lj_eps: 0.1,
            ..Default::default()
        });

        let mut ff = ForceFieldParamsIndexed::default();
        ff.mass.insert(
            0,
            MassParams {
                atom_type: "CT".into(),
                mass: 12.01,
                comment: None,
            },
        );
        ff.mass.insert(
            1,
            MassParams {
                atom_type: "CT".into(),
                mass: 12.01,
                comment: None,
            },
        );
        ff.lennard_jones.insert(
            0,
            LjParams {
                atom_type: "CT".into(),
                sigma: 3.4,
                eps: 0.1,
            },
        );
        ff.lennard_jones.insert(
            1,
            LjParams {
                atom_type: "CT".into(),
                sigma: 3.4,
                eps: 0.1,
            },
        );
        ff.bonds_topology.insert((0, 1));

        let cfg = MdConfig {
            solvent: Solvent::None,
            sim_box: SimBoxInit::Fixed((
                Vec3::new(-25.0, -25.0, -25.0),
                Vec3::new(25.0, 25.0, 25.0),
            )),
            ..Default::default()
        };

        let mut state = MdState::default();
        state.cfg = cfg;
        state.atoms = atoms;
        state.water = Vec::new();
        state.adjacency_list = vec![vec![1], vec![0]];
        state.force_field_params = ff;
        state.time = 12.5;
        state.step_count = 6250;
        state.cell = SimBox::new(Vec3::new(-25.0, -25.0, -25.0), Vec3::new(25.0, 25.0, 25.0));
        state.solute_atom_count = 2;
        state.mol_start_indices = vec![0];
        let dev = ComputationDevice::Cpu;
        state.rebuild_runtime_caches(&dev);

        SpiceEngine {
            state,
            topology: crate::system::SystemTopology {
                components: vec![crate::system::ComponentTopology {
                    id: "protein".into(),
                    kind: crate::system::ComponentKind::Protein,
                    molecule_index: 0,
                    atom_indices: vec![0, 1],
                }],
                atom_to_component: vec![0, 0],
                protein: Some(ProteinTopology {
                    sequence: "AA".into(),
                    residues: vec![ResidueInfo {
                        seq_id: 1,
                        one_letter: 'A',
                        atom_indices: vec![0, 1],
                        atom_names: vec!["CA".into(), "CB".into()],
                        chain_id: "A".into(),
                        is_nterm: true,
                        is_cterm: true,
                    }],
                    ca_indices: vec![0],
                    n_indices: vec![],
                    c_indices: vec![],
                    o_indices: vec![],
                    heavy_indices: vec![0, 1],
                }),
            },
            env: EnvParams {
                ph: 6.8,
                temp_k: 315.0,
                ..Default::default()
            },
            dev,
            dt_ps: 0.002,
            computation_content: ComputationContent::Protein,
            force_field: ForceFieldSelection::Amber19,
            u_history: VecDeque::from(vec![-100.0, -99.5]),
            trend: None,
            ca_acc: vec![[1.0, 2.0, 3.0]],
            ca_n: 5,
        }
    }

    #[test]
    fn roundtrip_engine_and_session_bytes() {
        let engine = dummy_engine();
        let mut session = CommandSession::default();
        session.plot_metrics = vec![Metric::PotentialEnergyKcal, Metric::RadiusOfGyration];
        session.plot_window = 500;
        session.vars.insert("target_temp".into(), "315".into());

        let bytes = save_to_bytes(&engine, Some(&session)).unwrap();
        let (restored, restored_session) = load_from_bytes(&bytes).unwrap();
        let rs = restored_session.expect("session should be present");

        assert_eq!(restored.state.step_count, 6250);
        assert!((restored.state.time - 12.5).abs() < 1e-9);
        assert_eq!(restored.state.atoms.len(), 2);
        assert!((restored.state.atoms[0].vel.x - 0.1).abs() < 1e-6);
        assert_eq!(restored.ca_n, 5);
        assert_eq!(restored.u_history.len(), 2);
        assert!((restored.env.ph - 6.8).abs() < 1e-6);
        assert_eq!(rs.plot_window, 500);
        assert_eq!(rs.vars.get("target_temp").map(String::as_str), Some("315"));
        assert_eq!(
            rs.plot_metrics,
            vec![Metric::PotentialEnergyKcal, Metric::RadiusOfGyration]
        );
    }
}
