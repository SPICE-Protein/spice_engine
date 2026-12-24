//! Five physical metrics — SPICE's reward/state vector `M` (RL decision input).
//!
//! Each metric is normalised so "closer to equilibrium / native state is better":
//! ```text
//!   m1 = MAD(U) / (k_B·T)         potential-energy fluctuation (spike-robust, unitless)
//!   m2 = |Rg − Rg_ref| / Rg_ref   radius-of-gyration drift (relative)
//!   m3 = 1 − SS_kept / SS_ref     secondary-structure loss (DSSP-lite backbone H-bonds)
//!   m4 = Clash score              fraction of heavy-atom pairs d/(vdW sum) < threshold
//!   m5 = surface-charge mismatch  surface ionizable residues' actual vs pH-ideal charge
//! ```
//!
//! Notes: m3 uses a simplified DSSP-lite (backbone C=O(i)···N(j) distance < cutoff
//! as the H-bond test, no full DSSP energy criterion); m5 approximates "surface"
//! by burial count (non-self heavy atoms within Cα radius 8 Å ≤ threshold), with
//! actual charge summed from atomic partial charges.

use na_seq::Element;

use crate::engine::SpiceEngine;

/// Boltzmann constant, kcal/(mol·K).
pub const KB_KCAL_MOL_K: f64 = 0.0019872;
/// `√332.06` — the dynamics crate's charge-unit scaler (q_internal = q_e × scaler).
pub const CHARGE_UNIT_SCALER: f32 = 18.2223;

/// Van der Waals radii by element (Å), used by the clash metric.
#[derive(Debug, Clone)]
pub struct VdwRadii {
    pub c: f64,
    pub n: f64,
    pub o: f64,
    pub s: f64,
    pub p: f64,
    pub h: f64,
}

impl VdwRadii {
    pub fn radius(&self, elm: Element) -> f64 {
        use Element::*;
        match elm {
            Carbon => self.c,
            Nitrogen => self.n,
            Oxygen => self.o,
            Sulfur => self.s,
            Phosphorus => self.p,
            Hydrogen => self.h,
            _ => 1.7,
        }
    }
}

impl Default for VdwRadii {
    fn default() -> Self {
        Self {
            c: 1.70,
            n: 1.55,
            o: 1.52,
            s: 1.80,
            p: 1.80,
            h: 1.20,
        }
    }
}

/// Simplified pKa table for surface-charge matching (m5).
#[derive(Debug, Clone)]
pub struct PkaTable {
    pub asp: f64,
    pub glu: f64,
    pub his: f64,
    pub lys: f64,
    pub arg: f64,
    pub nterm: f64,
    pub cterm: f64,
}

impl Default for PkaTable {
    fn default() -> Self {
        Self {
            asp: 3.9,
            glu: 4.3,
            his: 6.0,
            lys: 10.5,
            arg: 12.5,
            nterm: 8.0,
            cterm: 3.6,
        }
    }
}

/// Tunables for the metric computation.
#[derive(Debug, Clone)]
pub struct MetricsConfig {
    /// `m1` variance window (# of U samples).
    pub u_window: usize,
    /// Skip this many *earliest* U samples when computing `m1` — drops the
    /// initial equilibration spike so `m1` reflects the equilibrated system.
    pub u_skip: usize,
    /// `m3` DSSP-lite hydrogen-bond cutoff: C=O(i)···N(j) distance (Å).
    pub hbond_n_o: f64,
    /// `m4` clash ratio threshold: d / (vdW sum) < ratio counts as a clash.
    pub clash_ratio: f64,
    /// `m5` surface detection: burial radius (Å) around each Cα.
    pub surface_radius: f64,
    /// `m5` a residue is "surface" if it has at most this many non-self heavy
    /// atoms within `surface_radius` of its Cα.
    pub surface_max_neighbors: usize,
    pub vdw: VdwRadii,
    pub pka: PkaTable,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            u_window: 100,
            u_skip: 0,
            hbond_n_o: 3.5,
            clash_ratio: 0.6,
            surface_radius: 6.0,
            surface_max_neighbors: 30,
            vdw: VdwRadii::default(),
            pka: PkaTable::default(),
        }
    }
}

/// One computed metrics vector (and some diagnostics for debugging).
#[derive(Debug, Clone)]
pub struct MetricsResult {
    pub m1: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
    pub m5: f64,
    /// Instantaneous potential energy, kcal/mol.
    pub u_t_kcal: f64,
    /// Current radius of gyration, Å.
    pub rg: f64,
    /// Number of reference secondary-structure hydrogen bonds.
    pub n_ss_ref: usize,
    /// Of those, how many are still present.
    pub n_ss_kept: usize,
    /// Number of charge-capable surface residues considered by m5.
    pub n_surface_charged: usize,
    /// Combined stability margin. Score representing how far the system is
    /// from the threshold across all five physical metrics. Margin > 0 is stable,
    /// and Margin <= 0 is unstable.
    pub stability_margin: f64,
    /// Root-mean-square fluctuation of Cα coordinates (Å) relative to the
    /// time-averaged structure.
    pub rmsf: f64,
}

/// Metrics evaluated against a *reference* (native) structure — the structure the
/// engine was built from. Construct once at build time; call `compute` each step.
pub struct Metrics {
    pub config: MetricsConfig,
    /// Radius of gyration of the reference structure, Å.
    pub rg_ref: f64,
    /// Reference secondary-structure hydrogen bonds: `(donor O res, acceptor N res)`.
    pub ss_ref: Vec<(usize, usize)>,
}

fn pos(engine: &SpiceEngine, i: usize) -> (f64, f64, f64) {
    let p = engine.state.atoms[i].posit;
    (p.x as f64, p.y as f64, p.z as f64)
}

/// Radius of gyration over protein heavy atoms (mass-weighted).
pub fn radius_of_gyration(engine: &SpiceEngine) -> f64 {
    let heavy = &engine.topology.heavy_indices;
    if heavy.is_empty() {
        return 0.0;
    }
    let mut com = (0.0f64, 0.0f64, 0.0f64);
    let mut m_sum = 0.0f64;

    for &i in heavy {
        let m = engine.state.atoms[i].mass as f64;
        let p = pos(engine, i);
        com.0 += m * p.0;
        com.1 += m * p.1;
        com.2 += m * p.2;
        m_sum += m;
    }
    if m_sum <= 0.0 {
        return 0.0;
    }
    com.0 /= m_sum;
    com.1 /= m_sum;
    com.2 /= m_sum;

    let mut acc = 0.0f64;
    for &i in heavy {
        let m = engine.state.atoms[i].mass as f64;
        let p = pos(engine, i);
        let dx = p.0 - com.0;
        let dy = p.1 - com.1;
        let dz = p.2 - com.2;
        let d2 = dx * dx + dy * dy + dz * dz;
        acc += m * d2;
    }
    (acc / m_sum).sqrt()
}

/// DSSP-lite: find main-chain C=O(i)···N(j) hydrogen bonds. Returns `(donor O res,
/// acceptor N res)` pairs with O–N distance under the cutoff.
pub(crate) fn backbone_hbonds(engine: &SpiceEngine, cutoff: f64) -> Vec<(usize, usize)> {
    let n = engine.topology.sequence.len();
    let mut out = Vec::new();

    let cutoff_sq = cutoff * cutoff;

    // Read O/N coordinates directly from topology indices. Avoid allocating
    // two Vec<Option<...>> work arrays on every metrics evaluation.
    for i in 0..n {
        let Some(&oi) = engine.topology.o_indices.get(i) else {
            continue;
        };
        let po = pos(engine, oi);
        for j in 0..n {
            if i == j {
                continue;
            }
            let Some(&nj) = engine.topology.n_indices.get(j) else {
                continue;
            };
            let pn = pos(engine, nj);
            let dx = po.0 - pn.0;
            let dy = po.1 - pn.1;
            let dz = po.2 - pn.2;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < cutoff_sq {
                out.push((i, j));
            }
        }
    }
    out
}

/// Cheap SS proxy for the long-MD trend detector: how many of the reference
/// main-chain H-bonds are still present right now. O(res²) per call — call at
/// the trend sampling frequency, not every step.
pub(crate) fn ss_kept_count(engine: &SpiceEngine, refs: &[(usize, usize)], cutoff: f64) -> usize {
    if refs.is_empty() {
        return 0;
    }
    let cutoff_sq = cutoff * cutoff;
    refs.iter()
        .filter(|&&(i, j)| {
            let (Some(&oi), Some(&nj)) = (
                engine.topology.o_indices.get(i),
                engine.topology.n_indices.get(j),
            ) else {
                return false;
            };
            let po = pos(engine, oi);
            let pn = pos(engine, nj);
            let dx = po.0 - pn.0;
            let dy = po.1 - pn.1;
            let dz = po.2 - pn.2;
            dx * dx + dy * dy + dz * dz < cutoff_sq
        })
        .count()
}

impl Metrics {
    /// Compute reference quantities from the freshly built engine (native structure).
    pub fn new(engine: &SpiceEngine, config: MetricsConfig) -> Self {
        Self {
            rg_ref: radius_of_gyration(engine),
            ss_ref: backbone_hbonds(engine, config.hbond_n_o),
            config,
        }
    }

    /// Ideal protonation charge (in e) of a residue at a given pH. Returns `None`
    /// for residues that cannot carry a net titratable charge.
    fn ideal_charge(
        one: char,
        ph: f64,
        pka: &PkaTable,
        is_nterm: bool,
        is_cterm: bool,
    ) -> Option<f64> {
        if is_nterm {
            return Some(if ph < pka.nterm { 1.0 } else { 0.0 });
        }
        if is_cterm {
            return Some(if ph < pka.cterm { 0.0 } else { -1.0 });
        }
        match one {
            'D' => Some(if ph < pka.asp { 0.0 } else { -1.0 }),
            'E' => Some(if ph < pka.glu { 0.0 } else { -1.0 }),
            'H' => Some(if ph < pka.his { 1.0 } else { 0.0 }),
            'K' => Some(1.0),
            'R' => Some(1.0),
            _ => None,
        }
    }

    fn actual_residue_charge(engine: &SpiceEngine, res: usize) -> f64 {
        let mut q = 0.0f64;
        for &ai in &engine.topology.residues[res].atom_indices {
            q += engine.state.atoms[ai].partial_charge as f64 / CHARGE_UNIT_SCALER as f64;
        }
        q
    }

    /// Clash fraction among protein heavy atoms (O(N²) over heavy atoms only).
    fn clash_fraction(engine: &SpiceEngine, config: &MetricsConfig) -> f64 {
        let heavy = &engine.topology.heavy_indices;
        let n_heavy = heavy.len();
        if n_heavy < 2 {
            return 0.0;
        }
        let mut clashes = 0usize;
        let r_factor = config.clash_ratio;

        for a in 0..n_heavy {
            let ia = heavy[a];
            let pa = pos(engine, ia);
            let ra = config.vdw.radius(engine.state.atoms[ia].element);
            for &ib in &heavy[(a + 1)..] {
                let pb = pos(engine, ib);
                let rb = config.vdw.radius(engine.state.atoms[ib].element);
                let r_sum = (ra + rb) * r_factor;
                let r_sum_sq = r_sum * r_sum;

                let dx = pa.0 - pb.0;
                let dy = pa.1 - pb.1;
                let dz = pa.2 - pb.2;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < r_sum_sq {
                    clashes += 1;
                }
            }
        }
        let pairs = n_heavy * (n_heavy - 1) / 2;
        clashes as f64 / pairs as f64
    }

    /// Surface residues via burial counting: a residue is "surface" when it has at
    /// most `surface_max_neighbors` non-self heavy atoms within `surface_radius` of
    /// its Cα (a cheap solvent-accessibility proxy).
    fn surface_residues(&self, engine: &SpiceEngine) -> Vec<bool> {
        let n_res = engine.topology.sequence.len();
        let heavy = &engine.topology.heavy_indices;
        let mut surface = vec![false; n_res];

        let r2 = self.config.surface_radius * self.config.surface_radius;
        let max_neighbors = self.config.surface_max_neighbors;

        for i in 0..n_res {
            let Some(&cai) = engine.topology.ca_indices.get(i) else {
                continue;
            };
            let pc = pos(engine, cai);
            let mut count = 0usize;
            for &hj in heavy {
                // Residues have few atoms, so a short local membership check
                // avoids allocating a full atom-to-residue work array.
                if engine.topology.residues[i].atom_indices.contains(&hj) {
                    continue;
                }
                let phj = pos(engine, hj);
                let dx = pc.0 - phj.0;
                let dy = pc.1 - phj.1;
                let dz = pc.2 - phj.2;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < r2 {
                    count += 1;
                    if count > max_neighbors {
                        break;
                    }
                }
            }
            surface[i] = count <= max_neighbors;
        }
        surface
    }

    /// Surface charge mismatch (m5): mean |actual − ideal| over surface,
    /// charge-capable residues. 0 when none.
    /// Compare the surface charge against the requested build environment pH.
    fn surface_charge_mismatch(&self, engine: &SpiceEngine) -> (f64, usize) {
        let ph = engine.env.ph as f64;
        let n = engine.topology.sequence.len();
        let surface = self.surface_residues(engine);
        let mut acc = 0.0f64;
        let mut count = 0usize;
        for i in 0..n {
            if !surface[i] {
                continue;
            }
            let one = engine.topology.residues[i].one_letter;
            let is_nterm = engine.topology.residues[i].is_nterm;
            let is_cterm = engine.topology.residues[i].is_cterm;
            let Some(ideal) = Self::ideal_charge(one, ph, &self.config.pka, is_nterm, is_cterm)
            else {
                continue;
            };
            let actual = Self::actual_residue_charge(engine, i);
            acc += (actual - ideal).abs();
            count += 1;
        }
        let m5 = if count == 0 { 0.0 } else { acc / count as f64 };
        (m5, count)
    }

    /// Evaluate all five metrics for the current engine state.
    pub fn compute(&self, engine: &SpiceEngine) -> MetricsResult {
        // m1: MAD(U)/(k_B T) — median absolute deviation (scaled like a σ) instead
        // of variance, so rare numerical spikes (accel clamps from residual build
        // strain) do not dominate the fluctuation estimate.
        let temp_k = engine.env.temp_k as f64;
        let mut hist: Vec<f64> = engine
            .u_history
            .iter()
            .skip(self.config.u_skip)
            .rev()
            .take(self.config.u_window)
            .copied()
            .collect();
        let m1 = if hist.len() >= 2 {
            hist.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = hist[hist.len() / 2];
            // Reuse the history allocation for absolute deviations instead of
            // cloning it and allocating a second vector.
            for u in &mut hist {
                *u = (*u - med).abs();
            }
            hist.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mad = hist[hist.len() / 2];
            // 1.4826 × MAD ≈ σ for normally distributed data.
            let sigma = mad * 1.4826;
            if temp_k > 0.0 {
                sigma / (KB_KCAL_MOL_K * temp_k)
            } else {
                0.0
            }
        } else {
            0.0
        };

        // m2: Rg drift
        let rg = radius_of_gyration(engine);
        let m2 = if self.rg_ref.abs() > 1e-9 {
            (rg - self.rg_ref).abs() / self.rg_ref.abs()
        } else {
            0.0
        };

        // m3: SS loss. Check only reference bonds directly; avoid building
        // the current O(res²) bond vector and HashSet on every observation.
        let kept = ss_kept_count(engine, &self.ss_ref, self.config.hbond_n_o);
        let m3 = if self.ss_ref.is_empty() {
            0.0
        } else {
            1.0 - kept as f64 / self.ss_ref.len() as f64
        };

        // m4: clash fraction
        let m4 = Self::clash_fraction(engine, &self.config);

        // m5: surface charge mismatch
        let (m5, n_surface_charged) = self.surface_charge_mismatch(engine);

        // Compute Cα root-mean-square fluctuation (rmsf) relative to the time-averaged structure.
        let ca_avg = engine.time_averaged_ca();
        let mut rmsf = 0.0f64;
        if !ca_avg.is_empty() {
            let coords_ca: Vec<[f32; 3]> = engine
                .topology
                .ca_indices
                .iter()
                .map(|&i| {
                    let p = engine.state.atoms[i].posit;
                    [p.x, p.y, p.z]
                })
                .collect();
            if coords_ca.len() == ca_avg.len() {
                let mut sum_sq = 0.0f64;
                for (c, avg) in coords_ca.iter().zip(&ca_avg) {
                    let dx = (c[0] - avg[0]) as f64;
                    let dy = (c[1] - avg[1]) as f64;
                    let dz = (c[2] - avg[2]) as f64;
                    sum_sq += dx * dx + dy * dy + dz * dz;
                }
                rmsf = (sum_sq / coords_ca.len() as f64).sqrt();
            }
        }

        // Calculate combined stability margin across all 5 metrics using default StabilityConfig thresholds:
        // m1_thresh = 1e5, m2_thresh = 0.15, m3_thresh = 0.55, m4_thresh = 0.05, m5_thresh = 1.0.
        let margin_m1 = 1.0 - m1 / 1e5;
        let margin_m2 = 1.0 - m2 / 0.15;
        let margin_m3 = 1.0 - m3 / 0.55;
        let margin_m4 = 1.0 - m4 / 0.05;
        let margin_m5 = 1.0 - m5 / 1.0;
        let stability_margin = margin_m1
            .min(margin_m2)
            .min(margin_m3)
            .min(margin_m4)
            .min(margin_m5);

        MetricsResult {
            m1,
            m2,
            m3,
            m4,
            m5,
            u_t_kcal: engine.state.potential_energy,
            rg,
            n_ss_ref: self.ss_ref.len(),
            n_ss_kept: kept,
            n_surface_charged,
            stability_margin,
            rmsf,
        }
    }
}

// ============================================================================
// Typed Entity-Based Open Metrics API (unrestricted, pull-based)
// ============================================================================

/// Strongly typed metric identifiers (entities) for pull-based reading via
/// [`SpiceEngine::read_metrics`]. Using an enum instead of raw strings provides
/// compile-time checking and IDE/Python autocomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    // --- Core 5 & Stability ---
    M1,
    M2,
    M3,
    M4,
    M5,
    StabilityMargin,

    // --- Energetics ---
    PotentialEnergyKcal,
    PotentialEnergyKj,
    KineticEnergyKcal,
    TotalEnergyKcal,
    PotentialEnergyBondedKcal,
    PotentialEnergyNonbondedKcal,
    PotentialEnergyBetweenMolsKcal,
    UHistoryKcal,
    DhDl,

    // --- Thermodynamics & Simulation Box ---
    TemperatureK,
    SoluteTemperatureK,
    WaterTemperatureK,
    PressureBar,
    VirialComponents,
    BoxExtent,
    BoxVolume,
    Density,
    NetChargeE,
    EffectiveIonicStrengthM,

    // --- Structural & Conformational ---
    RadiusOfGyration,
    RefRadiusOfGyration,
    SecondaryStructureRefCount,
    SecondaryStructureKeptCount,
    SurfaceChargedResidueCount,
    RmsfCa,
    PerResidueRmsfCa,
    TimeAveragedCa,
    CoordsCa,
    CoordsAll,
    VelocitiesAll,
    ForcesAll,
    PerResidueMaxForce,
    WaterCoords,
    WaterVelocities,

    // --- Surface, H-Bonds & Pockets ---
    AtomSasa,
    TotalSasa,
    HydrogenBonds,
    HydrogenBondCount,
    Pockets,

    // --- Step Diagnostics ---
    StepCount,
    TimePs,
    LastClampedCount,
    LastClampedMag,
}

/// Unrestricted options controlling how requested [`Metric`] values are computed.
#[derive(Debug, Clone)]
pub struct MetricsOptions {
    pub config: MetricsConfig,
    /// Stability thresholds for `[m1, m2, m3, m4, m5]` used when computing
    /// `Metric::StabilityMargin`. No Engine-side clamping is applied.
    pub stability_thresholds: [f64; 5],
    /// Probe radius (Å) for `AtomSasa` / `TotalSasa` (unrestricted).
    pub sasa_probe_radius: f64,
    /// Fibonacci lattice point count per atom for `AtomSasa` / `TotalSasa`.
    pub sasa_n_sphere: usize,
    /// Grid spacing (Å) for `Pockets` (unrestricted).
    pub pocket_grid_spacing: f32,
    /// Optional precomputed reference Rg (Å) for `M2` / `RefRadiusOfGyration`.
    /// When `None`, falls back to current `radius_of_gyration(engine)`.
    pub reference_rg: Option<f64>,
    /// Optional precomputed reference backbone H-bonds for `M3` /
    /// `SecondaryStructureRefCount` / `SecondaryStructureKeptCount`.
    /// When `None`, falls back to current `backbone_hbonds(engine, config.hbond_n_o)`.
    pub reference_ss: Option<Vec<(usize, usize)>>,
}

impl Default for MetricsOptions {
    fn default() -> Self {
        Self {
            config: MetricsConfig::default(),
            stability_thresholds: [1e5, 0.15, 0.55, 0.05, 1.0],
            sasa_probe_radius: 1.4,
            sasa_n_sphere: 100,
            pocket_grid_spacing: 1.0,
            reference_rg: None,
            reference_ss: None,
        }
    }
}

/// Pull-based metrics payload: only fields corresponding to requested
/// [`Metric`] entities are populated (`Some(...)`); unrequested fields remain `None`.
#[derive(Debug, Clone, Default)]
pub struct MetricsData {
    pub m1: Option<f64>,
    pub m2: Option<f64>,
    pub m3: Option<f64>,
    pub m4: Option<f64>,
    pub m5: Option<f64>,
    pub stability_margin: Option<f64>,

    pub potential_energy_kcal: Option<f64>,
    pub potential_energy_kj: Option<f64>,
    pub kinetic_energy_kcal: Option<f64>,
    pub total_energy_kcal: Option<f64>,
    pub potential_energy_bonded_kcal: Option<f64>,
    pub potential_energy_nonbonded_kcal: Option<f64>,
    pub potential_energy_between_mols_kcal: Option<Vec<f64>>,
    pub u_history_kcal: Option<Vec<f64>>,
    pub dh_dl: Option<f64>,

    pub temperature_k: Option<f64>,
    pub solute_temperature_k: Option<f64>,
    pub water_temperature_k: Option<f64>,
    pub pressure_bar: Option<f64>,
    pub virial_components: Option<(f64, f64, f64, f64)>,
    pub box_extent: Option<[f32; 3]>,
    pub box_volume: Option<f32>,
    pub density: Option<f64>,
    pub net_charge_e: Option<f32>,
    pub effective_ionic_strength_m: Option<f32>,

    pub radius_of_gyration: Option<f64>,
    pub ref_radius_of_gyration: Option<f64>,
    pub secondary_structure_ref_count: Option<usize>,
    pub secondary_structure_kept_count: Option<usize>,
    pub surface_charged_residue_count: Option<usize>,
    pub rmsf_ca: Option<f64>,
    pub per_residue_rmsf_ca: Option<Vec<f64>>,
    pub time_averaged_ca: Option<Vec<[f32; 3]>>,
    pub coords_ca: Option<Vec<[f32; 3]>>,
    pub coords_all: Option<Vec<[f32; 3]>>,
    pub velocities_all: Option<Vec<[f32; 3]>>,
    pub forces_all: Option<Vec<[f32; 3]>>,
    pub per_residue_max_force: Option<Vec<f32>>,
    pub water_coords: Option<Vec<[[f32; 3]; 3]>>,
    pub water_velocities: Option<Vec<[f32; 3]>>,

    pub atom_sasa: Option<Vec<f64>>,
    pub total_sasa: Option<f64>,
    pub hydrogen_bonds: Option<Vec<crate::engine::md_core::snapshot::HydrogenBond>>,
    pub hydrogen_bond_count: Option<usize>,
    pub pockets: Option<Vec<crate::pocket::NativePocket>>,

    pub step_count: Option<usize>,
    pub time_ps: Option<f64>,
    pub last_clamped_count: Option<usize>,
    pub last_clamped_mag: Option<f32>,
}

fn compute_m1(engine: &SpiceEngine, cfg: &MetricsConfig) -> f64 {
    let temp_k = engine.env.temp_k as f64;
    let mut hist: Vec<f64> = engine
        .u_history
        .iter()
        .skip(cfg.u_skip)
        .rev()
        .take(cfg.u_window)
        .copied()
        .collect();
    if hist.len() >= 2 {
        hist.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = hist[hist.len() / 2];
        for u in &mut hist {
            *u = (*u - med).abs();
        }
        hist.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mad = hist[hist.len() / 2];
        let sigma = mad * 1.4826;
        if temp_k > 0.0 {
            sigma / (KB_KCAL_MOL_K * temp_k)
        } else {
            0.0
        }
    } else {
        0.0
    }
}

fn compute_solute_water_temps(engine: &SpiceEngine) -> (f64, f64) {
    const NATIVE_TO_KCAL: f64 = 1.0 / 418.4;
    const GAS_CONST_R: f64 = 0.001_987_204_1;

    let mut ke_solute_raw = 0.0f64;
    for a in &engine.state.atoms {
        if !a.static_ {
            ke_solute_raw += (a.mass * a.vel.magnitude_squared()) as f64;
        }
    }
    let ke_solute = ke_solute_raw * 0.5 * NATIVE_TO_KCAL;
    let water_dof = 6 * engine.state.water.len();
    let solute_dof = engine.state.thermo_dof().saturating_sub(water_dof);
    let t_solute = if solute_dof > 0 {
        (2.0 * ke_solute) / (solute_dof as f64 * GAS_CONST_R)
    } else {
        0.0
    };

    let mut ke_water_raw = 0.0f64;
    for w in &engine.state.water {
        let m_o = w.o.mass;
        let m_h0 = w.h0.mass;
        let m_h1 = w.h1.mass;
        let m_total = m_o + m_h0 + m_h1;
        let v_com = (w.o.vel * m_o + w.h0.vel * m_h0 + w.h1.vel * m_h1) / m_total;
        let v_o = w.o.vel - v_com;
        let v_h0 = w.h0.vel - v_com;
        let v_h1 = w.h1.vel - v_com;
        ke_water_raw += (m_total * v_com.magnitude_squared()) as f64;
        ke_water_raw += (m_o * v_o.magnitude_squared()
            + m_h0 * v_h0.magnitude_squared()
            + m_h1 * v_h1.magnitude_squared()) as f64;
    }
    let ke_water = ke_water_raw * 0.5 * NATIVE_TO_KCAL;
    let t_water = if water_dof > 0 {
        (2.0 * ke_water) / (water_dof as f64 * GAS_CONST_R)
    } else {
        0.0
    };

    (t_solute, t_water)
}

/// Compute only the requested [`Metric`] entities from `engine` without
/// Engine-side parameter restrictions.
pub fn read_metrics(
    engine: &SpiceEngine,
    metrics: &[Metric],
    opts: Option<&MetricsOptions>,
) -> MetricsData {
    use std::collections::HashSet;

    let default_opts = MetricsOptions::default();
    let opts = opts.unwrap_or(&default_opts);
    let requested: HashSet<Metric> = metrics.iter().copied().collect();
    let mut out = MetricsData::default();

    if requested.is_empty() {
        return out;
    }

    let need_margin = requested.contains(&Metric::StabilityMargin);

    // Lazy shared intermediates so requesting related metrics computes each once.
    let rg_val = if requested.contains(&Metric::RadiusOfGyration)
        || requested.contains(&Metric::M2)
        || need_margin
    {
        Some(radius_of_gyration(engine))
    } else {
        None
    };

    let rg_ref_val = if requested.contains(&Metric::RefRadiusOfGyration)
        || requested.contains(&Metric::M2)
        || need_margin
    {
        Some(
            opts.reference_rg
                .unwrap_or_else(|| rg_val.unwrap_or_else(|| radius_of_gyration(engine))),
        )
    } else {
        None
    };

    let ss_ref_owned: Option<Vec<(usize, usize)>> = if opts.reference_ss.is_none()
        && (requested.contains(&Metric::M3)
            || requested.contains(&Metric::SecondaryStructureRefCount)
            || requested.contains(&Metric::SecondaryStructureKeptCount)
            || need_margin)
    {
        Some(backbone_hbonds(engine, opts.config.hbond_n_o))
    } else {
        None
    };
    let ss_ref_slice: Option<&[(usize, usize)]> =
        opts.reference_ss.as_deref().or(ss_ref_owned.as_deref());

    let ss_kept_val = if requested.contains(&Metric::M3)
        || requested.contains(&Metric::SecondaryStructureKeptCount)
        || need_margin
    {
        ss_ref_slice.map(|r| ss_kept_count(engine, r, opts.config.hbond_n_o))
    } else {
        None
    };

    let m1_val = if requested.contains(&Metric::M1) || need_margin {
        Some(compute_m1(engine, &opts.config))
    } else {
        None
    };

    let m2_val = if requested.contains(&Metric::M2) || need_margin {
        let rg = rg_val.unwrap();
        let rg_ref = rg_ref_val.unwrap();
        Some(if rg_ref.abs() > 1e-9 {
            (rg - rg_ref).abs() / rg_ref.abs()
        } else {
            0.0
        })
    } else {
        None
    };

    let m3_val = if requested.contains(&Metric::M3) || need_margin {
        let ss_ref = ss_ref_slice.unwrap();
        let kept = ss_kept_val.unwrap();
        Some(if ss_ref.is_empty() {
            0.0
        } else {
            1.0 - kept as f64 / ss_ref.len() as f64
        })
    } else {
        None
    };

    let m4_val = if requested.contains(&Metric::M4) || need_margin {
        Some(Metrics::clash_fraction(engine, &opts.config))
    } else {
        None
    };

    let m5_pair = if requested.contains(&Metric::M5)
        || requested.contains(&Metric::SurfaceChargedResidueCount)
        || need_margin
    {
        let temp_metrics = Metrics {
            config: opts.config.clone(),
            rg_ref: 0.0,
            ss_ref: Vec::new(),
        };
        Some(temp_metrics.surface_charge_mismatch(engine))
    } else {
        None
    };

    if requested.contains(&Metric::M1) {
        out.m1 = m1_val;
    }
    if requested.contains(&Metric::M2) {
        out.m2 = m2_val;
    }
    if requested.contains(&Metric::M3) {
        out.m3 = m3_val;
    }
    if requested.contains(&Metric::M4) {
        out.m4 = m4_val;
    }
    if requested.contains(&Metric::M5) {
        out.m5 = m5_pair.map(|(v, _)| v);
    }
    if need_margin {
        let t = opts.stability_thresholds;
        let margin = (1.0 - m1_val.unwrap() / t[0])
            .min(1.0 - m2_val.unwrap() / t[1])
            .min(1.0 - m3_val.unwrap() / t[2])
            .min(1.0 - m4_val.unwrap() / t[3])
            .min(1.0 - m5_pair.unwrap().0 / t[4]);
        out.stability_margin = Some(margin);
    }

    // Energetics
    if requested.contains(&Metric::PotentialEnergyKcal) {
        out.potential_energy_kcal = Some(engine.state.potential_energy);
    }
    if requested.contains(&Metric::PotentialEnergyKj) {
        out.potential_energy_kj = Some(engine.state.potential_energy * 4.184);
    }
    if requested.contains(&Metric::KineticEnergyKcal) {
        out.kinetic_energy_kcal = Some(engine.state.kinetic_energy);
    }
    if requested.contains(&Metric::TotalEnergyKcal) {
        out.total_energy_kcal = Some(engine.state.potential_energy + engine.state.kinetic_energy);
    }
    if requested.contains(&Metric::PotentialEnergyBondedKcal) {
        out.potential_energy_bonded_kcal = Some(engine.state.potential_energy_bonded);
    }
    if requested.contains(&Metric::PotentialEnergyNonbondedKcal) {
        out.potential_energy_nonbonded_kcal = Some(engine.state.potential_energy_nonbonded);
    }
    if requested.contains(&Metric::PotentialEnergyBetweenMolsKcal) {
        out.potential_energy_between_mols_kcal =
            Some(engine.state.potential_energy_between_mols.clone());
    }
    if requested.contains(&Metric::UHistoryKcal) {
        out.u_history_kcal = Some(engine.u_history.iter().copied().collect());
    }
    if requested.contains(&Metric::DhDl) {
        out.dh_dl = engine
            .state
            .alchemical
            .mol_idx
            .map(|_| engine.state.alchemical.dh_dl);
    }

    // Thermodynamics & Box
    if requested.contains(&Metric::TemperatureK) {
        out.temperature_k = Some(engine.state.last_temperature_k as f64);
    }
    if requested.contains(&Metric::SoluteTemperatureK)
        || requested.contains(&Metric::WaterTemperatureK)
    {
        let (ts, tw) = compute_solute_water_temps(engine);
        if requested.contains(&Metric::SoluteTemperatureK) {
            out.solute_temperature_k = Some(ts);
        }
        if requested.contains(&Metric::WaterTemperatureK) {
            out.water_temperature_k = Some(tw);
        }
    }
    if requested.contains(&Metric::PressureBar) {
        out.pressure_bar = Some(engine.state.last_pressure_bar);
    }
    if requested.contains(&Metric::VirialComponents) {
        out.virial_components = Some(engine.state.virial_components());
    }
    if requested.contains(&Metric::BoxExtent) {
        let e = engine.state.cell.extent;
        out.box_extent = Some([e.x, e.y, e.z]);
    }
    if requested.contains(&Metric::BoxVolume) {
        out.box_volume = Some(engine.state.cell.volume());
    }
    if requested.contains(&Metric::Density) {
        let mut mass = 0.0f64;
        for a in &engine.state.atoms {
            mass += a.mass as f64;
        }
        mass += 18.015_28f64 * engine.state.water.len() as f64;
        let vol = engine.state.cell.volume() as f64;
        out.density = Some(if vol > 0.0 { mass / vol } else { 0.0 });
    }
    if requested.contains(&Metric::NetChargeE) {
        out.net_charge_e = Some(engine.state.net_charge_e());
    }
    if requested.contains(&Metric::EffectiveIonicStrengthM) {
        out.effective_ionic_strength_m = Some(engine.state.effective_ionic_strength_m());
    }

    // Structural & Conformational
    if requested.contains(&Metric::RadiusOfGyration) {
        out.radius_of_gyration = rg_val;
    }
    if requested.contains(&Metric::RefRadiusOfGyration) {
        out.ref_radius_of_gyration = rg_ref_val;
    }
    if requested.contains(&Metric::SecondaryStructureRefCount) {
        out.secondary_structure_ref_count = ss_ref_slice.map(|s| s.len());
    }
    if requested.contains(&Metric::SecondaryStructureKeptCount) {
        out.secondary_structure_kept_count = ss_kept_val;
    }
    if requested.contains(&Metric::SurfaceChargedResidueCount) {
        out.surface_charged_residue_count = m5_pair.map(|(_, c)| c);
    }

    if requested.contains(&Metric::RmsfCa) || requested.contains(&Metric::PerResidueRmsfCa) {
        let ca_avg = engine.time_averaged_ca();
        let mut per_res = Vec::with_capacity(engine.topology.ca_indices.len());
        let mut sum_sq = 0.0f64;
        if ca_avg.len() == engine.topology.ca_indices.len() && !ca_avg.is_empty() {
            for (&ai, avg) in engine.topology.ca_indices.iter().zip(&ca_avg) {
                let p = engine.state.atoms[ai].posit;
                let dx = (p.x - avg[0]) as f64;
                let dy = (p.y - avg[1]) as f64;
                let dz = (p.z - avg[2]) as f64;
                let d2 = dx * dx + dy * dy + dz * dz;
                sum_sq += d2;
                per_res.push(d2.sqrt());
            }
            if requested.contains(&Metric::RmsfCa) {
                out.rmsf_ca = Some((sum_sq / per_res.len() as f64).sqrt());
            }
            if requested.contains(&Metric::PerResidueRmsfCa) {
                out.per_residue_rmsf_ca = Some(per_res);
            }
        } else {
            if requested.contains(&Metric::RmsfCa) {
                out.rmsf_ca = Some(0.0);
            }
            if requested.contains(&Metric::PerResidueRmsfCa) {
                out.per_residue_rmsf_ca = Some(vec![0.0; engine.topology.ca_indices.len()]);
            }
        }
        if requested.contains(&Metric::TimeAveragedCa) {
            out.time_averaged_ca = Some(ca_avg);
        }
    } else if requested.contains(&Metric::TimeAveragedCa) {
        out.time_averaged_ca = Some(engine.time_averaged_ca());
    }

    if requested.contains(&Metric::CoordsCa) {
        out.coords_ca = Some(
            engine
                .topology
                .ca_indices
                .iter()
                .map(|&i| {
                    let p = engine.state.atoms[i].posit;
                    [p.x, p.y, p.z]
                })
                .collect(),
        );
    }
    if requested.contains(&Metric::CoordsAll) {
        out.coords_all = Some(
            engine
                .state
                .atoms
                .iter()
                .map(|a| [a.posit.x, a.posit.y, a.posit.z])
                .collect(),
        );
    }
    if requested.contains(&Metric::VelocitiesAll) {
        out.velocities_all = Some(
            engine
                .state
                .atoms
                .iter()
                .map(|a| [a.vel.x, a.vel.y, a.vel.z])
                .collect(),
        );
    }
    if requested.contains(&Metric::ForcesAll) {
        out.forces_all = Some(
            engine
                .state
                .atoms
                .iter()
                .map(|a| [a.force.x, a.force.y, a.force.z])
                .collect(),
        );
    }
    if requested.contains(&Metric::PerResidueMaxForce) {
        let mut per_res = Vec::with_capacity(engine.topology.residues.len());
        for r in &engine.topology.residues {
            let max_f = r
                .atom_indices
                .iter()
                .filter_map(|&ai| engine.state.atoms.get(ai))
                .map(|a| a.force.magnitude())
                .fold(0.0f32, f32::max);
            per_res.push(max_f);
        }
        out.per_residue_max_force = Some(per_res);
    }
    if requested.contains(&Metric::WaterCoords) {
        out.water_coords = Some(
            engine
                .state
                .water
                .iter()
                .map(|w| {
                    [
                        [w.o.posit.x, w.o.posit.y, w.o.posit.z],
                        [w.h0.posit.x, w.h0.posit.y, w.h0.posit.z],
                        [w.h1.posit.x, w.h1.posit.y, w.h1.posit.z],
                    ]
                })
                .collect(),
        );
    }
    if requested.contains(&Metric::WaterVelocities) {
        out.water_velocities = Some(
            engine
                .state
                .water
                .iter()
                .map(|w| [w.o.vel.x, w.o.vel.y, w.o.vel.z])
                .collect(),
        );
    }

    // Surface, H-Bonds & Pockets
    if requested.contains(&Metric::AtomSasa) || requested.contains(&Metric::TotalSasa) {
        let sasa = engine
            .state
            .atom_sasa(opts.sasa_probe_radius, opts.sasa_n_sphere);
        if requested.contains(&Metric::TotalSasa) {
            out.total_sasa = Some(sasa.iter().sum());
        }
        if requested.contains(&Metric::AtomSasa) {
            out.atom_sasa = Some(sasa);
        }
    }

    if requested.contains(&Metric::HydrogenBonds) || requested.contains(&Metric::HydrogenBondCount)
    {
        let atom_posits: Vec<_> = engine
            .state
            .atoms
            .iter()
            .map(|a| engine.state.cell.wrap(a.posit))
            .collect();
        let mut water_o = Vec::with_capacity(engine.state.water.len());
        let mut water_h0 = Vec::with_capacity(engine.state.water.len());
        let mut water_h1 = Vec::with_capacity(engine.state.water.len());
        for w in &engine.state.water {
            water_o.push(w.o.posit);
            water_h0.push(w.h0.posit);
            water_h1.push(w.h1.posit);
        }
        let hbonds = crate::engine::md_core::snapshot::compute_h_bonds(
            &engine.state.atoms,
            &atom_posits,
            &engine.state.adjacency_list,
            &water_o,
            &water_h0,
            &water_h1,
            &engine.state.cell,
        );
        if requested.contains(&Metric::HydrogenBondCount) {
            out.hydrogen_bond_count = Some(hbonds.len());
        }
        if requested.contains(&Metric::HydrogenBonds) {
            out.hydrogen_bonds = Some(hbonds);
        }
    }

    if requested.contains(&Metric::Pockets) {
        out.pockets = Some(crate::pocket::calculate_engine_pockets(
            engine,
            opts.pocket_grid_spacing,
        ));
    }

    // Step Diagnostics
    if requested.contains(&Metric::StepCount) {
        out.step_count = Some(engine.state.step_count);
    }
    if requested.contains(&Metric::TimePs) {
        out.time_ps = Some(engine.state.time);
    }
    if requested.contains(&Metric::LastClampedCount) {
        out.last_clamped_count = Some(engine.state.last_clamped_count);
    }
    if requested.contains(&Metric::LastClampedMag) {
        out.last_clamped_mag = Some(engine.state.last_clamped_mag);
    }

    out
}

#[cfg(test)]
mod open_metrics_tests {
    use super::*;

    #[test]
    fn metric_enum_is_distinct_and_hashable() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(Metric::M1);
        set.insert(Metric::PotentialEnergyKcal);
        set.insert(Metric::TemperatureK);
        set.insert(Metric::Pockets);
        assert_eq!(set.len(), 4);
        assert!(set.contains(&Metric::M1));
    }

    #[test]
    fn metrics_options_defaults_are_unrestricted() {
        let opts = MetricsOptions::default();
        assert_eq!(opts.sasa_probe_radius, 1.4);
        assert_eq!(opts.sasa_n_sphere, 100);
        assert_eq!(opts.pocket_grid_spacing, 1.0);
        assert_eq!(opts.stability_thresholds, [1e5, 0.15, 0.55, 0.05, 1.0]);
    }
}
