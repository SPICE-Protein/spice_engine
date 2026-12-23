//! This module contains code for maintaining non-bonded neighbor (Verlet) neighbor lists.
//! This is an optimization to determine which atoms we count in Lennard Jones
//! and short-term Ewald Coulomb interactions.
//!
//! Note: GPU is probably not a good fit for rebuilding neighbor lists.
//!
//! We generally use cell-wrapped distances for solvent, and direct distances for non-solvent.

use crate::engine::md_core::clock::Mono;

use lin_alg::f32::Vec3;
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use crate::engine::md_core::gpu_interface::PerNeighborGpu;
use crate::engine::md_core::{ComputationDevice, MdState, barostat::SimBox};
use crate::forcefield::neighbors::ClusterPairStream;

/// By index for fast lookups; separate fields, as these indices are applied differently for non-solvent atoms
/// and solvent.
///
/// These are historically called "Verlet lists", but we're not using that term, as we use "Verlet" to refer
/// to the integrator, which this has nothing to do with. They do have to do with their applicability to
/// non-bonded interactions, so we call them "Non-bonded neighbors".
#[derive(Default, Clone)]
pub(crate) struct NeighborRowsCsr {
    pub offsets: Vec<u32>,
    pub indices: Vec<u32>,
}

impl NeighborRowsCsr {
    /// Rebuild a CSR view without reallocating its backing arrays. Neighbor
    /// topology changes frequently, while the typical pair count is stable.
    fn replace_from_rows(&mut self, rows: &[Vec<usize>]) {
        self.offsets.clear();
        self.indices.clear();
        self.offsets.reserve(rows.len() + 1);
        self.offsets.push(0);
        for row in rows {
            self.indices.extend(row.iter().map(|&i| i as u32));
            let offset = u32::try_from(self.indices.len()).expect("neighbor CSR exceeds u32 range");
            self.offsets.push(offset);
        }
    }

    #[inline]
    pub(crate) fn row(&self, i: usize) -> &[u32] {
        let start = self.offsets[i] as usize;
        let end = self.offsets[i + 1] as usize;
        &self.indices[start..end]
    }
}

#[derive(Default, Clone)]
pub struct NeighborsNb {
    /// Symmetric std-std indices.
    pub std_std: Vec<Vec<usize>>,
    /// Outer: standard. Inner: solvent.
    pub std_water: Vec<Vec<usize>>,
    /// Symmetric solvent-solvent indices.
    pub water_water: Vec<Vec<usize>>,
    /// Contiguous CSR views used by pair construction.
    pub(crate) std_std_csr: NeighborRowsCsr,
    pub(crate) std_water_csr: NeighborRowsCsr,
    pub(crate) water_water_csr: NeighborRowsCsr,
    //
    /// Reference positions used to determine when we rebuild.
    pub atom_posits_last_rebuild: Vec<Vec3>,
    /// We use O as proxy for the rigid solvent, omitting its hydrogens to save computation; they
    /// will always be near.
    pub water_o_posits_last_rebuild: Vec<Vec3>,
    /// Used to determine when to rebuild neighbor lists.
    pub max_displacement_sq: f32,
    /// These values are set up at init.
    pub half_skin_sq: f32,
    pub skin_sq_w_cutoff: f32,
    /// Reused build scratch; keeping these outside `build_all_neighbors` avoids
    /// reallocating the large coordinate/mask arrays on every rebuild.
    pub(crate) build_atom_posits: Vec<Vec3>,
    pub(crate) build_water_posits: Vec<Vec3>,
    pub(crate) build_is_static: Vec<bool>,
    pub(crate) soa_x: Vec<f32>,
    pub(crate) soa_y: Vec<f32>,
    pub(crate) soa_z: Vec<f32>,
    pub(crate) std_cluster_stream: ClusterPairStream,
}

impl NeighborsNb {
    pub fn new(skin: f32, cutoff: f32) -> Self {
        Self {
            half_skin_sq: (skin * 0.5).powi(2),
            skin_sq_w_cutoff: (cutoff + skin) * (cutoff + skin),
            ..Default::default()
        }
    }

    /// Re-sync the fused-kernel SoA coordinate cache with the live positions.
    ///
    /// The SoA triples are a gather optimization for the x86
    /// `std_simd_lanes_x86` kernel, NOT a rebuild snapshot: pair *lists* are
    /// skin-tolerant, but pair *evaluations* must see current positions —
    /// exactly what the scalar path and the arm64 kernel (which reads
    /// `atoms[i].posit` directly) always did. Leaving them at the last rebuild
    /// frame made the x86 force law evaluate up to half-a-skin of stale
    /// coordinates: the Kaggle canary localized it (1.3.10 wheel — water-site
    /// Δf ≈ 2e-4 but solute Δf ≈ 33% of |f| on one frame, equilibration
    /// diverging from step 4), which is why x86 SIMD MD exploded while arm64
    /// was bit-stable. Three linear passes over the std atoms per force call
    /// — noise against the evaluation itself.
    pub(crate) fn set_soa_from(&mut self, atoms: &[crate::engine::md_core::AtomDynamics]) {
        self.soa_x.clear();
        self.soa_y.clear();
        self.soa_z.clear();
        self.soa_x.extend(atoms.iter().map(|a| a.posit.x));
        self.soa_y.extend(atoms.iter().map(|a| a.posit.y));
        self.soa_z.extend(atoms.iter().map(|a| a.posit.z));
    }
}

impl MdState {
    pub(crate) fn update_max_displacement_since_rebuild(&mut self) {
        for (i, a) in self.atoms.iter().enumerate() {
            // Static atoms always have 0 displacement.
            if a.static_ {
                continue;
            }

            let dv = a.posit - self.neighbors_nb.atom_posits_last_rebuild[i];

            self.neighbors_nb.max_displacement_sq = self
                .neighbors_nb
                .max_displacement_sq
                .max(dv.magnitude_squared());
        }

        // We only track oxygen position here. The hydrogens affect the need to rebuild as well,
        // but since they're always near their oxygen, we omit them, with a slight accuracy impact.
        for (i, w) in self.water.iter().enumerate() {
            let diff_water_o = self
                .cell
                .min_image(w.o.posit - self.neighbors_nb.water_o_posits_last_rebuild[i]);

            let dist_sq = diff_water_o.magnitude_squared();

            self.neighbors_nb.max_displacement_sq =
                self.neighbors_nb.max_displacement_sq.max(dist_sq);
        }
    }

    fn save_rebuild_posits(&mut self) {
        self.neighbors_nb.atom_posits_last_rebuild.clear();
        self.neighbors_nb
            .atom_posits_last_rebuild
            .extend(self.atoms.iter().map(|a| a.posit));

        self.neighbors_nb.water_o_posits_last_rebuild.clear();

        self.neighbors_nb
            .water_o_posits_last_rebuild
            .extend(self.water.iter().map(|w| self.cell.wrap(w.o.posit)));

        self.neighbors_nb.max_displacement_sq = 0.0;
    }

    /// Align the SoA cache with live std positions before every CPU force
    /// evaluation — see [`NeighborsNb::set_soa_from`] for the why.
    pub(crate) fn refresh_soa_posits(&mut self) {
        let Self {
            atoms,
            neighbors_nb,
            ..
        } = self;
        neighbors_nb.set_soa_from(atoms);
    }

    #[allow(unused)] // Unused when not using GPU.
    /// This rebuilds all neighbor lists.
    pub(crate) fn build_all_neighbors(&mut self, dev: &ComputationDevice) {
        self.neighbors_nb.build_atom_posits.clear();
        self.neighbors_nb
            .build_atom_posits
            .extend(self.atoms.iter().map(|a| a.posit));
        {
            // One SoA producer everywhere (see `set_soa_from`).
            let Self {
                atoms,
                neighbors_nb,
                ..
            } = self;
            neighbors_nb.set_soa_from(atoms);
        }
        self.neighbors_nb.build_water_posits.clear();
        self.neighbors_nb
            .build_water_posits
            .extend(self.water.iter().map(|m| self.cell.wrap(m.o.posit)));

        // Compute a static mask. We use this to prevent building static-static neighbors; this is an
        // optimization, as their displacement will always be 0.
        self.neighbors_nb.build_is_static.clear();
        self.neighbors_nb
            .build_is_static
            .extend(self.atoms.iter().map(|a| a.static_));

        let atom_posits = &self.neighbors_nb.build_atom_posits;
        let water_posits = &self.neighbors_nb.build_water_posits;
        let is_static = &self.neighbors_nb.build_is_static;

        self.neighbors_nb.std_std = build_neighbors_half(
            atom_posits,
            atom_posits,
            Some(is_static),
            &self.cell,
            self.neighbors_nb.skin_sq_w_cutoff,
        );

        self.neighbors_nb.std_water = build_neighbors(
            atom_posits,
            water_posits,
            None,
            &self.cell,
            false,
            self.neighbors_nb.skin_sq_w_cutoff,
        );

        self.neighbors_nb.water_water = build_neighbors_half(
            water_posits,
            water_posits,
            None,
            &self.cell,
            self.neighbors_nb.skin_sq_w_cutoff,
        );
        self.neighbors_nb
            .std_std_csr
            .replace_from_rows(&self.neighbors_nb.std_std);
        self.neighbors_nb
            .std_water_csr
            .replace_from_rows(&self.neighbors_nb.std_water);
        self.neighbors_nb
            .water_water_csr
            .replace_from_rows(&self.neighbors_nb.water_water);

        self.setup_pairs();

        // Pair construction consumes the CSR views; release the nested-row
        // copies so each RL worker keeps one neighbor representation only.
        self.neighbors_nb.std_std = Vec::new();
        self.neighbors_nb.std_water = Vec::new();
        self.neighbors_nb.water_water = Vec::new();

        #[cfg(feature = "cuda")]
        if let ComputationDevice::Gpu(stream) = dev {
            self.per_neighbor_gpu = Some(PerNeighborGpu::new(
                stream,
                &self.nb_pairs,
                &self.atoms,
                &self.water,
                &self.lj_tables,
            ));
        }

        // Refresh refs and reset displacement
        self.save_rebuild_posits();
    }

    /// Call during each step; determines if we need to rebuild neighbors, and if so, do it.
    pub(crate) fn build_neighbors_if_needed(&mut self, dev: &ComputationDevice) {
        if self.neighbors_nb.max_displacement_sq >= self.neighbors_nb.half_skin_sq {
            let start = Mono::now();

            self.build_all_neighbors(dev);
            self.computation_time.neighbor_rebuild_count += 1;

            let elapsed = start.elapsed().as_micros() as u64;
            self.computation_time.neighbor_rebuild_sum += elapsed;
        }
    }
}

/// [Re]build a neighbor list, used for non-bonded interactions. Run this periodically.
/// The static mask both prevents computing distance for re-build here, and prevents
/// running unnecessary non-bonded calculations downstream.
///
/// Result Outer index: target atoms. Inner: Source atoms that are within our cutoff distance.
/// These get converted to pairs, and passed to the GPU or CPU.
///
/// Dynamic nodes will include static neighbors, and static nodes will have empty lists.
pub fn build_neighbors(
    posits_outer: &[Vec3],
    posits_inner: &[Vec3],
    // This helps us skip static-static rebuilds. Symmetric only. Indices must match source and tgt posits.
    is_static: Option<&[bool]>,
    cell: &SimBox,
    symmetric: bool,
    skin_sq_w_cutoff: f32,
) -> Vec<Vec<usize>> {
    build_neighbors_impl(
        posits_outer,
        posits_inner,
        is_static,
        cell,
        symmetric,
        false,
        skin_sq_w_cutoff,
    )
}

/// Half-list variant for symmetric sets: emits each unordered pair once, in
/// the lower-index row (`row i` contains only `j > i`). This is exactly the
/// subset that pair construction consumes for std-std and water-water, so
/// building it directly halves CSR rows, pair-generation scans, and water
/// batch streaming work without changing pair order.
pub(crate) fn build_neighbors_half(
    posits_outer: &[Vec3],
    posits_inner: &[Vec3],
    is_static: Option<&[bool]>,
    cell: &SimBox,
    skin_sq_w_cutoff: f32,
) -> Vec<Vec<usize>> {
    assert_eq!(
        posits_inner.len(),
        posits_outer.len(),
        "half-list requires identical sets"
    );
    build_neighbors_impl(
        posits_outer,
        posits_inner,
        is_static,
        cell,
        true,
        true,
        skin_sq_w_cutoff,
    )
}

fn build_neighbors_impl(
    posits_outer: &[Vec3],
    posits_inner: &[Vec3],
    is_static: Option<&[bool]>,
    cell: &SimBox,
    symmetric: bool,
    half_list: bool,
    skin_sq_w_cutoff: f32,
) -> Vec<Vec<usize>> {
    if is_static.is_some() && !symmetric {
        panic!("Invalid neighbor build config; can't pass static indices if non-symmetric.")
    }
    if symmetric {
        assert_eq!(
            posits_inner.len(),
            posits_outer.len(),
            "symmetric=true requires identical sets"
        );
    }

    // LAMMPS `npair_bin`-style bin-cell construction (O(N) instead of O(N²)).
    //
    // Every atom is bucketed into a 3D grid of cells whose size is >= the
    // neighbor cutoff, so all within-cutoff partners of an atom live in the
    // atom's own cell or one of its 26 neighbors. We then walk that 3×3×3
    // stencil (wrapping at the box faces for PBC) and keep the pairs within
    // `skin_sq_w_cutoff` — no O(N²) all-pairs scan, and — for `symmetric`
    // sets — no half-list/expansion bookkeeping: each (i, j) pair is emitted
    // from both ends, exactly like the old full symmetric expansion.
    //
    // Bin construction is serial; each outer row is independent and is built
    // in parallel below. Rayon preserves the indexed output order.
    let cutoff = skin_sq_w_cutoff.sqrt();
    let lo = cell.bounds_low;
    let ext = cell.extent;

    // Grid resolution: bin edge >= cutoff ⇒ neighbors stay within the stencil.
    let nx = ((ext.x / cutoff).ceil() as usize).max(1);
    let ny = ((ext.y / cutoff).ceil() as usize).max(1);
    let nz = ((ext.z / cutoff).ceil() as usize).max(1);
    let bx = ext.x / nx as f32;
    let by = ext.y / ny as f32;
    let bz = ext.z / nz as f32;

    let n_inner = posits_inner.len();

    // LAMMPS linked-list bins: binhead[bin] → first atom index, bins[j] → next.
    let n_bins = nx * ny * nz;
    let mut binhead: Vec<isize> = vec![-1; n_bins];
    let mut bins: Vec<isize> = vec![-1; n_inner];

    // Wrapped cell + flat bin index for a position.
    let bin_index = |p: Vec3| -> (usize, usize, usize, usize) {
        let wx = (p.x - lo.x).rem_euclid(ext.x);
        let wy = (p.y - lo.y).rem_euclid(ext.y);
        let wz = (p.z - lo.z).rem_euclid(ext.z);
        let ix = (wx / bx) as usize;
        let iy = (wy / by) as usize;
        let iz = (wz / bz) as usize;
        let ix = ix.min(nx - 1);
        let iy = iy.min(ny - 1);
        let iz = iz.min(nz - 1);
        (ix, iy, iz, (ix * ny + iy) * nz + iz)
    };

    for (j, &p) in posits_inner.iter().enumerate() {
        let (_, _, _, b) = bin_index(p);
        bins[j] = binhead[b];
        binhead[b] = j as isize;
    }

    let outer_len = posits_outer.len();
    (0..outer_len)
        .into_par_iter()
        .map(|i_outer| {
            let mut out = Vec::new();
            let pos_outer = posits_outer[i_outer];
            let (ix, iy, iz, _) = bin_index(pos_outer);

            for dz in -1i32..=1 {
                let niz = (iz as i32 + dz).rem_euclid(nz as i32) as usize;
                for dy in -1i32..=1 {
                    let niy = (iy as i32 + dy).rem_euclid(ny as i32) as usize;
                    for dx in -1i32..=1 {
                        let nix = (ix as i32 + dx).rem_euclid(nx as i32) as usize;
                        let nb = (nix * ny + niy) * nz + niz;
                        let mut j = binhead[nb];
                        while j >= 0 {
                            let jj = j as usize;
                            if jj != i_outer && (!half_list || jj > i_outer) {
                                // Skip static-static pairs; downstream also
                                // skips the actual NB force between them.
                                let mut st_st = false;
                                if let Some(st) = is_static
                                    && st[i_outer]
                                    && st[jj]
                                {
                                    st_st = true;
                                }
                                if !st_st {
                                    let d = cell.min_image(pos_outer - posits_inner[jj]);
                                    if d.magnitude_squared() < skin_sq_w_cutoff {
                                        out.push(jj);
                                    }
                                }
                            }
                            j = bins[jj];
                        }
                    }
                }
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod soa_freshness_tests {
    use super::*;
    use crate::engine::md_core::AtomDynamics;

    /// The x86 fused kernel reads the SoA view; if it lags the live
    /// positions by the skin drift accumulated between rebuilds, pair forces
    /// are evaluated at wrong distances (Kaggle canary: solute Δf ≈ 33% of
    /// |f|, equilibration diverged from step 4 on 1.3.10). This pins the
    /// contract that every refresh reflects CURRENT coordinates.
    #[test]
    fn set_soa_from_tracks_live_positions_not_rebuild_frame() {
        let mut nb = NeighborsNb::new(2.0, 10.0);
        let mut atoms = vec![
            AtomDynamics {
                posit: Vec3::new(1.0, 2.0, 3.0),
                ..Default::default()
            },
            AtomDynamics {
                posit: Vec3::new(-4.0, 0.5, 9.0),
                ..Default::default()
            },
        ];
        nb.set_soa_from(&atoms);
        assert_eq!(nb.soa_x, vec![1.0, -4.0]);
        assert_eq!(nb.soa_y, vec![2.0, 0.5]);
        assert_eq!(nb.soa_z, vec![3.0, 9.0]);
        // MD advances a sub-skin drift without triggering a rebuild — the
        // fused kernel must still see the moved atom, not the rebuild frame.
        atoms[0].posit = Vec3::new(1.25, 2.0, 3.0);
        nb.set_soa_from(&atoms);
        assert_eq!(nb.soa_x[0], 1.25);
    }
}
