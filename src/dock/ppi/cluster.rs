//! ClusPro-style greedy clustering of PPI docking hits by ligand Cα RMSD (LRMSD).
//!
//! Reference:
//! - Kozakov et al., *Nat. Protoc.* 2017, 12, 255–278 (ClusPro 2.0):
//!   rank top FFT decoys by cluster population within a Cα RMSD radius (default 9.0 Å).

use rayon::prelude::*;

use super::super::math::{Vec3, dist_sqr};
use super::grid_fft::FftHit;
use super::protein::PpiProtein;
use super::so3::transform_coords;

#[derive(Clone, Debug)]
pub struct PpiCluster {
    /// Representative hit (center of the densest cluster).
    pub center: FftHit,
    /// Number of FFT hits within `rmsd_radius` of `center` (including itself).
    pub size: usize,
    /// Best FFT score among members of this cluster.
    pub best_member_score: f64,
}

fn rmsd(a: &[Vec3], b: &[Vec3]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    let s: f64 = a.iter().zip(b).map(|(&x, &y)| dist_sqr(x, y)).sum();
    (s / a.len() as f64).sqrt()
}

/// Greedy ClusPro clustering: iteratively pick the unclustered pose with the most neighbors
/// within `rmsd_radius` (Å, default `9.0` Å), remove it and its neighbors, up to `max_clusters`.
pub fn cluster_hits(
    lig: &PpiProtein,
    hits: &[FftHit],
    rmsd_radius: f64,
    max_clusters: usize,
) -> Vec<PpiCluster> {
    let m = hits.len();
    if m == 0 || max_clusters == 0 {
        return Vec::new();
    }
    // Use Cα atoms for speed (fall back to every 4th heavy atom if no Cα present).
    let ref_pts: Vec<Vec3> = if !lig.ca_indices.is_empty() {
        lig.ca_indices.iter().map(|&i| lig.atoms[i].pos).collect()
    } else {
        lig.atoms.iter().step_by(4).map(|a| a.pos).collect()
    };

    // Precompute transformed Cα coordinates for all hits in parallel.
    let ca_coords: Vec<Vec<Vec3>> = hits
        .par_iter()
        .map(|h| transform_coords(&ref_pts, lig.centroid, h.q, h.translation))
        .collect();

    // Precompute neighbor adjacency lists (symmetric, parallel over rows).
    let neighbors: Vec<Vec<usize>> = (0..m)
        .into_par_iter()
        .map(|i| {
            let mut nb = Vec::new();
            for j in 0..m {
                if i != j && rmsd(&ca_coords[i], &ca_coords[j]) <= rmsd_radius {
                    nb.push(j);
                }
            }
            nb
        })
        .collect();

    let mut active = vec![true; m];
    let mut clusters = Vec::new();
    while clusters.len() < max_clusters {
        // Pick active hit with maximum active neighbor count (tie-break by highest FFT score).
        let mut best: Option<(usize, usize, f64)> = None; // (idx, count, fft_score)
        for i in 0..m {
            if !active[i] {
                continue;
            }
            let cnt = neighbors[i].iter().filter(|&&j| active[j]).count();
            let s = hits[i].fft_score;
            let better = match best {
                None => true,
                Some((_, bc, bs)) => cnt > bc || (cnt == bc && s > bs),
            };
            if better {
                best = Some((i, cnt, s));
            }
        }
        let Some((ci, _, _)) = best else { break };
        active[ci] = false;
        let mut size = 1usize;
        let mut best_score = hits[ci].fft_score;
        for &j in &neighbors[ci] {
            if active[j] {
                active[j] = false;
                size += 1;
                best_score = best_score.max(hits[j].fft_score);
            }
        }
        clusters.push(PpiCluster { center: hits[ci].clone(), size, best_member_score: best_score });
    }
    clusters
}
