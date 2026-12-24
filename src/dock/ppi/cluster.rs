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
    /// Optional distant uniform-fallback member retained for soft/unbound coverage.
    pub alternate_uniform: Option<FftHit>,
    pub is_isolated_basin: bool,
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
    cluster_with_reserve(lig, hits, rmsd_radius, max_clusters, 0, true, 0)
}

/// Use the last `reserve` seats for high-scoring poses in translation regions
/// not yet represented. Fall back to population if all regions are covered.
pub(super) fn cluster_with_reserve(
    lig: &PpiProtein,
    hits: &[FftHit],
    rmsd_radius: f64,
    max_clusters: usize,
    reserve: usize,
    prefer_best_member: bool,
    uniform_reserve: usize,
) -> Vec<PpiCluster> {
    let m = hits.len();
    let trace_id = std::env::var("SPICE_PPI_TRACE_ID")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    if let Some(trace_id) = trace_id {
        match hits.iter().position(|h| h.provenance_id == trace_id) {
            Some(index) => eprintln!(
                "STAGE cluster_input id={} index={} n={} fft={:.3} uniform={} max_clusters={} reserve={}",
                trace_id,
                index,
                m,
                hits[index].fft_score,
                hits[index].is_uniform_fallback,
                max_clusters,
                reserve
            ),
            None => eprintln!(
                "STAGE cluster_input_missing id={} n={} max_clusters={} reserve={}",
                trace_id, m, max_clusters, reserve
            ),
        }
    }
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
    let mut owner: Vec<Option<usize>> = vec![None; m];
    let mut uniform_order: Vec<usize> = (0..m).filter(|&i| hits[i].is_uniform_fallback).collect();
    uniform_order.sort_by(|&a, &b| hits[b].fft_score.total_cmp(&hits[a].fft_score));
    let mut score_order: Vec<usize> = (0..m).collect();
    score_order.sort_by(|&a, &b| hits[b].fft_score.total_cmp(&hits[a].fft_score));
    let isolated_uniform_indices: Vec<usize> = if uniform_reserve > 0 {
        uniform_order
            .iter()
            .copied()
            .filter(|&i| {
                neighbors[i]
                    .iter()
                    .filter(|&&j| hits[j].is_uniform_fallback)
                    .count()
                    <= 2
            })
            .collect()
    } else {
        Vec::new()
    };
    let isolated_uniform = if uniform_reserve > 0 {
        let uniform_count = uniform_order.len();
        let isolated_count = isolated_uniform_indices.len();
        let isolated_ratio = isolated_count as f64 / uniform_count.max(1) as f64;
        if isolated_ratio >= 0.20 {
            let budget = ((max_clusters as f64) * isolated_ratio.sqrt() * 0.35).ceil() as usize;
            budget.min(max_clusters / 3).min(isolated_count)
        } else {
            0
        }
    } else {
        0
    };
    let effective_reserve = reserve.max(isolated_uniform);
    if isolated_uniform > 0 && std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
        eprintln!(
            "STAGE isolated_basin_router uniform={} isolated={} reserve={} ratio={:.3}",
            uniform_order.len(),
            isolated_uniform,
            effective_reserve,
            isolated_uniform as f64 / uniform_order.len().max(1) as f64
        );
    }
    let supplement_budget = effective_reserve.min(max_clusters);
    let main_budget = max_clusters.saturating_sub(supplement_budget);
    let mut clusters: Vec<PpiCluster> = Vec::new();
    while clusters.len() < main_budget {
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
        if uniform_reserve > 0
            && (clusters.len() < uniform_reserve
                || clusters.len() >= max_clusters.saturating_sub(uniform_reserve))
        {
            let mut best_uniform: Option<(usize, f64, f64)> = None; // idx, min separation, score
            let quantile_target = if clusters.is_empty() && !uniform_order.is_empty() {
                uniform_order.len() - 1
            } else if clusters.len() < uniform_reserve && uniform_order.len() > 1 {
                clusters.len() * (uniform_order.len() - 1) / (uniform_reserve - 1).max(1)
            } else {
                usize::MAX
            };
            for i in 0..m {
                if !active[i] || !hits[i].is_uniform_fallback {
                    continue;
                }
                let min_sep = clusters
                    .iter()
                    .map(|c| {
                        let center = transform_coords(
                            &ref_pts,
                            lig.centroid,
                            c.center.q,
                            c.center.translation,
                        );
                        rmsd(&center, &ca_coords[i])
                    })
                    .fold(f64::INFINITY, f64::min);
                let quantile_distance = uniform_order
                    .iter()
                    .position(|&candidate| candidate == i)
                    .map_or(usize::MAX, |rank| rank.abs_diff(quantile_target));
                let old_quantile_distance = best_uniform
                    .and_then(|(old_i, _, _)| {
                        uniform_order
                            .iter()
                            .position(|&candidate| candidate == old_i)
                    })
                    .map_or(usize::MAX, |rank| rank.abs_diff(quantile_target));
                let better = if quantile_target != usize::MAX {
                    quantile_distance < old_quantile_distance
                        || (quantile_distance == old_quantile_distance
                            && hits[i].fft_score > best_uniform.map_or(f64::NEG_INFINITY, |x| x.2))
                } else {
                    best_uniform.is_none_or(|(_, old_sep, old_score)| {
                        min_sep > old_sep + 1e-9
                            || ((min_sep - old_sep).abs() <= 1e-9 && hits[i].fft_score > old_score)
                    })
                };
                if better {
                    best_uniform = Some((i, min_sep, hits[i].fft_score));
                }
            }
            if let Some((i, _, score)) = best_uniform {
                best = Some((i, 0, score));
            }
        }
        // Prefer an unrepresented pose by ligand RMSD, not centroid distance. An elongated
        // ligand can have nearly identical centroids while occupying a different basin.
        if reserve > 0 && clusters.len() >= max_clusters.saturating_sub(reserve) {
            // One rescue seat per coarse translation block. A global score-only
            // choice still spends all reserve seats on the same interface basin.
            const BLOCK_A: f64 = 12.0;
            let block_key = |t: Vec3| -> [i64; 3] {
                [
                    (t[0] / BLOCK_A).floor() as i64,
                    (t[1] / BLOCK_A).floor() as i64,
                    (t[2] / BLOCK_A).floor() as i64,
                ]
            };
            let reserve_index = clusters
                .len()
                .saturating_sub(max_clusters.saturating_sub(reserve));
            let target_rank = if reserve <= 1 {
                score_order.len().saturating_sub(1)
            } else {
                reserve_index * score_order.len().saturating_sub(1) / (reserve - 1)
            };
            let rank_window = (score_order.len() / reserve.max(1)).max(1);
            let mut diverse: Option<(usize, usize, f64, f64)> = None;
            let trace_target =
                trace_id.and_then(|id| hits.iter().position(|h| h.provenance_id == id));
            let trace_target_rank =
                trace_target.and_then(|i| score_order.iter().position(|&j| j == i));
            let trace_target_sep = trace_target.map(|i| {
                clusters
                    .iter()
                    .map(|c| {
                        let center_coords = transform_coords(
                            &ref_pts,
                            lig.centroid,
                            c.center.q,
                            c.center.translation,
                        );
                        rmsd(&center_coords, &ca_coords[i])
                    })
                    .fold(f64::INFINITY, f64::min)
            });
            if let (Some(id), Some(rank), Some(sep)) =
                (trace_id, trace_target_rank, trace_target_sep)
            {
                eprintln!(
                    "STAGE cluster_reserve_probe id={} seat={} target_rank={} target_rank_goal={} target_sep={:.3}",
                    id,
                    clusters.len(),
                    rank,
                    target_rank,
                    sep
                );
            }
            // Cover the full FFT score distribution. Among hits near the target score
            // quantile, prefer the one farthest from existing representatives.
            for i in 0..m {
                if !active[i] {
                    continue;
                }
                let Some(rank) = score_order.iter().position(|&j| j == i) else {
                    continue;
                };
                let min_sep = clusters
                    .iter()
                    .map(|c| {
                        let center_coords = transform_coords(
                            &ref_pts,
                            lig.centroid,
                            c.center.q,
                            c.center.translation,
                        );
                        rmsd(&center_coords, &ca_coords[i])
                    })
                    .fold(f64::INFINITY, f64::min);
                let rank_distance = rank.abs_diff(target_rank);
                if rank_distance > rank_window {
                    continue;
                }
                let better = diverse.is_none_or(|(_, old_rank_distance, old_sep, old_score)| {
                    min_sep > old_sep + 1e-9
                        || ((min_sep - old_sep).abs() <= 1e-9
                            && (rank_distance < old_rank_distance
                                || (rank_distance == old_rank_distance
                                    && hits[i].fft_score > old_score)))
                });
                if better {
                    diverse = Some((i, rank_distance, min_sep, hits[i].fft_score));
                }
            }
            if let Some((i, _, min_sep, _)) = diverse {
                if std::env::var_os("SPICE_PPI_TRACE_CLUSTERS").is_some() {
                    eprintln!(
                        "cluster reserve seat={} candidate_score={:.3} block={:?}",
                        clusters.len(),
                        hits[i].fft_score,
                        block_key(hits[i].translation)
                    );
                }
                if let Some(trace_id) = trace_id {
                    eprintln!(
                        "STAGE cluster_reserve_choice target={} selected={} selected_rank={} min_sep={:.3} seat={}",
                        trace_id,
                        hits[i].provenance_id,
                        score_order
                            .iter()
                            .position(|&j| j == i)
                            .unwrap_or(usize::MAX),
                        min_sep,
                        clusters.len()
                    );
                    if hits[i].provenance_id == trace_id {
                        eprintln!(
                            "STAGE cluster_reserve_selected id={} min_sep={:.3} seat={}",
                            trace_id,
                            min_sep,
                            clusters.len()
                        );
                    }
                }
                // The reserve window is a coverage guarantee: an uncovered block takes
                // precedence over the population/FFT winner selected above.
                best = Some((i, 0, hits[i].fft_score));
            }
        }
        let Some((ci, _, _)) = best else { break };
        active[ci] = false;
        owner[ci] = Some(ci);
        if trace_id.is_some_and(|id| hits[ci].provenance_id == id) {
            eprintln!(
                "STAGE cluster_center_selected id={} fft={:.3} seat={}",
                hits[ci].provenance_id,
                hits[ci].fft_score,
                clusters.len()
            );
        }
        let mut size = 1usize;
        let mut best_score = hits[ci].fft_score;
        let mut best_idx = ci;
        for &j in &neighbors[ci] {
            if active[j] {
                if std::env::var("SPICE_PPI_TRACE_ID")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .is_some_and(|trace_id| hits[j].provenance_id == trace_id)
                {
                    eprintln!(
                        "STAGE cluster_absorb target={} center={} rmsd={:.3} center_fft={:.3} target_fft={:.3}",
                        hits[j].provenance_id,
                        hits[ci].provenance_id,
                        rmsd(&ca_coords[ci], &ca_coords[j]),
                        hits[ci].fft_score,
                        hits[j].fft_score
                    );
                }
                active[j] = false;
                owner[j] = Some(ci);
                size += 1;
                if hits[j].fft_score > best_score {
                    best_score = hits[j].fft_score;
                    best_idx = j;
                }
            }
        }
        // A uniform-fallback rescue seat is intentionally kept even when a higher FFT-score
        // member lies in the same basin; replacing it here would undo the rescue before
        // physical refinement sees the candidate.
        let representative = if hits[ci].is_uniform_fallback {
            ci
        } else if prefer_best_member {
            best_idx
        } else {
            ci
        };
        let center_coords = &ca_coords[ci];
        if let Some(trace_id) = std::env::var("SPICE_PPI_TRACE_ID")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            if let Some(&target) = neighbors[ci]
                .iter()
                .find(|&&j| hits[j].provenance_id == trace_id)
            {
                eprintln!(
                    "STAGE cluster_member target={} center={} rmsd={:.3} size={} target_fft={:.3} center_fft={:.3}",
                    trace_id,
                    hits[best_idx].provenance_id,
                    rmsd(center_coords, &ca_coords[target]),
                    size,
                    hits[target].fft_score,
                    hits[best_idx].fft_score
                );
            }
        }
        let alternate_uniform = neighbors[ci]
            .iter()
            .copied()
            .filter(|&j| hits[j].is_uniform_fallback)
            .max_by(|&a, &b| {
                rmsd(center_coords, &ca_coords[a]).total_cmp(&rmsd(center_coords, &ca_coords[b]))
            })
            .map(|j| hits[j].clone());
        clusters.push(PpiCluster {
            center: hits[representative].clone(),
            size,
            best_member_score: best_score,
            alternate_uniform,
            is_isolated_basin: false,
        });
    }
    // The main greedy pass can exhaust its budget while many active basins remain.
    // Add an adaptive quantile supplement so an unrepresented basin is not lost solely
    // because a neighboring score quantile already consumed the seat.
    if effective_reserve > 0 && !active.iter().all(|&is_active| !is_active) {
        let mut active_snapshot: Vec<usize> =
            score_order.iter().copied().filter(|&i| active[i]).collect();
        let isolated_candidates: Vec<usize> = isolated_uniform_indices
            .iter()
            .copied()
            .filter(|&i| active[i])
            .collect();
        let available_supplement = supplement_budget.min(active_snapshot.len());
        if isolated_uniform > 0 && std::env::var_os("SPICE_PPI_TRACE_STAGES").is_some() {
            let traced = std::env::var("SPICE_PPI_TRACE_ID")
                .ok()
                .and_then(|v| v.parse::<usize>().ok());
            eprintln!(
                "STAGE isolated_active total={} available={} target_active={}",
                isolated_candidates.len(),
                available_supplement,
                traced
                    .and_then(|id| hits.iter().position(|h| h.provenance_id == id))
                    .is_some_and(|i| isolated_candidates.contains(&i))
            );
        }
        let direct_isolated = isolated_uniform > 0
            && isolated_candidates.len() <= supplement_budget
            && isolated_candidates.len() <= available_supplement.max(1);
        if isolated_uniform > 0 {
            active_snapshot = if direct_isolated {
                isolated_candidates.clone()
            } else if isolated_candidates.len() >= supplement_budget.max(1) {
                isolated_candidates
            } else {
                active_snapshot
            };
        }
        let supplement_count = supplement_budget.min(active_snapshot.len());
        let window_count = supplement_count.div_ceil(2).max(1);
        for k in 0..supplement_count {
            let window_index = k / 2;
            let target_pos = if window_count <= 1 {
                active_snapshot.len() / 2
            } else {
                window_index * active_snapshot.len().saturating_sub(1) / (window_count - 1)
            };
            let window = (active_snapshot.len() / window_count).max(1);
            let start = target_pos.saturating_sub(window / 2);
            let end = (target_pos + window / 2 + 1).min(active_snapshot.len());
            let selection_target_pos = if k % 2 == 0 {
                start
            } else {
                end.saturating_sub(1)
            };
            let mut choice: Option<(usize, f64)> = None;
            if direct_isolated {
                if let Some(&ci) = active_snapshot.get(k) {
                    let min_sep = clusters
                        .iter()
                        .map(|c| {
                            let center_coords = transform_coords(
                                &ref_pts,
                                lig.centroid,
                                c.center.q,
                                c.center.translation,
                            );
                            rmsd(&center_coords, &ca_coords[ci])
                        })
                        .fold(f64::INFINITY, f64::min);
                    choice = Some((ci, min_sep));
                }
            }
            if let Some(trace_id) = trace_id {
                let Some(target_index) = hits.iter().position(|h| h.provenance_id == trace_id)
                else {
                    continue;
                };
                if active_snapshot[start..end].contains(&target_index) {
                    let target_snapshot_pos = active_snapshot
                        .iter()
                        .position(|&j| j == target_index)
                        .unwrap_or(usize::MAX);
                    let target_sep = clusters
                        .iter()
                        .map(|c| {
                            let center_coords = transform_coords(
                                &ref_pts,
                                lig.centroid,
                                c.center.q,
                                c.center.translation,
                            );
                            rmsd(&center_coords, &ca_coords[target_index])
                        })
                        .fold(f64::INFINITY, f64::min);
                    eprintln!(
                        "STAGE cluster_supplement_probe id={} k={} target_pos={} target_snapshot_pos={} range={}..{} target_sep={:.3}",
                        trace_id, k, target_pos, target_snapshot_pos, start, end, target_sep
                    );
                }
            }
            for &i in &active_snapshot[start..end] {
                if !active[i] {
                    continue;
                }
                let min_sep = clusters
                    .iter()
                    .map(|c| {
                        let center_coords = transform_coords(
                            &ref_pts,
                            lig.centroid,
                            c.center.q,
                            c.center.translation,
                        );
                        rmsd(&center_coords, &ca_coords[i])
                    })
                    .fold(f64::INFINITY, f64::min);
                if min_sep <= rmsd_radius {
                    continue;
                }
                let better = choice.is_none_or(|(old_i, _)| {
                    let old_rank = active_snapshot
                        .iter()
                        .position(|&j| j == old_i)
                        .unwrap_or(usize::MAX);
                    let new_rank = active_snapshot
                        .iter()
                        .position(|&j| j == i)
                        .unwrap_or(usize::MAX);
                    new_rank.abs_diff(selection_target_pos)
                        < old_rank.abs_diff(selection_target_pos)
                        || (new_rank.abs_diff(selection_target_pos)
                            == old_rank.abs_diff(selection_target_pos)
                            && (min_sep > choice.map_or(f64::NEG_INFINITY, |(_, sep)| sep)
                                || hits[i].fft_score > hits[old_i].fft_score))
                });
                if better {
                    choice = Some((i, min_sep));
                }
            }
            let Some((ci, min_sep)) = choice else {
                continue;
            };
            if let Some(trace_id) = trace_id {
                eprintln!(
                    "STAGE cluster_supplement_choice target={} selected={} selected_snapshot_pos={} target_snapshot_pos={} selection_target_pos={} k={} min_sep={:.3}",
                    trace_id,
                    hits[ci].provenance_id,
                    active_snapshot
                        .iter()
                        .position(|&j| j == ci)
                        .unwrap_or(usize::MAX),
                    hits.iter()
                        .position(|h| h.provenance_id == trace_id)
                        .and_then(|target| active_snapshot.iter().position(|&j| j == target))
                        .unwrap_or(usize::MAX),
                    selection_target_pos,
                    k,
                    min_sep
                );
            }
            active[ci] = false;
            owner[ci] = Some(ci);
            if trace_id.is_some_and(|id| hits[ci].provenance_id == id) {
                eprintln!(
                    "STAGE cluster_supplement_selected id={} min_sep={:.3} supplement={}/{}",
                    hits[ci].provenance_id,
                    min_sep,
                    k + 1,
                    supplement_count
                );
            }
            let mut isolated_center = hits[ci].clone();
            isolated_center.is_isolated_basin = true;
            clusters.push(PpiCluster {
                center: isolated_center,
                size: 1,
                best_member_score: hits[ci].fft_score,
                alternate_uniform: None,
                is_isolated_basin: true,
            });
        }
    }
    if let Some(trace_id) = trace_id {
        let selected = clusters.iter().find(|c| c.center.provenance_id == trace_id);
        let alternate = clusters.iter().find(|c| {
            c.alternate_uniform
                .as_ref()
                .is_some_and(|h| h.provenance_id == trace_id)
        });
        let target_index = hits.iter().position(|h| h.provenance_id == trace_id);
        let target_owner = target_index.and_then(|i| owner[i]);
        let active_rank = target_index.and_then(|target| {
            score_order
                .iter()
                .filter(|&&i| active[i])
                .position(|&i| i == target)
        });
        let active_count = active.iter().filter(|&&is_active| is_active).count();
        eprintln!(
            "STAGE cluster_output id={} center={} alternate={} owner={} owner_id={} active={} active_rank={:?} clusters={}",
            trace_id,
            selected.is_some(),
            alternate.is_some(),
            target_owner.is_some(),
            target_owner.map_or(usize::MAX, |i| hits[i].provenance_id),
            active_count,
            active_rank,
            clusters.len()
        );
    }
    clusters
}
