//! GNINA 1.3 default 3-model 3D CNN ensemble rescoring (`dense_1.3`,
//! `dense_1.3_PT_KD_3`, `crossdock_default2018_KD_4`) running on `candle`.
//!
//! Weights: `models/gnina13_default_fp16.safetensors` (3.58 MB, Apache-2.0,
//! pinned to `gnina/gnina` commit `97fa6bcc465d62b40d87ccc85d3c53e9921a7cc0`).

use std::collections::HashMap;
use std::sync::OnceLock;

use candle_core::safetensors::load_buffer;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::softmax;
use rayon::prelude::*;

use super::Pose;
use super::atom::*;
use super::ligand::Ligand;
use super::math::Vec3;
use super::pdbqt::Receptor;

const GNINA_WEIGHTS: &[u8] = include_bytes!("models/gnina13_default_fp16.safetensors");

const GRID_DIM: usize = 48;
const GRID_RES: f32 = 0.5;
const GRID_HALF: f32 = 11.75; // 23.5 / 2.0
const NUM_CHANNELS: usize = 28;
const E2: f32 = std::f32::consts::E * std::f32::consts::E;

#[derive(Clone, Copy, Debug)]
pub struct GninaScore {
    /// Ensemble probability that the pose is near-native (RMSD <= 2.0 Å).
    pub cnn_score: f32,
    /// Ensemble predicted binding affinity (pK).
    pub cnn_affinity: f32,
    /// Virtual screening score (`cnn_score * cnn_affinity`).
    pub cnn_vs: f32,
}

fn err_msg(e: candle_core::Error) -> String {
    format!("gnina candle error: {e}")
}

fn get_tensor(tensors: &HashMap<String, Tensor>, key: &str) -> Result<Tensor, String> {
    tensors
        .get(key)
        .ok_or_else(|| format!("missing tensor {key:?} in gnina weights"))?
        .to_dtype(DType::F32)
        .map_err(err_msg)
}

struct Conv3dK3 {
    w0: Tensor,
    w1: Tensor,
    w2: Tensor,
    bias: Tensor,
    c_out: usize,
}

impl Conv3dK3 {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let w = get_tensor(tensors, &format!("{prefix}.weight"))?;
        let b = get_tensor(tensors, &format!("{prefix}.bias"))?;
        let dims = w.dims();
        if dims.len() != 5 || dims[2] != 3 || dims[3] != 3 || dims[4] != 3 {
            return Err(format!(
                "unexpected Conv3dK3 weight shape {dims:?} for {prefix}"
            ));
        }
        let c_out = dims[0];
        let w0 = w
            .narrow(2, 0, 1)
            .and_then(|t| t.squeeze(2))
            .map_err(err_msg)?;
        let w1 = w
            .narrow(2, 1, 1)
            .and_then(|t| t.squeeze(2))
            .map_err(err_msg)?;
        let w2 = w
            .narrow(2, 2, 1)
            .and_then(|t| t.squeeze(2))
            .map_err(err_msg)?;
        let bias = b.reshape((1, c_out, 1, 1)).map_err(err_msg)?;
        Ok(Self {
            w0,
            w1,
            w2,
            bias,
            c_out,
        })
    }

    /// Forward on `x` of shape `[D, C_in, H, W]` -> `[D, C_out, H, W]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        let (d, _, h, w) = x.dims4().map_err(err_msg)?;
        let y1 = x.conv2d(&self.w1, 1, 1, 1, 1).map_err(err_msg)?;
        let zeros =
            Tensor::zeros((1, self.c_out, h, w), DType::F32, x.device()).map_err(err_msg)?;

        let y0_inner = x
            .narrow(0, 0, d - 1)
            .and_then(|t| t.conv2d(&self.w0, 1, 1, 1, 1))
            .map_err(err_msg)?;
        let y0 = Tensor::cat(&[&zeros, &y0_inner], 0).map_err(err_msg)?;

        let y2_inner = x
            .narrow(0, 1, d - 1)
            .and_then(|t| t.conv2d(&self.w2, 1, 1, 1, 1))
            .map_err(err_msg)?;
        let y2 = Tensor::cat(&[&y2_inner, &zeros], 0).map_err(err_msg)?;

        ((y1 + y0).and_then(|t| t + y2))
            .and_then(|t| t.broadcast_add(&self.bias))
            .map_err(err_msg)
    }
}

struct Conv3dK1 {
    w: Tensor,
    bias: Tensor,
}

impl Conv3dK1 {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let w = get_tensor(tensors, &format!("{prefix}.weight"))?;
        let b = get_tensor(tensors, &format!("{prefix}.bias"))?;
        let dims = w.dims();
        if dims.len() != 5 || dims[2] != 1 || dims[3] != 1 || dims[4] != 1 {
            return Err(format!(
                "unexpected Conv3dK1 weight shape {dims:?} for {prefix}"
            ));
        }
        let c_out = dims[0];
        let c_in = dims[1];
        let w = w.reshape((c_out, c_in, 1, 1)).map_err(err_msg)?;
        let bias = b.reshape((1, c_out, 1, 1)).map_err(err_msg)?;
        Ok(Self { w, bias })
    }

    /// Forward on `x` of shape `[D, C_in, H, W]` -> `[D, C_out, H, W]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        x.conv2d(&self.w, 0, 1, 1, 1)
            .and_then(|t| t.broadcast_add(&self.bias))
            .map_err(err_msg)
    }
}

struct BatchNorm3dEval {
    scale: Tensor,
    shift: Tensor,
}

impl BatchNorm3dEval {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let w = get_tensor(tensors, &format!("{prefix}.weight"))?;
        let b = get_tensor(tensors, &format!("{prefix}.bias"))?;
        let mean = get_tensor(tensors, &format!("{prefix}.running_mean"))?;
        let var = get_tensor(tensors, &format!("{prefix}.running_var"))?;
        let c = w.dims1().map_err(err_msg)?;
        let denom = (var + 1e-5_f64).and_then(|v| v.sqrt()).map_err(err_msg)?;
        let scale = w.div(&denom).map_err(err_msg)?;
        let shift = (b - (mean * &scale).map_err(err_msg)?).map_err(err_msg)?;
        Ok(Self {
            scale: scale.reshape((1, c, 1, 1)).map_err(err_msg)?,
            shift: shift.reshape((1, c, 1, 1)).map_err(err_msg)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        x.broadcast_mul(&self.scale)
            .and_then(|t| t.broadcast_add(&self.shift))
            .map_err(err_msg)
    }
}

struct LinearLayer {
    w_t: Tensor,
    bias: Tensor,
}

impl LinearLayer {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let w = get_tensor(tensors, &format!("{prefix}.weight"))?;
        let b = get_tensor(tensors, &format!("{prefix}.bias"))?;
        let w_t = w.t().map_err(err_msg)?;
        let out_dim = b.dims1().map_err(err_msg)?;
        let bias = b.reshape((1, out_dim)).map_err(err_msg)?;
        Ok(Self { w_t, bias })
    }

    /// Forward on `x` of shape `[1, in_dim]` -> `[1, out_dim]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        x.matmul(&self.w_t)
            .and_then(|t| t.broadcast_add(&self.bias))
            .map_err(err_msg)
    }
}

fn max_pool3d_2(x: &Tensor) -> Result<Tensor, String> {
    let (d, c, h, w) = x.dims4().map_err(err_msg)?;
    x.reshape(&[d / 2, 2, c, h / 2, 2, w / 2, 2])
        .and_then(|t| t.max(6))
        .and_then(|t| t.max(4))
        .and_then(|t| t.max(1))
        .map_err(err_msg)
}

fn avg_pool3d_2(x: &Tensor) -> Result<Tensor, String> {
    let (d, c, h, w) = x.dims4().map_err(err_msg)?;
    x.reshape(&[d / 2, 2, c, h / 2, 2, w / 2, 2])
        .and_then(|t| t.mean(6))
        .and_then(|t| t.mean(4))
        .and_then(|t| t.mean(1))
        .map_err(err_msg)
}

fn global_max_pool3d(x: &Tensor) -> Result<Tensor, String> {
    let (_, c, _, _) = x.dims4().map_err(err_msg)?;
    x.max(3)
        .and_then(|t| t.max(2))
        .and_then(|t| t.max(0))
        .and_then(|t| t.reshape((1, c)))
        .map_err(err_msg)
}

struct DenseBlock {
    layers: Vec<(BatchNorm3dEval, Conv3dK3)>,
}

impl DenseBlock {
    fn load(
        tensors: &HashMap<String, Tensor>,
        model: &str,
        block_idx: usize,
    ) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(4);
        for i in 0..4 {
            let bn = BatchNorm3dEval::load(
                tensors,
                &format!(
                    "{model}/dense_block_{block_idx}.data_enc_level{block_idx}_batchnorm_conv{i}"
                ),
            )?;
            let conv = Conv3dK3::load(
                tensors,
                &format!("{model}/dense_block_{block_idx}.data_enc_level{block_idx}_conv{i}"),
            )?;
            layers.push((bn, conv));
        }
        Ok(Self { layers })
    }

    fn forward(&self, x: Tensor) -> Result<Tensor, String> {
        let mut cur = x;
        for (bn, conv) in &self.layers {
            let out = bn
                .forward(&cur)
                .and_then(|t| conv.forward(&t))
                .and_then(|t| t.relu().map_err(err_msg))?;
            cur = Tensor::cat(&[&cur, &out], 1).map_err(err_msg)?;
        }
        Ok(cur)
    }
}

struct DenseModel {
    init_conv: Conv3dK3,
    block0: DenseBlock,
    bottleneck0: Conv3dK1,
    block1: DenseBlock,
    bottleneck1: Conv3dK1,
    block2: DenseBlock,
    pose_out: LinearLayer,
    affinity_out: LinearLayer,
}

impl DenseModel {
    fn load(tensors: &HashMap<String, Tensor>, model: &str) -> Result<Self, String> {
        Ok(Self {
            init_conv: Conv3dK3::load(tensors, &format!("{model}/data_enc_init_conv"))?,
            block0: DenseBlock::load(tensors, model, 0)?,
            bottleneck0: Conv3dK1::load(tensors, &format!("{model}/data_enc_level0_bottleneck"))?,
            block1: DenseBlock::load(tensors, model, 1)?,
            bottleneck1: Conv3dK1::load(tensors, &format!("{model}/data_enc_level1_bottleneck"))?,
            block2: DenseBlock::load(tensors, model, 2)?,
            pose_out: LinearLayer::load(tensors, &format!("{model}/pose_output"))?,
            affinity_out: LinearLayer::load(tensors, &format!("{model}/affinity_output"))?,
        })
    }

    fn forward(&self, x_dchw: &Tensor) -> Result<(f32, f32), String> {
        let x = max_pool3d_2(x_dchw)?;
        let x = self.init_conv.forward(&x)?.relu().map_err(err_msg)?;
        let x = self.block0.forward(x)?;
        let x = self.bottleneck0.forward(&x)?.relu().map_err(err_msg)?;
        let x = max_pool3d_2(&x)?;
        let x = self.block1.forward(x)?;
        let x = self.bottleneck1.forward(&x)?.relu().map_err(err_msg)?;
        let x = max_pool3d_2(&x)?;
        let x = self.block2.forward(x)?;
        let feat = global_max_pool3d(&x)?;
        let pose_logits = self.pose_out.forward(&feat)?;
        let pose_probs = softmax(&pose_logits, 1).map_err(err_msg)?;
        let p = pose_probs
            .squeeze(0)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(err_msg)?;
        let aff = self
            .affinity_out
            .forward(&feat)?
            .squeeze(0)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(err_msg)?;
        Ok((p[1], aff[0]))
    }
}

struct Default2018Model {
    unit1: Conv3dK3,
    unit2: Conv3dK1,
    unit3: Conv3dK3,
    unit4: Conv3dK1,
    unit5: Conv3dK3,
    pose_out: LinearLayer,
    affinity_out: LinearLayer,
}

impl Default2018Model {
    fn load(tensors: &HashMap<String, Tensor>, model: &str) -> Result<Self, String> {
        Ok(Self {
            unit1: Conv3dK3::load(tensors, &format!("{model}/unit1_conv"))?,
            unit2: Conv3dK1::load(tensors, &format!("{model}/unit2_conv"))?,
            unit3: Conv3dK3::load(tensors, &format!("{model}/unit3_conv"))?,
            unit4: Conv3dK1::load(tensors, &format!("{model}/unit4_conv"))?,
            unit5: Conv3dK3::load(tensors, &format!("{model}/unit5_conv"))?,
            pose_out: LinearLayer::load(tensors, &format!("{model}/pose_output"))?,
            affinity_out: LinearLayer::load(tensors, &format!("{model}/affinity_output"))?,
        })
    }

    fn forward(&self, x_dchw: &Tensor) -> Result<(f32, f32), String> {
        let x = avg_pool3d_2(x_dchw)?;
        let x = self.unit1.forward(&x)?.relu().map_err(err_msg)?;
        let x = self.unit2.forward(&x)?.relu().map_err(err_msg)?;
        let x = avg_pool3d_2(&x)?;
        let x = self.unit3.forward(&x)?.relu().map_err(err_msg)?;
        let x = self.unit4.forward(&x)?.relu().map_err(err_msg)?;
        let x = avg_pool3d_2(&x)?;
        let x = self.unit5.forward(&x)?.relu().map_err(err_msg)?;
        // Permute [D=6, C=128, H=6, W=6] back to PyTorch [C, D, H, W] before flattening.
        let feat = x
            .transpose(0, 1)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape((1, 27648)))
            .map_err(err_msg)?;
        let pose_logits = self.pose_out.forward(&feat)?;
        let pose_probs = softmax(&pose_logits, 1).map_err(err_msg)?;
        let p = pose_probs
            .squeeze(0)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(err_msg)?;
        let aff = self
            .affinity_out
            .forward(&feat)?
            .squeeze(0)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(err_msg)?;
        Ok((p[1], aff[0]))
    }
}

pub struct GninaScorer {
    dense_1_3: DenseModel,
    dense_1_3_kd: DenseModel,
    default2018_kd: Default2018Model,
}

static GLOBAL_SCORER: OnceLock<Result<GninaScorer, String>> = OnceLock::new();

impl GninaScorer {
    pub fn global() -> Result<&'static GninaScorer, String> {
        match GLOBAL_SCORER.get_or_init(Self::load_embedded) {
            Ok(s) => Ok(s),
            Err(e) => Err(e.clone()),
        }
    }

    fn load_embedded() -> Result<Self, String> {
        let tensors = load_buffer(GNINA_WEIGHTS, &Device::Cpu).map_err(err_msg)?;
        Ok(Self {
            dense_1_3: DenseModel::load(&tensors, "dense_1.3")?,
            dense_1_3_kd: DenseModel::load(&tensors, "dense_1.3_PT_KD_3")?,
            default2018_kd: Default2018Model::load(&tensors, "crossdock_default2018_KD_4")?,
        })
    }

    /// Score a single docked pose (`coords` in `lig.atoms[..lig.n_ligand]` order).
    pub fn score_pose(
        &self,
        rec: &Receptor,
        lig: &Ligand,
        coords: &[Vec3],
    ) -> Result<GninaScore, String> {
        let grid = voxelize_complex(rec, lig, coords)?;
        let (p1, a1) = self.dense_1_3.forward(&grid)?;
        let (p2, a2) = self.dense_1_3_kd.forward(&grid)?;
        let (p3, a3) = self.default2018_kd.forward(&grid)?;
        let cnn_score = (p1 + p2 + p3) / 3.0;
        let cnn_affinity = (a1 + a2 + a3) / 3.0;
        Ok(GninaScore {
            cnn_score,
            cnn_affinity,
            cnn_vs: cnn_score * cnn_affinity,
        })
    }
}

/// Rescore docked poses in parallel using the GNINA 1.3 default 3-model ensemble.
/// Returns `(original_pose_index, GninaScore)` sorted by `cnn_score` descending.
pub fn rescore_poses(
    rec: &Receptor,
    lig: &Ligand,
    poses: &[Pose],
) -> Result<Vec<(usize, GninaScore)>, String> {
    let scorer = GninaScorer::global()?;
    let mut scored: Vec<(usize, GninaScore)> = poses
        .par_iter()
        .enumerate()
        .map(|(i, p)| scorer.score_pose(rec, lig, &p.coords).map(|s| (i, s)))
        .collect::<Result<Vec<_>, _>>()?;
    scored.sort_by(|a, b| b.1.cnn_score.total_cmp(&a.1.cnn_score));
    Ok(scored)
}

/// Check if any ligand polar atom (N/O/S) is within coordination distance (1.9–2.6 A)
/// of a receptor metal ion.
fn has_metal_coord(rec: &Receptor, lig: &Ligand, coords: &[[f64; 3]]) -> bool {
    use crate::dock::atom::{
        AD_CA, AD_FE, AD_MG, AD_MN, AD_N, AD_NA, AD_NONE, AD_O, AD_OA, AD_S, AD_SA, AD_ZN,
    };
    const MIN_D2: f64 = 1.9 * 1.9;
    const MAX_D2: f64 = 2.6 * 2.6;

    let is_metal = |ad: u8| matches!(ad, AD_ZN | AD_MG | AD_FE | AD_MN | AD_CA | AD_NONE);
    let is_polar = |ad: u8| matches!(ad, AD_N | AD_NA | AD_O | AD_OA | AD_S | AD_SA);

    for ra in &rec.atoms {
        if !is_metal(ra.ad) {
            continue;
        }
        for (li, la) in lig.atoms.iter().enumerate() {
            if !is_polar(la.ad) {
                continue;
            }
            let d2 = crate::dock::math::dist_sqr(ra.coords, coords[li]);
            if (MIN_D2..=MAX_D2).contains(&d2) {
                return true;
            }
        }
    }
    false
}

/// Consensus rescoring combining GNINA 1.3 CNN pose score & affinity with Z-score
/// normalized physical Vina affinity, size-aware weighting, metal-coordination
/// protection, and PoseBusters clash-free prioritization.
/// Returns `(original_pose_index, GninaScore, consensus_score)` sorted descending.
pub fn rescore_poses_consensus(
    rec: &Receptor,
    lig: &Ligand,
    poses: &[Pose],
) -> Result<Vec<(usize, GninaScore, f64)>, String> {
    if poses.is_empty() {
        return Ok(Vec::new());
    }
    let cnn_scored = rescore_poses(rec, lig, poses)?;

    let n = poses.len() as f64;
    let mean_neg_aff = poses.iter().map(|p| -p.affinity).sum::<f64>() / n;
    let std_phys = (poses
        .iter()
        .map(|p| {
            let d = -p.affinity - mean_neg_aff;
            d * d
        })
        .sum::<f64>()
        / n)
        .sqrt();

    let mean_cnn_aff = cnn_scored
        .iter()
        .map(|(_, gs)| gs.cnn_affinity as f64)
        .sum::<f64>()
        / n;
    let std_cnn_aff = (cnn_scored
        .iter()
        .map(|(_, gs)| {
            let d = gs.cnn_affinity as f64 - mean_cnn_aff;
            d * d
        })
        .sum::<f64>()
        / n)
        .sqrt();

    let n_heavy_lig = lig.atoms[..lig.n_ligand]
        .iter()
        .filter(|a| !a.is_hydrogen())
        .count();

    let mut out: Vec<(usize, GninaScore, f64)> = cnn_scored
        .into_iter()
        .map(|(idx, gs)| {
            let norm_phys = if std_phys > 1e-6 {
                let z = (-poses[idx].affinity - mean_neg_aff) / std_phys;
                1.0 / (1.0 + (-z).exp())
            } else {
                0.5
            };
            let norm_cnn_aff = if std_cnn_aff > 1e-6 {
                let z = (gs.cnn_affinity as f64 - mean_cnn_aff) / std_cnn_aff;
                1.0 / (1.0 + (-z).exp())
            } else {
                0.5
            };
            let (w_cnn, w_phys, w_aff) =
                if has_metal_coord(rec, lig, &poses[idx].coords) && gs.cnn_score >= 0.25 {
                    (0.55, 0.45, 0.0)
                } else if n_heavy_lig <= 14 {
                    (0.48, 0.42, 0.10)
                } else if n_heavy_lig <= 16 {
                    (0.60, 0.30, 0.10)
                } else {
                    (0.75, 0.15, 0.10)
                };
            let pb_penalty = if super::is_pb_clash_free(rec, lig, &poses[idx].coords) {
                0.0
            } else {
                -10.0
            };
            let consensus = w_cnn * (gs.cnn_score as f64)
                + w_phys * norm_phys
                + w_aff * norm_cnn_aff
                + pb_penalty;
            (idx, gs, consensus)
        })
        .collect();

    out.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok(out)
}

fn gnina_xs_radius(ad: u8) -> f32 {
    match ad {
        AD_C | AD_A | AD_CG0..=AD_CG3 => 1.90,
        AD_N | AD_NA => 1.80,
        AD_O | AD_OA => 1.70,
        AD_S | AD_SA => 2.00,
        AD_P => 2.10,
        AD_F => 1.50,
        AD_CL => 1.80,
        AD_BR => 2.00,
        AD_I => 2.20,
        AD_MG | AD_MN | AD_ZN | AD_CA | AD_FE | AD_NONE => 1.20,
        AD_SI => 2.10,
        AD_AT => 2.20,
        _ => 1.90,
    }
}

fn receptor_channel(ad: u8, xs: u8) -> Option<usize> {
    if ad == AD_H || ad == AD_HD || ad_is_glue_dummy(ad) {
        return None;
    }
    match ad {
        AD_C | AD_CG0..=AD_CG3 => Some(if xs == XS_C_P { 1 } else { 0 }),
        AD_A => Some(if xs == XS_C_P { 3 } else { 2 }),
        AD_BR | AD_I | AD_CL | AD_F => Some(4),
        AD_N | AD_NA => Some(match xs {
            XS_N_D | XS_N_DA => 6,
            _ => 5,
        }),
        AD_O | AD_OA => Some(match xs {
            XS_O_D | XS_O_DA => 8,
            _ => 7,
        }),
        AD_S | AD_SA => Some(9),
        AD_P => Some(10),
        AD_CA => Some(11),
        AD_ZN => Some(12),
        AD_MG | AD_MN | AD_FE | AD_NONE => Some(13),
        _ => None,
    }
}

fn ligand_channel(ad: u8, xs: u8) -> Option<usize> {
    if ad == AD_H || ad == AD_HD || ad_is_glue_dummy(ad) {
        return None;
    }
    let ch = match ad {
        AD_C | AD_CG0..=AD_CG3 => {
            if xs == XS_C_P {
                15
            } else {
                14
            }
        }
        AD_A => {
            if xs == XS_C_P {
                17
            } else {
                16
            }
        }
        AD_BR | AD_I => 18,
        AD_CL => 19,
        AD_F => 20,
        AD_N | AD_NA => match xs {
            XS_N_D | XS_N_DA => 22,
            _ => 21,
        },
        AD_O | AD_OA => match xs {
            XS_O_D | XS_O_DA => 24,
            _ => 23,
        },
        AD_S | AD_SA => 25,
        AD_P => 26,
        AD_MG | AD_MN | AD_ZN | AD_CA | AD_FE | AD_NONE => 27,
        _ => return None,
    };
    Some(ch)
}

#[inline]
fn splat_atom(buf: &mut [f32], ch: usize, pos: [f32; 3], origin: [f32; 3], r: f32) {
    let cutoff = 1.5 * r;
    let cutoff2 = cutoff * cutoff;
    let r2_inv = 1.0 / (r * r);
    let r_inv = 1.0 / r;

    let range = |c: f32, o: f32| -> (usize, usize) {
        let lo = ((c - o - cutoff) / GRID_RES).floor() as isize;
        let hi = ((c - o + cutoff) / GRID_RES).ceil() as isize;
        if hi < 0 || lo >= GRID_DIM as isize {
            return (1, 0);
        }
        (lo.max(0) as usize, hi.min(GRID_DIM as isize - 1) as usize)
    };
    let (ix0, ix1) = range(pos[0], origin[0]);
    let (iy0, iy1) = range(pos[1], origin[1]);
    let (iz0, iz1) = range(pos[2], origin[2]);
    if ix0 > ix1 || iy0 > iy1 || iz0 > iz1 {
        return;
    }

    // Store directly in [D=X, C, H=Y, W=Z] layout so Conv3dK3 avoids an initial transpose.
    for ix in ix0..=ix1 {
        let dx = origin[0] + ix as f32 * GRID_RES - pos[0];
        let dx2 = dx * dx;
        let x_off = (ix * NUM_CHANNELS + ch) * GRID_DIM * GRID_DIM;
        for iy in iy0..=iy1 {
            let dy = origin[1] + iy as f32 * GRID_RES - pos[1];
            let dxy2 = dx2 + dy * dy;
            if dxy2 > cutoff2 {
                continue;
            }
            let y_off = x_off + iy * GRID_DIM;
            for iz in iz0..=iz1 {
                let dz = origin[2] + iz as f32 * GRID_RES - pos[2];
                let d2 = dxy2 + dz * dz;
                if d2 > cutoff2 {
                    continue;
                }
                let val = if d2 <= r * r {
                    (-2.0 * d2 * r2_inv).exp()
                } else {
                    let dr = d2.sqrt() * r_inv;
                    (((4.0 * dr - 12.0) * dr + 9.0) / E2).max(0.0)
                };
                buf[y_off + iz] += val;
            }
        }
    }
}

/// Build the `[48, 28, 48, 48]` (`[D, C, H, W]`) 28-channel Gaussian density grid.
fn voxelize_complex(rec: &Receptor, lig: &Ligand, coords: &[Vec3]) -> Result<Tensor, String> {
    if coords.len() < lig.n_ligand {
        return Err(format!(
            "ligand coords length {} < lig.n_ligand {}",
            coords.len(),
            lig.n_ligand
        ));
    }

    let mut center = [0.0_f64; 3];
    let mut n_heavy = 0usize;
    for (i, a) in lig.atoms[..lig.n_ligand].iter().enumerate() {
        if a.ad != AD_H && a.ad != AD_HD && !ad_is_glue_dummy(a.ad) {
            center[0] += coords[i][0];
            center[1] += coords[i][1];
            center[2] += coords[i][2];
            n_heavy += 1;
        }
    }
    if n_heavy == 0 {
        return Err("ligand has no heavy atoms".into());
    }
    let inv = 1.0 / n_heavy as f64;
    let origin = [
        (center[0] * inv) as f32 - GRID_HALF,
        (center[1] * inv) as f32 - GRID_HALF,
        (center[2] * inv) as f32 - GRID_HALF,
    ];

    let mut buf = vec![0.0_f32; GRID_DIM * NUM_CHANNELS * GRID_DIM * GRID_DIM];

    for a in &rec.atoms {
        let Some(ch) = receptor_channel(a.ad, a.xs) else {
            continue;
        };
        let pos = [a.coords[0] as f32, a.coords[1] as f32, a.coords[2] as f32];
        splat_atom(&mut buf, ch, pos, origin, gnina_xs_radius(a.ad));
    }

    for (i, a) in lig.atoms[..lig.n_ligand].iter().enumerate() {
        let xs = lig.xs.get(i).copied().unwrap_or(a.xs);
        let Some(ch) = ligand_channel(a.ad, xs) else {
            continue;
        };
        let pos = [
            coords[i][0] as f32,
            coords[i][1] as f32,
            coords[i][2] as f32,
        ];
        splat_atom(&mut buf, ch, pos, origin, gnina_xs_radius(a.ad));
    }

    Tensor::from_vec(
        buf,
        (GRID_DIM, NUM_CHANNELS, GRID_DIM, GRID_DIM),
        &Device::Cpu,
    )
    .map_err(err_msg)
}
