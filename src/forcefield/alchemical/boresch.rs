//! Boresch 6-DOF orientational/positional restraints and analytical standard-state
//! correction for Absolute Binding Free Energy (ABFE) calculations:
//! Boresch, Tettinger, Leitgeb, Karplus (*J. Phys. Chem. B* 2003, 107, 9535–9551, Eq. 32).

use std::f64::consts::PI;

use lin_alg::f32::Vec3;

use super::{AlchemicalError, KB_KCAL_MOL_K};
use crate::engine::md_core::barostat::SimBox;

/// Standard-state volume V° = 1660.539067 Å³ corresponding to 1 M concentration.
pub const V0_ANGSTROM3: f64 = 1660.539067;

/// Six anchor atom indices defining the Boresch virtual bond:
/// receptor `r3 - r2 - r1` and ligand `l1 - l2 - l3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoreschAnchors {
    pub r1: usize,
    pub r2: usize,
    pub r3: usize,
    pub l1: usize,
    pub l2: usize,
    pub l3: usize,
}

impl BoreschAnchors {
    pub fn as_array(&self) -> [usize; 6] {
        [self.r1, self.r2, self.r3, self.l1, self.l2, self.l3]
    }
}

/// Harmonic Boresch 6-DOF restraint (1 distance, 2 angles, 3 dihedrals).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoreschRestraint {
    pub anchors: BoreschAnchors,
    /// Equilibrium distance |r1 - l1| in Å.
    pub r0: f64,
    /// Equilibrium angle ∠(r2, r1, l1) in radians.
    pub theta_a0: f64,
    /// Equilibrium angle ∠(r1, l1, l2) in radians.
    pub theta_b0: f64,
    /// Equilibrium dihedral (r3, r2, r1, l1) in radians.
    pub phi_a0: f64,
    /// Equilibrium dihedral (r2, r1, l1, l2) in radians.
    pub phi_b0: f64,
    /// Equilibrium dihedral (r1, l1, l2, l3) in radians.
    pub phi_c0: f64,
    /// Distance force constant K_r in kcal/(mol·Å²).
    pub k_r: f64,
    /// Angle force constant K_θA in kcal/(mol·rad²).
    pub k_theta_a: f64,
    /// Angle force constant K_θB in kcal/(mol·rad²).
    pub k_theta_b: f64,
    /// Dihedral force constant K_φA in kcal/(mol·rad²).
    pub k_phi_a: f64,
    /// Dihedral force constant K_φB in kcal/(mol·rad²).
    pub k_phi_b: f64,
    /// Dihedral force constant K_φC in kcal/(mol·rad²).
    pub k_phi_c: f64,
}

#[derive(Clone, Copy)]
struct V3([f64; 3]);

impl V3 {
    fn from_f32(v: Vec3) -> Self {
        Self([v.x as f64, v.y as f64, v.z as f64])
    }
    fn to_f32(self) -> Vec3 {
        Vec3::new(self.0[0] as f32, self.0[1] as f32, self.0[2] as f32)
    }
    fn sub(self, o: Self) -> Self {
        Self([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
    fn add(self, o: Self) -> Self {
        Self([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
    fn scale(self, s: f64) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
    fn dot(self, o: Self) -> f64 {
        self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2]
    }
    fn cross(self, o: Self) -> Self {
        Self([
            self.0[1] * o.0[2] - self.0[2] * o.0[1],
            self.0[2] * o.0[0] - self.0[0] * o.0[2],
            self.0[0] * o.0[1] - self.0[1] * o.0[0],
        ])
    }
    fn norm2(self) -> f64 {
        self.dot(self)
    }
    fn norm(self) -> f64 {
        self.norm2().sqrt()
    }
}

fn min_image_v3(a: V3, b: V3, cell: &SimBox) -> V3 {
    let diff = cell.min_image(a.sub(b).to_f32());
    V3::from_f32(diff)
}

fn wrap_pi(d: f64) -> f64 {
    (d + PI).rem_euclid(2.0 * PI) - PI
}

fn measure_angle(p0: V3, p1: V3, p2: V3, cell: &SimBox) -> f64 {
    let u = min_image_v3(p0, p1, cell);
    let v = min_image_v3(p2, p1, cell);
    let nu = u.norm();
    let nv = v.norm();
    if nu < 1e-12 || nv < 1e-12 {
        return 0.0;
    }
    (u.dot(v) / (nu * nv)).clamp(-1.0, 1.0).acos()
}

fn measure_dihedral(pi: V3, pj: V3, pk: V3, pl: V3, cell: &SimBox) -> f64 {
    let f = min_image_v3(pi, pj, cell);
    let g = min_image_v3(pj, pk, cell);
    let h = min_image_v3(pl, pk, cell);
    let a = f.cross(g);
    let b = h.cross(g);
    let na = a.norm();
    let nb = b.norm();
    let ng = g.norm();
    if na < 1e-12 || nb < 1e-12 || ng < 1e-12 {
        return 0.0;
    }
    let cos_phi = a.dot(b) / (na * nb);
    let sin_phi = b.cross(a).dot(g) / (na * nb * ng);
    sin_phi.atan2(cos_phi)
}

impl BoreschRestraint {
    /// Measure equilibrium internal coordinates from `positions` and build a harmonic
    /// Boresch restraint with distance constant `k_r` (kcal/(mol·Å²)) and angular/dihedral
    /// constant `k_ang` (kcal/(mol·rad²)).
    pub fn from_positions(
        anchors: BoreschAnchors,
        positions: &[Vec3],
        cell: &SimBox,
        k_r: f64,
        k_ang: f64,
    ) -> Result<Self, AlchemicalError> {
        let n = positions.len();
        for idx in anchors.as_array() {
            if idx >= n {
                return Err(AlchemicalError::InvalidMoleculeIndex {
                    mol_idx: idx,
                    mol_count: n,
                });
            }
        }
        let r1 = V3::from_f32(positions[anchors.r1]);
        let r2 = V3::from_f32(positions[anchors.r2]);
        let r3 = V3::from_f32(positions[anchors.r3]);
        let l1 = V3::from_f32(positions[anchors.l1]);
        let l2 = V3::from_f32(positions[anchors.l2]);
        let l3 = V3::from_f32(positions[anchors.l3]);

        let r0 = min_image_v3(l1, r1, cell).norm();
        let theta_a0 = measure_angle(r2, r1, l1, cell);
        let theta_b0 = measure_angle(r1, l1, l2, cell);
        if theta_a0.sin() < 0.25 || theta_b0.sin() < 0.25 || r0 < 0.5 {
            return Err(AlchemicalError::InvalidFreeEnergy(r0));
        }

        let phi_a0 = measure_dihedral(r3, r2, r1, l1, cell);
        let phi_b0 = measure_dihedral(r2, r1, l1, l2, cell);
        let phi_c0 = measure_dihedral(r1, l1, l2, l3, cell);

        Ok(Self {
            anchors,
            r0,
            theta_a0,
            theta_b0,
            phi_a0,
            phi_b0,
            phi_c0,
            k_r,
            k_theta_a: k_ang,
            k_theta_b: k_ang,
            k_phi_a: k_ang,
            k_phi_b: k_ang,
            k_phi_c: k_ang,
        })
    }

    /// Automatically select 3 receptor + 3 ligand heavy-atom anchors avoiding collinearity
    /// (`sin(θ_A) >= 0.5`, `sin(θ_B) >= 0.5`, internal angles in `[40°, 140°]`, `r0 in [3, 12] Å`).
    pub fn auto_select(
        rec_heavy: &[(usize, Vec3)],
        lig_heavy: &[(usize, Vec3)],
        cell: &SimBox,
    ) -> Result<Self, AlchemicalError> {
        if rec_heavy.len() < 3 || lig_heavy.len() < 3 {
            return Err(AlchemicalError::NotEnoughWindows(0));
        }
        let min_ang = 40.0_f64.to_radians();
        let max_ang = 140.0_f64.to_radians();

        let mut best: Option<(f64, BoreschAnchors)> = None;
        // Build candidate triplets from first ~24 local heavy atoms near the interface.
        for &(r1_i, r1_p) in rec_heavy.iter().take(60) {
            let pr1 = V3::from_f32(r1_p);
            for &(l1_i, l1_p) in lig_heavy.iter().take(40) {
                let pl1 = V3::from_f32(l1_p);
                let r0 = min_image_v3(pl1, pr1, cell).norm();
                if !(3.0..=12.0).contains(&r0) {
                    continue;
                }
                // Pick r2, r3 near r1.
                let mut rec_nbrs: Vec<(f64, usize, V3)> = rec_heavy
                    .iter()
                    .filter(|&&(i, _)| i != r1_i)
                    .map(|&(i, p)| {
                        let pv = V3::from_f32(p);
                        (min_image_v3(pv, pr1, cell).norm(), i, pv)
                    })
                    .filter(|(d, _, _)| *d >= 1.3 && *d <= 6.0)
                    .collect();
                rec_nbrs.sort_by(|a, b| a.0.total_cmp(&b.0));

                let mut lig_nbrs: Vec<(f64, usize, V3)> = lig_heavy
                    .iter()
                    .filter(|&&(i, _)| i != l1_i)
                    .map(|&(i, p)| {
                        let pv = V3::from_f32(p);
                        (min_image_v3(pv, pl1, cell).norm(), i, pv)
                    })
                    .filter(|(d, _, _)| *d >= 1.3 && *d <= 6.0)
                    .collect();
                lig_nbrs.sort_by(|a, b| a.0.total_cmp(&b.0));

                for &(_, r2_i, pr2) in rec_nbrs.iter().take(6) {
                    let ta = measure_angle(pr2, pr1, pl1, cell);
                    if ta.sin() < 0.5 {
                        continue;
                    }
                    for &(_, r3_i, pr3) in rec_nbrs.iter().take(6) {
                        if r3_i == r2_i || min_image_v3(pr3, pr2, cell).norm() < 1.3 {
                            continue;
                        }
                        let tr = measure_angle(pr3, pr2, pr1, cell);
                        if tr < min_ang || tr > max_ang {
                            continue;
                        }
                        for &(_, l2_i, pl2) in lig_nbrs.iter().take(6) {
                            let tb = measure_angle(pr1, pl1, pl2, cell);
                            if tb.sin() < 0.5 {
                                continue;
                            }
                            for &(_, l3_i, pl3) in lig_nbrs.iter().take(6) {
                                if l3_i == l2_i || min_image_v3(pl3, pl2, cell).norm() < 1.3 {
                                    continue;
                                }
                                let tl = measure_angle(pl1, pl2, pl3, cell);
                                if tl < min_ang || tl > max_ang {
                                    continue;
                                }
                                let score = ta.sin() * tb.sin() - 0.02 * (r0 - 6.0).abs();
                                if best.as_ref().is_none_or(|b| score > b.0) {
                                    best = Some((
                                        score,
                                        BoreschAnchors {
                                            r1: r1_i,
                                            r2: r2_i,
                                            r3: r3_i,
                                            l1: l1_i,
                                            l2: l2_i,
                                            l3: l3_i,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        let (_, anchors) = best.ok_or(AlchemicalError::MissingDhDl)?;
        // Build temporary dense position vector indexed up to max anchor index.
        let max_idx = anchors.as_array().into_iter().max().unwrap_or(0);
        let mut pos = vec![Vec3::new_zero(); max_idx + 1];
        for &(i, p) in rec_heavy.iter().chain(lig_heavy.iter()) {
            if i <= max_idx {
                pos[i] = p;
            }
        }
        Self::from_positions(anchors, &pos, cell, 10.0, 10.0)
    }

    /// Evaluate unscaled harmonic restraint potential `V_restr(x)` (kcal/mol) and exact
    /// Cartesian forces `-∇V_restr` on the 6 anchor atoms.
    pub fn energy_and_forces(
        &self,
        positions: &[Vec3],
        cell: &SimBox,
    ) -> (f64, [(usize, Vec3); 6]) {
        let a = self.anchors;
        let pr1 = V3::from_f32(positions[a.r1]);
        let pr2 = V3::from_f32(positions[a.r2]);
        let pr3 = V3::from_f32(positions[a.r3]);
        let pl1 = V3::from_f32(positions[a.l1]);
        let pl2 = V3::from_f32(positions[a.l2]);
        let pl3 = V3::from_f32(positions[a.l3]);

        let mut f_r1 = V3([0.0; 3]);
        let mut f_r2 = V3([0.0; 3]);
        let mut f_r3 = V3([0.0; 3]);
        let mut f_l1 = V3([0.0; 3]);
        let mut f_l2 = V3([0.0; 3]);
        let mut f_l3 = V3([0.0; 3]);
        let mut energy = 0.0;

        // 1. Distance r = |l1 - r1|
        let dr_vec = min_image_v3(pl1, pr1, cell);
        let r = dr_vec.norm();
        if r > 1e-10 {
            let delta = r - self.r0;
            energy += 0.5 * self.k_r * delta * delta;
            let f_mag = -self.k_r * delta / r;
            let f_vec = dr_vec.scale(f_mag);
            f_l1 = f_l1.add(f_vec);
            f_r1 = f_r1.sub(f_vec);
        }

        // Helper: harmonic angle potential V = 0.5 * k * (theta - theta0)^2
        let accum_angle = |pa: V3,
                           pb: V3,
                           pc: V3,
                           theta0: f64,
                           k_th: f64,
                           fa: &mut V3,
                           fb: &mut V3,
                           fc: &mut V3|
         -> f64 {
            let u = min_image_v3(pa, pb, cell);
            let v = min_image_v3(pc, pb, cell);
            let nu2 = u.norm2();
            let nv2 = v.norm2();
            let nu = nu2.sqrt();
            let nv = nv2.sqrt();
            if nu < 1e-10 || nv < 1e-10 {
                return 0.0;
            }
            let cos_t = (u.dot(v) / (nu * nv)).clamp(-1.0 + 1e-12, 1.0 - 1e-12);
            let theta = cos_t.acos();
            let sin_t = theta.sin().max(1e-10);
            let dt = theta - theta0;
            let e = 0.5 * k_th * dt * dt;
            // dV/d(cos_t) = -k_th * dt / sin_t
            let dv_dcos = -k_th * dt / sin_t;
            // cos_t = (u·v)/(nu*nv) => d(cos_t)/du = (v/(nu*nv) - cos_t * u / nu^2)
            let grad_a = v
                .scale(1.0 / (nu * nv))
                .sub(u.scale(cos_t / nu2))
                .scale(dv_dcos);
            let grad_c = u
                .scale(1.0 / (nu * nv))
                .sub(v.scale(cos_t / nv2))
                .scale(dv_dcos);
            *fa = fa.sub(grad_a);
            *fc = fc.sub(grad_c);
            *fb = fb.add(grad_a).add(grad_c);
            e
        };

        // 2. Angles θ_A = ∠(r2, r1, l1) and θ_B = ∠(r1, l1, l2)
        energy += accum_angle(
            pr2,
            pr1,
            pl1,
            self.theta_a0,
            self.k_theta_a,
            &mut f_r2,
            &mut f_r1,
            &mut f_l1,
        );
        energy += accum_angle(
            pr1,
            pl1,
            pl2,
            self.theta_b0,
            self.k_theta_b,
            &mut f_r1,
            &mut f_l1,
            &mut f_l2,
        );

        // Helper: harmonic dihedral potential V = 0.5 * k * wrap(phi - phi0)^2
        // using Blondel & Karplus (1996) Cartesian gradients.
        let accum_dihedral = |pi: V3,
                              pj: V3,
                              pk: V3,
                              pl: V3,
                              phi0: f64,
                              k_phi: f64,
                              fi: &mut V3,
                              fj: &mut V3,
                              fk: &mut V3,
                              fl: &mut V3|
         -> f64 {
            let f = min_image_v3(pi, pj, cell);
            let g = min_image_v3(pj, pk, cell);
            let h = min_image_v3(pl, pk, cell);
            let a_vec = f.cross(g);
            let b_vec = h.cross(g);
            let na2 = a_vec.norm2();
            let nb2 = b_vec.norm2();
            let ng2 = g.norm2();
            let na = na2.sqrt();
            let nb = nb2.sqrt();
            let ng = ng2.sqrt();
            if na < 1e-10 || nb < 1e-10 || ng < 1e-10 {
                return 0.0;
            }
            let cos_phi = a_vec.dot(b_vec) / (na * nb);
            let sin_phi = b_vec.cross(a_vec).dot(g) / (na * nb * ng);
            let phi = sin_phi.atan2(cos_phi);
            let dphi = wrap_pi(phi - phi0);
            let e = 0.5 * k_phi * dphi * dphi;

            let dv_dphi = k_phi * dphi;
            let dphi_dri = a_vec.scale(-ng / na2);
            let dphi_drl = b_vec.scale(ng / nb2);
            let fg_g2 = f.dot(g) / ng2;
            let hg_g2 = h.dot(g) / ng2;
            let dphi_drj = dphi_dri.scale(-fg_g2 - 1.0).sub(dphi_drl.scale(hg_g2));
            let dphi_drk = dphi_dri.add(dphi_drj).add(dphi_drl).scale(-1.0);

            *fi = fi.sub(dphi_dri.scale(dv_dphi));
            *fj = fj.sub(dphi_drj.scale(dv_dphi));
            *fk = fk.sub(dphi_drk.scale(dv_dphi));
            *fl = fl.sub(dphi_drl.scale(dv_dphi));
            e
        };

        // 3. Dihedrals φ_A, φ_B, φ_C
        energy += accum_dihedral(
            pr3,
            pr2,
            pr1,
            pl1,
            self.phi_a0,
            self.k_phi_a,
            &mut f_r3,
            &mut f_r2,
            &mut f_r1,
            &mut f_l1,
        );
        energy += accum_dihedral(
            pr2,
            pr1,
            pl1,
            pl2,
            self.phi_b0,
            self.k_phi_b,
            &mut f_r2,
            &mut f_r1,
            &mut f_l1,
            &mut f_l2,
        );
        energy += accum_dihedral(
            pr1,
            pl1,
            pl2,
            pl3,
            self.phi_c0,
            self.k_phi_c,
            &mut f_r1,
            &mut f_l1,
            &mut f_l2,
            &mut f_l3,
        );

        (
            energy,
            [
                (a.r1, f_r1.to_f32()),
                (a.r2, f_r2.to_f32()),
                (a.r3, f_r3.to_f32()),
                (a.l1, f_l1.to_f32()),
                (a.l2, f_l2.to_f32()),
                (a.l3, f_l3.to_f32()),
            ],
        )
    }

    /// Analytical standard-state free-energy correction for releasing the Boresch restraints
    /// from the decoupled ligand to 1 M standard state (Boresch et al. 2003, Eq. 32), in kcal/mol:
    ///
    /// `ΔG_restr^off = -k_B T ln [ (8 π² V°) / (r0² sin θ_A0 sin θ_B0) * sqrt(K_r K_θA K_θB K_φA K_φB K_φC) / (2 π k_B T)^3 ]`
    pub fn analytical_correction_off(&self, temp_k: f64) -> Result<f64, AlchemicalError> {
        if !temp_k.is_finite() || temp_k <= 0.0 {
            return Err(AlchemicalError::InvalidTemperature(temp_k));
        }
        let kbt = KB_KCAL_MOL_K * temp_k;
        let sin_a = self.theta_a0.sin();
        let sin_b = self.theta_b0.sin();
        let k_prod =
            self.k_r * self.k_theta_a * self.k_theta_b * self.k_phi_a * self.k_phi_b * self.k_phi_c;
        if self.r0 <= 0.0 || sin_a <= 0.0 || sin_b <= 0.0 || k_prod <= 0.0 {
            return Err(AlchemicalError::InvalidFreeEnergy(self.r0));
        }
        let prefactor = (8.0 * PI * PI * V0_ANGSTROM3) / (self.r0 * self.r0 * sin_a * sin_b);
        let spring_term = k_prod.sqrt() / (2.0 * PI * kbt).powi(3);
        Ok(-kbt * (prefactor * spring_term).ln())
    }
}
