//! Movable model: ligand + flexible receptor residues. Torsion trees, conformation,
//! forward kinematics, analytic gradient and pair lists
//! (ports of `tree.h`, `conf.h`, and the ligand/flex parts of `model.cpp`).

use std::collections::{HashMap, HashSet};

use super::atom::*;
use super::math::*;
use super::pdbqt::{PNode, PTree, ParseError, Receptor, err, parse_flex_trees, parse_ligand_tree};
use super::scoring::{AtomKey, Kernel, ModelPre, ScoringKind, curl};

/// Conformation: ligand root position + orientation, then one angle per torsion
/// (ligand torsions first, then each flexible residue's torsions).
#[derive(Clone, Debug)]
pub struct Conf {
    pub pos: Vec3,
    pub q: Quat,
    pub tors: Vec<f64>,
}

impl Conf {
    pub fn randomize<R: rand::Rng>(&mut self, c1: Vec3, c2: Vec3, rng: &mut R) {
        self.pos = random_in_box(c1, c2, rng);
        self.q = random_orientation(rng);
        for t in &mut self.tors {
            *t = random_fl(-PI, PI, rng);
        }
    }

    /// `conf::increment`: `p` is flattened [pos(3), rot(3), torsions].
    pub fn increment(&mut self, p: &[f64], factor: f64) {
        for k in 0..3 {
            self.pos[k] += factor * p[k];
        }
        self.q = quat_increment(self.q, [factor * p[3], factor * p[4], factor * p[5]]);
        for (i, t) in self.tors.iter_mut().enumerate() {
            *t += normalized_angle(factor * p[6 + i]);
            *t = normalized_angle(*t);
        }
    }

    pub fn num_floats(&self) -> usize {
        6 + self.tors.len()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// The ligand's rigid root (6 degrees of freedom).
    Rigid,
    /// First segment of a flexible residue: rotates about a fixed receptor axis.
    AxisRoot,
    /// Torsion about an axis carried by the parent frame.
    Child,
}

struct Frame {
    parent: Option<usize>,
    kind: Kind,
    origin0: Vec3,
    axis0: Vec3,
    atoms: Vec<usize>,
    tors_idx: Option<usize>,
}

/// Scratch state recomputed by [`Ligand::set`].
pub struct State {
    /// Movable atoms first, then the (static) inflex atoms.
    pub coords: Vec<Vec3>,
    origin: Vec<Vec3>,
    q: Vec<Quat>,
    rot: Vec<[[f64; 3]; 3]>,
    axis: Vec<Vec3>,
    pub grad: Vec<Vec3>,
}

/// Index-keyed pair lists, classified as Vina does.
#[derive(Default)]
pub struct Pairs {
    /// ligand–ligand (cap `v[0]`)
    pub lig: Vec<(usize, usize)>,
    /// ligand–flex
    pub inter: Vec<(usize, usize)>,
    /// flex–flex and flex–inflex
    pub other: Vec<(usize, usize)>,
    /// macrocycle glue (G–CG), evaluated with the max cutoff
    pub glue: Vec<(usize, usize)>,
}

pub struct Ligand {
    /// Movable atoms (ligand, then flex) at their input positions.
    pub atoms: Vec<Atom>,
    /// Static atoms of flexible residues' roots, kept for pairing with flex atoms.
    pub inflex: Vec<Atom>,
    pub n_ligand: usize,
    /// Per movable atom XS type (`>= XS_ALL` ⇒ not scored).
    pub xs: Vec<u8>,
    /// Keys for movable atoms then inflex atoms.
    pub keys: Vec<AtomKey>,
    frames: Vec<Frame>,
    local: Vec<Vec3>,
    frame_of: Vec<usize>,
    pub pairs: Pairs,
    pub num_tors_conf_indep: f64,
    pub torsdof: u32,
    /// Heavy (non-hydrogen) movable atoms, for RMSD.
    pub heavy: Vec<usize>,
    /// Variable heavy-atom ligand pairs with graph distance >= 3 and their
    /// minimum allowed PoseBusters distance `0.70 * (r_i + r_j)`.
    pub pb_intra_pairs: Vec<(usize, usize, f64)>,
    n_tors: usize,
}

#[derive(Clone, Copy)]
enum R {
    Mov(usize),
    Inf(usize),
}

struct Spec {
    parent: Option<usize>,
    kind: Kind,
    atoms: Vec<usize>,
    axis_from: Option<R>,
    origin: Option<R>,
}

/// Flatten one parsed tree into movable atoms / frames (shared by ligand and residues).
struct Flat {
    mov: Vec<Atom>,
    inflex: Vec<Atom>,
    specs: Vec<Spec>,
}

fn flatten_child(
    flat: &mut Flat,
    node: &PNode,
    from: R,
    to_serial: u32,
    parent: usize,
    kind: Kind,
    base_mov: usize,
    ser2ref: &mut HashMap<u32, R>,
) -> Result<(), ParseError> {
    let fi = flat.specs.len();
    let mut atoms = Vec::new();
    let mut origin = None;
    for (serial, a) in &node.atoms {
        if kind == Kind::AxisRoot && *serial == to_serial {
            // the origin atom of a residue's first segment sits on the axis: it is static
            flat.inflex.push(a.clone());
            let r = R::Inf(flat.inflex.len() - 1);
            ser2ref.insert(*serial, r);
            origin = Some(r);
        } else {
            flat.mov.push(a.clone());
            let idx = base_mov + flat.mov.len() - 1;
            atoms.push(idx);
            let r = R::Mov(idx);
            ser2ref.insert(*serial, r);
            if *serial == to_serial {
                origin = Some(r);
            }
        }
    }
    flat.specs.push(Spec {
        parent: Some(parent),
        kind,
        atoms,
        axis_from: Some(from),
        origin,
    });
    for c in &node.children {
        let Some(&f) = ser2ref.get(&c.from) else {
            return err(format!("branch atom {} not found", c.from));
        };
        flatten_child(flat, &c.node, f, c.to, fi, Kind::Child, base_mov, ser2ref)?;
    }
    Ok(())
}

fn rc(a: &Atom) -> Vec3 {
    a.coords
}

impl Ligand {
    pub fn from_pdbqt(text: &str) -> Result<Self, ParseError> {
        Self::build(parse_ligand_tree(text)?, &[], None)
    }

    /// Ligand plus flexible receptor residues. `rec` supplies neighbours for XS typing and is
    /// the rigid part of the receptor (without the flexible side chains).
    pub fn from_pdbqt_flex(
        text: &str,
        flex_text: &str,
        rec: &Receptor,
    ) -> Result<Self, ParseError> {
        let flex = parse_flex_trees(flex_text)?;
        Self::build(parse_ligand_tree(text)?, &flex, Some(rec))
    }

    /// From an already-built torsion tree (see [`super::gaff`]).
    pub fn from_tree(tree: PTree) -> Result<Self, ParseError> {
        Self::build(tree, &[], None)
    }

    /// From an already-built ligand tree plus automatically generated flexible side-chain trees.
    pub fn from_tree_with_flex(
        tree: PTree,
        flex: &[PTree],
        rec: &Receptor,
    ) -> Result<Self, ParseError> {
        Self::build(tree, flex, Some(rec))
    }

    fn build(lt: PTree, flex: &[PTree], rec: Option<&Receptor>) -> Result<Self, ParseError> {
        // ---- ligand
        let mut lig = Flat {
            mov: Vec::new(),
            inflex: Vec::new(),
            specs: Vec::new(),
        };
        let mut ser2ref: HashMap<u32, R> = HashMap::new();
        let mut root_atoms = Vec::new();
        for (serial, a) in &lt.root.atoms {
            lig.mov.push(a.clone());
            root_atoms.push(lig.mov.len() - 1);
            ser2ref.insert(*serial, R::Mov(lig.mov.len() - 1));
        }
        lig.specs.push(Spec {
            parent: None,
            kind: Kind::Rigid,
            atoms: root_atoms,
            axis_from: None,
            origin: None,
        });
        for c in &lt.root.children {
            let f = *ser2ref
                .get(&c.from)
                .ok_or_else(|| ParseError(format!("atom {} missing", c.from)))?;
            flatten_child(&mut lig, &c.node, f, c.to, 0, Kind::Child, 0, &mut ser2ref)?;
        }
        let n_ligand = lig.mov.len();

        // ---- flexible residues
        let mut fx = Flat {
            mov: Vec::new(),
            inflex: Vec::new(),
            specs: Vec::new(),
        };
        for res in flex {
            let mut s2r: HashMap<u32, R> = HashMap::new();
            for (serial, a) in &res.root.atoms {
                fx.inflex.push(a.clone());
                s2r.insert(*serial, R::Inf(fx.inflex.len() - 1));
            }
            for c in &res.root.children {
                let f = *s2r
                    .get(&c.from)
                    .ok_or_else(|| ParseError(format!("atom {} missing", c.from)))?;
                // frame parent is irrelevant for AxisRoot (no parent); use 0 as placeholder
                let at = fx.specs.len();
                flatten_child(
                    &mut fx,
                    &c.node,
                    f,
                    c.to,
                    0,
                    Kind::AxisRoot,
                    n_ligand,
                    &mut s2r,
                )?;
                fx.specs[at].parent = None;
            }
        }
        let n_flex = fx.mov.len();
        let n_mov = n_ligand + n_flex;

        // ---- assemble extended atom list: [ligand mov, flex mov, inflex]
        let mut atoms = lig.mov;
        atoms.extend(fx.mov);
        let mut inflex = fx.inflex;
        let n_inf = inflex.len();
        let ext = n_mov + n_inf;

        // ---- frames (built before bond perception so mobility can filter covalent bonds,
        // matching Vina's `assign_bonds(mobility)` — crucial for macrocycle glue atoms at r=0)
        let resolve = |r: R| -> usize {
            match r {
                R::Mov(i) => i,
                R::Inf(i) => n_mov + i,
            }
        };
        let n_lig_frames = lig.specs.len();
        let all_specs: Vec<Spec> = lig.specs.into_iter().chain(fx.specs.into_iter()).collect();
        let mut frames: Vec<Frame> = Vec::new();
        let mut tors = 0usize;
        let mut axis_pairs: Vec<(usize, usize)> = Vec::new(); // (axis_from, origin) ext indices
        for (fi, s) in all_specs.iter().enumerate() {
            let coords_of = |i: usize| -> Vec3 {
                if i < n_mov {
                    rc(&atoms[i])
                } else {
                    rc(&inflex[i - n_mov])
                }
            };
            let parent = if fi >= n_lig_frames && s.kind == Kind::AxisRoot {
                None
            } else {
                s.parent
            };
            let parent = parent.map(|p| {
                if fi >= n_lig_frames {
                    p + n_lig_frames
                } else {
                    p
                }
            });
            let (origin0, axis0, ap) = match s.kind {
                Kind::Rigid => {
                    let first = *s
                        .atoms
                        .first()
                        .ok_or_else(|| ParseError("empty ROOT".into()))?;
                    (coords_of(first), [0.0, 0.0, 1.0], (usize::MAX, usize::MAX))
                }
                _ => {
                    let a = resolve(s.axis_from.unwrap());
                    let b = resolve(
                        s.origin
                            .ok_or_else(|| ParseError("branch origin atom missing".into()))?,
                    );
                    let d = sub(coords_of(b), coords_of(a));
                    let n = norm(d);
                    if n < EPS {
                        return err("zero-length torsion axis");
                    }
                    (coords_of(b), scale(d, 1.0 / n), (a, b))
                }
            };
            if ap.0 != usize::MAX {
                axis_pairs.push(ap);
            }
            let tors_idx = if s.kind == Kind::Rigid {
                None
            } else {
                tors += 1;
                Some(tors - 1)
            };
            frames.push(Frame {
                parent,
                kind: s.kind,
                origin0,
                axis0,
                atoms: s.atoms.clone(),
                tors_idx,
            });
        }

        let mut frame_of = vec![usize::MAX; n_mov];
        for (fi, f) in frames.iter().enumerate() {
            for &i in &f.atoms {
                frame_of[i] = fi;
            }
        }
        let local: Vec<Vec3> = (0..n_mov)
            .map(|i| sub(rc(&atoms[i]), frames[frame_of[i]].origin0))
            .collect();

        // ---- mobility exemptions
        let mut fixed: HashSet<(usize, usize)> = HashSet::new();
        let mut rotatable: HashSet<(usize, usize)> = HashSet::new();
        let norm2 = |a: usize, b: usize| (a.min(b), a.max(b));
        for f in frames.iter() {
            if f.kind == Kind::Rigid {
                continue;
            }
            let (a, b) = axis_pairs[f.tors_idx.unwrap()];
            rotatable.insert(norm2(a, b));
            for &k in &f.atoms {
                fixed.insert(norm2(a, k));
                fixed.insert(norm2(b, k));
            }
            if let Some(p) = f.parent {
                for &k in &frames[p].atoms {
                    fixed.insert(norm2(b, k));
                }
            }
        }
        let frame_id = |i: usize| if i < n_mov { frame_of[i] } else { usize::MAX };
        let non_variable = |i: usize, j: usize| {
            frame_id(i) == frame_id(j)
                || fixed.contains(&norm2(i, j))
                || rotatable.contains(&norm2(i, j))
        };

        // ---- typing (using mobility-filtered covalent bonds)
        let mut lig_atoms: Vec<Atom> = atoms[..n_ligand].to_vec();
        let lig_bonds = assign_bonds_filtered(&lig_atoms, |i, j| non_variable(i, j));
        assign_xs_types(&mut lig_atoms, &lig_bonds);
        atoms[..n_ligand].clone_from_slice(&lig_atoms);

        let mut ext_bonds: Vec<Vec<usize>> = vec![Vec::new(); ext];
        for (i, b) in lig_bonds.iter().enumerate() {
            ext_bonds[i] = b.clone();
        }
        if n_flex + n_inf > 0 {
            let mut local_atoms: Vec<Atom> = atoms[n_ligand..].to_vec();
            local_atoms.extend(inflex.iter().cloned());
            let n_local = local_atoms.len();
            if let Some(r) = rec {
                local_atoms.extend(r.atoms.iter().cloned());
            }
            let map = |l: usize| {
                if l < n_flex {
                    n_ligand + l
                } else {
                    n_mov + (l - n_flex)
                }
            };
            let b = assign_bonds_filtered(&local_atoms, |l, m| {
                if l < n_local && m < n_local {
                    non_variable(map(l), map(m))
                } else {
                    true
                }
            });
            assign_xs_types_range(&mut local_atoms, &b, 0..n_local);
            for k in 0..n_flex {
                atoms[n_ligand + k] = local_atoms[k].clone();
            }
            for k in 0..n_inf {
                inflex[k] = local_atoms[n_flex + k].clone();
            }
            for l in 0..n_local {
                for &m in &b[l] {
                    if m < n_local {
                        ext_bonds[map(l)].push(map(m));
                    }
                }
            }
        }

        // ---- keys / types over extended indices
        let mut keys = Vec::with_capacity(ext);
        for a in atoms.iter().chain(inflex.iter()) {
            keys.push(AtomKey {
                ad: a.ad,
                xs: a.xs,
                charge: a.charge,
            });
        }
        let xs: Vec<u8> = atoms.iter().map(|a| a.xs).collect();

        // ---- pair lists
        let near = |i: usize| -> HashSet<usize> {
            let mut seen = HashSet::from([i]);
            let mut frontier = vec![i];
            for _ in 0..3 {
                let mut next = Vec::new();
                for &u in &frontier {
                    for &v in &ext_bonds[u] {
                        if seen.insert(v) {
                            next.push(v);
                        }
                    }
                }
                frontier = next;
            }
            seen
        };
        let ad_of = |i: usize| keys[i].ad;
        let closure_neighbors = |i: usize| -> [bool; 4] {
            let mut has = [false; 4];
            let mut nb = vec![i];
            nb.extend(ext_bonds[i].iter().copied());
            for j in nb {
                if ad_is_glue_carbon(ad_of(j)) {
                    has[(ad_of(j) - AD_CG0) as usize] = true;
                }
            }
            has
        };
        let is_closure_clash = |i: usize, j: usize| -> bool {
            let (t1, t2) = (ad_of(i), ad_of(j));
            for n in 0..4u8 {
                if (t1 == AD_CG0 + n && t2 == AD_G0 + n) || (t2 == AD_CG0 + n && t1 == AD_G0 + n) {
                    return false;
                }
            }
            // `bonded_to(i, 1)` includes i itself; the neighbour sets are the atoms within 1 bond.
            let hi = closure_neighbors(i);
            let mut nbj = vec![j];
            nbj.extend(ext_bonds[j].iter().copied());
            nbj.iter()
                .any(|&k| ad_is_glue_carbon(ad_of(k)) && hi[(ad_of(k) - AD_CG0) as usize])
        };
        let is_glue_pair = |i: usize, j: usize| -> bool {
            let (t1, t2) = (ad_of(i), ad_of(j));
            (0..4u8).any(|n| {
                (t1 == AD_CG0 + n && t2 == AD_G0 + n) || (t2 == AD_CG0 + n && t1 == AD_G0 + n)
            })
        };
        let is_unmatched_dummy = |i: usize, j: usize| -> bool {
            let (t1, t2) = (ad_of(i), ad_of(j));
            (0..4u8).any(|n| {
                (t1 == AD_G0 + n && t2 != AD_CG0 + n) || (t2 == AD_G0 + n && t1 != AD_CG0 + n)
            })
        };
        let typed = |i: usize| (keys[i].xs as usize) < XS_ALL;

        let mut pairs = Pairs::default();
        let frame_id = |i: usize| if i < n_mov { frame_of[i] } else { usize::MAX };
        for i in 0..n_mov {
            let nr = near(i);
            for j in (i + 1)..ext {
                let i_lig = i < n_ligand;
                let j_lig = j < n_ligand;
                if j >= n_mov && i_lig {
                    continue; // ligand never pairs with inflex atoms
                }
                if is_closure_clash(i, j) || is_unmatched_dummy(i, j) {
                    continue;
                }
                if !(typed(i) && typed(j)) {
                    continue;
                }
                let cross_body = i_lig != j_lig; // ligand vs flex
                if !cross_body {
                    // same body: need mobility and > 3 bonds apart
                    let variable = frame_id(i) != frame_id(j) && !fixed.contains(&norm2(i, j));
                    if !variable || nr.contains(&j) {
                        continue;
                    }
                }
                if is_glue_pair(i, j) {
                    pairs.glue.push((i, j));
                } else if i_lig && j_lig {
                    pairs.lig.push((i, j));
                } else if cross_body {
                    pairs.inter.push((i, j));
                } else {
                    pairs.other.push((i, j));
                }
            }
        }

        // ---- conf_independent_inputs::num_tors (ligand only)
        let heavy_bonded = |i: usize| {
            ext_bonds[i]
                .iter()
                .filter(|&&j| !atoms[j].is_hydrogen())
                .count()
        };
        let mut num_tors = 0.0;
        for i in 0..n_ligand {
            if atoms[i].is_hydrogen() {
                continue;
            }
            let mut ar = 0;
            for &j in &ext_bonds[i] {
                let rot = rotatable.contains(&norm2(i, j));
                if rot && !atoms[j].is_hydrogen() && heavy_bonded(j) > 1 {
                    ar += 1;
                }
            }
            num_tors += 0.5 * ar as f64;
        }

        // ---- PoseBusters internal non-bonded heavy-atom pairs (graph distance >= 3, variable)
        let mut pb_intra_pairs = Vec::new();
        for i in 0..n_ligand {
            if atoms[i].is_hydrogen() || ad_is_glue_dummy(ad_of(i)) {
                continue;
            }
            let mut seen2 = HashSet::from([i]);
            let mut frontier = vec![i];
            for _ in 0..2 {
                let mut next = Vec::new();
                for &u in &frontier {
                    for &v in &ext_bonds[u] {
                        if seen2.insert(v) {
                            next.push(v);
                        }
                    }
                }
                frontier = next;
            }
            let ri = xs_radius(keys[i].xs);
            for j in (i + 1)..n_ligand {
                if atoms[j].is_hydrogen() || ad_is_glue_dummy(ad_of(j)) || seen2.contains(&j) {
                    continue;
                }
                if is_closure_clash(i, j) || is_unmatched_dummy(i, j) {
                    continue;
                }
                if frame_id(i) == frame_id(j) || fixed.contains(&norm2(i, j)) {
                    continue;
                }
                let min_d = 0.70 * (ri + xs_radius(keys[j].xs));
                pb_intra_pairs.push((i, j, min_d));
            }
        }

        let heavy = (0..n_mov).filter(|&i| !atoms[i].is_hydrogen()).collect();
        Ok(Ligand {
            atoms,
            inflex,
            n_ligand,
            xs,
            keys,
            frames,
            local,
            frame_of,
            pairs,
            num_tors_conf_indep: num_tors,
            torsdof: lt.torsdof.unwrap_or(0),
            heavy,
            pb_intra_pairs,
            n_tors: tors,
        })
    }

    pub fn num_torsions(&self) -> usize {
        self.n_tors
    }
    pub fn num_atoms(&self) -> usize {
        self.atoms.len()
    }
    pub(crate) fn num_frames(&self) -> usize {
        self.frames.len()
    }
    pub fn dof(&self) -> usize {
        6 + self.n_tors
    }
    pub fn num_flex_atoms(&self) -> usize {
        self.atoms.len() - self.n_ligand
    }

    /// Conformation reproducing the input coordinates.
    pub fn initial_conf(&self) -> Conf {
        Conf {
            pos: self.frames[0].origin0,
            q: QT_IDENTITY,
            tors: vec![0.0; self.n_tors],
        }
    }

    pub fn new_state(&self) -> State {
        let n = self.atoms.len();
        let m = self.frames.len();
        let mut coords = vec![[0.0; 3]; n + self.inflex.len()];
        for (k, a) in self.inflex.iter().enumerate() {
            coords[n + k] = a.coords;
        }
        State {
            grad: vec![[0.0; 3]; coords.len()],
            coords,
            origin: vec![[0.0; 3]; m],
            q: vec![QT_IDENTITY; m],
            rot: vec![[[0.0; 3]; 3]; m],
            axis: vec![[0.0; 3]; m],
        }
    }

    /// Forward kinematics (`heterotree::set_conf`).
    pub fn set(&self, c: &Conf, st: &mut State) {
        for (fi, f) in self.frames.iter().enumerate() {
            match f.kind {
                Kind::Rigid => {
                    st.origin[fi] = c.pos;
                    st.q[fi] = c.q;
                }
                Kind::AxisRoot => {
                    st.origin[fi] = f.origin0;
                    st.axis[fi] = f.axis0;
                    st.q[fi] = angle_axis_to_quat(f.axis0, c.tors[f.tors_idx.unwrap()]);
                }
                Kind::Child => {
                    let p = f.parent.unwrap();
                    let rel_origin = sub(f.origin0, self.frames[p].origin0);
                    st.origin[fi] = add(st.origin[p], mat_vec(&st.rot[p], rel_origin));
                    st.axis[fi] = mat_vec(&st.rot[p], f.axis0);
                    let tq = angle_axis_to_quat(st.axis[fi], c.tors[f.tors_idx.unwrap()]);
                    st.q[fi] = qnormalize(qmul(tq, st.q[p]));
                }
            }
            st.rot[fi] = quat_to_mat(st.q[fi]);
            for &i in &f.atoms {
                st.coords[i] = add(st.origin[fi], mat_vec(&st.rot[fi], self.local[i]));
            }
        }
    }

    /// RMS distance of the ligand's heavy atoms from its root origin (`model::gyration_radius`).
    pub fn gyration_radius(&self, st: &State) -> f64 {
        let mut acc = 0.0;
        let mut n = 0;
        for i in 0..self.n_ligand {
            if !self.atoms[i].is_hydrogen() {
                acc += dist_sqr(st.coords[i], st.origin[0]);
                n += 1;
            }
        }
        if n > 0 { (acc / n as f64).sqrt() } else { 0.0 }
    }

    pub fn heavy_coords(&self, st: &State) -> Vec<Vec3> {
        self.heavy.iter().map(|&i| st.coords[i]).collect()
    }

    /// Convert per-atom gradients in `st.grad` into the [pos, rot, torsions] gradient
    /// (`heterotree::derivative`).
    pub fn derivative(&self, st: &State, out: &mut [f64]) {
        let m = self.frames.len();
        let mut force = vec![[0.0; 3]; m];
        let mut torque = vec![[0.0; 3]; m];
        self.derivative_into(st, out, &mut force, &mut torque);
    }

    /// Convert atom gradients using caller-owned frame scratch buffers.
    pub fn derivative_into(
        &self,
        st: &State,
        out: &mut [f64],
        force: &mut [[f64; 3]],
        torque: &mut [[f64; 3]],
    ) {
        let m = self.frames.len();
        debug_assert!(force.len() >= m && torque.len() >= m);
        for x in &mut force[..m] {
            *x = [0.0; 3];
        }
        for x in &mut torque[..m] {
            *x = [0.0; 3];
        }
        for (fi, f) in self.frames.iter().enumerate() {
            for &i in &f.atoms {
                force[fi] = add(force[fi], st.grad[i]);
                torque[fi] = add(
                    torque[fi],
                    cross(sub(st.coords[i], st.origin[fi]), st.grad[i]),
                );
            }
        }
        for fi in (0..m).rev() {
            let f = &self.frames[fi];
            if let Some(t) = f.tors_idx {
                out[6 + t] = dot(torque[fi], st.axis[fi]);
            }
            if f.kind == Kind::Child {
                let p = f.parent.unwrap();
                let r = sub(st.origin[fi], st.origin[p]);
                force[p] = add(force[p], force[fi]);
                torque[p] = add(torque[p], add(cross(r, force[fi]), torque[fi]));
            }
        }
        for k in 0..3 {
            out[k] = force[0][k];
            out[3 + k] = torque[0][k];
        }
    }

    pub fn frame_of(&self, atom: usize) -> usize {
        self.frame_of[atom]
    }
}

/// Pair kernels for every pair in [`Pairs`], for one scoring function.
pub struct PairSet {
    pub pre: ModelPre,
    lig: Vec<Kernel>,
    inter: Vec<Kernel>,
    other: Vec<Kernel>,
    glue: Vec<Kernel>,
}

impl PairSet {
    pub fn new(lig: &Ligand, kind: ScoringKind) -> Self {
        let mut pre = ModelPre::new(kind);
        let mut mk = |v: &Vec<(usize, usize)>| -> Vec<Kernel> {
            v.iter()
                .map(|&(a, b)| pre.kernel(lig.keys[a], lig.keys[b]))
                .collect()
        };
        let l = mk(&lig.pairs.lig);
        let i = mk(&lig.pairs.inter);
        let o = mk(&lig.pairs.other);
        let g = mk(&lig.pairs.glue);
        PairSet {
            pre,
            lig: l,
            inter: i,
            other: o,
            glue: g,
        }
    }

    fn eval_list(
        &self,
        pairs: &[(usize, usize)],
        ks: &[Kernel],
        coords: &[Vec3],
        v: f64,
        cutoff_sqr: f64,
    ) -> f64 {
        let mut e = 0.0;
        for (&(a, b), k) in pairs.iter().zip(ks) {
            let r2 = dist_sqr(coords[a], coords[b]);
            if r2 < cutoff_sqr {
                let mut t = self.pre.eval_fast(k, r2);
                curl(&mut t, v);
                e += t;
            }
        }
        e
    }

    fn deriv_list(
        &self,
        pairs: &[(usize, usize)],
        ks: &[Kernel],
        coords: &[Vec3],
        grad: &mut [Vec3],
        v: f64,
        cutoff_sqr: f64,
    ) -> f64 {
        let mut e = 0.0;
        for (&(a, b), k) in pairs.iter().zip(ks) {
            let r = sub(coords[b], coords[a]);
            let r2 = dot(r, r);
            if r2 < cutoff_sqr {
                let (mut en, dor) = self.pre.eval_deriv(k, r2);
                let t2 = curl(&mut en, v);
                let force = scale(r, dor * t2);
                e += en;
                grad[a] = sub(grad[a], force);
                grad[b] = add(grad[b], force);
            }
        }
        e
    }

    /// Ligand–ligand pair energy (`model::evali`).
    pub fn eval_lig(&self, l: &Ligand, st: &State, v: f64) -> f64 {
        self.eval_list(&l.pairs.lig, &self.lig, &st.coords, v, self.pre.cutoff_sqr)
    }
    /// Ligand–flex pair energy (`model::eval_inter`).
    pub fn eval_inter(&self, l: &Ligand, st: &State, v: f64) -> f64 {
        self.eval_list(
            &l.pairs.inter,
            &self.inter,
            &st.coords,
            v,
            self.pre.cutoff_sqr,
        )
    }
    /// flex–flex / flex–inflex energy (`model::evalo`).
    pub fn eval_other(&self, l: &Ligand, st: &State, v: f64) -> f64 {
        self.eval_list(
            &l.pairs.other,
            &self.other,
            &st.coords,
            v,
            self.pre.cutoff_sqr,
        )
    }
    pub fn eval_glue(&self, l: &Ligand, st: &State, v: f64) -> f64 {
        self.eval_list(
            &l.pairs.glue,
            &self.glue,
            &st.coords,
            v,
            self.pre.max_cutoff_sqr,
        )
    }

    /// All pair terms with gradients added to `st.grad`; returns the summed energy
    /// (`model::eval_deriv` minus the receptor grid part). `v = [intra, inter(grid), other]`.
    pub fn eval_deriv(&self, l: &Ligand, st: &mut State, v: [f64; 3]) -> f64 {
        let c = self.pre.cutoff_sqr;
        let m = self.pre.max_cutoff_sqr;
        let State { coords, grad, .. } = st;
        let mut e = self.deriv_list(&l.pairs.lig, &self.lig, coords, grad, v[0], c);
        e += self.deriv_list(&l.pairs.inter, &self.inter, coords, grad, v[2], c);
        e += self.deriv_list(&l.pairs.other, &self.other, coords, grad, v[2], c);
        e += self.deriv_list(&l.pairs.glue, &self.glue, coords, grad, v[2], m);
        e
    }
}
