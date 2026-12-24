# Alchemical FEP and ABFE

This is a tutorial for SPICE Engine's alchemical free-energy code. It starts with the
statistical mechanics behind the calculation, then maps each piece onto the engine:
TI/FEP/BAR/MBAR estimators, staged decoupling, soft-core LJ, Boresch restraints, and
the Python ABFE helper.

The short version is simple: a free-energy calculation compares ensembles, not single
structures. We create a series of intermediate Hamiltonians, simulate each one long
enough to sample it, evaluate the energy of those samples at neighboring states, and
combine the results. Most failures come from poor sampling, bad state spacing, or a
thermodynamic cycle that does not match the systems being simulated.

SPICE's implementation is ready for development and short validation runs. A production
binding free energy needs longer simulations, independent repeats, convergence checks,
and comparison with a reference calculation.

## 1. What problem does FEP solve?

Suppose a system has coordinates `x` and potential energy `U(x)`. At temperature `T`,
the canonical partition function is

\[
Z = \int \exp[-\beta U(x)]\,dx, \qquad
\beta = \frac{1}{k_B T}.
\]

The Helmholtz free energy is

\[
F = -k_B T \ln Z.
\]

For two states, A and B, the quantity we want is

\[
\Delta F_{A\to B} = F_B - F_A
= -k_B T \ln\!\left(\frac{Z_B}{Z_A}\right).
\]

The free energy is an ensemble property. The potential energy of one minimized pose,
or the average potential-energy difference between two poses, is not a free-energy
difference. Entropy, solvent rearrangement, ligand motion, and the populations of all
accessible configurations are inside `Z`.

Directly calculating `ZA` and `ZB` is impractical for a molecular system. Alchemical
methods avoid that calculation by connecting A and B through a parameterized Hamiltonian
`U(x; λ)`:

\[
U(x;0)=U_A(x), \qquad U(x;1)=U_B(x).
\]

The intermediate states do not need to correspond to real chemical species. They are a
numerical path between the two endpoint ensembles. The free-energy difference is a state
function, so a reversible path gives the same exact answer as any other reversible path,
although the statistical error can vary by a large amount from one path to another.

## 2. Three different ideas that are easy to mix up

### 2.1 Physical transformation

A relative free-energy calculation transforms one chemical system into another, for
example ligand A into ligand B. Both endpoints are physical molecules.

### 2.2 Decoupling transformation

A decoupling calculation keeps the molecule's internal bonded terms and removes its
non-bonded interactions with an environment. At `λ = 0` the molecule interacts normally;
at `λ = 1` it is a non-interacting ghost with its bonded structure still present.

Decoupling a ligand from water gives a solvation or hydration leg. Decoupling the same
ligand from a receptor complex gives a complex leg. Neither leg alone is a binding free
energy.

### 2.3 Statistical estimator

FEP, TI, BAR, and MBAR are different ways to estimate the free-energy difference from
samples. They do not define the physical path. The path is defined by `U(x; λ)` and the
lambda schedule; the estimator processes the samples generated along that path.

## 3. The Zwanzig FEP identity

For samples drawn from state A, the exact free-energy perturbation identity is

\[
\Delta F_{A\to B}
= -k_B T\ln\left\langle
\exp\left[-\beta\bigl(U_B(x)-U_A(x)\bigr)\right]
\right\rangle_A.
\]

Writing `ΔU(x) = UB(x) - UA(x)`:

\[
\Delta F_{A\to B} = -k_B T\ln\left\langle e^{-\beta\Delta U}\right\rangle_A.
\]

The average is over configurations distributed according to A. In practice, SPICE's
forward FEP function takes a list of `ΔU` values in kcal/mol and applies this formula.
Backward FEP uses samples from B and returns the same A-to-B sign convention.

FEP is exact in the infinite-sample limit, but its exponential average can be dominated
by rare configurations. If A and B have little phase-space overlap, the important low-
energy B-like configurations may almost never appear in an A simulation. The result can
look finite while remaining strongly biased.

That is why a large transformation is split into neighboring lambda states. FEP is then
applied between states whose ensembles overlap.

## 4. Thermodynamic integration

For a differentiable Hamiltonian, differentiate the free energy with respect to lambda:

\[
\frac{dF}{d\lambda}
= \left\langle\frac{\partial U(x;\lambda)}{\partial\lambda}\right\rangle_\lambda.
\]

Integrating gives

\[
\Delta F = \int_0^1
\left\langle\frac{\partial U}{\partial\lambda}\right\rangle_\lambda\,d\lambda.
\]

SPICE records `dH/dλ` during the force calculation. For a set of windows, it uses the
trapezoidal rule:

\[
\Delta F \approx \sum_i \frac{1}{2}
\left[
\left\langle\frac{dH}{d\lambda}\right\rangle_i
+\left\langle\frac{dH}{d\lambda}\right\rangle_{i+1}
\right](\lambda_{i+1}-\lambda_i).
\]

TI avoids the exponential average used by one-sided FEP. Its main numerical error is
quadrature error: the lambda grid must resolve curvature in `<dH/dλ>`. Endpoint regions
and the Coulomb-to-LJ staging transition often need denser windows.

TI also depends on the derivative being consistent with the actual Hamiltonian. A
soft-core potential changes both the energy and its lambda derivative; differentiating
only the linear prefactor is not enough.

## 5. BAR and MBAR

### 5.1 BAR

BAR uses samples from both neighboring states. For states A and B, it solves for `ΔF`
through Bennett's logistic weighting equation. In reduced units, with forward work
`wF = β(UB-UA)` and reverse work `wR = β(UA-UB)`, the equation can be written as

\[
\sum_{x\sim A}
\frac{1}{1+\exp\!\left[\ln\!\left(\frac{N_A}{N_B}\right)+w_F-\Delta f\right]}
=
\sum_{x\sim B}
\frac{1}{1+\exp\!\left[-\ln\!\left(\frac{N_A}{N_B}\right)+w_R+\Delta f\right]},
\]
\[
w_F=\beta(U_B-U_A),\qquad
w_R=\beta(U_A-U_B),\qquad
\Delta f=\beta\Delta F.
\]

where `Δf = β ΔF`. BAR uses both directions and usually has much lower variance than
one-sided FEP when the two ensembles overlap. SPICE applies BAR to every adjacent pair
and sums the pairwise free energies.

### 5.2 MBAR

MBAR generalizes BAR to all windows at once. Given `K` states, `Nk` samples from each
state, and reduced energies `uk(xn) = β Uk(xn)`, MBAR solves self-consistent equations
for all state free energies:

\[
f_i=-\ln\sum_{n=1}^{N}
\frac{\exp[-u_i(x_n)]}
{\sum_{k=1}^{K}N_k\exp[f_k-u_k(x_n)]}.
\]

One free energy is arbitrary, so SPICE sets the first state to zero. The reported
`delta_f` is the last state's free energy minus the first state's free energy.

MBAR can reuse the energy of every sample at every state. That is why an alchemical run
stores an energy matrix instead of only the instantaneous derivative. With well-spaced
windows, MBAR is usually the best default estimator available from the collected data.

For two states, BAR and MBAR are mathematically equivalent when they use the same
samples. For a carefully spaced ladder, adjacent BAR and MBAR should also be close.
Large disagreement usually points to insufficient sampling, poor overlap, or a bug in
the energy evaluation.

## 6. Why lambda windows are needed

The endpoints of a molecular transformation can have very different distributions.
A single FEP jump from fully interacting to fully decoupled often has an overlap problem:

- configurations common in the decoupled state may be sterically forbidden in the
  coupled state;
- configurations common in the coupled state may be absent from the decoupled state;
- exponential averages then depend on a small number of rare frames.

A lambda ladder reduces each jump. Neighboring states should have enough overlap for
BAR/MBAR and enough smoothness for TI. There is no universal number of windows. Start
with a denser schedule where the energy changes rapidly, inspect overlap, and add states
where needed.

A practical first schedule for a staged decoupling path is:

```python
lambdas = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40,
           0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0]
```

This is a starting point, not a convergence guarantee. The correct schedule depends on
the molecule, environment, charge, force field, box, and sampling time.

## 7. Coulomb first, LJ with a soft core

A naive linear interpolation of a Lennard-Jones potential can expose a singular
repulsive core. If the LJ interaction is almost off, another atom can enter the same
region. Turning the LJ interaction back on then produces a very large energy and force.
The resulting `dH/dλ` samples are noisy and can destabilize the simulation.

A soft-core potential replaces the physical distance by a lambda-dependent effective
distance. SPICE uses a Beutler/GROMACS-style form for the decoupling LJ interaction:

\[
V_{\mathrm{sc}}(r,\lambda)
=(1-\lambda_{\mathrm{LJ}})V_{\mathrm{LJ}}(r_{\mathrm{sc}}),
\qquad
r_{\mathrm{sc}}^6=r^6+\alpha\sigma_{\mathrm{sc}}^6
\lambda_{\mathrm{LJ}}^p.
\]

The current constants are exposed in the alchemical module:

```text
SOFT_CORE_ALPHA = 0.5
SOFT_CORE_POWER = 1
SOFT_CORE_SIGMA_MIN = 3.0 Å
```

The derivative includes both the change in the prefactor and the change in `rsc`. That
derivative contributes to TI and to the recorded `dH/dλ`.

SPICE uses a staged schedule:

\[
\begin{array}{c|c|c}
\lambda & \text{Coulomb scale} & \text{LJ scale}\\
\hline
0\le\lambda<0.5 & 1-2\lambda & 1\\
0.5\le\lambda\le1 & 0 & 2\lambda-1
\end{array}
\]

This removes charge interactions before soft-core LJ decoupling. It avoids the unstable
combination of a still-charged particle and a weakened steric core.

## 8. What SPICE records in one window

Each window holds lambda fixed and runs MD in two phases:

1. equilibration, whose samples are discarded;
2. production, where SPICE records `dH/dλ` and evaluates the alchemical energy at every
   requested lambda state at the sampling interval.

The production data are used for:

- TI: the mean `dH/dλ` at each lambda;
- FEP/BAR: energy differences between adjacent states;
- MBAR: the full state-by-sample energy matrix;
- statistical inefficiency: an autocorrelation estimate for the derivative series;
- overlap: the MBAR state overlap matrix.

The `sample_interval` controls storage and analysis cadence. It does not replace
adequate MD sampling. If the saved derivative series is strongly autocorrelated, the
number of saved frames overstates the effective sample count.

## 9. Python: one decoupling leg

```python
import spice_engine as se

structure = se.Structure.from_mmcif("system.cif")
engine = se.Engine.build(structure, ph=7.0, temp=298.15)

result = engine.run_alchemical_decoupling(
    mol_idx=0,
    lambdas=[0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
    equil_steps=200,
    prod_steps=500,
    sample_interval=10,
    dt_ps=0.002,
    temp_k=298.15,
)

print(f"TI:   {result['ti']:+.3f} +/- {result['ti_err']:.3f} kcal/mol")
print(f"FEP:  {result['fep_forward']:+.3f} / {result['fep_backward']:+.3f} kcal/mol")
print(f"BAR:  {result['bar']:+.3f} +/- {result['bar_err']:.3f} kcal/mol")
print(f"MBAR: {result['mbar']:+.3f} +/- {result['mbar_err']:.3f} kcal/mol")
print(f"minimum adjacent overlap: {result['min_adjacent_overlap']:.3f}")
```

The returned dictionary contains:

| Key | Meaning |
| --- | --- |
| `ti`, `ti_err` | TI estimate and propagated standard error |
| `fep_forward` | Forward Zwanzig estimate |
| `fep_backward` | Backward Zwanzig estimate |
| `bar`, `bar_err` | Summed adjacent BAR estimate and error |
| `mbar`, `mbar_err` | MBAR endpoint estimate and error |
| `min_adjacent_overlap` | Minimum overlap between neighboring lambda states |
| `overlap_matrix` | Full MBAR overlap matrix |

## 10. From decoupling to binding free energy

An absolute binding free energy compares a ligand bound to a receptor with the ligand
free in solution. A direct simulation that turns off ligand-receptor interactions lets
the ligand drift away, which makes the bound leg hard to sample and changes the
standard-state problem.

The double-decoupling cycle solves this by adding a temporary restraint that keeps the
ligand in the binding site while its interactions are removed.

Use these states:

```text
complex, coupled, unrestrained
complex, coupled, restrained
complex, decoupled, restrained
solvent, coupled
solvent, decoupled
```

The three simulated legs are:

1. decouple the ligand from solvent;
2. decouple the ligand from the receptor complex while the ligand is unrestrained;
3. turn on the restraint in the coupled complex.

The Boresch analytical term releases the restraint from the decoupled ligand and maps
the restrained configuration to the chosen standard concentration. SPICE combines the
legs as:

\[
\Delta G^\circ_{\mathrm{bind}}
=\Delta G_{\mathrm{solv,decouple}}
-\Delta G_{\mathrm{complex,decouple}}
-\Delta G_{\mathrm{complex,restr,on}}
-\Delta G_{\mathrm{restr,off,analytic}}.
\]

Sign conventions are easy to reverse. The best check is a simple physical one: a
favorable binding free energy should be negative under the convention used here. Record
the sign and endpoint definition for every leg before combining results.

This cycle assumes that the solvent and complex systems use the same ligand topology,
charge state, force field, temperature, and compatible standard-state convention. If
the ligand protonation or net charge differs between the two systems, the cycle is not
the same thermodynamic transformation.

## 11. Boresch restraints

A Boresch restraint uses six atoms:

- three receptor atoms: `r1`, `r2`, `r3`;
- three ligand atoms: `l1`, `l2`, `l3`.

It restrains one distance, two angles, and three dihedrals. Together these six internal
coordinates constrain ligand translation and rotation relative to the receptor without
anchoring the whole complex to an external point.

SPICE measures the reference geometry from the selected anchors and applies harmonic
restraint forces. The analytical release correction follows Boresch et al. and uses the
standard-state volume `V° = 1660.539067 Å³` for 1 M:

\[
\Delta G_{\mathrm{restr,off}}
=-k_B T\ln\left[
\frac{8\pi^2 V^\circ}{r_0^2\sin\theta_A\sin\theta_B}
\frac{\sqrt{K_rK_{\theta_A}K_{\theta_B}K_{\phi_A}K_{\phi_B}K_{\phi_C}}}
{(2\pi k_B T)^3}
\right].
\]

The correction is sensitive to anchor geometry and force constants. Avoid nearly linear
angles, very short anchor distances, and atoms that undergo large local rearrangements.
Explicit anchors are preferable for production runs; automatic selection is useful for
smoke tests and exploration.

## 12. Complete Python ABFE cycle

Prepare two compatible systems:

- a ligand-in-solvent system;
- a receptor-ligand complex system.

The current helper accepts two already-built engines. It does not build a ligand system
from the complex or infer how the two systems should be matched.

Call `run_abfe` on the complex engine and pass the solvent engine:

```python
solvent = se.Engine.build(ligand_structure, env=env)
complex = se.Engine.build(complex_structure, env=env)

abfe = complex.run_abfe(
    solvent,
    complex_mol_idx=1,       # ligand molecule index in the complex
    solvent_mol_idx=0,       # ligand molecule index in the solvent system
    anchors=[120, 121, 122, 0, 1, 2],
    lambdas=[0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
    equil_steps=200,
    prod_steps=500,
    sample_interval=10,
    dt_ps=0.002,
    temp_k=298.15,
    k_r=10.0,
    k_ang=10.0,
)

print(f"ABFE MBAR: {abfe['dg_bind_mbar']:+.3f} +/- "
      f"{abfe['dg_bind_mbar_err']:.3f} kcal/mol")
print(f"ABFE TI:   {abfe['dg_bind_ti']:+.3f} kcal/mol")
print(f"ABFE BAR:  {abfe['dg_bind_bar']:+.3f} kcal/mol")
print(f"anchors:   {abfe['anchors']}")
```

The anchors are zero-based indices in the complex engine's atom order:

```text
[r1, r2, r3, l1, l2, l3]
```

The helper performs:

1. solvent decoupling;
2. complex decoupling;
3. restraint turn-on in the complex;
4. the analytical Boresch correction;
5. TI, BAR, and MBAR cycle combination.

The returned dictionary contains:

- `dg_bind_mbar`, `dg_bind_mbar_err`;
- `dg_bind_ti`, `dg_bind_bar`;
- `dg_solv_decouple`;
- `dg_complex_decouple`;
- `dg_complex_restr_on`;
- `dg_restr_off_analytic`;
- selected `anchors`;
- minimum adjacent overlap for all three legs.

## 13. Standalone estimators

Python also exposes the estimators directly. FEP and BAR take energy differences in
kcal/mol. MBAR takes a `K x N` matrix of state energies in kcal/mol and one sample count
per state.

```python
forward, forward_err = se.free_energy_fep(
    delta_u_kcal=u_forward,
    temp_k=298.15,
    backward=False,
)

backward, backward_err = se.free_energy_fep(
    delta_u_kcal=u_reverse,
    temp_k=298.15,
    backward=True,
)

bar, bar_err = se.free_energy_bar(
    w_f_kcal=u_forward,
    w_r_kcal=u_reverse,
    temp_k=298.15,
)

mbar = se.free_energy_mbar(
    e_kn_kcal=energies,
    n_k=[n0, n1, n2],
    temp_k=298.15,
)

print(mbar["delta_f"], mbar["min_adjacent_overlap"])
```

## 14. CLI and `.secs`

Run one decoupling leg:

```text
fep mode=decouple mol=0 windows=12 equil=200 prod=500 interval=10 temp=298.15
```

Configure and run a restraint turn-on leg:

```text
boresch auto mol=0 kr=10 kang=10 lambda=1.0 temp=298.15
fep mode=restraint mol=0 lambdas=0.0,0.1,0.2,0.4,0.6,0.8,1.0 equil=200 prod=500 interval=10 temp=298.15
```

Use explicit anchors when automatic selection is not appropriate:

```text
boresch set anchors=0,1,2,10,11,12 kr=10 kang=10 lambda=1.0 temp=298.15
boresch status temp=298.15
boresch clear
```

The CLI currently exposes individual legs and Boresch configuration. The complete
three-leg ABFE combination is exposed through the Python `run_abfe` API and the Rust
workflow function `combine_abfe_cycle`.

## 15. How to judge a result

A finite number is not evidence of convergence. Check all of the following:

### Agreement between estimators

TI, BAR, and MBAR should agree within their sampling error. Forward and backward FEP
should also be close. Agreement is useful evidence, but it cannot prove correctness:
all estimators can share the same bias when the trajectory missed an important state.

### Overlap

Inspect the full MBAR overlap matrix and the minimum adjacent overlap. A low value means
neighboring states exchange little statistical information. Add windows or increase
sampling where overlap drops.

Overlap is local. A good neighbor overlap does not detect a ligand that never translates,
rotates, unbinds, or samples an alternate protein conformation.

### Autocorrelation

SPICE reports a statistical inefficiency `g` for each derivative series. Roughly,
`N_eff ≈ N/g`. A large `g` means that adding more saved frames at the same cadence gives
less information than the raw count suggests. Increase the trajectory length and check
that the estimate stabilizes in independent blocks.

### Block and repeat stability

Split each window into time blocks and compare block estimates. Then repeat the full
calculation with independent initial velocities or seeds. The spread between repeats is
often more informative than the formal estimator error from one trajectory.

### Physical stability

Inspect coordinates, forces, potential energy, temperature, and restraint energy. An
acceleration clamp or a finite final number does not make a trajectory physically valid.
A run with repeated force clamps, bad contacts, or a drifting ligand needs better setup
before its free energy is used.

## 16. A practical workflow

Use this order for a new system:

1. Validate the ligand topology, atom order, charge, protonation, and bonded terms.
2. Build and equilibrate the solvent and complex systems separately.
3. Run a short decoupling test with a small number of windows.
4. Confirm that `dH/dλ` is finite and changes with lambda.
5. Inspect overlap and compare TI, BAR, and MBAR.
6. Add windows around low-overlap or high-curvature regions.
7. Increase equilibration and production lengths.
8. Run independent repeats and block analyses.
9. Only then run the full ABFE cycle and apply the standard-state correction.
10. Compare the final result with a reference method or experimental value only after
    checking protonation, charge neutrality, standard state, and system preparation.

## 17. Built-in benchmarks

The repository has two alchemical validation tests.

### Mathematical estimator benchmark

`tests/alchemical_fep.rs` uses a harmonic oscillator with an analytic free-energy
difference. It checks FEP, BAR, MBAR, TI, autocorrelation, and Boresch force/correction
behavior.

```bash
cargo test --test alchemical_fep --no-default-features
```

### Real force-field smoke benchmark

`tests/alchemical_benchmark.rs` uses the repository's GAFF-parameterized 1IEP ligand
fixture and a solvated protein environment. It is ignored because it runs real MD:

```bash
cargo test --test alchemical_benchmark \
  --no-default-features -- --ignored --nocapture
```

One short run on the current development tree produced:

```text
TI   = +1.5053 +/- 0.0812 kcal/mol
FEP  = +1.6774 / +1.6861 kcal/mol
BAR  = +1.6522 +/- 0.0629 kcal/mol
MBAR = +1.7158 +/- 0.0817 kcal/mol
min adjacent overlap = 0.1953
```

This tests the software and force-field pipeline. It does not reproduce an experimental
hydration or binding free energy. The fixture carries a net charge of about `+8e`, so
the run uses PME's neutralizing background. Quantitative comparison requires a
neutralized and equilibrated benchmark.

## 18. Current implementation limits

- The Python ABFE helper requires two already prepared engines. It does not extract a
  ligand, build matching solvent boxes, or verify that both systems use identical ligand
  parameters.
- The CLI runs individual legs; it does not provide a one-command ABFE cycle.
- The current public benchmark is a pipeline smoke test, not a production convergence
  study with an experimental target.
- Lambda schedules, restraints, protonation, charge state, box size, salt, and anchors
  remain part of the user's protocol and must be recorded.
- The current helper combines formal leg estimates. It does not perform replica exchange,
  adaptive lambda placement, or automated block/bootstrap uncertainty analysis.

## 19. Source files and tests

- Core state and lambda schedule: `src/forcefield/alchemical/mod.rs`
- Leg workflows and ABFE combination: `src/forcefield/alchemical/workflow.rs`
- Estimators: `src/forcefield/alchemical/estimators.rs`
- Boresch restraints: `src/forcefield/alchemical/boresch.rs`
- Python bindings: `src/ffi/alchemical.rs`, `src/ffi/engine.rs`
- Mathematical tests: `tests/alchemical_fep.rs`
- Real-system benchmark: `tests/alchemical_benchmark.rs`

## 20. Further reading

These references explain the equations and practical choices used in this page:

- Zwanzig, R. W. (1954), *High-Temperature Equation of State by a Perturbation Method*.
- Bennett, C. H. (1976), *Efficient estimation of free energy differences from Monte
  Carlo data*.
- Shirts, M. R. and Chodera, J. D. (2008), *Statistically optimal analysis of samples
  from multiple equilibrium states*.
- Boresch, S. et al. (2003), *Absolute binding free energies: a quantitative approach
  for their calculation*.
- Mey, A. S. J. S. et al. (2020), *Best Practices for Alchemical Free Energy
  Calculations*:
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC8388617/>
- GROMACS reference manual, *Free energy interactions*:
  <https://manual.gromacs.org/current/reference-manual/functions/free-energy-interactions.html>
- NAMD, *In silico alchemy: a tutorial for alchemical free-energy perturbation
  calculations*:
  <http://www.ks.uiuc.edu/Training/Tutorials/namd/FEP/tutorial-FEP.pdf>
