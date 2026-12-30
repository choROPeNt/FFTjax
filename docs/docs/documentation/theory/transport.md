# Transport: Heat, Diffusion, Conduction

:::info[What you will learn]
- why heat conduction, mass diffusion and electrical conduction are one and the same problem for
  the solver,
- how mass transport is written with Fick's, Henry's and Darcy's law, and why the pressure is the
  variable to solve for when the solubility differs between phases,
- how the cell problem is posed: a potential split into a mean gradient and a periodic
  fluctuation,
- how the steady problem is solved, and how gradient and flux control are mixed,
- how a time step of the transient problem turns into one more linear solve,
- how to get an effective conductivity or diffusivity tensor from three solves.
:::

Mechanics asks for a vector field, the displacement. Transport asks for a scalar: a temperature, a
concentration, an electric potential. Everything else carries over from the mechanical problem with
one tensor rank removed. This page builds the scalar problem once and then reads it three ways.

## 1. One equation, three physics

All these problems have the same structure. A scalar potential $u$ has a gradient, a material law
turns the gradient into a flux, and a balance law says what the divergence of that flux has to be:

$$
\mathbf{g} = \nabla u, \qquad
\mathbf{f} = -\mathbf{K}(\mathbf{x})\cdot\mathbf{g}, \qquad
c(\mathbf{x})\,\dot u + \nabla\!\cdot\mathbf{f} = s .
$$

$\mathbf{K}$ is a symmetric, positive definite second-order tensor, $c$ a storage capacity and
$s$ a volumetric source. Only the names change:

| | Potential $u$ | Flux $\mathbf{f}$ | Tensor $\mathbf{K}$ | Capacity $c$ | Law |
|---|---|---|---|---|---|
| Heat conduction | temperature $\vartheta$ | heat flux $\mathbf{q}$ | conductivity $\boldsymbol\kappa$ | $\rho c_p$ | Fourier |
| Mass diffusion | concentration $c$ | mass flux $\mathbf{J}$ | diffusivity $\mathbf{D}$ | 1 | Fick |
| Permeation (solution and diffusion) | partial pressure $p$ | mass flux $\mathbf{J}$ | permeability $\mathbf{P} = \mathbf{D}\,S$ | solubility $S$ | Fick and Henry |
| Flow in pores and cracks | pressure $p$ | volume flux $\mathbf{v}$ | $\mathbf{k}/\mu_g$ | none (steady) | Darcy |
| Electrical conduction | potential $\varphi$ | current density $\mathbf{j}$ | conductivity $\boldsymbol\kappa_{\mathrm{el}}$ | none (steady) | Ohm |

The three mass-transport rows are closely related and are taken up in
[Section 1.1](#11-mass-transport-fick-henry-and-darcy) below.

FFTjax has one solver for all of them. `fftjax.problems.transport` picks the names of the output
fields from the material type: a `ConductivityModel` gives `temperature`, a `DiffusivityModel`
gives `concentration`.

:::note[Electrical conduction]
There is no separate material class for electrical conduction. The steady problem is identical to
steady heat conduction, so a `ConductivityModel` with $\kappa_{\mathrm{el}}$ in place of $\kappa$
solves it; read the `temperature` output as the electric potential.
:::

Compared with [mechanics](mechanics/formulations.md), every object loses one tensor rank:

| Mechanics | Transport |
|---|---|
| displacement $\mathbf{u}$ (vector) | potential $u$ (scalar) |
| strain $\varepsilon = \nabla^{\mathrm{s}}\mathbf{u}$ (rank 2) | gradient $\mathbf{g} = \nabla u$ (rank 1) |
| stress $\sigma$ (rank 2) | flux $\mathbf{f}$ (rank 1) |
| stiffness $\mathbb{C}$ (rank 4) | conductivity $\mathbf{K}$ (rank 2) |
| `control` mask `(3, 3)` | `control` mask `(3,)` |

### 1.1 Mass transport: Fick, Henry and Darcy

Mass transport comes in three forms. Which one applies depends on whether the cell holds one
material or several, and on whether the species diffuses or flows.

**Fick: one material.** A dissolved species moves down its concentration gradient,

$$
\mathbf{J} = -D\,\nabla c .
$$

This is the mass-diffusion row of the table, with the concentration $c$ as potential. It is
complete as long as the concentration is continuous, that is, inside one material or between
materials that dissolve the species equally well.

**Henry: several materials.** How much of a gas a material dissolves at a given partial pressure
$p$ is set by its **solubility** $S$,

$$
c = S\,p .
$$

Two phases in contact are in equilibrium when they see the same partial pressure, not the same
concentration. At an interface the pressure is therefore continuous and the concentration jumps
by the ratio of the two solubilities. A solver that takes gradients across interfaces has to work
with the continuous variable. Inserting Henry's law into Fick's law gives the flux in terms of
pressure,

$$
\mathbf{J} = -D\,S\,\nabla p = -P\,\nabla p, \qquad P = D\,S ,
$$

with the **permeability** $P$. The balance law follows in the same way,

$$
S(\mathbf{x})\,\dot p = \nabla\!\cdot\big(P(\mathbf{x})\,\nabla p\big),
$$

so the permeability takes the place of the tensor $\mathbf{K}$ and the solubility that of the
capacity. In the steady state the solubility drops out of the equation and only $P$ per phase is
needed.

:::tip[Permeation with the diffusion materials]
There is no separate material class for permeation. Give each phase a `DiffusivityIsotropic` (or
its transversely isotropic counterpart) with the permeability $P = D\,S$ as its `D`, and for a
transient solve set its `capacity` attribute to $S$. The output field named `concentration` then
holds the partial pressure; the concentration is $c = S\,p$ phase by phase.
:::

Two effective properties follow from the cell solve. Three unit pressure gradients give the
effective permeability $\mathbf{P}^{\mathrm{eff}}$. At a uniform pressure every phase holds
$c = S\,p$, so the effective solubility is the volume average $\langle S\rangle$, and the
effective diffusivity is their ratio,

$$
\mathbf{D}^{\mathrm{eff}} = \frac{\mathbf{P}^{\mathrm{eff}}}{\langle S \rangle} .
$$

**Darcy: flow through open space.** In a pore or an open crack the gas does not diffuse through a
solid; it flows. Darcy's law gives the volume flux driven by the pressure gradient,

$$
\mathbf{v} = -\frac{k}{\mu_g}\,\nabla p ,
$$

with the permeability $k$ of the pore space (in m²) and the viscosity $\mu_g$ of the gas. This is
again a linear law between a gradient and a flux, so a cell of a porous medium is solved like a
conduction problem with $k/\mu_g$ as the tensor. For a gas the transported mass is the volume
flux times the density, which is proportional to $p$; the mass balance is then nonlinear in $p$
and is linearized at the mean pressure $\bar p$, which gives a permeability
$P_{\mathrm{cr}} = k\,\bar p/\mu_g$ in the same units as the polymer permeability.

| | Fick | Fick and Henry | Darcy |
|---|---|---|---|
| Mechanism | diffusion | solution and diffusion | viscous flow |
| Where | within one material | dense solids with different solubility | pores, gaps, open cracks |
| Variable solved for | concentration $c$ | partial pressure $p$ | pressure $p$ |
| Coefficient | $D$ | $P = D\,S$ | $k/\mu_g$ |
| Continuous at interfaces | $c$ only if $S$ is equal | $p$ | $p$ |

**Both at once: permeation of a cracked material.** A polymer with cracks has both mechanisms in
one cell: solution and diffusion in the intact material, flow in the cracks. Since both are
written in the pressure, they combine into a single permeability field $P(\mathbf{x})$ and one
scalar solve. When the cracks come from a fracture simulation, the field depends on the damage,
$P(\mathbf{x}, d)$, and the problem is the coupled one described in
[Damage-Dependent Permeation](coupled/permeation.md).

## 2. The cell problem

As in [homogenization](foundations/homogenization.md), the potential in a periodic cell is a linear
part, which carries the macroscopic gradient $\bar{\mathbf{g}}$, plus a periodic fluctuation:

$$
u(\mathbf{x}) = \bar{\mathbf{g}}\cdot\mathbf{x} + \tilde u(\mathbf{x}),
\qquad
\mathbf{g}(\mathbf{x}) = \bar{\mathbf{g}} + \nabla\tilde u(\mathbf{x}),
\qquad
\langle \nabla \tilde u\rangle_\Omega = 0 .
$$

For the steady problem without a source this leaves one equation for $\tilde u$:

$$
\nabla\!\cdot\!\big(\mathbf{K}(\mathbf{x})\cdot\nabla\tilde u\big)
= -\nabla\!\cdot\!\big(\mathbf{K}(\mathbf{x})\cdot\bar{\mathbf{g}}\big).
$$

The right-hand side is the flux imbalance that a uniform gradient would leave at every material
interface. The fluctuation $\tilde u$ repairs it.

:::note[The steady potential is defined up to a constant]
Adding a constant to $\tilde u$ changes neither the gradient nor the flux. The steady solver
returns the fluctuation with whatever constant CG leaves; only differences of $u$ are meaningful.
The transient problem of Section 5 is different: there the mean of $\tilde u$ is the stored
quantity and is determined.
:::

## 3. Solving the steady problem

`fftjax.solvers.elliptic.scalar.solve_scalar_transport` solves the equation above by preconditioned
CG for the fluctuation $\tilde u$ itself. It is the scalar counterpart of the
[displacement-based mechanical solver](mechanics/formulations.md): the true heterogeneous
$\mathbf{K}(\mathbf{x})$ is applied in real space, the derivatives in Fourier space. One
application of the operator reads, from right to left,

$$
A(\tilde u) = \mathcal{F}^{-1}\Big[\, i\boldsymbol\xi\cdot
\mathcal{F}\big[-\mathbf{K}(\mathbf{x})\cdot\mathcal{F}^{-1}[\, i\boldsymbol\xi\,\hat{\tilde u}\,]\big]\Big].
$$

| Step | Operation | Space |
|---|---|---|
| 1 | gradient, $i\boldsymbol\xi\,\hat{\tilde u}$ | Fourier |
| 2 | flux, $-\mathbf{K}(\mathbf{x})\cdot\mathbf{g}$ | real |
| 3 | divergence, $i\boldsymbol\xi\cdot\hat{\mathbf{f}}$ | Fourier |

**Preconditioner.** For a homogeneous medium $\mathbf{K}_0$ the operator is diagonal in Fourier
space, with the entry $\boldsymbol\xi\cdot\mathbf{K}_0\cdot\boldsymbol\xi$ per frequency. Its
reciprocal is the preconditioner. $\mathbf{K}_0$ defaults to the voxel mean of
$\mathbf{K}(\mathbf{x})$. Since the unknown has one component, this is a scalar division per
frequency; the mechanical solver needs a $3\times3$ inverse there.

**Conditioning.** The number of CG iterations grows with the contrast between the largest and
smallest conductivity in the cell. A phase with $\mathbf{K} = 0$ leaves the potential inside it
undetermined and CG stalls; give such a phase a small finite value instead.

:::warning[Nyquist]
Steps 1 and 3 each contain a single factor $i\boldsymbol\xi$, an odd power. The solver therefore
zeros the Nyquist frequencies with `nyquist_safe_xi` before using them, as explained in
[Grid Discretization](foundations/discretization.mdx#5-the-nyquist-frequency). There is no
`scheme` switch for the scalar solvers.
:::

There is no Lippmann-Schwinger variant with a reference medium for the scalar problem in FFTjax.
The `formulation` argument of the mechanical problems has no counterpart here.

## 4. Mixed gradient and flux control

So far the macroscopic gradient $\bar{\mathbf{g}}$ was given. In an experiment the mean flux is
often the known quantity, or zero: an insulated lateral face means zero mean flux across it. A
`control` mask of three entries selects, per direction, which of the two is prescribed:

| `control[i]` | Prescribed | Solved for |
|---|---|---|
| 0 | mean gradient $\bar g_i$ | mean flux $\bar f_i$ |
| 1 | mean flux $\bar f_i$ (`flux_goal`, default 0) | mean gradient $\bar g_i$ |

The unknown mean gradients are added to the CG unknowns. They live in the zero-frequency
coefficient of the gradient field, and the matching equations demand that the zero-frequency
coefficient of the flux equals the goal. Fluctuation and free mean gradients are then found in one
CG solve, at no extra cost. This is the scalar version of the scheme described in
[Mixed Boundary Conditions](mechanics/mixed-bc.md); see also Section 3.6.2 of [Lucarini, Upadhyay
and Segurado (2022)](references.mdx#lucarini-2022).

## 5. Time-dependent transport

With storage, the potential changes in time:

$$
c(\mathbf{x})\,\dot{\tilde u} = \nabla\!\cdot\!\big(\mathbf{K}\cdot\nabla \tilde u\big)
+ \nabla\!\cdot\!\big(\mathbf{K}\cdot\bar{\mathbf{g}}\big) + s .
$$

FFTjax integrates this with the backward (implicit) Euler method. Replace the time derivative by
the difference over one step $\Delta t$ and evaluate everything else at the *end* of the step:

$$
\Big(\frac{c}{\Delta t} - \nabla\!\cdot\mathbf{K}\cdot\nabla\Big)\,\tilde u_{n+1}
= \frac{c}{\Delta t}\,\tilde u_n + \nabla\!\cdot\!\big(\mathbf{K}\cdot\bar{\mathbf{g}}\big) + s .
$$

Each time step is one linear solve of the Helmholtz type: the steady operator plus a positive
"mass" term $c/\Delta t$. Three consequences follow.

- **Unconditionally stable.** The step size is chosen for accuracy, not for stability. An explicit
  scheme would need $\Delta t \lesssim h^2 c / K$, which is hopeless on a fine grid with a
  conductive phase.
- **Easier than the steady solve.** The mass term makes the operator symmetric positive definite
  for $c > 0$, including the constant mode. The preconditioner becomes
  $1/(c_0/\Delta t + \boldsymbol\xi\cdot\mathbf{K}_0\cdot\boldsymbol\xi)$ with the mean capacity
  $c_0$, and CG starts from the previous time step. Small time steps need few iterations.
- **The mean is physical.** $\int c\,\tilde u\,\mathrm{d}V$ is the stored heat or mass. It changes
  only through the source.

`fftjax.solvers.parabolic.scalar.solve_backward_euler_step` does one such step;
`fftjax.problems.transport.solve_transport_transient` strings them together over a list of output
times.

:::note[A detail at the Nyquist frequency]
The Nyquist-safe gradient has no stiffness in the Nyquist modes, so anything a sharp source or
initial field puts there would be stored by the mass term and never diffuse: a checkerboard that
grows linearly in time. The transient solver removes the Nyquist modes from the right-hand side.
:::

## 6. Materials

A transport material implements `TransportModel` (`fftjax.materialmodels.base`): one method that
returns the $3\times3$ tensor, and a `capacity` attribute for transient solves.

| Class | Tensor | Parameters | Capacity |
|---|---|---|---|
| `ThermalConductivityIsotropic` | $k\,\mathbf{I}$ | `k` | `rho_cp` |
| `ThermalConductivityTransverseIsotropic` | $k_T\mathbf{I} + (k_L-k_T)\,\mathbf{a}\otimes\mathbf{a}$ | `k_L`, `k_T`, `fiber_dir` | `rho_cp` |
| `DiffusivityIsotropic` | $D\,\mathbf{I}$ | `D` | 1 |
| `DiffusivityTransverseIsotropic` | $D_T\mathbf{I} + (D_L-D_T)\,\mathbf{a}\otimes\mathbf{a}$ | `D_L`, `D_T`, `fiber_dir` | 1 |

A transversely isotropic second-order tensor has two constants, along and across the fiber
direction $\mathbf{a}$; the elastic counterpart needs five. `fiber_dir` is one direction for the
whole phase or a per-voxel field, for example from a textile geometry.

:::warning[Diffusion across interfaces]
The diffusion materials take the concentration as continuous across phase interfaces, which holds
only if all phases have the same solubility. When they do not, the concentration jumps at the
interface and the pressure is the continuous variable. Formulate the problem in the pressure
instead, with the permeability $P = D\,S$ in place of $D$, as described in
[Section 1.1](#11-mass-transport-fick-henry-and-darcy).
:::

## 7. Effective properties: a worked example

The effective tensor $\mathbf{K}_{\mathrm{eff}}$ relates the mean flux to the mean gradient,
$\langle\mathbf{f}\rangle = -\mathbf{K}_{\mathrm{eff}}\cdot\bar{\mathbf{g}}$. Three solves with
unit gradients along $x$, $y$ and $z$ give its three columns as the negative mean flux.
`effective_transport_tensor` does exactly this:

```python
import fftjax.utils.precision  # noqa: F401
import jax.numpy as jnp
import numpy as np
from fftjax.materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from fftjax.problems.transport import effective_transport_tensor

n, L = (64, 64, 1), (1.0, 1.0, 1.0 / 64)
x = (np.arange(64) + 0.5) / 64
X, Y = np.meshgrid(x, x, indexing="ij")
phase = jnp.asarray(((X - 0.5) ** 2 + (Y - 0.5) ** 2 < 0.3 ** 2).astype(int).reshape(-1))

materials = [ThermalConductivityIsotropic(0.2, name="matrix"),
             ThermalConductivityIsotropic(10.0, name="fiber")]
print(np.round(effective_transport_tensor(n, L, phase, materials), 4))
# [[0.3526 0.     0.    ]
#  [0.     0.3526 0.    ]
#  [0.     0.     2.9754]]
```

One fiber with 28.3 % volume fraction, fifty times more conductive than the matrix. Across the
fibers the composite conducts only 1.8 times better than the matrix, because the heat has to cross
the matrix between the fibers. Along the fibers both phases conduct in parallel and the value is
the arithmetic mean, $0.717\cdot0.2 + 0.283\cdot10 = 2.975$. The solver reproduces this limit
exactly, which makes it a useful first check of any new setup.

For a single load case with mixed control, `solve_transport(n, L, phase, materials, grad_bar,
control=(0, 1, 1))` prescribes the gradient along $x$ and zero mean flux along $y$ and $z$.

## 8. Warm start

Transport solves often come in families: the same cell at increasing contrast, or at successive
load steps of a fracture simulation. The solution of one is a good first guess for the next.
`ScalarTransportSolver.solve(K_field, grad_bar, flux_goal, warm=(potential, grad_bar))` takes the
potential and the mean gradient of an earlier solution as the CG start. The stopping test is
unchanged, so the result is the same to within the tolerance.

In the permeation study of the paper, chaining the contrasts and load increments this way saves
19 % of the run time. The solve at the highest contrast gains little: it is limited by the
conditioning of the problem, not by the start value.

## Summary

- Heat conduction, diffusion and electrical conduction share one scalar equation. The material
  type decides the names.
- Mass transport across phases with different solubility is solved in the partial pressure, with
  the permeability $P = D\,S$ (Fick and Henry). Flow in pores and cracks follows Darcy's law and
  has the same form; both together give the permeation of a cracked material.
- The potential is a mean gradient times position plus a periodic fluctuation. CG solves for the
  fluctuation with the true $\mathbf{K}(\mathbf{x})$; the homogeneous operator is the
  preconditioner.
- A `control` mask of three entries switches each direction between prescribed gradient and
  prescribed flux.
- A backward Euler time step is the steady operator plus $c/\Delta t$: one better-conditioned
  linear solve per step.
- Three unit-gradient solves give the effective tensor. Along continuous fibers it equals the
  arithmetic mean.

## Check yourself

<details>
<summary>A cell is loaded with a mean temperature gradient along x and has insulated faces normal to y and z. Which control mask describes this?</summary>

`control=(0, 1, 1)` with the default `flux_goal` of zero. The gradient is prescribed along $x$;
along $y$ and $z$ the mean flux is prescribed to vanish and the mean gradients there are part of
the solution.
</details>

<details>
<summary>Why does the steady solver return the fluctuation only up to a constant, while the transient solver does not?</summary>

The steady operator contains only derivatives of $\tilde u$, so a constant is in its null space.
The transient operator adds $c/\Delta t$ times $\tilde u$ itself. The constant then carries the
stored quantity $\int c\,\tilde u\,\mathrm{d}V$, which the balance law fixes.
</details>

<details>
<summary>Halving the time step of a transient solve: does a single step get harder or easier for CG?</summary>

Easier. The mass term $c/\Delta t$ doubles and dominates more of the spectrum, which lowers the
condition number, and the previous step is a better start value.
</details>

<details>
<summary>Why is the effective conductivity along straight, continuous fibers the arithmetic mean?</summary>

A uniform gradient along the fibers is already a solution: the flux in each phase is constant
along the fiber direction, so its divergence is zero and no fluctuation is needed. The mean flux
is then the volume average of $\mathbf{K}$ times the gradient.
</details>

<details>
<summary>A matrix has D = 2 and S = 1, an inclusion D = 1 and S = 4 (arbitrary units). Which phase carries more flux under the same pressure gradient, and what happens to the concentration at the interface?</summary>

The inclusion: its permeability is $P = D\,S = 4$, against 2 for the matrix, although its
diffusivity is the lower one. At the interface the pressure is continuous and the concentration
jumps by a factor of four, the ratio of the solubilities.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  doi:10.1088/1361-651X/ac34e1. Section 3.4 for displacement-based solvers, Section 3.6.2 for
  mixed control, Section 4.6 for multi-physics couplings.
- Example: [Steady-State Thermal Conduction Homogenization](../examples/thermal-conduction.md).

Next: [Thermochemical Cure](coupled/cure.md) uses the transient solver for the temperature field
of a curing composite.
