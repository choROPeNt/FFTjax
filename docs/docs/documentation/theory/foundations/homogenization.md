# Homogenization in a Nutshell

:::info[What you will learn]
- what problem every FFTjax solver solves: the *cell problem* on a periodic piece of material,
- why the unknown is a fluctuation and the load is an average,
- how effective properties follow from a handful of cell solves,
- the one pattern, gradient and flux, that mechanics, heat conduction and diffusion share,
- what "representative" means for a cell.
:::

A fiber composite, a foam or a polycrystal looks uniform from far away and heterogeneous up close.
Homogenization connects the two views. It takes a small piece of the microstructure, loads it, and
asks how that piece responds on average. FFTjax is a tool for exactly this computation. This page
states the problem; the pages that follow explain how the grid, the operators and the iterative
solvers solve it.

## 1. Two scales

Think of a point in a component, for example a point in a laminate under load. At this
*macroscopic* point the engineer knows a strain $\bar\varepsilon$ and wants a stress
$\bar\sigma$. Under a microscope the same point is a whole landscape of fibers and matrix, the
*microscopic* scale, with fields $\varepsilon(\mathbf{x})$ and $\sigma(\mathbf{x})$ that vary from
voxel to voxel.

Homogenization assumes that the two scales are well separated: the microstructure is much smaller
than the distance over which the macroscopic fields change. The macroscopic quantities are then
the volume averages of the microscopic ones,

$$
\bar\varepsilon = \langle \varepsilon \rangle_\Omega, \qquad
\bar\sigma = \langle \sigma \rangle_\Omega, \qquad
\langle q \rangle_\Omega = \frac{1}{|\Omega|}\int_\Omega q(\mathbf{x})\,\mathrm{d}V ,
$$

taken over a cell $\Omega$ of the microstructure.

## 2. The cell problem

The cell $\Omega$ is a box that is repeated periodically in all directions. Each point of it
belongs to one phase with its own material law. The task is to find the strain and stress fields
in the cell that satisfy four conditions ([Lucarini et al. 2022](../references.mdx#lucarini-2022), Sec. 3.1):

$$
\begin{aligned}
&\nabla\cdot\sigma(\mathbf{x}) = 0 &&\text{equilibrium,}\\
&\sigma(\mathbf{x}) = \mathbb{C}(\mathbf{x}) : \varepsilon(\mathbf{x}) &&\text{material law, here linear elastic,}\\
&\langle \varepsilon \rangle_\Omega = \bar\varepsilon &&\text{the prescribed macroscopic strain,}\\
&\varepsilon \ \text{periodic}, \quad \sigma\cdot\mathbf{n}\ \text{anti-periodic} &&\text{on the cell boundary.}
\end{aligned}
$$

Three things are worth noticing.

**The load is an average.** Nothing is clamped and no force is applied anywhere. The only input is
the mean strain $\bar\varepsilon$ (or a mean stress, see
[Mixed Boundary Conditions](../mechanics/mixed-bc.md)).

**The unknown is a fluctuation.** The strain is the prescribed mean plus a periodic part that
averages to zero,

$$
\varepsilon(\mathbf{x}) = \bar\varepsilon + \nabla^{\mathrm{s}}\tilde{\mathbf{u}}(\mathbf{x}),
\qquad \langle \nabla^{\mathrm{s}}\tilde{\mathbf{u}} \rangle_\Omega = 0 ,
$$

with the periodic displacement fluctuation $\tilde{\mathbf{u}}$ and the symmetric gradient
$\nabla^{\mathrm{s}}$. In a homogeneous material the fluctuation is zero and the strain is
$\bar\varepsilon$ everywhere. The fluctuation is the answer of the microstructure to the load.

**Periodicity replaces boundary conditions.** A periodic strain and an anti-periodic traction mean
that the cell fits to its own copies on all sides, with no gaps and no jumps in the traction.

:::note[Why periodic?]
Among the usual choices for the boundary of a cell (uniform displacement, uniform traction,
periodic), periodic conditions give the fastest convergence of the effective properties with the
cell size. They are also the only ones the FFT handles without extra work. A microstructure that is
not periodic, such as a window cut from a micrograph, is still solved as if it were; the mismatch
at the edges is part of the modeling error and shrinks with the window size.
:::

## 3. From fields to effective properties

Once the fields are known, the macroscopic stress is their average. On the voxel grid, where all
voxels have the same volume, this is an arithmetic mean
(see [Grid Discretization](discretization.mdx#2-periodicity-and-the-split-into-mean-and-fluctuation)):

$$
\bar\sigma = \frac{1}{N_v}\sum_{I=1}^{N_v}\sigma_I .
$$

For a linear material the relation between the two averages is itself linear,

$$
\bar\sigma = \mathbb{C}^{\mathrm{eff}} : \bar\varepsilon ,
$$

and $\mathbb{C}^{\mathrm{eff}}$ is the **effective stiffness**. It has 21 independent entries in
the general case. Each cell solve with one unit strain returns one column of its 6 × 6 matrix
form, so **six solves** give the full tensor: three normal strains and three shears.

| Load case | $\bar\varepsilon$ | Column of $\mathbb{C}^{\mathrm{eff}}$ |
|---|---|---|
| 1 to 3 | $\bar\varepsilon_{11}$, $\bar\varepsilon_{22}$ or $\bar\varepsilon_{33} = 1$ | 11, 22, 33 |
| 4 to 6 | $\bar\varepsilon_{12}$, $\bar\varepsilon_{13}$ or $\bar\varepsilon_{23} = \tfrac12$ (and its symmetric partner) | 12, 13, 23 |

The six cases are independent of each other, which makes them an ideal batch: see
[Batching and Domain Decomposition](../data-driven/batching-decomposition.md).

:::tip[A sanity check that costs nothing]
The effective stiffness always lies between two bounds that need no solve at all. The Voigt bound
is the volume average of the phase stiffnesses, $\langle\mathbb{C}\rangle$ (all phases at the same
strain). The Reuss bound is the inverse of the averaged compliance,
$\langle\mathbb{C}^{-1}\rangle^{-1}$ (all phases at the same stress). A result outside this
interval points to a wrong unit, a swapped phase or a solve that did not converge.
:::

### Energy is preserved between the scales

For a periodic cell the average of the microscopic work equals the work of the averages,

$$
\langle \sigma : \varepsilon \rangle_\Omega = \bar\sigma : \bar\varepsilon .
$$

This is the Hill-Mandel condition. It holds for any equilibrated stress and any compatible strain
in a periodic cell, and it is the reason why the effective stiffness defined through averages is
the same as the one defined through the stored energy. For nonlinear materials there is no single
$\mathbb{C}^{\mathrm{eff}}$, but the averages remain meaningful: the cell is driven along a path
$\bar\varepsilon(t)$ and returns the curve $\bar\sigma(t)$.

## 4. One pattern for all physics

Elasticity is one member of a family. Heat conduction, mass transport and electrical conduction
have the same structure with smaller tensors: a **gradient** of a primary field, a **flux**
conjugate to it, a material law between the two, and a balance equation for the flux.

| Problem | Primary field | Gradient $g$ | Flux $f$ | Material law | Balance |
|---|---|---|---|---|---|
| Elasticity | displacement $\mathbf{u}$ | strain $\varepsilon$ | stress $\sigma$ | $\sigma = \mathbb{C}:\varepsilon$ | $\nabla\cdot\sigma = 0$ |
| Heat conduction | temperature $\vartheta$ | $\nabla\vartheta$ | heat flux $\mathbf{q}$ | $\mathbf{q} = -\kappa\,\nabla\vartheta$ | $\nabla\cdot\mathbf{q} = 0$ |
| Mass diffusion | concentration $c$ | $\nabla c$ | mass flux $\mathbf{J}$ | $\mathbf{J} = -D\,\nabla c$ (Fick) | $\nabla\cdot\mathbf{J} = 0$ |
| Permeation | partial pressure $p$ | $\nabla p$ | mass flux $\mathbf{J}$ | $\mathbf{J} = -D\,S\,\nabla p$ (Fick and Henry, $c = S\,p$) | $\nabla\cdot\mathbf{J} = 0$ |
| Flow in pores and cracks | pressure $p$ | $\nabla p$ | volume flux $\mathbf{v}$ | $\mathbf{v} = -(k/\mu_g)\,\nabla p$ (Darcy) | $\nabla\cdot\mathbf{v} = 0$ |
| Electrical conduction | potential $\varphi$ | $\nabla\varphi$ | current density $\mathbf{j}$ | $\mathbf{j} = -\kappa_{\mathrm{el}}\nabla\varphi$ | $\nabla\cdot\mathbf{j} = 0$ |

In every row the cell problem reads the same: split the gradient into a prescribed mean
$\bar g$ and a periodic fluctuation, and find the fluctuation for which the flux is balanced.
FFTjax uses this directly. All these solves return the same result type, with the fields `grad`
and `flux`, and they come in two sizes: a *vector-valued* solver for mechanics (the unknown is a
displacement or a strain) and a *scalar* solver for everything else.
[Transport](../transport.md) covers the scalar family, including the transient case.

The load follows the same pattern. Each component of the macroscopic gradient $\bar g$ is either
prescribed directly, or left free and determined so that the mean flux in that component reaches
a target $f_{\mathrm{goal}}$. A boolean mask selects which is which. Uniaxial tension, for
example, prescribes one strain component and requires zero mean stress in all others.

## 5. How large must the cell be?

Two words are used throughout this documentation. A **realization** is one cell of a material:
one arrangement of fibers, one window of a micrograph. An **ensemble** is a set of realizations
of the same material.

A cell is *representative* (an RVE) when its effective properties no longer change if it is made
larger or replaced by another realization. Smaller cells are *statistical* volume elements (SVE):
each realization gives a slightly different answer, and the property of the material is the mean
over the ensemble, with a scatter that shrinks as the cells grow.

Both routes are valid and FFTjax supports both: one large realization, or an ensemble of small
ones solved as a batch. How to estimate the required size from the microstructure alone, before any
simulation, is the subject of
[Microstructure Descriptors](../data-driven/descriptors.md).

:::note[Two different convergence questions]
Cell *size* (is the piece of material large enough?) and grid *resolution* (are the voxels small
enough?) are independent. Doubling the number of voxels can serve either, and a study should say
which one it varied. Resolution is discussed in
[Grid Discretization](discretization.mdx#6-how-fine-does-the-grid-have-to-be).
:::

## Summary

- Homogenization replaces a heterogeneous material by its average response. The link between the
  scales is the volume average.
- The cell problem: equilibrium in a periodic cell whose mean strain is prescribed. The unknown is
  the periodic fluctuation around that mean.
- Six unit-strain solves give the effective stiffness of a linear material; three unit-gradient
  solves give an effective conductivity or diffusivity.
- Mechanics and transport share one structure, gradient and flux, and FFTjax solves them with one
  vector-valued and one scalar solver.
- A cell must be large enough to be representative, or the property must be averaged over an
  ensemble of smaller realizations.

## Check yourself

<details>
<summary>A cell of a homogeneous material is loaded by a mean strain. What is the fluctuation?</summary>

Zero. The uniform strain $\bar\varepsilon$ gives a uniform stress, which is in equilibrium. The
fluctuation exists only because the stiffness varies in space.
</details>

<details>
<summary>How many solves are needed for the effective conductivity tensor, and why fewer than for the stiffness?</summary>

Three. The macroscopic gradient is a vector with three components, so three unit gradients span all
loads. The macroscopic strain is a symmetric tensor with six independent components.
</details>

<details>
<summary>Two fiber arrangements with the same fiber volume fraction give different transverse stiffness. Does this contradict the bounds?</summary>

No. The Voigt and Reuss bounds depend only on the volume fractions and enclose all arrangements.
Where a specific arrangement falls between them is exactly the information the cell solve adds.
</details>

<details>
<summary>An ensemble of 64 small realizations and one cell with 64 times the volume use the same number of voxels. What does each give you that the other does not?</summary>

The ensemble gives a mean and a scatter, and its realizations can be solved in one batch. The large cell
gives one value with less bias from the periodic boundary and contains long-range features the
small realizations cannot hold.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  [doi:10.1088/1361-651X/ac34e1](https://doi.org/10.1088/1361-651X/ac34e1). Section 3.1 states the
  cell problem used here. This open-access review is the companion text for the whole theory part.
- M. Schneider (2021). A review of nonlinear FFT-based computational homogenization methods.
  *Acta Mech.* 232, 2051-2100.
- T. Kanit, S. Forest, I. Galliet, V. Mounoury, D. Jeulin (2003). Determination of the size of the
  representative volume element for random composites: statistical and numerical approach.
  *Int. J. Solids Struct.* 40, 3647-3679.

Next: [Grid Discretization](discretization.mdx) puts the cell on a voxel grid.
