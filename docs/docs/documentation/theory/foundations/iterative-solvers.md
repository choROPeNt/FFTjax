# Iterative Solvers

:::info[What you will learn]
- why FFT-based methods never build a matrix, and what they use in its place,
- how the conjugate gradient method works and what controls its speed,
- what a preconditioner does,
- which Krylov solver FFTjax uses where, and which one may be differentiated,
- how outer loops (Newton, staggered, load stepping) are wrapped around the linear solve, and the
  two tools that make them fast: acceleration and warm start.
:::

The [cell problem](homogenization.md) on a [voxel grid](discretization.mdx) is a linear system with
one unknown tensor per voxel. For a 512³ grid that is about 800 million strain components. No
matrix of that size can be stored, let alone factorized. FFT-based methods get around this with
one observation: an iterative solver does not need the matrix. It only needs to *apply* it.

## 1. Operators in place of matrices

Write the discrete cell problem as

$$
A(x) = b ,
$$

where $x$ is the unknown field, $b$ a known right-hand side, and $A$ a linear map from fields to
fields. In FFTjax $A$ is a short Python function. For the Lippmann-Schwinger formulation it reads,
in words:

1. multiply the field by the stiffness, voxel by voxel (real space),
2. transform to Fourier space,
3. multiply by the Green's operator, frequency by frequency,
4. transform back.

One application costs two FFTs and some local arithmetic, $\mathcal{O}(N_v \log N_v)$, and needs
memory for a few fields only. The [operators page](operators.md) describes step 3; the
[formulations page](../mechanics/formulations.md) derives what $A$ and $b$ are for each scheme.

Solvers that work with nothing but applications of $A$ are called *Krylov methods*. They build
the solution from the vectors $b, A(b), A(A(b)), \dots$

## 2. Conjugate gradients

For a symmetric positive definite $A$, the conjugate gradient method (CG) is the Krylov method of
choice. Each iteration applies $A$ once and updates three fields:

| Field | Meaning |
|---|---|
| $x$ | current approximation of the solution |
| $r = b - A(x)$ | residual: how far $x$ is from solving the system |
| $p$ | search direction |

In each step CG moves $x$ along $p$ by the optimal distance, updates the residual, and chooses the
next direction so that it does not undo the progress made along the earlier ones:

$$
\alpha = \frac{r\cdot r}{p\cdot A(p)}, \qquad
x \leftarrow x + \alpha\, p, \qquad
r_{\mathrm{new}} = r - \alpha\, A(p), \qquad
p \leftarrow r_{\mathrm{new}} + \frac{r_{\mathrm{new}}\cdot r_{\mathrm{new}}}{r\cdot r}\, p .
$$

The loop stops when the residual is small compared to the right-hand side,

$$
\frac{\lVert b - A(x) \rVert}{\lVert b \rVert} \le \texttt{toler\_lin},
$$

or when `maxiter_lin` iterations are used up. Every solve reports a
`SolveStatus(converged, iterations, residual)`, which is what the progress monitor prints and what
ends up in the statistics table of a run.

### What controls the number of iterations

The speed of CG depends on the *condition number* $\kappa$ of $A$, the ratio of its largest to its
smallest eigenvalue. The number of iterations for a fixed tolerance grows roughly like
$\sqrt{\kappa}$, and for the cell problem $\kappa$ is tied to the **stiffness contrast** between
the phases.

![CG iterations against stiffness contrast](/img/theory/solvers_cg_contrast.png)

*CG iterations to a relative residual of $10^{-8}$ for one stiff fiber in a soft matrix on a
64 × 64 grid, uniaxial strain, as a function of the ratio of the two Young's moduli
(`examples/theory_solvers_figures.py`).*

The figure holds two lessons.

- With the `standard` scheme the iteration count keeps growing with the contrast: 56 iterations at
  a contrast of 10, 371 at 1000, more than 4000 at 10 000.
- With the `rotated` scheme it levels off: 21 iterations at a contrast of 10 and 35 at 10 000. The
  [discretization](discretization.mdx#4-two-ways-to-differentiate-standard-and-rotated) changes
  the operator, and with it the condition number. This is why `rotated` is the default and why it
  is the scheme to use for cracks and pores, where the contrast is practically infinite.

:::note[The mean is not part of the system]
The operators of the cell problem are singular on purpose: they return zero for a constant field,
because the mean is prescribed by the load and not solved for
(see [Grid Discretization](discretization.mdx#3-the-discrete-fourier-transform)). CG is unaffected
as long as the right-hand side has zero mean too, which the construction guarantees. The
singularity matters in one place only: when a solve is differentiated. See
[Differentiating Through a Solve](../data-driven/differentiation.md).
:::

## 3. Preconditioning

A preconditioner $M$ is a cheap, approximate inverse of $A$. CG is then applied to the system
$M(A(x)) = M(b)$, which has the same solution but a smaller condition number.

FFT-based methods have a natural preconditioner: the exact inverse of the problem for a
*homogeneous* reference material, which is diagonal in Fourier space and costs one FFT round trip.

- In the **Lippmann-Schwinger** formulation this preconditioner is built in. The Green's operator
  $\Gamma^0$ *is* the solution operator of the reference medium, so the system comes
  preconditioned and no separate $M$ is passed.
- In the **displacement-based** formulation the operator is the plain
  $\nabla\cdot\mathbb{C}:\nabla^{\mathrm{s}}$, whose condition number also grows with the grid
  size. Here $M$ is given explicitly as the inverse of the reference operator,
  $(\boldsymbol\xi\cdot\mathbb{C}^0\cdot\boldsymbol\xi)^{-1}$ per frequency, with $\mathbb{C}^0$ the
  mean stiffness by default. The orange curve in the figure is this preconditioned solve.
- The **scalar** solvers for transport and damage do the same with a reference conductivity or
  toughness.

## 4. The solvers in the code

All Krylov drivers live in `fftjax.solvers.krylov`, share the signature
`(A, b, x0, tol, maxiter, M=None)` and return `(x, SolveStatus)`.

| Function | Loop | Use it for | Differentiable with `jax.grad` |
|---|---|---|---|
| `cg_solve` | `while_loop`, stops when converged | the default forward solve | forward mode yes; reverse mode correct for the displacement-based solver, wrong for Lippmann-Schwinger |
| `cg_solve_pmap` | as `cg_solve`, inner products summed over devices | solves on a grid split across devices | not supported yet |
| `cg_solve_best` | as `cg_solve`, returns the best iterate if the cap is hit | ill-conditioned Newton corrections (cracked, plastic cells) | no |
| `cg_solve_scan` | fixed-length `scan`, unrolled | building block for a differentiated solve; not used by the problem functions | yes, through the executed iterations |
| `cg_solve_diff` | implicit differentiation | non-singular operators only | not for the cell problem |
| `bicgstab_solve` | BiCGSTAB, `while_loop` | non-symmetric tangents (non-associated plasticity) | no |

:::tip[Which one do I need?]
None, as a user. The problem functions (`solve_elastic`, `solve_transport`,
`solve_phasefield_fracture`, ...) pick the driver. The table matters when you write a new solver
or take a gradient through one.
:::

**Why BiCGSTAB.** CG requires a symmetric operator. A stiffness that comes from a potential is
always symmetric, but the consistent tangent of a plasticity model with a non-associated flow rule
is not. BiCGSTAB handles such systems at the price of two operator applications per iteration.

## 5. Loops around the linear solve

A single linear solve answers one linear question. Most simulations wrap it in one or more outer
loops.

| Outer loop | Why it is needed | Where |
|---|---|---|
| Newton iteration | the material law is nonlinear in the strain | [Plasticity](../mechanics/plasticity.md) |
| Stress regulation | some components of the mean *stress* are prescribed, the matching mean strains are unknown | [Mixed Boundary Conditions](../mechanics/mixed-bc.md) |
| Staggered iteration | two fields depend on each other (strain and damage) | [Phase-Field Fracture](../coupled/fracture.md) |
| Load or time stepping | the load is applied in increments, or the problem is transient | all path-dependent problems |

Load stepping is shared by all problems. `fftjax.problems.utils.incremental` offers equal
increments (`solve_fixed`) and an adaptive step that grows after a converged increment and is cut
back after a failed one (`solve_automatic`).

### Fixed-point acceleration

A staggered loop is a *fixed-point iteration*: one sweep maps the current damage field $d$ to a
new one, $d \leftarrow G(d)$, and the loop ends when $d$ stops changing. Plain repetition (Picard
iteration) converges linearly and becomes very slow just before a crack runs through the cell.

Acceleration methods use the last few pairs $(d_k, G(d_k))$, which the loop has computed anyway,
to extrapolate to a better next iterate. FFTjax provides two (`fftjax.solvers.fixed_point`):

- **Anderson mixing** ([Walker and Ni 2011](../references.mdx#walker-ni-2011)): a least-squares fit on the differences of the last
  residuals, with optional damping.
- **NGMRES**: a constrained least-squares recombination of the last map values, as used by
  [Schneider and Kästner (2025)](../references.mdx#schneider-kastner-2025).

Both cost no extra sweep. Both are guarded: the extrapolated damage is clamped to $[0, 1]$ and may
not fall below the damage at the start of the increment, and a step that makes the residual grow
too much is rejected in favor of a plain Picard step.

### Warm start

Every outer loop solves a sequence of *nearby* linear problems. The solution of the previous one
is an excellent first guess for the next. Starting CG from it, and not from zero, is called a warm
start, and it is the single most effective measure in a coupled simulation:

- Phase-field fracture with free surfaces, 288 × 288 cell: 6.7 times fewer CG iterations before
  the crack appears, and about 300 to 450 iterations per sweep with an open crack where a cold
  start needs about 6000. The results agree to $5\cdot10^{-5}$.
- Displacement-based formulation: 33 % fewer CG iterations on the test case.
- Chained permeation solves: 19 % less run time.

:::warning[When you write a loop]
Whenever a linear solve sits inside a staggered, outer or incremental loop, pass the last solution
in as the start value (`x0`). In the library the option is off by default so that results stay
bit-for-bit reproducible; the problem functions expose it as `warm_start=True`.
:::

## Summary

- The cell problem is solved without a matrix. The solver only needs a function that applies the
  operator, at the cost of two FFTs.
- CG is the workhorse. Its iteration count grows with the condition number, which grows with the
  stiffness contrast; the `rotated` discretization keeps it bounded.
- The reference medium acts as preconditioner: built into the Green's operator, or passed
  explicitly in the displacement-based and scalar solvers.
- `cg_solve` for forward solves, `bicgstab_solve` for non-symmetric tangents; which solves can be
  differentiated, and how, is a topic of its own.
- Outer loops are accelerated by Anderson or NGMRES extrapolation and, above all, by warm starts.

## Check yourself

<details>
<summary>A CG solve on a 256³ grid takes 80 iterations. Roughly how many FFTs is that, and how does the cost change on a 512³ grid at the same iteration count?</summary>

Two FFTs per iteration (one forward, one inverse, each of a tensor field), so 160 transforms. The
finer grid has eight times the voxels, and each FFT costs $N_v \log N_v$, so slightly more than
eight times the work.
</details>

<details>
<summary>Why does the Lippmann-Schwinger formulation not take a preconditioner argument?</summary>

Its operator already contains the Green's operator of the reference medium, which is the inverse of
the homogeneous problem. The system is preconditioned by construction.
</details>

<details>
<summary>What does the unrolled driver `cg_solve_scan` cost compared to `cg_solve`?</summary>

It always runs `maxiter` steps (frozen after convergence), so it is slower, and reverse-mode
differentiation through it stores every iterate. In return its gradient follows the iterations
that were actually executed and does not rely on properties of the operator.
</details>

<details>
<summary>Why is a warm start more effective late in a staggered loop than at its first sweep?</summary>

Late in the loop the fields change little from sweep to sweep, so the previous solution is very
close to the new one and CG has only a small correction left to find.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  Section 3.2.3 (Krylov-based schemes) and Section 3.7 (numerical performance).
- H. F. Walker, P. Ni (2011). Anderson acceleration for fixed-point iterations.
  *SIAM J. Numer. Anal.* 49, 1715-1735.
- M. Schneider (2021). A review of nonlinear FFT-based computational homogenization methods.
  *Acta Mech.* 232, 2051-2100.

Next: [Three Formulations](../mechanics/formulations.md) derives the operator $A$ and the
right-hand side $b$ for the mechanical problem.
