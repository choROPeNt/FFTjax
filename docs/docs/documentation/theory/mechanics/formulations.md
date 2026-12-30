# Three Formulations

:::info[What you will learn]
- the cell problem that every mechanical solver in FFTjax solves,
- how the Lippmann-Schwinger equation follows from a reference medium, and how it becomes the
  linear system that FFTjax hands to CG,
- how the Fourier-Galerkin scheme reaches the same solution without a reference medium,
- how the displacement-based scheme changes the unknown from strain to displacement,
- which of the three to pick for a given task.
:::

FFTjax offers three ways to solve mechanical equilibrium on a voxel grid: Lippmann-Schwinger (LS),
Fourier-Galerkin (FG) and displacement-based (DBFFT). All three give the same strain and stress
fields up to the solver tolerance and the discrete derivative they use. They differ in the unknown,
in the frequency-space operator, and in what they need from a reference medium. This page derives
each of them from the same starting point. It follows the classification of the review by [Lucarini,
Upadhyay and Segurado (2022)](../references.mdx#lucarini-2022), Sections 3.1 to 3.4.

The page builds on [Homogenization](../foundations/homogenization.md),
[Grid Discretization](../foundations/discretization.mdx) and
[Frequency-Space Operators](../foundations/operators.md).

## 1. The cell problem

A periodic cell $\Omega$ is made of phases with stiffness $\mathbb{C}(\mathbf{x})$. A macroscopic
strain $\bar\varepsilon$ is prescribed. We look for the strain and stress fields that satisfy
(review Eq. 38)

$$
\begin{cases}
\nabla\cdot\sigma(\mathbf{x}) = 0 & \text{equilibrium}\\[2pt]
\sigma(\mathbf{x}) = \mathbb{C}(\mathbf{x}) : \varepsilon(\mathbf{x}) & \text{material law}\\[2pt]
\langle \varepsilon \rangle_\Omega = \bar\varepsilon & \text{macroscopic load}\\[2pt]
\varepsilon \ \text{periodic and compatible}, \quad \sigma\cdot\mathbf{n} \ \text{anti-periodic.}
\end{cases}
$$

"Compatible" means that the strain is the symmetric gradient of a displacement. With the split into
mean and fluctuation,

$$
\mathbf{u}(\mathbf{x}) = \bar\varepsilon\cdot\mathbf{x} + \tilde{\mathbf{u}}(\mathbf{x}),
\qquad
\varepsilon(\mathbf{x}) = \bar\varepsilon + \nabla^{\mathrm{s}}\tilde{\mathbf{u}}(\mathbf{x}),
$$

the only unknown is the periodic fluctuation. In Fourier space the fluctuation strain is
$\hat{\tilde\varepsilon} = \mathrm{sym}(i\boldsymbol\xi\otimes\hat{\tilde{\mathbf{u}}})$, and the
mean $\bar\varepsilon$ sits alone in the zero-frequency coefficient.

All solvers write the solution as $\varepsilon = \varepsilon_0 + \Delta\varepsilon$, where
$\varepsilon_0 = \bar\varepsilon$ in every voxel and $\Delta\varepsilon$ is the correction that CG
computes. In the code these are `eps`, `eps0` and `delta`.

## Three formulations, one problem

| | Lippmann-Schwinger | Fourier-Galerkin | Displacement-based |
|---|---|---|---|
| Starting point | strong form with a reference medium | weak form | strong form |
| Unknown | strain correction $\Delta\varepsilon$ | strain correction $\Delta\varepsilon$ | displacement fluctuation $\tilde{\mathbf{u}}$ |
| Frequency-space operator | Green's operator $\hat\Gamma_0$ | projector $\hat G_s$ | gradient and divergence, $i\boldsymbol\xi$ |
| Reference medium | yes, in the operator | none | only in the preconditioner |
| `formulation=` | `"lippmann_schwinger"` | `"fourier_galerkin"` | `"displacement"` |
| Solver class | `LippmannSchwingerSolver` | `FourierGalerkinSolver` | `DisplacementBasedSolver` |

The three classes live in `solvers/elliptic/vector/` and share one interface,
`.solve(K_field, grad_bar, flux_goal)`, which returns an `EllipticSolution`. The entry point
`fftjax.problems.elastic.solve_elastic` assembles the stiffness, builds the solver chosen by
`formulation` and runs it. The same interface serves the scalar
[transport solver](../transport.md), which is why its arguments carry the neutral names "gradient"
and "flux".

## 2. Lippmann-Schwinger

### 2.1 Reference medium and polarization

Pick a homogeneous stiffness $\mathbb{C}_0$, the reference medium, and split the stress into the
part this medium would carry and the rest:

$$
\sigma = \mathbb{C}_0 : \varepsilon + \tau,
\qquad
\tau(\mathbf{x}) = \big(\mathbb{C}(\mathbf{x}) - \mathbb{C}_0\big) : \varepsilon(\mathbf{x}) .
$$

The field $\tau$ is the **polarization**. Equilibrium becomes

$$
\nabla\cdot\big(\mathbb{C}_0 : \nabla^{\mathrm{s}}\tilde{\mathbf{u}}\big) = -\nabla\cdot\tau .
$$

The left side is a differential operator with constant coefficients. On a periodic cell such an
operator is inverted frequency by frequency. The result is the Green's operator
$\hat\Gamma_0(\boldsymbol\xi)$ of the reference medium, which maps a polarization to the strain
fluctuation it causes:

$$
\varepsilon(\mathbf{x}) = \bar\varepsilon - \big(\Gamma_0 * \tau\big)(\mathbf{x}),
\qquad
\Gamma_0 * \tau = \mathcal{F}^{-1}\big[\hat\Gamma_0 : \mathcal{F}[\tau]\big] .
$$

This is the **Lippmann-Schwinger equation**. It is an equation for $\varepsilon$ and not yet a
solution, because $\tau$ contains $\varepsilon$.

:::note[The basic scheme]
The original method of [Moulinec and Suquet (1998)](../references.mdx#moulinec-suquet-1998) reads the equation as a fixed-point iteration:
insert the current strain on the right, obtain a new strain on the left. Its number of iterations
grows with the stiffness contrast of the phases (review Section 3.2.1). FFTjax does not use it.
:::

### 2.2 From the integral equation to a linear system

Collect all terms with $\varepsilon$ on the left. The Lippmann-Schwinger equation is then a linear
system for the strain ([Zeman et al. 2010](../references.mdx#zeman-2010); review Eq. 68):

$$
\varepsilon + \Gamma_0 * \big[(\mathbb{C} - \mathbb{C}_0) : \varepsilon\big] = \bar\varepsilon .
$$

The left side is a linear operator that needs two FFTs per application. A Krylov method such as CG
only needs this application, so no matrix is assembled.

FFTjax solves an equivalent but shorter system. Insert
$\varepsilon = \bar\varepsilon + \Delta\varepsilon$ and use two properties of $\hat\Gamma_0$:

1. $\hat\Gamma_0$ is zero at $\boldsymbol\xi = 0$, so it removes any constant field:
   $\Gamma_0 * (\mathbb{C}_0 : \bar\varepsilon) = 0$.
2. For a compatible fluctuation, $\Gamma_0 * (\mathbb{C}_0 : \Delta\varepsilon) = \Delta\varepsilon$.
   This is the definition of $\Gamma_0$ read backwards: the strain that the reference medium needs
   to carry the stress $\mathbb{C}_0:\Delta\varepsilon$ is $\Delta\varepsilon$ itself.

The terms $\Delta\varepsilon$ and $-\Gamma_0 * (\mathbb{C}_0:\Delta\varepsilon)$ cancel, and what
remains is

$$
\underbrace{\Gamma_0 * \big(\mathbb{C} : \Delta\varepsilon\big)}_{A(\Delta\varepsilon)}
= \underbrace{-\,\Gamma_0 * \big(\mathbb{C} : \varepsilon_0 - \tau_0\big)}_{b},
\qquad \varepsilon_0 = \bar\varepsilon .
$$

Here $\tau_0$ is an optional prestress in the material law $\sigma = \mathbb{C}:\varepsilon -
\tau_0$, for example $\mathbb{C}:\varepsilon^{\ast}$ of an eigenstrain; it is zero for plain
elasticity. This is exactly what `solve_lippmann_schwinger` implements (argument `prestress`). The
equation has a direct reading: **the Green's operator applied to the stress must vanish**, that is,
the stress has no part that would drive a further compatible strain.

:::note[Why CG may start from zero only, or from a compatible field]
Step 2 holds for compatible $\Delta\varepsilon$. CG builds its iterates from $b$ and from repeated
applications of $A$, and both are outputs of $\Gamma_0$, hence compatible. A start value has to be
compatible as well. That is why the warm start `delta0` of `solve_lippmann_schwinger` must be the
`delta` of an earlier solve and not an arbitrary field.
:::

:::warning[Even grids and the standard scheme]
On a grid with an even number of voxels, the `standard` operators are not exact projectors: at the
Nyquist frequencies the operator is not Hermitian-symmetric, and part of its output is lost when
the real part is taken. Property 2 then holds only approximately (checked on an $8^3$ grid: an
error of a few percent for $\Gamma_0$, exact to round-off on a $9^3$ grid and for the `rotated`
scheme on both). The review sets the projector to zero at the Nyquist frequencies for this reason
(its Eq. 110). Prefer `rotated`, the default, or an odd grid when you need `standard`.
:::

### 2.3 The reference medium in FFTjax

`build_reference_green_operator(n, L, materials, scheme)` chooses the reference medium for you: it
averages the stiffness tensors of the materials and takes the isotropic part
(`isotropic_equivalent_lame`), which gives $\lambda_0$ and $\mu_0$. Anisotropic phases are
therefore allowed; they only make the reference medium a less accurate stand-in.

The reference medium does not change the converged solution (review Section 3.2.3). It changes how
many iterations CG needs, and this number grows with the stiffness contrast between the phases.

The operator $A = \Gamma_0\,\mathbb{C}$ is a product of two symmetric operators and is not a
symmetric matrix in the ordinary sense. It is symmetric and positive definite on compatible fields
in the inner product weighted by $\mathbb{C}_0$, and CG converges on it in practice, as first shown
by [Zeman et al. (2010)](../references.mdx#zeman-2010).

### 2.4 The algorithm

The full strain-controlled solve of `solve_elastic` with `formulation="lippmann_schwinger"` and
`scheme="rotated"` (both defaults), Algorithm 1 of the FFTjax paper:

1. **Stiffness per phase.** For each phase $i$, call
   `materials[i].elastic_stiffness_tensor()` to get $\mathbb{C}_i$.
2. **Stiffness field.** `assemble_C_field(materials, phase)` stores one matrix per phase and the
   phase index per voxel. No dense field is built (see
   [Material Models](material-models.md#4-how-the-stiffness-field-is-stored)).
3. **Reference medium.** $\lambda_0, \mu_0$ from the isotropic part of the mean of the
   $\mathbb{C}_i$.
4. **Green's operator.** `GreenOperatorWillot` for $(\lambda_0, \mu_0)$, wrapped in
   `Gamma0Operator`, which performs the FFT round trip.
5. **Start.** $\varepsilon_0 = \bar\varepsilon$ in every voxel.
6. **Operator.** $A(v) = \mathcal{F}^{-1}\big[\hat\Gamma_0 : \mathcal{F}[\mathbb{C}:v]\big]$.
7. **Right-hand side.** $b = -\Gamma_0 * (\mathbb{C}:\varepsilon_0 - \tau_0)$.
8. **Solve.** `cg_solve(A, b, x0, toler_lin, maxiter_lin)` with $x_0 = 0$, or the warm start. On
   more than one device the whole CG runs sharded
   (see [Batching and Domain Decomposition](../data-driven/batching-decomposition.md)).
9. **Result.** $\varepsilon = \varepsilon_0 + \Delta\varepsilon$ and
   $\sigma = \mathbb{C}:\varepsilon$, together with the `SolveStatus` of the CG solve.

Each CG iteration costs one application of the material law in real space, one forward FFT, one
multiplication with $\hat\Gamma_0$ per frequency, and one inverse FFT.

## 3. Fourier-Galerkin

### 3.1 Weak form

The Fourier-Galerkin scheme ([Vondřejc et al. 2014](../references.mdx#vondrejc-2014); review Section 3.3) starts from the weak form
of equilibrium. The stress has to do no work on any compatible, periodic test strain
$\delta\varepsilon$ with zero mean:

$$
\int_\Omega \delta\varepsilon : \sigma \,\mathrm{d}V = 0
\qquad \text{for all compatible } \delta\varepsilon .
$$

A finite-element code enforces compatibility by building $\delta\varepsilon$ from nodal
displacements. Here it is enforced by a **projection**. Let $\mathbb{G}$ be the operator that takes
any symmetric tensor field and returns its compatible, zero-mean part. Then every test strain can
be written as $\delta\varepsilon = \mathbb{G} * \zeta$ with an arbitrary field $\zeta$. Because
$\mathbb{G}$ is symmetric, it can be moved to the stress:

$$
\int_\Omega (\mathbb{G} * \zeta) : \sigma \,\mathrm{d}V
= \int_\Omega \zeta : (\mathbb{G} * \sigma) \,\mathrm{d}V = 0
\quad \text{for all } \zeta
\qquad\Longrightarrow\qquad
\mathbb{G} * \sigma = 0 .
$$

### 3.2 The projector and the linear system

In Fourier space the projector is a fixed tensor per frequency, built from the direction
$\hat{\mathbf{n}} = \boldsymbol\xi/|\boldsymbol\xi|$ only. Its form is given on the
[operators page](../foundations/operators.md#galerkin-projector-reference-medium-free). It contains
no material constant.

With $\sigma = \mathbb{C}:(\varepsilon_0 + \Delta\varepsilon)$ the equation
$\mathbb{G}*\sigma = 0$ becomes

$$
\mathbb{G} * \big(\mathbb{C} : \Delta\varepsilon\big) = -\,\mathbb{G} * \big(\mathbb{C} : \varepsilon_0\big) .
$$

This has the same shape as the Lippmann-Schwinger system of Section 2.2 with $\Gamma_0$ replaced by
$\mathbb{G}$, and the code reflects it: `solve_fourier_galerkin` and the single-solve
Lippmann-Schwinger variant call the same function, `solve_mixed_bc_dc_identity`, and only pass a
different operator. On compatible fields $\mathbb{G}$ acts as the identity, so
$\mathbb{G}\,\mathbb{C}$ is symmetric and positive definite there in the ordinary inner product,
which is the setting CG is made for.

:::tip[What the missing reference medium buys]
There is no $\mathbb{C}_0$ to choose and nothing to isotropize. For strongly anisotropic phases,
where an isotropic reference medium is a poor average, this removes one source of slow convergence.
Mixed strain and stress control comes at no extra cost, see
[Mixed Boundary Conditions](mixed-bc.md).
:::

## 4. Displacement-based

### 4.1 Solving for the displacement

The two schemes above solve for a strain, which has six independent components per voxel, and rely
on the operator to keep it compatible. The displacement-based scheme (DBFFT, [Lucarini and Segurado 2019b](../references.mdx#lucarini-segurado-2019b);
review Section 3.4) solves for the displacement fluctuation $\tilde{\mathbf{u}}$ with three
components per voxel. Compatibility then holds by construction.

Insert the split of Section 1 into equilibrium (review Eq. 81):

$$
\nabla\cdot\big[\mathbb{C}(\mathbf{x}) : \nabla^{\mathrm{s}}\tilde{\mathbf{u}}\big]
= -\,\nabla\cdot\big[\mathbb{C}(\mathbf{x}) : \bar\varepsilon\big] .
$$

Both derivatives are taken in Fourier space, the material law in real space. One application of the
operator in `solve_displacement_based` is:

1. transform $\tilde{\mathbf{u}}$ and form the strain
   $\hat\varepsilon = \mathrm{sym}(i\boldsymbol\xi\otimes\hat{\tilde{\mathbf{u}}})$,
2. transform back and apply the true stiffness, $\sigma = \mathbb{C}(\mathbf{x}):\varepsilon$,
3. transform $\sigma$ and take the divergence, $i\boldsymbol\xi\cdot\hat\sigma$,
4. transform back.

No reference medium appears in the operator. The stiffness that acts is the true heterogeneous one.

### 4.2 Preconditioner

Without help, CG on this operator is slow: the operator scales with $|\boldsymbol\xi|^2$, so short
and long waves are treated very unequally. The cure is a preconditioner that is cheap to apply in
Fourier space. For a homogeneous stiffness $\mathbb{C}_0$ the operator above is, per frequency, the
$3\times3$ matrix

$$
\hat K_{0,ik}(\boldsymbol\xi) = \xi_j\, \mathbb{C}_{0,ijkl}\, \xi_l ,
$$

the acoustic tensor of $\mathbb{C}_0$. FFTjax inverts it once for all frequencies and uses
$\hat K_0^{-1}$ as the preconditioner `M` of `cg_solve`. The default $\mathbb{C}_0$ is the voxel
mean of $\mathbb{C}$ (argument `C0`). With this choice the preconditioned operator is the identity
for a homogeneous cell, and its condition worsens only with the contrast, as in the other two
schemes.

:::note[A reference medium after all?]
$\mathbb{C}_0$ enters the preconditioner, not the equation. A poor choice costs iterations and
never accuracy. In the Lippmann-Schwinger scheme the reference medium plays the same role, but
there it is built into the operator.
:::

### 4.3 Nyquist and the zero frequency

The gradient and the divergence each contain a single factor $i\boldsymbol\xi$, an odd power. The
operator therefore needs the Nyquist rule of the
[discretization page](../foundations/discretization.mdx#5-the-nyquist-frequency):
`solve_displacement_based` passes the frequencies through `nyquist_safe_xi` first.

At $\boldsymbol\xi = 0$, and at the zeroed Nyquist bins, the matrix $\hat K_0$ is zero and cannot
be inverted. The operator is blind there as well: a constant shift of the displacement produces no
strain. FFTjax puts the identity into $\hat K_0$ at these frequencies, which leaves the solution
untouched.

This solver has no `scheme` argument. It always uses the plain spectral derivative.

## 5. Which one to use

| | Lippmann-Schwinger | Fourier-Galerkin | Displacement-based |
|---|---|---|---|
| Unknowns per voxel | strain, stored as $3\times3$ | strain, stored as $3\times3$ | displacement, 3 |
| `scheme` (`standard`, `rotated`) | yes | yes | no, plain $i\boldsymbol\xi$ |
| Nyquist zeroing | not applied (see the warning in Section 2.2) | not applied | applied (`nyquist_safe_xi`) |
| Preconditioner | none, the reference medium is in the operator | none | $\hat K_0^{-1}$ |
| Mixed strain/stress control | outer correction loop | in the same CG solve | in the same CG solve |
| Warm start from an earlier solve | yes (`delta0`) | no | yes (`u0`, `eps_bar_free0`) |
| Batched solve (`solve_elastic_batch`) | strain control only | yes | yes, the default there |
| Nonlinear local laws (Newton) | no | no | yes, see [Plasticity](plasticity.md) |

Some guidance that follows from this table:

- **Start with Lippmann-Schwinger and the rotated scheme.** It is the default of `solve_elastic`
  and the mechanical sub-solve of [phase-field fracture](../coupled/fracture.md).
- **Use Fourier-Galerkin** when you want no reference medium, for example with strongly anisotropic
  phases, or when you need mixed control in a single CG solve together with the rotated scheme.
- **Use the displacement-based scheme** for plasticity, for an ensemble of realizations under mixed
  control, and when the smaller unknown matters.

:::tip[Check, do not assume]
The three schemes are interchangeable in the call: only `formulation` changes. Running a small
cell with two of them and comparing the homogenized stress is a quick test of a new material model
or load case. Keep in mind that `standard` and `rotated` are different discretizations and agree
only up to the discretization error.
:::

```python
import fftjax.utils.precision  # noqa: F401
import jax.numpy as jnp
from fftjax.problems.elastic import solve_elastic

eps_bar = jnp.zeros((3, 3)).at[0, 0].set(1e-3)
for formulation in ("lippmann_schwinger", "fourier_galerkin", "displacement"):
    sol = solve_elastic(n, L, phase, materials, eps_bar, formulation=formulation)[-1].solution
    print(formulation, sol.macroscopic())
```

## Summary

- All three formulations solve the same periodic cell problem for the correction
  $\Delta\varepsilon$ to a uniform strain $\bar\varepsilon$.
- Lippmann-Schwinger introduces a reference medium $\mathbb{C}_0$ and its Green's operator. In
  FFTjax the linear system is $\Gamma_0 * (\mathbb{C}:\Delta\varepsilon) = -\Gamma_0 *
  (\mathbb{C}:\varepsilon_0 - \tau_0)$.
- Fourier-Galerkin replaces $\Gamma_0$ by a projector onto compatible fields. No material constant
  enters the operator.
- The displacement-based scheme solves for $\tilde{\mathbf{u}}$ with the true stiffness and needs a
  preconditioner, the inverse acoustic tensor of a mean stiffness, and the Nyquist rule.
- The reference medium, or the preconditioner, affects the number of iterations and not the
  result.

## Check yourself

<details>
<summary>Why does the reference stiffness drop out of the linear system that FFTjax solves?</summary>

For a compatible fluctuation, $\Gamma_0 * (\mathbb{C}_0:\Delta\varepsilon) = \Delta\varepsilon$.
This term cancels the $\Delta\varepsilon$ that stands alone in the Lippmann-Schwinger equation, and
$\Gamma_0 * (\mathbb{C}_0:\bar\varepsilon)$ is zero because $\hat\Gamma_0$ vanishes at
$\boldsymbol\xi = 0$. The reference medium remains only inside $\hat\Gamma_0$.
</details>

<details>
<summary>The Lippmann-Schwinger and the Fourier-Galerkin system look the same. What is the difference?</summary>

The operator in front. $\hat\Gamma_0$ depends on $\lambda_0$ and $\mu_0$; the projector
$\hat G_s$ depends on the frequency direction only. Both annihilate the same fields, so both
systems have the same solution, but the iteration counts differ.
</details>

<details>
<summary>Why does the displacement-based solver need a preconditioner while the other two do not?</summary>

Its operator contains two derivatives and scales with $|\boldsymbol\xi|^2$. The Green's operator
and the projector are of degree zero in $\boldsymbol\xi$: the two derivatives are already divided
out. The preconditioner $\hat K_0^{-1}$ does this division for the displacement-based scheme.
</details>

<details>
<summary>You pass a random field as warm start to the Lippmann-Schwinger solve. What goes wrong?</summary>

A random field is not compatible. The cancellation of Section 2.2 holds for compatible fields
only, so the reduced system is no longer equivalent to equilibrium for that start value. Use the
`delta` of an earlier solve.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  [doi:10.1088/1361-651X/ac34e1](https://doi.org/10.1088/1361-651X/ac34e1). Sections 3.1 to 3.4.
- H. Moulinec, P. Suquet (1998). A numerical method for computing the overall response of nonlinear
  composites with complex microstructure. *Comput. Methods Appl. Mech. Engrg.* 157, 69-94.
- J. Vondřejc, J. Zeman, I. Marek (2014). An FFT-based Galerkin method for homogenization of
  periodic media. *Comput. Math. Appl.* 68, 156-173.
- T. W. J. de Geus, J. Vondřejc, J. Zeman, R. H. J. Peerlings, M. G. D. Geers (2017). Finite strain
  FFT-based non-linear solvers made simple. *Comput. Methods Appl. Mech. Engrg.* 318, 412-430.
- F. Willot (2015). Fourier-based schemes for computing the mechanical response of composites with
  accurate local fields. *C. R. Mécanique* 343, 232-245.

Worked example: [Linear elasticity under strain control](../../examples/lin-elastic-strain.md).

Next: [Mixed Boundary Conditions](mixed-bc.md) shows how to prescribe a macroscopic stress instead
of a strain.
