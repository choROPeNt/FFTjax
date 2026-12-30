# Frequency-Space Operators

:::info[What you will learn]
- what a Green's operator is and where its formula comes from,
- why it depends only on the *direction* of the frequency, not on its length,
- the Galerkin projector, a second operator that needs no reference medium,
- how FFTjax stores and applies these operators without ever building an 81-component tensor
  per voxel.
:::

The [discretization page](discretization.mdx) showed that a derivative is a multiplication in
Fourier space. This page takes the next step: whole *solution operators* of the homogeneous
problem are multiplications too. Two of them carry all mechanical solvers in FFTjax, the Green's
operator $\hat\Gamma^0$ and the Galerkin projector $\hat G$.

## 1. The idea of a Green's operator

Take the [cell problem](homogenization.md) for a *homogeneous* material with stiffness
$\mathbb{C}^0$, and load it not by a mean strain but by an arbitrary stress field $\tau(\mathbf{x})$
that acts like a body force:

$$
\nabla\cdot\big(\mathbb{C}^0 : \nabla^{\mathrm{s}}\tilde{\mathbf{u}}\big) = -\nabla\cdot\tau .
$$

In Fourier space every derivative becomes a factor $i\boldsymbol\xi$, and the equation can be
solved frequency by frequency. The strain that answers the load $\tau$ is

$$
\hat{\tilde\varepsilon}(\boldsymbol\xi) = -\,\hat\Gamma^0(\boldsymbol\xi) : \hat\tau(\boldsymbol\xi),
\qquad \boldsymbol\xi \neq 0 .
$$

$\hat\Gamma^0$ is the **Green's operator** of the reference medium $\mathbb{C}^0$. It is a
fourth-order tensor for each frequency that maps a stress to the compatible strain it causes in
the reference medium ([Lucarini et al. 2022](../references.mdx#lucarini-2022), Sec. 2.2 and 3.2). For a heterogeneous material the
same operator is applied to the *polarization* $\tau = (\mathbb{C} - \mathbb{C}^0):\varepsilon$,
which leads to the Lippmann-Schwinger equation derived on the
[formulations page](../mechanics/formulations.md).

## 2. The Green's operator of an isotropic reference medium {#greens-operator-lippmann-schwinger}

For an isotropic reference medium with Lamé constants $(\lambda_0, \mu_0)$ the operator has a
closed form in the unit vector $\hat{\mathbf{n}} = \boldsymbol\xi/|\boldsymbol\xi|$:

$$
K_{ik} = \frac{\delta_{ik} - c\,\hat n_i \hat n_k}{\mu_0},
\qquad
c = \frac{\lambda_0+\mu_0}{\lambda_0+2\mu_0},
$$

$$
\hat\Gamma^0_{ijkl} = \tfrac14\big(K_{ik}\hat n_j \hat n_l + K_{il}\hat n_j \hat n_k
+ K_{jk}\hat n_i \hat n_l + K_{jl}\hat n_i \hat n_k\big) .
$$

$K$ is the inverse of the acoustic tensor $\hat{\mathbf{n}}\cdot\mathbb{C}^0\cdot\hat{\mathbf{n}}$,
that is, the Green's function of the displacement problem; the four terms wrap it in one
symmetric gradient on each side.

**Properties worth remembering**

- *It depends on the direction only.* Two gradients contribute $|\boldsymbol\xi|^2$, the Green's
  function contributes $1/|\boldsymbol\xi|^2$, and the two cancel exactly. The operator is the same
  for a cell of 1 µm and of 1 m.
- *It is zero at $\boldsymbol\xi = 0$.* The mean strain is prescribed by the load and must not be
  changed by the solver.
- *It is symmetric*, $\hat\Gamma^0_{ijkl} = \hat\Gamma^0_{klij}$, with the minor symmetries of a
  strain and a stress. In the code the adjoint of the operator is the operator itself.
- *It contains even powers of $\boldsymbol\xi$ only*, so no imaginary factor meets the
  [Nyquist bin](discretization.mdx#5-the-nyquist-frequency). With the `standard` scheme on an even
  grid the mixed Nyquist frequencies are still not treated exactly; the note there explains why
  the `rotated` scheme is.

:::warning[Use the direction, not the frequency]
An implementation that builds $\hat\Gamma^0$ from $\boldsymbol\xi$ and divides by
$|\boldsymbol\xi|^2$ afterwards is mathematically the same but numerically fragile, and a
forgotten normalization makes the result depend on the cell size $L$. FFTjax computes
$\hat{\mathbf{n}}$ once (`fftjax.operators.green.unit_frequencies`) and uses nothing else.
:::

### Choosing the reference medium

The solution of the cell problem does not depend on $\mathbb{C}^0$; the number of iterations does.
`build_reference_green_operator(n, L, materials, scheme=...)` takes the mean stiffness of the
materials and projects it onto an isotropic tensor
(`fftjax.materialmodels.tensors.isotropic_equivalent_lame`). For isotropic phases this is exact.
For anisotropic ones, such as a transversely isotropic fiber, it is the closest isotropic
approximation, which is all a reference medium has to be.

### The two schemes

The `scheme` argument selects which frequency the direction $\hat{\mathbf{n}}$ is built from
(see [Two ways to differentiate](discretization.mdx#4-two-ways-to-differentiate-standard-and-rotated)):

| `scheme` | Class | $\hat{\mathbf{n}}$ built from |
|---|---|---|
| `"standard"` | `GreenOperatorBasic` | $\boldsymbol\xi$ (Moulinec and Suquet) |
| `"rotated"` (default) | `GreenOperatorWillot` | $\boldsymbol\xi^{\mathrm{eff}}$ ([Willot 2015](../references.mdx#willot-2015)) |

Everything else is identical. With the rotated scheme the operator is also set to zero at the
hourglass frequencies, where $\boldsymbol\xi^{\mathrm{eff}} = 0$.

## 3. The Galerkin projector {#galerkin-projector-reference-medium-free}

A strain field is *compatible* if it is the symmetric gradient of some displacement. In Fourier
space compatible fields have the form
$\mathrm{sym}(\hat{\mathbf{n}}\otimes\hat{\mathbf{v}})$ for some vector $\hat{\mathbf{v}}$. The
**Galerkin projector** $\hat G$ takes any symmetric tensor field and returns its compatible part
([Vondřejc et al. 2014](../references.mdx#vondrejc-2014); [Lucarini et al. 2022](../references.mdx#lucarini-2022), Sec. 3.3):

$$
\hat G_{ijkl} = \tfrac12\big(\delta_{ik}\hat n_j \hat n_l + \delta_{il}\hat n_j \hat n_k
+ \delta_{jk}\hat n_i \hat n_l + \delta_{jl}\hat n_i \hat n_k\big)
- \hat n_i \hat n_j \hat n_k \hat n_l .
$$

It is purely geometric: no material constant appears.

**Properties worth remembering**

- *It is a projector*: applying it twice changes nothing, $\hat G : \hat G = \hat G$.
- *It keeps compatible fields* and removes everything orthogonal to them. Of the six components
  of a symmetric tensor it keeps three (its trace is 3).
- *It is symmetric and zero at $\boldsymbol\xi = 0$*, like $\hat\Gamma^0$, and takes the same
  `scheme` argument (`fftjax.operators.galerkin.GalerkinProjector`).

:::note[Two operators, not one]
$\hat\Gamma^0$ and $\hat G$ are related but different. $\hat\Gamma^0$ maps a *stress* to a strain
and carries the compliance of the reference medium; $\hat G$ maps a strain-like field to a strain
and carries no material at all. No choice of $(\lambda_0, \mu_0)$ turns one into the other. Both
lead to the same converged fields. They differ in the linear system the solver sees.
:::

## 4. How the operators are stored and applied

A dense fourth-order tensor per frequency would need 81 numbers per voxel, more than the fields it
acts on. FFTjax never builds it. Both operators are evaluated in closed form from
$\hat{\mathbf{n}}$, which is **three numbers per voxel**. For the Green's operator, with
$\mathbf{s} = \hat x\cdot\hat{\mathbf{n}} + \hat x^{\mathsf T}\!\cdot\hat{\mathbf{n}}$ for an input
field $\hat x$:

$$
\hat\Gamma^0 : \hat x = \tfrac14\big(K\mathbf{s}\otimes\hat{\mathbf{n}} + \hat{\mathbf{n}}\otimes K\mathbf{s}\big).
$$

Applying an operator to a real-space field is then a round trip,

$$
x \;\longmapsto\; \mathcal{F}^{-1}\big[\hat\Gamma^0 : \mathcal{F}[x]\big],
$$

which is what `fftjax.operators.projection.Gamma0Operator` does on one device. On several devices
the same round trip runs slab by slab; see
[Batching and Domain Decomposition](../data-driven/batching-decomposition.md).

All operators share one small interface, `fftjax.operators.base.LinearOperator`:

| Syntax | Meaning |
|---|---|
| `A(x)` | apply the operator |
| `A.T` | the adjoint operator |
| `A @ B` | the composition, built without evaluating either side |

The operators are JAX pytrees, so they pass through `jit`, `vmap` and `shard_map` like any array.

:::tip[Checking an operator]
`op.dense()` returns the full `(3, 3, 3, 3, Nv)` tensor by applying the operator to the nine unit
tensors. It is meant for tests on small grids: symmetry, the projector property and the zero at
$\boldsymbol\xi = 0$ can all be checked in a few lines.
:::

## Summary

- The Green's operator $\hat\Gamma^0$ solves the homogeneous reference problem: stress in,
  compatible strain out. It depends on the reference medium and on the direction of the frequency.
- The Galerkin projector $\hat G$ extracts the compatible part of a field and needs no reference
  medium.
- Both are symmetric, zero at $\boldsymbol\xi = 0$, built from even powers of the frequency, and
  available in the `standard` and the `rotated` scheme.
- Neither is stored as a tensor. Three numbers per voxel and a closed-form formula are enough.

## Check yourself

<details>
<summary>The cell is scaled from 10 µm to 20 µm at the same number of voxels. How does the Green's operator change?</summary>

Not at all. All frequencies are halved, but their directions stay the same, and the operator
depends on the direction only.
</details>

<details>
<summary>What does the Galerkin projector return for a field that is constant in space?</summary>

Zero. A constant field has only the $\boldsymbol\xi = 0$ coefficient, and the projector is zero
there. The mean is handled by the load, not by the projector.
</details>

<details>
<summary>The reference medium is chosen twice as stiff as before. What changes in the result of a converged Lippmann-Schwinger solve?</summary>

Nothing in the fields. The number of CG iterations changes, because the reference medium acts as
preconditioner.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  Section 2.2 (Green's functions), Section 3.3 (Fourier-Galerkin).
- J. Vondřejc, J. Zeman, I. Marek (2014). An FFT-based Galerkin method for homogenization of
  periodic media. *Comput. Math. Appl.* 68, 156-173.
- F. Willot (2015). Fourier-based schemes for computing the mechanical response of composites with
  accurate local fields. *C. R. Mécanique* 343, 232-245.

Next: [Iterative Solvers](iterative-solvers.md) shows how these operators are used to solve the
cell problem.
