# Mixed Boundary Conditions

:::info[What you will learn]
- why a pure strain load is often not the test you want to simulate,
- how the `control` mask selects, component by component, between a prescribed strain and a
  prescribed stress,
- the three ways FFTjax solves for the unknown mean strains, one per formulation,
- how the zero-stress regulation of the Lippmann-Schwinger solver works, and why starting it from
  the previous solution matters so much.
:::

On a periodic cell the load enters only through the mean of a field (see
[Homogenization](../foundations/homogenization.md)). So far that mean was the macroscopic strain
$\bar\varepsilon$, all six components of it. A real test rarely prescribes six strains. In a
tensile test the machine sets one strain, and the specimen is free to contract sideways: there the
*stress* is known, namely zero. This page shows how to prescribe strain on some components and
stress on the others. It covers Section 3.6 of the review by [Lucarini, Upadhyay and Segurado
(2022)](../references.mdx#lucarini-2022).

## 1. The problem with pure strain control

Prescribing $\bar\varepsilon_{11} = 10^{-3}$ and all other components as zero does not simulate
uniaxial tension. It simulates a cell that is pulled in $x$ and held at fixed width in $y$ and
$z$. The cell answers with lateral stresses, and the axial stress divided by the axial strain is a
constrained modulus, not Young's modulus.

For uniaxial *stress* the conditions are

$$
\bar\varepsilon_{11} = \text{given},
\qquad
\bar\sigma_{22} = \bar\sigma_{33} = 0,
$$

and the lateral strains $\bar\varepsilon_{22}, \bar\varepsilon_{33}$ are part of the solution.

## 2. The control mask

Each of the six independent components of the macroscopic load is either strain-controlled or
stress-controlled. FFTjax encodes the choice in a symmetric $3\times3$ mask of zeros and ones:

| `control[i][j]` | Prescribed | Solved for |
|---|---|---|
| `0` | $\bar\varepsilon_{ij}$, from `eps_bar` | $\bar\sigma_{ij}$, read from the result |
| `1` | $\bar\sigma_{ij}$, from `stress_goal` | $\bar\varepsilon_{ij}$, returned in `eps_bar` of the solution |

Entries of `eps_bar` at stress-controlled positions are ignored, and so are entries of
`stress_goal` at strain-controlled positions. `stress_goal=None` means zero. The uniaxial stress
test along $x$ reads:

```python
import fftjax.utils.precision  # noqa: F401
import jax.numpy as jnp
from fftjax.problems.elastic import solve_elastic

control = ((0, 0, 0),      # eps_11 prescribed, shears held at zero strain
           (0, 1, 0),      # sigma_22 = 0
           (0, 0, 1))      # sigma_33 = 0
eps_bar = jnp.zeros((3, 3)).at[0, 0].set(1e-3)

sol = solve_elastic(n, L, phase, materials, eps_bar, control=control)[-1].solution
print(sol.eps_bar)         # lateral strains are now filled in
```

:::tip[Free surfaces in one call]
`fftjax.problems.utils.loadcases.free_surface_control(i, j)` returns the mask that strain-drives
only the component $(i, j)$ and leaves every other component, shears included, stress-controlled.
With a zero stress goal this is a cell that is loaded in one direction and traction-free in the
mean everywhere else.
:::

In the general solver interface the same mask applies to any gradient and flux pair. The scalar
[transport solver](../transport.md) uses a mask of length three.

## 3. Where the unknown mean strain lives

Recall from the [discretization page](../foundations/discretization.mdx#3-the-discrete-fourier-transform)
that the mean of a field is its Fourier coefficient at $\boldsymbol\xi = 0$, and from the
[operators page](../foundations/operators.md) that the Green's operator and the Galerkin projector
are zero there. This zero is what keeps the mean strain fixed during a solve: whatever CG adds to
the strain passes through the operator and has no mean.

Stress control needs the opposite on the selected components. The mean strain has to become an
unknown. The three formulations of [Three Formulations](formulations.md) do this in three ways:

| Formulation | Method | Extra cost |
|---|---|---|
| Fourier-Galerkin | modify the operator at $\boldsymbol\xi = 0$ | none, same single CG solve |
| Displacement-based | add the mean strains as unknowns to the CG system | up to 6 extra unknowns |
| Lippmann-Schwinger | repeat the strain-controlled solve, correct $\bar\varepsilon$ in between | several CG solves |

## 4. One CG solve: the zero-frequency identity

Take the equation of the Fourier-Galerkin scheme, $\mathbb{G} * \sigma = 0$, and write it with the
target stress:

$$
\mathbb{G}^{\ast} * \big(\mathbb{C}:\varepsilon - \bar\sigma_{\text{goal}}\big) = 0 .
$$

The modified operator $\hat{\mathbb{G}}^{\ast}$ equals $\hat{\mathbb{G}}$ at every frequency but
zero. At $\boldsymbol\xi = 0$ it is (review Eq. 110)

$$
\hat G^{\ast}_{ijkl}(\boldsymbol 0) =
\begin{cases}
\tfrac12(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk}) & (i,j) \text{ stress-controlled,}\\[2pt]
0 & (i,j) \text{ strain-controlled.}
\end{cases}
$$

Read the equation at $\boldsymbol\xi = 0$: for a stress-controlled component it says
$\langle\sigma_{ij}\rangle - \bar\sigma_{\text{goal},ij} = 0$, which is the boundary condition. For
a strain-controlled component it says $0 = 0$, and the mean strain stays where it was put. At all
other frequencies nothing changes. The idea goes back to [Kabel et al. (2016)](../references.mdx#kabel-2016) for the Green's
operator and to [Lucarini and Segurado (2019a)](../references.mdx#lucarini-segurado-2019a) for the Galerkin projector (review Section 3.6.2).

In the code this is `apply_dc_identity` in `solvers/elliptic/vector/mixed_bc.py`: after the
operator has been applied in Fourier space, the single entry at flat index 0 is overwritten with
the masked, symmetrized input. The solve `solve_mixed_bc_dc_identity` then runs as before, with two
small changes:

- the start field holds only the strain-controlled part,
  $\varepsilon_0 = (1 - \texttt{control})\odot\bar\varepsilon$,
- the solved macroscopic strain is read off at the end as the mean of $\varepsilon$.

With an all-zero mask the patch does nothing, and the function reproduces the strain-controlled
solve exactly. `FourierGalerkinSolver` always takes this route. The same function accepts a Green's
operator instead of the projector (`solve_lippmann_schwinger_dc`); FFTjax keeps this variant as a
cross-check for the outer correction of Section 6.

## 5. The displacement-based solver: a bordered system

The displacement-based scheme has no operator to patch, because its unknown is a displacement and
a displacement has no mean strain. Instead, the stress-controlled mean strains join the unknowns.
With $K$ controlled components the CG vector is

$$
x = \big(\tilde{\mathbf{u}},\ \bar\varepsilon_{\text{free}}\big),
\qquad 3N_v + K \text{ entries.}
$$

When the strain is built from $x$, the free mean strains are written into the zero-frequency
coefficient. The system gets $K$ extra rows, one per controlled component, that demand
$\langle\sigma_{ij}\rangle = \bar\sigma_{\text{goal},ij}$. Fluctuation and mean strain are solved
together in one CG run (`solve_displacement_based`; review Section 3.6.2 describes the finite-strain
form).

Two details keep this system symmetric and well conditioned:

- **Shear components count twice.** A shear unknown is written into both $(i,j)$ and $(j,i)$ of
  the strain tensor (`sv2sm`). The matching residual is therefore the *sum*
  $\sigma_{ij} + \sigma_{ji}$ (`sm2sv`), the adjoint of the first operation and not its inverse.
  Reading only $\sigma_{ij}$ makes the operator non-symmetric, which CG does not tolerate.
- **The extra block needs its own preconditioner.** The displacement block is preconditioned by
  the inverse acoustic tensor (see
  [Three Formulations](formulations.md#42-preconditioner)), the mean-strain block by the $K\times
  K$ matrix that the reference stiffness $\mathbb{C}_0$ gives for these components
  (`macro_block_preconditioner`).

The Newton solver for nonlinear materials uses the same bordered system, see
[Plasticity](plasticity.md).

## 6. Lippmann-Schwinger: outer correction

For the Lippmann-Schwinger formulation FFTjax leaves the strain-controlled solve untouched and
wraps a small loop around it (`solve_lippmann_schwinger_mixed_bc`, the method of [Michel et al.
1999](../references.mdx#michel-1999); review Section 3.6.1):

1. Solve the cell problem under the current guess of $\bar\varepsilon$.
2. Compare the mean stress with the target on the controlled components,
   $r = \bar\sigma_{\text{goal}} - \langle\sigma\rangle$.
3. Stop when $\lVert r\rVert \le \texttt{toler\_outer}\cdot\lVert\langle\sigma\rangle\rVert$.
4. Otherwise correct the free strains by $M\,\Delta\bar\varepsilon_{\text{free}} = r$ and go to 1.

$M$ is a fixed $K\times K$ matrix, a reference stiffness $\mathbb{C}_0$ restricted to the
controlled components. If the cell were homogeneous with stiffness $\mathbb{C}_0$, one correction
would be exact. For a heterogeneous cell several are needed.

:::note[The tolerance is relative to the current mean stress]
A traction-free target has norm zero, so a tolerance relative to the target could never be met.
The test in step 3 uses the norm of the current mean stress instead.
:::

:::warning[Use the anisotropic mean for the correction]
The step in 4 is undamped. With a poor $\mathbb{C}_0$ it does not just converge slowly, it can
diverge. $\mathbb{C}_0$ defaults to the true voxel mean of the stiffness, which keeps the
anisotropy of the phases. Using the isotropic reference medium of the Green's operator instead
made the loop diverge on a carbon fiber and epoxy cell, where the fiber is about 15 times stiffer
along its axis than across.
:::

When the zero-stress conditions are imposed on all components but the loaded one, this loop is the
**zero-stress regulation** of the fracture simulations: the cell is strained in the load direction
and all other mean stresses are regulated to zero.

### 6.1 Warm start

An outer correction changes $\bar\varepsilon$ by a small amount. The new cell problem is almost
the old one, and its solution is almost the old solution. Starting CG from zero throws this away
and repeats the whole solve.

With a warm start each inner CG begins from the fluctuation $\Delta\varepsilon$ of the previous
one (`delta0`), and the free strains begin from their previous values. In a staggered or
incremental simulation the same holds from sweep to sweep and from increment to increment:
`LippmannSchwingerSolver.solve(..., warm=(delta, grad_bar))` takes both from an earlier solution.

Measured on a $288^2$ fiber cell under phase-field fracture with free surfaces:

| | Cold start | Warm start |
|---|---|---|
| Mechanics CG iterations before the crack | reference | 6.7 times fewer |
| CG iterations per staggered sweep, open crack | about 6000 | 300 to 450 |
| Difference in the results | | $5\cdot10^{-5}$ |

The same idea applies to the displacement-based solver (`u0`, `eps_bar_free0`, or
`warm=(potential, grad_bar)` in the solver class), where it saved 33 % of the CG iterations on the
test case. The warm start is off by default in the library and switched on in the fracture
configurations with `warm_start: true`.

:::tip[A rule for your own loops]
Whenever a linear solve sits inside a staggered, outer or incremental loop, pass the last solution
in as the start. The stopping test stays relative to the right-hand side, so the accuracy does not
change.
:::

### 6.2 Anderson acceleration of the outer loop

The mean-stress residual depends affinely on the free strains, and there are only a handful of
them. A fixed-point iteration on so few unknowns is a good case for Anderson acceleration, which
combines the last few iterates into a better one (see
[Iterative Solvers](../foundations/iterative-solvers.md)). With `accel_outer=True` the loop keeps
a history of depth $K+1$ and reaches the tolerance in about $K+1$ corrections, where the plain step
gains a roughly constant factor per correction. The result is the same. Once the warm start is on,
the extra gain is small.

The history holds the free strains as `sv2sm` writes them, that is, $\bar\varepsilon_{ij}$ itself.
Storing them through `sm2sv` would double the shears and corrupt the history.

## 7. Choosing a route

| You want | Use |
|---|---|
| mixed control with the fewest moving parts | `formulation="fourier_galerkin"` or `"displacement"`: one CG solve |
| the Lippmann-Schwinger operator, for example in phase-field fracture | `formulation="lippmann_schwinger"` with `warm_start` |
| an ensemble of realizations under mixed control | `"displacement"` or `"fourier_galerkin"`; the outer loop of Lippmann-Schwinger is a Python loop and cannot be batched |
| a nonlinear material | `"displacement"`, see [Plasticity](plasticity.md) |

## Summary

- A `control` mask chooses per component between prescribed strain (`0`) and prescribed stress
  (`1`). The solved mean strain is returned with the solution.
- The mean strain is the zero-frequency coefficient. The operators are zero there, which is what
  fixes the mean under strain control.
- Fourier-Galerkin puts an identity into the operator at zero frequency for the controlled
  components. The cost of the solve does not change.
- The displacement-based solver adds the free mean strains to the CG unknowns.
- The Lippmann-Schwinger solver repeats the strain-controlled solve and corrects the mean strain
  with a fixed reference stiffness. A warm start makes these repeated solves cheap.

## Check yourself

<details>
<summary>Which mask and which stress goal describe a cell under a prescribed hydrostatic pressure p?</summary>

All three normal components are stress-controlled, `control = ((1,0,0),(0,1,0),(0,0,1))`, with
`stress_goal = -p * jnp.eye(3)`. The shear components stay strain-controlled at zero. The three
normal strains come out of the solve.
</details>

<details>
<summary>Why does an all-zero control mask give exactly the strain-controlled solution in the zero-frequency identity scheme?</summary>

The patch multiplies the zero-frequency input by the mask. With a zero mask the operator keeps its
original zero at $\boldsymbol\xi = 0$, the start field is the full $\bar\varepsilon$, and nothing
else in the solve differs.
</details>

<details>
<summary>For a homogeneous cell, how many outer corrections does the Lippmann-Schwinger route need?</summary>

One. The correction matrix is built from the mean stiffness, which is then the exact stiffness, so
the first correction lands on the solution. The second pass only confirms it.
</details>

<details>
<summary>Why is the stress residual of a shear unknown the sum of two stress components?</summary>

The unknown enters the strain tensor at $(i,j)$ and at $(j,i)$. The work-conjugate quantity is
therefore $\sigma_{ij} + \sigma_{ji}$. Using the sum makes the extra rows the transpose of the
extra columns, so the system stays symmetric.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  [doi:10.1088/1361-651X/ac34e1](https://doi.org/10.1088/1361-651X/ac34e1). Section 3.6.
- J. C. Michel, H. Moulinec, P. Suquet (1999). Effective properties of composite materials with
  periodic microstructure: a computational approach. *Comput. Methods Appl. Mech. Engrg.* 172.
- S. Lucarini, J. Segurado (2019). On the accuracy of spectral solvers for micromechanics based
  fatigue modeling. *Comput. Mech.* 63, 365-382.

Worked example: [Linear elasticity under mixed boundary conditions](../../examples/lin-elastic-mixed-bc.md).

Next: [Material Models](material-models.md) explains what a material has to provide and how its
stiffness is stored.
