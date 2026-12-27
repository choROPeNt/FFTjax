# Plasticity

:::info[What you will learn]
- what changes in the cell problem when the material law is nonlinear and remembers its history,
- how a return mapping turns a strain into a stress, for J2 and for Drucker-Prager plasticity,
- that both models reduce to one scalar equation, which is where the hardening law plugs in,
- how Newton's method and CG work together to solve the nonlinear cell problem,
- one rule about the plastic state that the whole load path depends on.
:::

Up to here the material was linear: one stiffness per voxel, one CG solve per load. A plastic
material breaks both simplifications. Its stress depends on the strain in a nonlinear way, and on
what happened before. This page extends the displacement-based scheme of
[Three Formulations](formulations.md#4-displacement-based) to such materials. It builds on
[Material Models](material-models.md) and corresponds to Section 3.5 of the review by [Lucarini,
Upadhyay and Segurado (2022)](../references.mdx#lucarini-2022).

## 1. What changes

Equilibrium and the load are as before. Only the material law is replaced:

$$
\nabla\cdot\sigma = 0,
\qquad
\sigma(\mathbf{x}) = \hat\sigma\big(\varepsilon(\mathbf{x}),\ \text{state}_n(\mathbf{x})\big),
\qquad
\langle\varepsilon\rangle_\Omega = \bar\varepsilon .
$$

Two consequences follow.

- **The problem is nonlinear in $\varepsilon$.** It is solved by Newton's method: linearize,
  solve the linear problem with CG, update, repeat.
- **The problem is path dependent.** The load is applied in steps, and each voxel carries state
  variables from one converged step to the next. For the models here the state is the plastic
  strain $\varepsilon_p$ and the accumulated plastic strain $\alpha$.

In the code the three levels are separate: the material model handles one voxel
(`materialmodels/inelastic/`), the Newton solver handles one load point
(`solvers/elliptic/vector/displacement_based_nonlinear.py`), and `solve_inelastic`
(`problems/inelastic.py`) walks along the load path and carries the state.

## 2. J2 plasticity

### 2.1 The model

The strain splits into an elastic and a plastic part, and only the elastic part produces stress:

$$
\varepsilon = \varepsilon_e + \varepsilon_p,
\qquad
\sigma = \lambda\,\mathrm{tr}(\varepsilon_e)\,\mathbf{I} + 2\mu\,\varepsilon_e .
$$

The material yields when the von Mises stress $q$ reaches the yield stress:

$$
f(\sigma, \alpha) = q - \sigma_y(\alpha) \le 0,
\qquad
q = \sqrt{\tfrac32}\,\lVert\mathbf{s}\rVert,
\qquad
\mathbf{s} = \sigma - p\,\mathbf{I},\quad p = \tfrac13\mathrm{tr}\,\sigma .
$$

The pressure $p$ does not appear in $f$: in stress space the yield surface is a cylinder around the
hydrostatic axis. The function $\sigma_y(\alpha)$ is the hardening law.

### 2.2 Return mapping

Given the strain of the current Newton iterate and the state of the last converged step, the
stress is found in two moves.

**Trial step.** Assume that the step is elastic, that is, the plastic strain did not change:

$$
\sigma_{\text{trial}} = \lambda\,\mathrm{tr}(\varepsilon - \varepsilon_p^n)\,\mathbf{I}
+ 2\mu\,(\varepsilon - \varepsilon_p^n),
\qquad
q_{\text{trial}} = \sqrt{\tfrac32}\,\lVert\mathbf{s}_{\text{trial}}\rVert .
$$

**Return.** If the trial stress lies outside the yield surface, bring it back. For J2 the way
back is radial: the deviator keeps its direction and shrinks, the pressure does not change. The
amount $\Delta\gamma$ of plastic flow follows from the condition that the returned stress lies on
the surface,

$$
q_{\text{trial}} - 3\mu\,\Delta\gamma = \sigma_y(\alpha^n + \Delta\gamma),
$$

and the update is

$$
\mathbf{s} = \mathbf{s}_{\text{trial}}\Big(1 - \frac{3\mu\,\Delta\gamma}{q_{\text{trial}}}\Big),
\qquad
\varepsilon_p = \varepsilon_p^n + \Delta\gamma\,\frac{3}{2}\frac{\mathbf{s}_{\text{trial}}}{q_{\text{trial}}},
\qquad
\alpha = \alpha^n + \Delta\gamma .
$$

For linear hardening, $\sigma_y = \sigma_{y0} + H\alpha$, the scalar equation has the closed form

$$
\Delta\gamma = \frac{\max\big(q_{\text{trial}} - \sigma_{y0} - H\alpha^n,\ 0\big)}{3\mu + H} .
$$

The $\max$ makes a separate elastic branch unnecessary: in the elastic case $\Delta\gamma = 0$ and
all update formulas reduce to the trial state. `J2Plasticity.stress` is written this way, without
an `if`.

## 3. One scalar equation for all models

Look again at the equation for $\Delta\gamma$. It has the form

$$
A - B\,\Delta\gamma = \sigma_y(\alpha^n + \Delta\gamma) .
$$

Every return mapping in FFTjax reduces to this equation with different $A$ and $B$:

| Return | $A$ | $B$ |
|---|---|---|
| J2, radial | $q_{\text{trial}}$ | $3\mu$ |
| Drucker-Prager, cone | $q_{\text{trial}} + 3a_f\,p_{\text{trial}}$ | $3\mu + 9K a_f a_g$ |
| Drucker-Prager, apex | $3a_f\,p_{\text{trial}}$ | $9K a_f a_g$ |

This is the whole interface between a plasticity model and a hardening law: the model owns the
yield surface and supplies $A$ and $B$; the law owns $\sigma_y$ and solves the equation
(`IsotropicHardening.solve_return`). As long as $\sigma_y$ does not decrease, there is exactly one
root.

| Hardening law | `law:` | $\sigma_y(\alpha)$ | Solution of the scalar equation |
|---|---|---|---|
| `LinearHardening` | `linear` | $\sigma_{y0} + H\alpha$ | closed form |
| `PiecewiseLinearHardening` | `piecewise_linear` | table, linear between rows, constant after the last | closed form per segment |
| the same with `tail: exponential` | `piecewise_linear` | table, then growing exponentially | safeguarded Newton |
| `VoceHardening` | `voce` | $\sigma_{y0} + Q\,(1 - e^{-b\alpha})$ | safeguarded Newton |

A model takes either `sigma_y0` and `H` for linear hardening, or a `hardening` mapping:

```yaml
- {model: j2_plasticity, name: matrix, E: 3.76e3, nu: 0.39,
   hardening: {law: voce, sigma_y0: 50.0, Q: 40.0, b: 60.0}}
```

:::tip[Cover the strain range of a table]
Past its last row a tabulated curve is perfectly plastic. There the global Newton iteration
converges much worse, as for $H = 0$. Compare the largest accumulated plastic strain of a run with
the last row of the table.
:::

## 4. Drucker-Prager plasticity

### 4.1 A yield surface that feels pressure

Polymers and many other materials yield earlier in tension than in compression. The
Drucker-Prager model adds the pressure to the yield function, and a second function for the
direction of plastic flow:

$$
f = q + 3a_f\,p - \sigma_y(\alpha),
\qquad
g = q + 3a_g\,p .
$$

$a_f$ is the friction coefficient and $a_g$ the dilatancy. With $a_f = a_g = 0$ the model is J2
exactly. $a_g = a_f$ is associated flow, the default. $a_g = 0$ is volume-preserving plastic flow.
The yield stresses in uniaxial tension and compression are

$$
\sigma_t = \frac{\sigma_{y0}}{1 + a_f},
\qquad
\sigma_c = \frac{\sigma_{y0}}{1 - a_f},
$$

so from a measured ratio $m = \sigma_c/\sigma_t$ follow $a_f = (m-1)/(m+1)$ and
$\sigma_{y0} = \sigma_t(1 + a_f)$. Note that $\sigma_{y0}$ is then no longer the tensile yield
stress.

### 4.2 Cone and apex

In stress space the surface is a cone that closes at a point on the tensile side of the hydrostatic
axis, the apex. The return mapping therefore has two branches:

- **Cone.** As for J2 the deviator shrinks radially. In addition the pressure changes by
  $-3K a_g\,\Delta\lambda$, because plastic flow now has a volumetric part.
- **Apex.** For a trial state beyond the apex the cone return would overshoot and flip the sign of
  the deviator. Such states return to the apex itself, with $\mathbf{s} = 0$.

Both are instances of the scalar equation of Section 3. In the code both branches are evaluated
for every voxel and one is selected with `jnp.where`, which is why the discarded branch has to stay
finite (see [Material Models](material-models.md#33-six-directions-instead-of-nine)).

### 4.3 Rounding the apex

At the apex the deviator is exactly zero, and the tangent stiffness loses its deviatoric part.
Voxels in this state make the linearized system singular, and the CG solve inside Newton stalls.
The parameter `a_tip` replaces the cone by a hyperbola,

$$
f = \sqrt{q^2 + a_{\text{tip}}^2} + 3a_f\,p - \sigma_y(\alpha),
$$

which approaches the cone away from the tip and is smooth at it. The return then keeps $q$
positive, and the tangent keeps a small but positive deviatoric stiffness. On a confined uniaxial
path the smallest eigenvalue of the tangent fell from 104 to 0 between
$\varepsilon_{11} = 0.024$ and $0.030$ with the sharp cone. With
$a_{\text{tip}} = 0.1\,\sigma_{y0}$ it stayed at 55, and the stress changed by less than 1 %.
`a_tip = 0` is the sharp cone.

:::warning[Two limits of the Drucker-Prager model]
- **Non-associated flow gives a non-symmetric tangent.** For $a_g \ne a_f$ the tangent has no
  major symmetry. This is correct and must not be symmetrized, since Newton needs the true
  tangent. CG then runs on a non-symmetric operator. It converges in practice for moderate
  differences (tested with $a_f = 0.13$, $a_g = 0.05$); for a stalling solve, `linear_solver` offers
  `"bicgstab"` and `"gmres"`.
- **No dilatancy with a capped yield stress.** With $a_g = 0$ plastic flow cannot change the
  pressure. If $\sigma_y$ also has a ceiling, a trial state with a high enough hydrostatic tension
  has no admissible return. FFTjax returns NaN for stress, tangent and state in that case, never a
  plausible wrong stress, and prints a warning with the limiting pressure when the model is
  created.
:::

## 5. The tangent

Newton's method needs the derivative of the stress update with respect to the strain, the
consistent tangent $\mathbb{C}_{\text{algo}} = \partial\sigma/\partial\varepsilon$. For J2 with
linear hardening a closed form exists; for Drucker-Prager with two branches, a rounded tip and an
arbitrary hardening law it would fill pages. FFTjax derives none of them by hand. The base class
differentiates `stress` with `jax.jacfwd` in Mandel coordinates and returns a $6\times6$ matrix per
voxel, as described in [Material Models](material-models.md#3-stress-and-tangent-by-automatic-differentiation).
Scalar Newton iterations inside a return mapping run a fixed number of steps, so that they can be
differentiated and vectorized over voxels like any other code.

## 6. Newton-CG on the cell

### 6.1 One load point

`solve_displacement_based_nonlinear` solves one load point. With the strain written as
$\varepsilon_k = \varepsilon_0 + \bar\varepsilon_{\text{free}} + \nabla^{\mathrm{s}}\tilde{\mathbf{u}}_k$,
iteration $k$ does the following:

1. **Local update.** Evaluate stress and tangent in every voxel at $\varepsilon_k$, starting from
   the state of the last converged load point:
   $(\sigma_k, \mathbb{C}_{\text{algo},k}) = \texttt{local\_update}(\varepsilon_k, \text{state}_n)$.
2. **Residual.** Take the divergence of the stress in Fourier space,
   $\mathbf{r}_k = \nabla\cdot\sigma_k$. This is the true nonlinear residual, not a linearized one.
3. **Test.** Stop when $\lVert\mathbf{r}_k\rVert / \lVert\sigma_k\rVert$ falls below `toler_nr`.
4. **Linear solve.** Solve
   $\nabla\cdot\big[\mathbb{C}_{\text{algo},k} : \nabla^{\mathrm{s}}\delta\mathbf{u}\big] = -\mathbf{r}_k$
   for the correction by preconditioned CG. This is the linear displacement-based solve of
   [Three Formulations](formulations.md#4-displacement-based) with the tangent in place of the
   elastic stiffness.
5. **Update.** $\tilde{\mathbf{u}}_{k+1} = \tilde{\mathbf{u}}_k + \delta\mathbf{u}$.

The tangent is a `MandelStiffness`, 36 numbers per voxel. The preconditioner uses the voxel mean of
the current tangent unless a fixed `C0` is given.

Mixed strain and stress control works as in the linear solver: the free mean strains are extra
unknowns of each linear solve, and the residual gets extra rows for
$\langle\sigma\rangle - \bar\sigma_{\text{goal}}$ (see
[Mixed Boundary Conditions](mixed-bc.md#5-the-displacement-based-solver-a-bordered-system)).

| Option | Meaning |
|---|---|
| `toler_nr`, `maxiter_nr` | Newton tolerance and iteration cap |
| `toler_lin`, `maxiter_lin` | tolerance and cap of each linear solve |
| `line_search` | maximal number of step halvings when a full step does not reduce the residual (0 = off) |
| `linear_solver` | `"cg"`, `"cg_best"` (best iterate if the cap is hit), `"bicgstab"`, `"gmres"` (one device only) |

### 6.2 The state stays frozen

:::warning[The rule the load path depends on]
During all Newton iterations of a load point the return mapping starts from the state of the
**last converged** load point. The state is advanced once, after convergence.

If the state were advanced in every iteration, each iteration would add plastic flow on top of the
previous one. The plastic strain ratchets up, the stress drifts, and the solve can settle on a
wrong state while every inner CG solve reports success. On a confined Drucker-Prager matrix this
led to stalled residuals and, at larger strain, to divergence; with the frozen state the same point
converged in 8 iterations.
:::

### 6.3 Along the load path

`solve_inelastic` takes a function `eps_bar(t)` and a list `path` of load parameters, for example a
loading, unloading and reloading cycle. For each entry it runs one Newton solve and then

- hands the converged state to the next load point,
- starts the next Newton iteration from the previous strain field instead of a uniform one. Deep
  in plasticity Newton may not converge without this start.

A load point that does not converge ends the path. The result is a list with one
`InelasticIncrement` per point, holding strain, stress, plastic strain, the state and the Newton
status.

```python
import fftjax.utils.precision  # noqa: F401
import jax.numpy as jnp
import numpy as np
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.inelastic.plasticity_j2 import J2Plasticity
from fftjax.problems.inelastic import solve_inelastic

materials = [J2Plasticity(E=3.76e3, nu=0.39, sigma_y0=50.0, H=1.0e3, name="matrix"),
             LinearElasticIsotropic(E=72.0e3, nu=0.22, name="fiber")]

eps_max = jnp.zeros((3, 3)).at[0, 0].set(0.03)
path = np.concatenate([np.linspace(0, 1, 11), np.linspace(1, 0.5, 6)[1:]])   # load, unload

results = solve_inelastic(n, L, phase, materials, eps_bar=lambda t: t * eps_max, path=path)
```

:::note[Compile once]
The FFT-heavy parts of the Newton solver are compiled once per problem
(`build_newton_kernels`) and reused for all iterations and load points. `solve_inelastic` does
this for you. In your own loop, build the kernels once and pass them in as `kernels`; a field that
changes between calls, such as damage, goes through `local_args` and costs no recompilation.
:::

The same Newton solver serves [phase-field fracture](../coupled/fracture.md) of an elastoplastic
matrix, where the damage field is such an extra argument.

## Summary

- A plastic cell problem is nonlinear and path dependent. FFTjax solves it with Newton's method
  around the displacement-based scheme and carries the state $(\varepsilon_p, \alpha)$ per voxel.
- A return mapping computes the stress from a trial state. J2 returns radially; Drucker-Prager has
  a cone branch and an apex branch.
- All returns reduce to $A - B\,\Delta\gamma = \sigma_y(\alpha^n + \Delta\gamma)$, which the
  hardening law solves. Laws are exchangeable.
- The consistent tangent comes from automatic differentiation of the stress update.
- The state is frozen during the Newton iterations of a load point and advanced only after
  convergence.

## Check yourself

<details>
<summary>Why does the J2 return mapping need no branch for the elastic case?</summary>

The plastic multiplier is $\Delta\gamma = \max(\dots, 0)/(3\mu + H)$. For a trial state inside the
yield surface it is zero, and with $\Delta\gamma = 0$ the update formulas give back the trial
stress and the old state.
</details>

<details>
<summary>A polymer yields at 80 MPa in tension and 100 MPa in compression. Which Drucker-Prager parameters follow?</summary>

$m = 100/80 = 1.25$, so $a_f = (m-1)/(m+1) = 0.111$ and
$\sigma_{y0} = \sigma_t(1 + a_f) = 88.9$ MPa. Check: $\sigma_c = 88.9/(1 - 0.111) = 100$ MPa.
</details>

<details>
<summary>What goes wrong if the plastic state is updated after every Newton iteration?</summary>

Each iteration would return-map from an already advanced state and add its plastic increment to
the previous ones. Intermediate iterates are not equilibrium states, so the accumulated plastic
strain depends on the iteration history and is too large. The converged result is then not the
solution of the load step.
</details>

<details>
<summary>The inner CG solve stalls in a Drucker-Prager simulation under hydrostatic tension. Name two things to check.</summary>

Whether voxels sit at the sharp apex, where the tangent is singular: set `a_tip` to a few percent
of $\sigma_{y0}$. And whether the flow is strongly non-associated, which makes the tangent
non-symmetric: try `linear_solver="bicgstab"`.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  [doi:10.1088/1361-651X/ac34e1](https://doi.org/10.1088/1361-651X/ac34e1). Section 3.5.
- M. Schneider (2021). A review of nonlinear FFT-based computational homogenization methods.
  *Acta Mech.* 232, 2051-2100.
- A. Vigliotti, F. Auricchio (2021). Automatic differentiation for solid mechanics. *Arch. Comput.
  Methods Eng.* 28, 875-895.

Worked example: [J2 plasticity of a fiber composite](../../examples/inelastic-j2.md).

Next: [Transport](../transport.md) carries the same solver structure over to scalar problems such
as heat conduction and diffusion.
