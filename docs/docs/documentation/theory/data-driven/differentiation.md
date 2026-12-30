# Differentiating Through a Solve

:::info[What you will learn]
- what it means to differentiate a whole FFT solve, and what the derivative is good for,
- the difference between forward and reverse mode, and which one to pick,
- why a gradient through an iterative solver can be wrong without any error message, and which
  combinations of solver and mode are safe in FFTjax,
- how a gradient turns the solver into a tool for inverse parameter identification.
:::

A solve in FFTjax is a function. Material parameters go in, a homogenized stress comes out, and in
between there are FFTs, tensor contractions and a CG loop. Every one of these steps is written in
JAX, so JAX can differentiate the chain as a whole. The result is the sensitivity of the simulated
response to its inputs, exact to rounding, with no finite-difference step to tune.

## 1. Two modes of automatic differentiation

Write the simulation as $\mathbf{y} = f(\boldsymbol\theta)$ with $p$ parameters and $m$ outputs.
Its derivative is the $m \times p$ Jacobian $\mathbf{J}$. Automatic differentiation never
approximates $\mathbf{J}$; it applies the chain rule to the operations $f$ is made of. It can do so
in two directions.

**Forward mode** pushes a direction in parameter space through the computation and returns
$\mathbf{J}\mathbf{v}$: how all outputs change when the parameters move along $\mathbf{v}$. One
pass gives one column of $\mathbf{J}$. In JAX: `jax.jvp`, `jax.jacfwd`.

**Reverse mode** runs the computation, then walks back through it and returns
$\mathbf{J}^\top\mathbf{w}$: how one weighted output depends on all parameters. One pass gives one
row of $\mathbf{J}$. In JAX: `jax.vjp`, `jax.grad`.

| | Forward mode | Reverse mode | Finite differences |
|---|---|---|---|
| Cost of a full gradient of a scalar loss | $p$ passes | **1 pass** | $p + 1$ or $2p$ solves |
| Memory | like the solve | grows with the number of stored steps | like the solve |
| Accuracy | exact to rounding | exact to rounding | depends on the step size |
| Good for | few parameters | many parameters, one loss | checking the other two |

The last row of the cost line is the reason reverse mode matters. A loss is a single number. Its
gradient with respect to a million parameters, for example one stiffness or one toughness value
per voxel, costs about as much as one extra solve, independent of the number of parameters.

:::tip[Rule of thumb]
A handful of global material constants: forward mode. A field of parameters: reverse mode. Always
compare once against a central finite difference in one direction before trusting either.
:::

## 2. Two places where derivatives appear

FFTjax uses automatic differentiation on two levels, and it helps to keep them apart.

**Inside a voxel.** The stress is the derivative of an energy density, and the tangent stiffness
is its second derivative:

$$
\sigma = \frac{\partial \psi}{\partial \varepsilon},
\qquad
\mathbb{C}_{\mathrm{tan}} = \frac{\partial^2 \psi}{\partial \varepsilon\, \partial \varepsilon} .
$$

This is a small, local computation with no solver in it, and it is always safe. It is described
on the [Material Models](../mechanics/material-models.md) page.

**Through the solve.** Here the question is how the converged fields, and the homogenized response
computed from them, depend on a parameter. The derivative has to pass through the CG iteration.
The rest of this page is about this second case.

## 3. Differentiating an iterative solver

The linear solve $\mathbf{A}(\theta)\,\mathbf{x} = \mathbf{b}(\theta)$ can be differentiated in two
ways.

**Unrolling.** Treat the iteration as an ordinary program and differentiate every step. This is
always consistent with what was actually computed. In reverse mode it needs a loop of fixed
length, because the backward pass has to retrace the steps, and it stores the state of every
iteration.

**Implicit differentiation.** Ignore how $\mathbf{x}$ was computed and differentiate the equation
it satisfies:

$$
\mathbf{A}\,\mathrm{d}\mathbf{x} = \mathrm{d}\mathbf{b} - \mathrm{d}\mathbf{A}\,\mathbf{x} .
$$

The derivative costs one more linear solve with the same operator (forward mode), or with its
transpose (reverse mode), and no iteration history is stored. This is elegant and cheap, but the
transposed solve rests on assumptions about $\mathbf{A}$.

Those assumptions are where FFT solvers need care. Two properties of their operators are unusual:

- **They are singular on purpose.** The mean of the solution is prescribed by the load, not solved
  for, so the operator is zero on the zero-frequency mode (see
  [Grid Discretization](../foundations/discretization.mdx)). CG copes with that because the
  right-hand side has no component in this direction. A transposed solve with a different
  right-hand side has no such guarantee.
- **They are not always symmetric in the plain sense.** The Lippmann-Schwinger operator
  $\Gamma^0 \mathbb{C}$ is self-adjoint with respect to the energy inner product, which is enough
  for CG, but its plain transpose is $\mathbb{C}\,\Gamma^0$, a different operator.

### The CG drivers and how they differentiate

All drivers live in `fftjax.solvers.krylov.cg`.

| Driver | Loop | Derivative rule |
|---|---|---|
| `cg_solve` | `while_loop`, stops on convergence | implicit, assumes a symmetric operator |
| `cg_solve_diff` | `while_loop`, stops on convergence | implicit, with an explicit transposed solve |
| `cg_solve_scan` | `scan`, always `maxiter` steps | unrolled |
| `cg_solve_pmap` | as `cg_solve`, sums over devices with `psum` | for the decomposed solve; not differentiated |

`cg_solve` is the driver behind every solver. `cg_solve_scan` is written for the cases in which
the implicit rule cannot be trusted: it follows the executed iterations, so a singular or
non-symmetric operator does no harm, at the price of always running the full iteration budget. It
is available as a building block and is not selected by any solver on its own. `cg_solve_diff` is
kept for regular operators and should not be used with the solvers here, whose operators are
singular.

### What is safe, measured

The table shows the derivative of the mean stress $\langle\sigma_{11}\rangle$ with respect to the
matrix modulus on a 16 × 16 cell with one fiber, for the production solvers as they are
(`examples/theory_datadriven_figures.py` prints these numbers).

| Solver | `jax.jacfwd` | `jax.grad` | central difference |
|---|---|---|---|
| Displacement-based, strain control | 2.34922060e-02 | 2.34922060e-02 | 2.34922060e-02 |
| Displacement-based, mixed control | 1.75878521e-02 | 1.75878521e-02 | 1.75878521e-02 |
| Lippmann-Schwinger | 2.35438416e-02 | **7.44e+04** | 2.35438416e-02 |

:::warning[A wrong gradient does not announce itself]
Reverse mode through the Lippmann-Schwinger solve returns a finite number that is wrong by six
orders of magnitude. There is no error, no NaN and no warning. Forward mode through the same solve
is correct, and so are both modes through the displacement-based solve in this test.
:::

The practical rules that follow:

1. **Forward mode works with every solver.** For a few parameters, use `jax.jacfwd` or `jax.jvp`
   and the fast production CG.
2. **For reverse mode, use the displacement-based formulation**, whose operator is symmetric, and
   confirm against a finite difference on your own problem. The test above covers linear
   elasticity on one small cell, not every configuration.
3. **Do not use `jax.grad` through the Lippmann-Schwinger solver.**

:::note[Parameters have to stay JAX values]
A derivative can only flow through operations JAX has traced. The built-in material classes
convert their parameters to Python floats when they are created, which cuts the chain. To
differentiate with respect to a modulus, build the stiffness tensor from it with `jax.numpy`
inside the differentiated function and call the solver function directly, as the
[inverse calibration example](../../examples/inverse-calibration.md) does.
:::

## 4. Inverse parameter identification

With a gradient at hand, the simulation can be turned around. Instead of asking what response a
set of parameters $\boldsymbol\theta$ gives, ask which parameters reproduce a measured response:

$$
\boldsymbol\theta^{*} = \arg\min_{\boldsymbol\theta}\, \mathcal{L}(\boldsymbol\theta),
\qquad
\mathcal{L}(\boldsymbol\theta) =
\underbrace{\frac{1}{N}\sum_{i=1}^{N} \big\| f_{\mathrm{sim}}(x_i, \boldsymbol\theta) - f_{\mathrm{exp}}(x_i) \big\|^2}_{\text{data misfit}}
+ \underbrace{\beta\, \mathcal{R}(\boldsymbol\theta)}_{\text{regularization}} .
$$

The measurement $f_{\mathrm{exp}}$ can be a stress-strain curve, with one point $x_i$ per load
level, or a full field such as a strain map from digital image correlation, with one point per
pixel.

**Why regularize?** A few global constants are usually well determined by the data and need no
regularization, $\beta = 0$. A parameter field has far more unknowns than the data can pin down.
The term $\mathcal{R}$ adds the missing information as a preference: a Tikhonov penalty
$\|\boldsymbol\theta\|^2$ prefers small values, a total-variation penalty
$\|\nabla\boldsymbol\theta\|_1$ prefers piecewise-constant fields.

**The loop.** Each iteration evaluates the loss and its gradient and hands both to a first-order
optimizer:

```python
import jax
from fftjax.calibration.calibrate import calibrate_adam

def loss(E_matrix):                              # sigma_axial: your forward model, plain jax.numpy
    sigma_sim = jax.vmap(lambda eps: sigma_axial(E_matrix, eps))(strain_obs)
    return ((sigma_sim - stress_obs) ** 2).sum()

value_and_grad = jax.jit(lambda E: (loss(E), jax.jacfwd(loss)(E)))
E_fit, history = calibrate_adam(value_and_grad, param_init=6.0e3, max_steps=90, init_lr=80.0)
```

`fftjax.calibration` holds two drivers for a scalar parameter:

| Function | Method | Use |
|---|---|---|
| `calibrate_adam` | Adam (Optax) with exponentially decaying step size | any gradient source, also finite differences |
| `calibrate_newton` | Newton, gradient and Hessian of the loss by autodiff | smooth convex loss; converges in a few steps |

For a parameter vector or field, the same loss and gradient functions go directly into an Optax
optimizer; the two drivers above only wrap that loop for the scalar case.

:::tip[Scale the parameters]
A modulus in MPa and a Poisson's ratio differ by four orders of magnitude, and a fixed step size
cannot serve both. Optimize dimensionless parameters, for example $\theta = E / E_{\mathrm{ref}}$,
or the logarithm of a quantity that must stay positive.
:::

## 5. Limits

- **Decomposed solves.** Gradients of the homogenized response through a solve that is split over
  several devices are not supported yet. Differentiate on one device
  (see [Batching and Domain Decomposition](batching-decomposition.md)).
- **Memory in reverse mode.** The unrolled driver `cg_solve_scan` stores every iteration. A long CG
  solve on a large grid can then exceed the device memory while the forward solve fits easily. The
  implicit rule of `cg_solve` does not have this cost.
- **History-dependent problems.** A load path with plasticity or a staggered phase-field loop
  chains many solves. Differentiating through the whole path multiplies the cost and the memory
  accordingly, and the convergence switches inside such loops are not differentiable themselves.
- **Convergence matters.** An implicit derivative is the derivative of the exact solution. If the
  solve stopped early, the derivative is still that of the converged one and the two do not match.
  Use a tight tolerance when the gradient is the goal.

## Summary

- Forward mode gives the sensitivity to one parameter per pass, reverse mode the gradient of one
  loss with respect to all parameters per pass.
- Derivatives inside a voxel (stress and tangent from an energy) are always safe. Derivatives
  through the CG solve depend on the solver and the mode.
- In FFTjax, forward mode is correct for every solver. Reverse mode is correct for the
  displacement-based solver in the test above and wrong for the Lippmann-Schwinger solver.
- A gradient makes inverse identification a minimization problem: data misfit plus, for parameter
  fields, a regularization term.
- Check every new gradient once against a finite difference.

## Check yourself

<details>
<summary>You want to fit the matrix modulus and Poisson's ratio to a stress-strain curve. Which mode?</summary>

Forward mode. Two parameters cost two forward passes, there is no iteration history to store, and
it is correct with every solver.
</details>

<details>
<summary>You want a per-voxel toughness field from a full-field measurement on a 256² grid. Why is forward mode not an option?</summary>

There are 65 536 parameters, and forward mode needs one pass per parameter. Reverse mode returns
the whole gradient field in one backward pass, at roughly the cost of one solve.
</details>

<details>
<summary>The operator of an FFT solver is singular. Why does CG still converge?</summary>

The singular direction is the mean of the field (the zero frequency). The right-hand side has no
component in that direction and the start value has none either, so the iteration never leaves
the subspace on which the operator is regular.
</details>

<details>
<summary>Your gradient and a central finite difference agree to three digits only. What do you check first?</summary>

The solver tolerance and the finite-difference step. A loosely converged solve changes by more
than the step moves it, so the difference quotient is noise. Tighten the tolerance, try two step
sizes, and compare again before suspecting the gradient.
</details>

## Further reading

- A. Vigliotti, F. Auricchio (2021). Automatic differentiation for solid mechanics.
  *Arch. Comput. Methods Eng.* 28, 875-895.
- M. Pundir, D. S. Kammer (2025). Simplifying FFT-based methods for solid mechanics with automatic
  differentiation. *Comput. Methods Appl. Mech. Engrg.* 435, 117572.
- DeepMind (2020). The DeepMind JAX Ecosystem (Optax).
- Examples: [Inverse Calibration](../../examples/inverse-calibration.md); benchmark of autodiff
  against finite-difference gradients on the [Benchmark](../../benchmark.mdx) page.

Next: [Microstructure Descriptors](descriptors.md) turns a voxel image into a few numbers, the
input of the surrogate models on the last page of this part.
