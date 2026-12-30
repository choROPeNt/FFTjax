# Phase-Field Fracture

:::info[What you will learn]
- how a sharp crack is replaced by a smooth damage field, and which energy it minimizes,
- why the strain energy is split into a tensile and a compressive part, and the two splits
  FFTjax offers,
- how stress and tangent stiffness follow from one energy function by automatic differentiation,
- the staggered algorithm that alternates a mechanical and a damage solve,
- what makes the algorithm fast in practice: acceleration, warm start, and the snap step for
  unstable cracks,
- how the model extends to a matrix that yields before it cracks.
:::

A crack is a surface inside the body, and a regular voxel grid has no place for surfaces. The
phase-field method avoids the problem: the crack becomes a scalar field $d(\mathbf{x})$ that is 0
in intact material and 1 where the material is broken, with a smooth transition in between. No
remeshing and no crack tracking are needed, cracks nucleate, branch and merge on their own, and the
regular grid of an FFT solver is an ideal host ([Lucarini, Upadhyay and Segurado 2022](../references.mdx#lucarini-2022), Section
4.5.2). The price is a second field equation, solved together with mechanics.

FFTjax implements the variational staggered scheme of [Schneider and Kästner (2025)](../references.mdx#schneider-kastner-2025).
`fftjax.problems.phasefield_fracture` owns the wiring from materials to per-voxel fields and the
staggered loop; `solvers/` stays free of fracture-specific knowledge.

## 1. A crack as a field

The model looks for the strain field and the damage field that together minimize one energy:

$$
\Pi(\varepsilon, d) =
\underbrace{\int_\Omega \psi(\varepsilon, d)\,\mathrm{d}V}_{\text{stored elastic energy}}
+ \underbrace{\mathcal{G}_c \int_\Omega \Big[\frac{d^2}{2\ell_0} + \frac{\ell_0}{2}\,|\nabla d|^2\Big]\mathrm{d}V}_{\text{energy spent on cracks}} .
$$

The two terms pull in opposite directions. Damage lowers the stored elastic energy, because
damaged material is soft. But damage costs fracture energy: $\mathcal{G}_c$ per unit crack
area, the critical energy release rate. A crack grows where the elastic energy released exceeds
the fracture energy spent, which is Griffith's criterion in regularized form.

| Symbol | Meaning | In the code |
|---|---|---|
| $d \in [0, 1]$ | damage, 0 intact, 1 broken | `d` |
| $\mathcal{G}_c$ | critical energy release rate, per phase or per voxel | `Gc` |
| $\ell_0$ | length scale, sets the width of the diffuse crack | `l0` |
| $g(d)$ | degradation function | `degradation_at2` |
| $k_{\mathrm{res}}$ | residual stiffness of a broken voxel | `k_res` |

The bracket is the AT2 crack density. For a single crack at $x = 0$ it is minimized by the profile
$d(x) = e^{-|x|/\ell_0}$: the damage decays over a few $\ell_0$ on both sides, and the integral
of the bracket over this profile is exactly 1 per unit crack area. The grid has to resolve the
profile; see [Grid Discretization](../foundations/discretization.mdx#6-how-fine-does-the-grid-have-to-be).

The stored energy is degraded by

$$
g(d) = (1 - k_{\mathrm{res}})\,(1 - d)^2 + k_{\mathrm{res}},
$$

which falls from 1 to $k_{\mathrm{res}}$. The small residual stiffness (default $10^{-6}$, set per
material) keeps the mechanical problem solvable when a crack has cut through the cell.

## 2. Tension cracks, compression does not

If the whole elastic energy were degraded, a material under compression would crack and the two
crack faces would pass through each other. Only the part of the energy that belongs to tension may
drive and feel the damage:

$$
\psi(\varepsilon, d) = g(d)\,\psi^{+}(\varepsilon) + \psi^{-}(\varepsilon).
$$

There is no unique way to define the two parts. FFTjax provides two common ones
(`fftjax.materialmodels.phasefield.splits`), chosen per material with
`PhaseFieldIsotropic(..., split="amor" | "miehe")`; the default is `"amor"`. With the Macaulay
brackets $\langle x\rangle_\pm = (x \pm |x|)/2$:

**Volumetric-deviatoric split** ([Amor, Marigo and Maurini 2009](../references.mdx#amor-2009)), with the bulk modulus
$K = \lambda + \tfrac23\mu$:

$$
\psi^{+} = \tfrac12 K\,\langle \operatorname{tr}\varepsilon\rangle_{+}^{2}
+ \mu\,\varepsilon_{\text{dev}} : \varepsilon_{\text{dev}},
\qquad
\psi^{-} = \tfrac12 K\,\langle \operatorname{tr}\varepsilon\rangle_{-}^{2}.
$$

**Spectral split** ([Miehe, Welschinger and Hofacker 2010](../references.mdx#miehe-2010b)), with the principal strains
$\varepsilon_i$:

$$
\psi^{\pm} = \tfrac12 \lambda\,\langle \operatorname{tr}\varepsilon\rangle_{\pm}^{2}
+ \mu \sum_{i=1}^{3} \langle \varepsilon_i\rangle_{\pm}^{2}.
$$

| | Amor (`"amor"`) | Miehe (`"miehe"`) |
|---|---|---|
| Tension and compression told apart by | sign of the volume change | sign of each principal strain |
| Shear | always degraded, also under compression | degraded in the tensile principal directions |
| Cost | cheap, no eigenvalues | eigendecomposition per voxel |

In both cases $\psi^{+} + \psi^{-}$ is the ordinary elastic energy.

:::note[Differentiating through an eigendecomposition]
Automatic differentiation of an eigendecomposition returns NaN wherever two principal strains
coincide, which includes zero, uniaxial and plane strain states. The spectral sums therefore
carry a custom derivative: $\partial_\varepsilon \sum_i f(\varepsilon_i) =
\mathbf{V}\,\mathrm{diag}(f'(\varepsilon_i))\,\mathbf{V}^{\mathsf T}$ for the stress and the
Daleckii-Krein divided differences, with $f''$ at coinciding eigenvalues, for the tangent. At the
kink of $\langle x\rangle_\pm$ both one-sided second derivatives are taken as one half, so that
the tangent at $d = 0$ is the elastic one for every strain, pure shear included. This holds for
both splits.
:::

A material without a split (a plain `LinearElasticIsotropic` in the materials list) takes part in
the fracture problem with Amor's driving force on its isotropized $(\lambda, \mu)$.

## 3. Stress and tangent from one energy

The mechanical solver needs the stress and a stiffness. Both follow from $\psi$ by
differentiation:

$$
\sigma = \frac{\partial\psi}{\partial\varepsilon}
= g(d)\,\frac{\partial\psi^{+}}{\partial\varepsilon} + \frac{\partial\psi^{-}}{\partial\varepsilon},
\qquad
\mathbb{C}_{\text{tan}} = \frac{\partial\sigma}{\partial\varepsilon}
= \frac{\partial^2\psi}{\partial\varepsilon\,\partial\varepsilon}.
$$

`PhaseFieldIsotropic` does not implement these formulas. It implements only the energy,

```python
def psi(self, eps, d):
    psi_pos, psi_neg = self.psi_split(eps)
    return degradation_at2(d, k=self.k_res) * psi_pos + psi_neg
```

and obtains the stress with `jax.grad` and the tangent with `jax.jacfwd` of the stress. The
compressive part never sees $g(d)$, so it is undegraded by construction, and stress and tangent
cannot drift apart. See [Material Models](../mechanics/material-models.md) for the general
mechanism.

:::warning[The shortcut that degrades everything]
`degrade_stiffness_field` (`fftjax.materialmodels.phasefield.degradation`) multiplies an assembled
stiffness field by $g(d)$, $\mathbb{C}_{\text{eff}} = g(d)\,\mathbb{C}$. This is simple, but it
reproduces neither split at the stress level: the compressive branch is degraded too. It is the
fallback for materials that define no split. `assemble_pff_local_update` picks, per material,
whichever is available, so one materials list can mix both kinds.
:::

## 4. Irreversibility

A crack does not heal. The damage equation is driven not by the current $\psi^{+}$ but by a
history variable $H$ that remembers its maximum. FFTjax uses the hybrid form ([Steinke and Kaliske
2019](../references.mdx#steinke-kaliske-2019), adopted by [Schneider and Kästner 2025](../references.mdx#schneider-kastner-2025)), which locks the history only where the material has
effectively cracked:

$$
H = \begin{cases}
\psi^{+} & d_{\text{prev}} < d_{\text{thres}} \quad \text{(free)}\\[2pt]
\max(H_{\text{prev}},\, \psi^{+}) & d_{\text{prev}} \ge d_{\text{thres}} \quad \text{(irreversible)}
\end{cases}
$$

with $d_{\text{thres}} = 0.95$ by default. Below the threshold the process zone ahead of a crack
can still relax when the load redistributes. Locking the history everywhere from the start widens
the damaged band artificially.

In addition, the damage itself may not decrease within an increment: the result of each damage
solve is floored at the damage of the previous sweep.

## 5. The staggered scheme

Minimizing $\Pi$ in $\varepsilon$ and $d$ at once is a hard, non-convex problem. Minimizing in
one field while the other is held fixed is easy: for fixed $d$ it is a mechanical equilibrium
problem, for fixed $\varepsilon$ a linear equation for $d$. The staggered scheme alternates the
two until nothing changes. One load increment of `solve_phasefield_fracture` runs as follows:

1. Start from the damage $d$, history $H$ and strain $\varepsilon_{\text{prev}}$ of the last
   accepted increment.
2. **Tangent.** Evaluate $\mathbb{C}_{\text{tan}}(\varepsilon_{\text{prev}}, d)$ in every voxel.
3. **Mechanics.** Solve the linear equilibrium problem with this stiffness under the macroscopic
   load. Any of the three [formulations](../mechanics/formulations.md) can be used, with
   [mixed boundary conditions](../mechanics/mixed-bc.md).
4. Set $\varepsilon_{\text{prev}} \leftarrow \varepsilon$.
5. **Driving force.** Evaluate $\psi^{+}(\varepsilon)$ and update the history $H$ (Section 4).
6. **Damage.** Solve the damage equation (Section 6) for $d$.
7. **Check.** Stop when the largest change of $d$ in this sweep is below `toler_st_abs`
   (default $10^{-2}$), or below `toler_st_rel` relative to the largest damage. Otherwise go to 2.

One pass through steps 2 to 7 is called a **sweep**.

**Why the tangent is frozen.** Because of the split, the stress is not linear in the strain, so
step 3 would be a nonlinear problem with its own Newton iteration. Evaluating the tangent at the
strain of the previous sweep keeps it a single linear CG solve. Nothing is lost at convergence:
both splits are homogeneous of degree two in the strain, so the stress is exactly
$\mathbb{C}_{\text{tan}}(\varepsilon) : \varepsilon$, and once $\varepsilon_{\text{prev}} =
\varepsilon$ the linear solve returns the true stress. The linearization error vanishes together
with the staggered error.

:::note[Residual stress from cure]
An eigenstrain field `eps_star`, for example from a [cure simulation](cure.md), enters steps 2,
3 and 5: stress and driving force are evaluated from $\varepsilon - \varepsilon^{\ast}$. This is
available for the linear path with the Lippmann-Schwinger formulation.
:::

## 6. The damage equation

Setting the variation of $\Pi$ with respect to $d$ to zero gives the equation for step 6. The
derivative of the degradation function, $-g'(d) = 2(1 - k_{\mathrm{res}})(1 - d)$, is affine in
$d$. The equation is therefore **linear** in $d$ and is solved by one preconditioned CG solve in
Fourier space (`fftjax.solvers.elliptic.scalar.solve_damage_helmholtz_cg`); no Newton iteration
per voxel is needed.

**Uniform $\mathcal{G}_c$.**

$$
\Big(\frac{\mathcal{G}_c}{\ell_0} + 2(1-k_{\mathrm{res}})H\Big)\,d
- \mathcal{G}_c\,\ell_0\,\Delta d = 2(1-k_{\mathrm{res}})H .
$$

This is a Helmholtz-type equation: a Laplacian plus a positive, spatially varying mass term. The
Laplacian is $-|\boldsymbol\xi|^2$ in Fourier space, an even power, so one FFT round trip applies
it and no Nyquist treatment is needed.

**Heterogeneous $\mathcal{G}_c(\mathbf{x})$.** With a toughness that varies in space, for example
per phase, the gradient term of $\Pi$ yields $\nabla\!\cdot(\mathcal{G}_c\nabla d)$, not
$\mathcal{G}_c\,\Delta d$:

$$
\Big(\frac{\mathcal{G}_c(\mathbf{x})}{\ell_0} + 2(1-k_{\mathrm{res}})H\Big)\,d
- \ell_0\,\nabla\!\cdot\!\big(\mathcal{G}_c(\mathbf{x})\,\nabla d\big) = 2(1-k_{\mathrm{res}})H .
$$

By the product rule the two differ by $\nabla\mathcal{G}_c\cdot\nabla d$, which is nonzero
wherever the toughness changes, in particular at every phase interface. Inserting a per-voxel
$\mathcal{G}_c$ into the first equation would solve the wrong problem without any warning.

| | Uniform $\mathcal{G}_c$ | Heterogeneous $\mathcal{G}_c(\mathbf{x})$ |
|---|---|---|
| Operator | $\mathcal{G}_c\,\ell_0\,\Delta d$ | $\ell_0\,\nabla\!\cdot(\mathcal{G}_c\nabla d)$ |
| FFT round trips per CG iteration | 1 | 3 (gradient, multiply, divergence) |
| Powers of $\boldsymbol\xi$ | even | odd, needs `nyquist_safe_xi` |
| Preconditioner | exact for uniform $H$ | same form with the mean toughness |

`solve_phasefield_fracture` chooses between the two on its own. A per-voxel $\mathcal{G}_c$ that
happens to be uniform is passed on as a scalar and uses the cheaper solve. For the Nyquist rule
see [Grid Discretization](../foundations/discretization.mdx#5-the-nyquist-frequency).

**Details of the solve.**

- The CG tolerance is relative to the *initial* residual, starting from the previous damage.
  Relative to the right-hand side, the large $H$ inside a crack would dominate the norm and the
  solve would stop with the bulk unsolved.
- After the solve the damage is floored at the previous sweep and clipped to $[0, 1]$
  (`damage_bounds="clip"`, the default). Where a bound is active, the clipped field is not the
  exact minimizer. `damage_bounds="solve"` solves the bound-constrained problem with a
  primal-dual active set instead (`solve_damage_helmholtz_bounded`, one device only).
- At $k_{\mathrm{res}} = 1$, a phase that cannot be damaged, both driving terms vanish exactly,
  consistent with $g'(d) \equiv 0$.

**Viscous regularization.** An optional term adds resistance to fast damage growth:

$$
\Big(\frac{\mathcal{G}_c}{\ell_0} + \frac{\eta}{\Delta t} + 2(1-k_{\mathrm{res}})H\Big)\,d - \dots
= 2(1-k_{\mathrm{res}})H + \frac{\eta}{\Delta t}\,d_n ,
$$

with the viscosity $\eta$, the size $\Delta t$ of the load increment and the damage $d_n$ of the
last accepted increment. With $\eta > 0$ a crack grows gradually over several increments instead
of snapping through in one, and a cutback of the load step stabilizes a softening increment.
It is a modeling choice, not only a numerical one: the damage lags behind the load, and since
$\Delta t$ is a load fraction, $\eta$ has to be rescaled when the load amplitude changes.
Section 8 describes the alternative used in the paper, $\eta = 0$ with a snap step.

## 7. Accelerating the staggered fixed point

Plain staggering is a fixed-point iteration $x_{k+1} = G(x_k)$ on the damage field, also called
Picard iteration. It converges slowly, and can stall, near the brittle snap-through, where the
mechanical and the damage problem are strongly coupled.
`fftjax.solvers.fixed_point.anderson` provides two accelerators that reuse the pairs
$(x_k, G(x_k))$ the loop produces anyway:

- **Anderson mixing** ([Walker and Ni 2011](../references.mdx#walker-ni-2011), Type II) solves an *unconstrained* least-squares
  problem on windowed differences of the residual $f_k = G(x_k) - x_k$ and mixes the next iterate
  as $x_{k+1} = x_k + \beta f_k - (\Delta X + \beta\,\Delta F)\,\gamma$, damped by
  $\beta \in (0, 1]$ and Tikhonov-regularized against nearly collinear residuals late in the
  snap-through.
- **NGMRES** (nonlinear GMRES) solves a *constrained* least-squares problem directly on the
  residuals, $\alpha = \arg\min \lVert F\alpha\rVert^2$ subject to $\mathbf{1}^\top\alpha = 1$,
  and combines past map values as $x_{k+1} = G\alpha$. This matches the outer
  `-snes_type ngmres` solver of DAMASK used by [Schneider and Kästner (2025)](../references.mdx#schneider-kastner-2025). The sum-to-one
  constraint stabilizes the solve when residuals become nearly collinear and guarantees exact
  recovery of any fixed point $x^\ast = G(x^\ast)$.

Both cost one staggered sweep per iteration, the same as Picard, with no extra function
evaluations, and share the same `reset()`/`step()` interface. They are selected with the
`accelerator: anderson | ngmres | none` config key. `none` is the default and reproduces the plain
loop bit for bit; depth 1 is also exactly Picard.

See [Iterative Solvers](../foundations/iterative-solvers.md) for the general picture.

### What they buy, measured

On a linear fixed point with a known solution, sweeps to a residual of $10^{-10}$:

| Spectral radius | Picard | Anderson (depth 5) | NGMRES (depth 5) |
|---|---|---|---|
| 0.97 | 610 | 130 (4.7×) | 130 (4.7×) |
| 0.995 | 3699 | 600 (6.2×) | 600 (6.2×) |

The gain grows with the difficulty, which is where it matters: a staggered loop is cheap when it
is easy and ruinous when it is hard.

Through the coupled solver, one increment before the crack cuts through: Picard 11 sweeps, either
accelerator 4 sweeps (2.75×), reaching the same state to $6\times10^{-5}$ MPa in stress and
$2.8\times10^{-6}$ in damage.

### Three details that are not in the textbook version

- **Clamping.** The iterate is a damage field, and an extrapolated step is a linear combination
  with possibly negative weights. It can leave $[0, 1]$ or move damage backwards. Every iterate
  is clamped to $[0, 1]$ and to an irreversibility floor. Without the floor, acceleration can
  un-crack voxels.
- **The safeguard looks back.** Anderson has no descent guarantee, so an accelerated step is
  judged by the residual the *next* sweep produces: if
  $\lVert f_{k+1}\rVert > \texttt{safeguard\_factor}\,\lVert f_k\rVert$ the history is flushed
  and the step falls back to Picard. This costs nothing, since that sweep happens anyway. A test
  on the step length *before* taking the step is wrong: an accelerated step is supposed to
  travel further than the Picard step, and such a rule rejects exactly the steps that work
  (measured: 497 rejections in 499 steps, no speedup).
- **Convergence is measured on the Picard residual** $\lVert G(d) - d\rVert$, not on the
  accelerated step $\lVert d_{k+1} - d_k\rVert$. Without an accelerator the two coincide. An
  extrapolated step is deliberately larger, so testing the step would make a converging run look
  divergent.

:::note[Reset once per load increment]
The fixed point moves with the applied strain, so the history of the previous increment
extrapolates toward the previous solution. The loop calls `reset(floor=d_init)` at the start of
every increment.
:::

## 8. Unstable cracks: cutbacks and the snap step

In a brittle microstructure a crack often does not grow steadily. At some load it becomes
unstable and runs through a large part of the cell at fixed load. For the staggered loop this
shows as an error that rises from sweep to sweep instead of falling.

`solve_phasefield_fracture_incremental` with `stepping="automatic"` handles this in two stages:

1. **Locate the onset.** An increment whose staggered loop does not converge within `maxiter_st`
   sweeps is rejected, and the load step is cut back. `rise_abort` ends such an attempt early,
   once the error has risen in that many consecutive sweeps. Stable increments converge in one
   or two sweeps, so the cutbacks are cheap and narrow the onset down to the smallest step
   `dt_min`.
2. **Let the crack run.** At `dt_min` a further cutback cannot help: the load is already resolved
   as finely as allowed. With `snap_maxiter_st` set, an increment at `dt_min` gets this larger
   budget of sweeps, and `rise_abort` is switched off. The unstable crack then runs to arrest at
   fixed load.

The paper's runs use this with $\eta = 0$ and `maxiter_st: 10`: no viscosity alters the model, a
small sweep budget keeps the search for the onset cheap, and only the one snap increment is
expensive. Without `snap_maxiter_st` the stepper raises an error at `dt_min`.

## 9. Warm start

Each sweep changes the stiffness only near the crack tip. Starting the mechanical CG from zero
nevertheless recomputes the whole cell, and with free surfaces (stress-controlled components) it
does so once per correction of the outer loop that regulates the mean stress. With
`warm_start=True` every mechanical solve starts from the solution of the previous sweep, and
every outer correction from the one before:

| Formulation | CG starts from | Measured |
|---|---|---|
| `lippmann_schwinger` | strain fluctuation and free mean strains of the previous sweep | 6.7× fewer CG iterations before the crack; about 6000 → 300-450 per sweep with an open crack (288² SVE) |
| `displacement` | displacement fluctuation of the previous sweep | 33 % fewer CG iterations on the test case |

The stopping test is unchanged, and the results agreed to $5\times10^{-5}$ in the measured case.
This is the single largest gain for cells with free surfaces, and it is what makes the snap
step of Section 8 affordable. `accel_outer=True` adds Anderson acceleration on the outer
stress-regulation loop of the Lippmann-Schwinger solver, a small further gain once the warm start
is on.

:::tip[Defaults]
`warm_start`, `accel_outer`, `snap_maxiter_st` and the accelerators are off by default in the
library, so that existing results are reproduced bit for bit. Switch them on in the configuration
of a production run.
:::

---

## Fracture of an elastoplastic matrix

The formulation above assumes that the bulk is elastic up to failure. A polymer matrix is not: it
yields, in a markedly pressure-sensitive way, well before it cracks. A brittle matrix model
over-predicts its strength and misplaces the crack.
`fftjax.materialmodels.phasefield.drucker_prager` couples AT2 damage to the Drucker-Prager
elastoplastic model of [Plasticity](../mechanics/plasticity.md) through the **effective stress**.

### Effective-stress coupling

The plastic return mapping runs in *undegraded* stress space, exactly as without damage, and $d$
then scales what the material transmits:

$$
\boldsymbol\sigma_{\text{eff}} = \mathbb{C} : (\boldsymbol\varepsilon - \boldsymbol\varepsilon_p),
\qquad
\boldsymbol\sigma = g(d)\left(\mathbf{s}_{\text{eff}} + \langle p_{\text{eff}}\rangle_+\mathbf{I}\right)
 + \langle p_{\text{eff}}\rangle_-\mathbf{I}
$$

with $\mathbf{s}_{\text{eff}}$ and $p_{\text{eff}}$ the deviatoric and mean parts of
$\boldsymbol\sigma_{\text{eff}}$. This is Amor's split applied at the stress level: everything
degrades *except* the compressive hydrostatic branch, so a fully cracked voxel still carries
compression. The yield surface never sees $d$, which is what lets the return mapping, with its
cone, apex and tip-rounded branches and all their guards, be reused unchanged. For the same
reason `PhaseFieldDruckerPrager` supports only the Amor split: its return mapping relies on
Amor's operator commuting with the deviatoric return.

Degrading the yield stress as well ($\sigma_y \to g(d)\,\sigma_y$, so that a cracking voxel also
loses strength) is the fuller coupling and is **not** implemented.

### Driving force

$$
\mathcal{H} = \psi_e^+(\boldsymbol\varepsilon - \boldsymbol\varepsilon_p)
            + \beta_p \, W_p ,
\qquad
W_p = \int \boldsymbol\sigma_{\text{eff}} : \mathrm{d}\boldsymbol\varepsilon_p
$$

Two parts, with $\beta_p$ selecting the physics:

- $\beta_p = 0$: a **brittle crack in a plastic solid**. Plasticity affects fracture only by
  capping the elastic energy that can be stored, which blunts the crack. Note that $\psi_e^+$ is
  evaluated on the *elastic* strain: plastic strain stores no energy, and using the total strain
  would let plastic flow drive cracking through the back door.
- $\beta_p > 0$: **ductile** fracture. Accumulated plastic work also drives the crack, so a
  voxel that has yielded heavily cracks sooner. $\beta_p$ trades off directly against
  $\mathcal{G}_c$; recalibrate $\mathcal{G}_c$ when changing it.

$W_p$ is accumulated as $\boldsymbol\sigma_{\text{eff}}:\mathrm{d}\boldsymbol\varepsilon_p$,
which is exact for associated *and* non-associated flow. The closed form
$\int\sigma_y\,\mathrm{d}\alpha$ is not, since
$\boldsymbol\sigma:\mathrm{d}\boldsymbol\varepsilon_p =
\mathrm{d}\lambda\,(\sigma_y + 3(a_g-a_f)p)$ and the two agree only at $a_g = a_f$.

$\mathcal{H}$ enters the damage equation exactly where $\psi^+$ did, so the Helmholtz solve of
Section 6 is structurally unchanged.

### What this costs numerically

The mechanical sub-problem is now nonlinear and path-dependent. The staggered loop switches from
one linear CG solve to a Newton iteration (`solve_displacement_based_nonlinear`).
`solve_phasefield_fracture` selects this automatically when a coupled material is present. It
then requires `formulation="displacement"`, and the run can no longer be `vmap`ped over several
realizations.

Three consequences worth knowing before trusting a result:

- **The tangent is non-symmetric** wherever a voxel is both damaged and plastic, and
  increasingly so with $d$. For *associated* flow, where the Drucker-Prager tangent alone is
  exactly symmetric, the relative major asymmetry $|C_{ijkl}-C_{klij}|/|C|$ measures
  $3\times10^{-16}$, $5\times10^{-2}$, $2\times10^{-1}$ and $3\times10^{-1}$ at
  $d = 0,\,0.1,\,0.5,\,0.9$, while a purely elastic state stays symmetric to $10^{-16}$ at any
  $d$. The Amor operator $g\mathbf{P}_+ + \mathbf{P}_-$ commutes with the isotropic elastic
  tangent but not with the $\mathbf{s}\otimes\mathbf{s}$ structure of the elastoplastic one. CG
  is applied to it unsymmetrized, which is formally outside the assumptions of CG.
- **Results past the softening branch are unverified.** Newton converges cleanly through the
  load, the peak and the softening. Once the transmitted stress is three to four orders below
  the peak it stops converging and can return a small *negative* macroscopic stress under applied
  tension. The cause is not established: severance, the stiffness contrast of about $10^6$, the
  preconditioner choice and plastic-strain-driven compressive strutting were each tested and
  ruled out. The mechanical failure is folded into the convergence flag of the increment, so
  the load stepper in `automatic` mode cuts back on it and does not accept a non-equilibrium
  state.
- **Plastic strain inside a crack is not meaningful.** A fully cracked voxel keeps its effective
  stress on the yield surface, so $\boldsymbol\varepsilon_p$ and $\alpha$ go on growing while it
  transmits almost nothing. This is inherent to effective-stress ductile phase-field models;
  mask on damage before homogenizing a plastic strain.

Further options of the Newton path (`line_search`, `linear_solver`, `d_cap`, `eps_init`) are
documented with their measured effect in the docstring of `solve_phasefield_fracture`.

## Summary

- A crack is a damage field $d$ that minimizes, together with the strain, the sum of degraded
  elastic energy and regularized fracture energy.
- Only the tensile part $\psi^{+}$ of the energy is degraded and drives damage. Amor splits by
  volume change, Miehe by principal strains.
- Stress and tangent are the first and second derivative of one energy function, taken by
  automatic differentiation.
- The staggered scheme alternates a linear mechanical solve with a frozen tangent and a linear
  Helmholtz solve for the damage. A heterogeneous $\mathcal{G}_c$ needs the divergence form.
- A history variable, locked only above $d_{\text{thres}}$, makes cracks irreversible.
- Anderson or NGMRES shorten the staggered loop; the warm start shortens every mechanical solve;
  the snap step lets an unstable crack run to arrest at fixed load.
- With a plastic matrix the mechanical step becomes a Newton iteration with a non-symmetric
  tangent.

## Check yourself

<details>
<summary>Why is the damage equation linear although the energy is not quadratic in strain and damage together?</summary>

For a fixed strain the energy is quadratic in $d$: the degradation function is a quadratic
polynomial and so is the crack density. Its derivative with respect to $d$ is therefore affine in
$d$, and the stationarity condition is a linear equation. The non-convexity lives in the coupling
of the two fields, which the staggered loop handles.
</details>

<details>
<summary>A two-phase cell has a tough fiber and a brittle matrix. Why can the per-voxel toughness not simply be inserted into the uniform damage equation?</summary>

The variation of the gradient term gives $\nabla\!\cdot(\mathcal{G}_c\nabla d)$. Writing
$\mathcal{G}_c\,\Delta d$ drops the term $\nabla\mathcal{G}_c\cdot\nabla d$, which is large at
the fiber-matrix interface. The solver uses the divergence form whenever the toughness is not
uniform.
</details>

<details>
<summary>The tangent in the mechanical step is evaluated at the strain of the previous sweep. Does the converged result depend on this choice?</summary>

No. Both splits are homogeneous of degree two in the strain, so the stress equals the tangent
contracted with the strain. At staggered convergence the strain no longer changes between sweeps,
and the linear solve with the frozen tangent returns the stress of the nonlinear law.
</details>

<details>
<summary>During one increment the staggered error rises for many sweeps. What does that indicate, and what are the two ways to deal with it?</summary>

A crack that grows unstably at fixed load. Either cut the load step back to find the onset and
then give the increment at the smallest step enough sweeps to let the crack arrest (the snap
step), or add viscosity so that the crack grows over several increments, which changes the model.
</details>

## Further reading

- T. Schneider, M. Kästner (2025). FFT-based phase-field fracture modeling of periodic
  inhomogeneous microstructures. *Fatigue Fract. Eng. Mater. Struct.* doi:10.1111/ffe.14553.
- H. Amor, J.-J. Marigo, C. Maurini (2009). Regularized formulation of the variational brittle
  fracture with unilateral contact: Numerical experiments. *J. Mech. Phys. Solids* 57, 1209-1229.
- C. Miehe, F. Welschinger, M. Hofacker (2010). Thermodynamically consistent phase-field models
  of fracture: Variational principles and multi-field FE implementations. *Int. J. Numer. Meth.
  Engng.* 83.
- C. Miehe, M. Hofacker, F. Welschinger (2010). A phase field model for rate-independent crack
  propagation: Robust algorithmic implementation based on operator splits. *Comput. Methods Appl.
  Mech. Engrg.* 199.
- C. Steinke, M. Kaliske (2019). A phase-field crack model based on directional stress
  decomposition. *Comput. Mech.* 63, 1019-1046.
- H. F. Walker, P. Ni (2011). Anderson acceleration for fixed-point iterations. *SIAM J. Numer.
  Anal.* 49.
- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  Section 4.5.2 reviews phase-field fracture in FFT solvers.
- Examples: [Phase-Field Fracture (AT2)](../../examples/phase-field.md),
  [Phase-Field Fracture of a Plastic Matrix](../../examples/phase-field-drucker-prager.md).

Next: [Damage-Dependent Permeation](permeation.md) asks how much gas leaks through the cracks
computed here.
