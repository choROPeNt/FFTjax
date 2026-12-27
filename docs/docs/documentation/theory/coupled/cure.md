# Thermochemical Cure

:::info[What you will learn]
- why a composite carries stress before any load is applied,
- the four ingredients of a cure simulation: reaction kinetics, glass transition, temperature
  field, and a stiffness that grows while the resin cures,
- how thermal expansion and chemical shrinkage enter mechanics as an eigenstrain,
- how one time step chains three sub-solves, and why the order matters,
- what the RTM6 material card predicts along its cure cycle.
:::

A thermoset matrix starts as a liquid, reacts into a solid at elevated temperature and is then
cooled to room temperature. On the way it shrinks, chemically and thermally, while the fibers
hardly change. The mismatch leaves **residual stresses** in every fiber-reinforced part. They are
there before the first service load and shift the onset of damage. The cure problem computes them
on the microstructure, along a prescribed temperature cycle.

## 1. The physics in one picture

Three fields evolve in the matrix during the cycle: the degree of cure $\alpha \in [0, 1]$, the
temperature $\vartheta$, and the stress $\sigma$:

| Step | Field | Equation type | Depends on |
|---|---|---|---|
| 1 | degree of cure $\alpha$ | ordinary differential equation per voxel | $\vartheta$ |
| 2 | temperature $\vartheta$ | transient heat equation | $\alpha$, $\dot\alpha$ |
| 3 | stress $\sigma$ | mechanical equilibrium | $\alpha$, $\vartheta$ |

Stress does not act back on cure or temperature, so mechanics comes last. Cure and temperature
influence each other; the scheme advances the cure first, with the temperature field of the
previous step, and then solves the temperature with the heat this releases. Each time step thus
solves the three in this order, once, without iterating between them.

Phases are fixed by convention in `fftjax.problems.cure`: phase 0 is the matrix
(`CuringThermoset`), phase 1 the fiber (`ThermoelasticFiber`). Only the matrix cures.

## 2. Cure kinetics

The degree of cure follows the two-path autocatalytic model of [Struzziero et al. (2019)](../references.mdx#struzziero-2019):

$$
\dot\alpha = k_1(\vartheta)\,(1-\alpha)^{n_1} + k_2(\vartheta)\,\alpha^{m}\,(1-\alpha)^{n_2}.
$$

The first term starts the reaction, the second one accelerates it once some product exists. Each
rate combines a chemical (Arrhenius) part and a diffusion part like two resistors in series:

$$
\frac{1}{k_i} = \frac{1}{A_i\,e^{-E_i/R\vartheta}} + \frac{1}{k_D},
\qquad
k_D = A_D\,e^{-E_D/R\vartheta}\,
\exp\!\Big(\!-\frac{b}{f\,(\vartheta - T_g(\alpha)) + g}\Big).
$$

While the resin is far above its glass transition temperature $T_g$, molecules move freely, $k_D$
is large and chemistry sets the pace. As the network tightens, $T_g$ rises toward the cure
temperature, the free-volume term $f(\vartheta - T_g) + g$ shrinks, and diffusion takes over. The
reaction slows down and finally freezes: the resin **vitrifies** before reaching $\alpha = 1$.

The glass transition temperature follows from the degree of cure by DiBenedetto's equation,

$$
\frac{T_g - T_{g0}}{T_{g\infty} - T_{g0}} = \frac{\lambda\,\alpha}{1 - (1-\lambda)\,\alpha},
$$

with $T_{g0}$ of the uncured and $T_{g\infty}$ of the fully cured resin.

In the code, `StruzzieroKinetics.advance` integrates $\alpha$ over a time step with the classical
fourth-order Runge-Kutta method, in substeps of at most 10 s, with the temperature varying
linearly over the step. Temperatures are given in °C and converted to Kelvin inside the Arrhenius
terms.

:::note[The free-volume clamp]
The free-volume fraction $f(\vartheta - T_g) + g$ reaches zero at $\vartheta = T_g - g/f$. The
implementation clamps it at a small positive value, so that $k_D \to 0$ there and the cure stops,
instead of the exponent changing sign.
:::

## 3. Temperature

In the simplest setting the temperature is uniform and equal to the prescribed cycle,
$\vartheta = \bar\vartheta(t)$. This is the default (`heat=None`) and it is what the paper's
application uses: a cell of some tens of micrometers equilibrates thermally much faster than the
cycle changes.

With `heat=RVEHeat(...)` the temperature becomes a field. The reaction is exothermic, so each
matrix voxel is a heat source, and $\vartheta$ solves

$$
\rho c_p\,\dot\vartheta = \nabla\!\cdot\!\big(\kappa(\alpha, \vartheta)\,\nabla\vartheta\big)
+ \rho_m H_{\mathrm{tot}}\,\dot\alpha + Q(t).
$$

$H_{\mathrm{tot}}$ is the total heat of reaction and $\rho_m$ the resin density. Heat capacity
and conductivity of the resin depend on cure and temperature (`ResinThermal`, after [Struzziero et
al. 2019](../references.mdx#struzziero-2019)); the fiber has constant values and a transversely isotropic conductivity.

The term $Q(t)$ needs an explanation. A periodic cell has no boundary through which the reaction
heat could leave, so on its own it would heat up without bound. In a real part the surrounding
material and the tool carry that heat away. $Q$ is this exchange, uniform over the cell, and its
value is fixed by the requirement that the cell follows the prescribed cycle on average:

$$
\vartheta(\mathbf{x}, t) = \bar\vartheta(t) + \theta(\mathbf{x}, t),
\qquad
\langle \rho c_p\,\theta \rangle_\Omega = 0 .
$$

What remains to solve is the periodic fluctuation $\theta$, by one backward Euler step of the
[scalar transport solver](../transport.md#5-time-dependent-transport) per time step.

## 4. A stiffness that grows: the CHILE model

A liquid resin carries no stress; a glassy one is a stiff solid. The cure-hardening
instantaneously linear elastic (CHILE) model of [Johnston et al. (2001)](../references.mdx#johnston-2001) describes the transition
with a single variable, the distance to the glass transition:

$$
T^{\ast} = T_g(\alpha) - \vartheta,
\qquad
w = \operatorname{clip}\!\Big(\frac{T^{\ast} - T_{c1}}{T_{c2} - T_{c1}},\, 0,\, 1\Big),
\qquad
E = E_r + w\,(E_g - E_r).
$$

Below $T_{c1}$ the resin is rubbery with modulus $E_r$, above $T_{c2}$ glassy with $E_g$, and
linear in between. Poisson's ratio is constant. The same weight $w$ blends the rubbery and the
glassy coefficient of thermal expansion.

"Instantaneously linear elastic" means: within one step the material is linear elastic with the
current modulus, and the stress is accumulated incrementally,

$$
\sigma_{n+1} = \sigma_n + \mathbb{C}(\alpha, \vartheta) : \big(\Delta\varepsilon - \Delta\varepsilon^{\ast}\big).
$$

Stress that built up while the resin was soft is not rescaled when it stiffens later. This is the
difference to an elastic law $\sigma = \mathbb{C}:(\varepsilon - \varepsilon^\ast)$ with a
changing $\mathbb{C}$, and the reason the history has to be integrated step by step.

:::tip[Memory]
Only the matrix modulus varies in space. The stiffness is therefore not stored per voxel but as
two phase matrices plus one scale factor per voxel, $\mathbb{C}(\mathbf{x}) = E(\mathbf{x})\,
\mathbb{C}_{\text{unit}}$ in the matrix (`PhaseStiffness`); see
[Material Models](../mechanics/material-models.md).
:::

## 5. Eigenstrain: thermal expansion and chemical shrinkage

The strain a free, unconstrained voxel would undergo during a step is the eigenstrain increment.
For the matrix it has a thermal and a chemical part, both isotropic:

$$
\Delta\varepsilon^{\ast} = \Big(\alpha_{\mathrm{th}}\,\Delta\vartheta
- \tfrac{1}{3}\,\beta_{\mathrm{sh}}\,\Delta\alpha\Big)\,\mathbf{I}.
$$

$\alpha_{\mathrm{th}}$ is the linear coefficient of thermal expansion, evaluated at the midpoint
of the step, and $\beta_{\mathrm{sh}}$ the total volumetric chemical shrinkage from $\alpha = 0$
to $1$; the factor $1/3$ converts volume to linear strain.

**Only what happens after gelation counts.** Below the gel point $\alpha_{\mathrm{gel}}$ the
resin is a liquid. It flows, and shrinkage is compensated without stress. The eigenstrain
therefore starts at $\alpha_{\mathrm{gel}}$; a step that crosses the gel point counts the
fraction of it that lies beyond.

The fibers expand thermally with their own transversely isotropic tensor (`cte_L` along, `cte_T`
across the fiber). While the surrounding resin is liquid they are stress-free too, so their
thermal eigenstrain is switched on with the mean gelation of the matrix.

## 6. One time step

Putting the pieces together, `solve_cure` performs the following for each step from $t_n$ to
$t_{n+1}$ of the cycle:

1. **Cure.** Advance $\alpha$ in every matrix voxel with the kinetics of Section 2, along the
   temperature ramp of the step.
2. **Heat** (optional). Solve one backward Euler step for the temperature fluctuation $\theta$,
   with the cure heat $\rho_m H_{\mathrm{tot}}\,\Delta\alpha/\Delta t$ of step 1 as the source.
3. **Material state.** Evaluate $T_g(\alpha)$, the CHILE modulus $E(\alpha, \vartheta)$ and the
   eigenstrain increment $\Delta\varepsilon^{\ast}$ at the new state.
4. **Mechanics.** Solve $\nabla\!\cdot\sigma_{n+1} = 0$ with the incremental law of Section 4.
   While everything is still liquid there is nothing to solve and the step is skipped.

The mechanical solve uses the displacement-based Newton solver
(`solve_displacement_based_nonlinear`). The law is linear within a step, so the Newton iteration
amounts to one linear solve. It starts from the strain of the previous step.

**Boundary conditions.** The default is traction-free: all six components of the macroscopic
stress are controlled to zero (`control=TRACTION_FREE`), and the macroscopic strain is the free
thermochemical strain of the cell. This describes a piece of material that can shrink freely as a
whole. The stresses that remain are the self-equilibrated ones between fiber and matrix. See
[Mixed Boundary Conditions](../mechanics/mixed-bc.md).

**Time steps.** `cure_cycle` turns a list of ramps and holds into step-end times and
temperatures. The paper's runs use steps of 5 minutes with at most 2 K temperature change per
step.

## 7. Worked example: RTM6

The material card `configs/materials/rtm6_carbon.yaml` holds the parameters of the RTM6 epoxy and
a carbon fiber, each with its source. `load_card` and `build_cure_materials`
(`fftjax.materialmodels.cure.card`) turn it into the two material models. The cycle on the card
is: start at 90 °C, 2 K/min to 130 °C, hold 180 min, 2 K/min to 180 °C, hold 180 min, cool at
10 K/min to 25 °C.

![Cure cycle of RTM6 with glass transition temperature, degree of cure and matrix modulus](/img/theory/cure_cycle_rtm6.png)

*One matrix point along the cycle with uniform temperature. Left: prescribed temperature and
glass transition temperature. Center: degree of cure. Right: CHILE modulus.*

Reading the figure from left to right in time:

- **First hold (130 °C).** The reaction proceeds steadily. The gel point $\alpha_{\mathrm{gel}} =
  0.26$ is passed after about 2.4 h. From here on shrinkage builds stress, but against the
  rubbery modulus of 50 MPa only.
- **Second ramp and hold (180 °C).** The reaction accelerates, $T_g$ catches up with the cure
  temperature, and the reaction slows down under diffusion control. The resin vitrifies after
  about 4 h: the modulus rises to the glassy range although the temperature is still high.
- **Cool-down.** The cure is frozen at $\alpha = 0.90$ and $T_g = 190$ °C. The glassy matrix now
  contracts thermally around stiff fibers that do not. In the paper's application about 85 % of
  the residual stress builds up in this last segment.

:::warning[Check the card before trusting numbers]
Several entries of the card are marked `verified: false`: they are typical literature values or
estimates, not RTM6 measurements. Among them are the rubbery modulus, the CHILE limits (values of
another resin), the gel point and the fiber's transverse expansion. `load_card` returns the list
of these entries. The free-volume constant $g$ is calibrated so that the cycle ends at the
measured $T_g$.
:::

## 8. Handing the result on

`solve_cure` returns one `CureIncrement` per step with strain, stress, accumulated eigenstrain,
$\alpha$, $\vartheta$, $T_g$ and the matrix modulus, and writes them through the usual observers.

The residual state is the starting point of the fracture simulation. The paper's chain
(`scripts/paper/spr_simulate.py`) converts the residual strain and stress into an eigenstrain
field $\varepsilon^\ast$ with
$\mathbb{C} : (\varepsilon_{\mathrm{res}} - \langle\varepsilon_{\mathrm{res}}\rangle -
\varepsilon^{\ast}) = \sigma_{\mathrm{res}}$ and passes it to the phase-field solver, where stress
and crack driving force are evaluated from $\varepsilon - \varepsilon^\ast$. See
[Phase-Field Fracture](fracture.md).

## Summary

- Cure is a one-way chain per time step: kinetics, then temperature, then mechanics.
- The reaction rate is limited by chemistry early and by diffusion late. It freezes when $T_g$
  approaches the cure temperature.
- In a periodic cell the temperature is the prescribed cycle plus a fluctuation; a uniform
  exchange term keeps the mean on the cycle.
- The CHILE model makes the modulus a function of $T_g(\alpha) - \vartheta$ and accumulates the
  stress incrementally.
- Thermal expansion and chemical shrinkage enter as an eigenstrain that counts only after
  gelation.
- With traction-free macroscopic conditions the result is the self-equilibrated residual stress
  between fiber and matrix.

## Check yourself

<details>
<summary>The resin shrinks chemically by 5.4 % in volume over the full reaction. Why is the stress-relevant shrinkage smaller?</summary>

Two reasons. Shrinkage before the gel point ($\alpha$ below 0.26 for the card) happens in the
liquid and builds no stress. And the reaction does not reach $\alpha = 1$: it vitrifies at about
0.90. Only the part between these two values counts, and most of it meets the low rubbery
modulus.
</details>

<details>
<summary>Why can the three sub-problems be solved one after the other, without iterating?</summary>

Stress depends on cure and temperature but influences neither, so mechanics can always come
last. Cure and temperature are coupled both ways; the scheme advances the cure along the old
temperature fluctuation and then solves the temperature with the resulting heat, which is a
first-order splitting in time.
</details>

<details>
<summary>What would go wrong with a plain elastic law, stress = C(alpha, T) : (strain - eigenstrain)?</summary>

All eigenstrain accumulated since gelation would be multiplied by the final glassy stiffness,
including the part that developed against the soft rubbery network. The residual stress would be
overestimated. The incremental law weights each strain increment with the modulus at the time it
occurred.
</details>

<details>
<summary>What is the role of the exchange term Q(t) in the heat equation?</summary>

It removes the mean reaction heat that a periodic cell cannot conduct away, so that the
capacity-weighted mean temperature follows the prescribed cycle. Without it the cell would be
adiabatic.
</details>

## Further reading

- G. Struzziero, B. Remy, A. A. Skordos (2019). Measurement of thermal conductivity of epoxy
  resins during cure. *J. Appl. Polym. Sci.* 136, 47015.
- A. Johnston, R. Vaziri, A. Poursartip (2001). A plane strain model for process-induced
  deformation of laminated composite structures. *J. Compos. Mater.* 35, 1435-1469.
- C. Brauner, T. B. Block, H. Purol, A. S. Herrmann (2012). Microlevel manufacturing process
  simulation of carbon fiber/epoxy composites to analyze the effect of chemical and thermal
  induced residual stresses. *J. Compos. Mater.* 46, 2123-2143.
- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  Section 4.6.2 reviews thermo-mechanical FFT models that treat the thermal strain as an
  eigenstrain.

Next: [Phase-Field Fracture](fracture.md) loads the cured microstructure until it cracks.
