# Damage-Dependent Permeation

:::info[What you will learn]
- how gas passes an intact polymer, and why pressure is the right variable for a composite,
- how flow through an open crack fits into the same equation,
- how a diffuse phase-field crack is turned into a permeability field,
- how the effective permeability of a cracked microstructure is computed, and why this costs
  nothing extra on the fracture side,
- what limits the solver at high crack permeability and how to get beyond it.
:::

A pressure vessel wall made of a fiber composite has to hold gas. An intact polymer matrix leaks
slowly, by diffusion. A matrix crack that connects the two sides leaks fast, by flow. The question
of this page is how much more, for a given crack pattern. The crack pattern comes from the
[phase-field fracture](fracture.md) simulation; the answer is one more scalar
[transport](../transport.md) solve on the same grid.

## 1. Through the intact polymer: solution and diffusion

Gas does not flow through a dense polymer. It dissolves at the high-pressure side, diffuses
through, and leaves at the low-pressure side. Two material laws describe this:

- **Henry's law**: the dissolved concentration is proportional to the partial pressure,
  $c = S\,p$, with the solubility $S$.
- **Fick's law**: the flux follows the concentration gradient, $\mathbf{J} = -D\,\nabla c$, with
  the diffusivity $D$.

Inserting one into the other gives the flux in terms of pressure,

$$
\mathbf{J} = -P\,\nabla p, \qquad P = D\,S .
$$

The product $P$ is the **permeability**. It is the quantity a permeation test measures in the
steady state.

:::note[Why pressure and not concentration]
At an interface between two materials with different solubility, the concentration jumps: each
side dissolves a different amount at the same pressure. The pressure, in contrast, is continuous.
A solver that computes gradients across interfaces needs the continuous variable. This is the
situation the warning on the [Transport](../transport.md#6-materials) page refers to.
:::

## 2. Through an open crack: flow

An open crack is a narrow gap filled with gas. There the gas moves as a viscous flow driven by
the pressure gradient. Darcy's law gives the volume flux,

$$
\mathbf{v} = -\frac{k_{\mathrm{cr}}}{\mu_g}\,\nabla p ,
$$

with the permeability $k_{\mathrm{cr}}$ of the gap, set by its opening, and the gas viscosity
$\mu_g$. Multiplied by the molar density $p/(R\vartheta)$ of an ideal gas this becomes a molar
flux, $\mathbf{J} = -k_{\mathrm{cr}}\,p/(\mu_g R\vartheta)\,\nabla p$.

To put both mechanisms into one equation, both fluxes are written in pressure-volume units, that
is, multiplied by $R\vartheta$. The polymer then has $P = D\,S\,R\vartheta$, and the crack takes
the same form $\mathbf{J} = -P_{\mathrm{cr}}\nabla p$ with

$$
P_{\mathrm{cr}} = \frac{k_{\mathrm{cr}}\,\bar p}{\mu_g},
$$

linearized at the mean pressure $\bar p$ of the two faces.

| | Polymer | Crack |
|---|---|---|
| Mechanism | solution and diffusion | viscous flow |
| Law | Henry and Fick | Darcy |
| Permeability | $P = D\,S\,R\vartheta$ | $P_{\mathrm{cr}} = k_{\mathrm{cr}}\,\bar p/\mu_g$ |
| Magnitude | small | larger by orders of magnitude |

Both are now linear laws in the same variable $p$, and $p$ is continuous across the crack face
by Henry's law.

## 3. From damage to permeability

The phase-field crack is diffuse. It has no faces and no opening, only a damage field
$d(\mathbf{x})$ that is 1 on the crack and decays to both sides. FFTjax therefore smears the two
mechanisms into one permeability field,

$$
P(\mathbf{x}, d) = \big(1 - h(d)\big)\,P_{\mathrm{ph}}(\mathbf{x}) + h(d)\,P_{\mathrm{cr}},
$$

where $P_{\mathrm{ph}}$ is the intact permeability of the local phase, and a crack indicator
$h(d) \in [0, 1]$ decides how much of a voxel counts as crack:

$$
h(d) = \begin{cases} 0, & d < d_{\mathrm{cr}}, \\[2pt]
3\hat d^{\,2} - 2\hat d^{\,3}, & d \ge d_{\mathrm{cr}}, \end{cases}
\qquad
\hat d = \frac{d - d_{\mathrm{cr}}}{1 - d_{\mathrm{cr}}} .
$$

This is a smoothstep, shifted to start at a threshold $d_{\mathrm{cr}}$
(`fftjax.post.fields.crack_indicator`). Its three properties each have a reason:

- **Zero below the threshold.** The AT2 model produces a small damage almost everywhere under
  load, long before anything cracks. Without a threshold this background would raise the
  permeability of the whole matrix.
- **One at $d = 1$.** A fully broken voxel is crack.
- **Zero slope at both ends.** $P$ stays differentiable in $d$, so gradients can be taken through
  the model.

![Damage, crack indicator and permeability across a diffuse crack](/img/theory/permeation_crack_profile.png)

*Across a crack at $x = 0$ with the AT2 profile $d = e^{-|x|/\ell_0}$, for $d_{\mathrm{cr}} =
0.5$ and $P_{\mathrm{cr}}/P_{\mathrm{ph}} = 10^4$. Left: damage and crack indicator. Right:
resulting permeability on a logarithmic axis.*

**How wide is the permeable band?** The indicator is nonzero where $d > d_{\mathrm{cr}}$. With
the exponential profile this is $|x| < \ell_0 \ln(1/d_{\mathrm{cr}})$:

| $d_{\mathrm{cr}}$ | Half-width of the band |
|---|---|
| 0.5 | $0.69\,\ell_0$ |
| 0.9 | $0.11\,\ell_0$ |

The permeable band is narrower than the diffuse crack, and the threshold sets its width. The
paper uses $d_{\mathrm{cr}} = 0.5$ and 0.9 as a variation.

:::warning[What the model does not know]
The crack opening is not resolved, so $P_{\mathrm{cr}}$ is not predicted. It is a parameter. The
paper estimates a range of $10^7$ to $10^{10}$ times the matrix value from slit flow and sweeps
the contrast $P_{\mathrm{cr}}/P_{\mathrm{ph}}$. The model also assumes constant diffusivity and
solubility in the polymer.
:::

## 4. The effective permeability

Steady transport through the cell solves

$$
\nabla\!\cdot\!\big(P(\mathbf{x}, d)\,\nabla p\big) = 0,
\qquad
p = \bar{\nabla} p\cdot\mathbf{x} + \tilde p(\mathbf{x}),
$$

for the periodic pressure fluctuation $\tilde p$ under a prescribed mean gradient. This is exactly
the steady problem of the [Transport](../transport.md) page with $\mathbf{K} = P\,\mathbf{I}$,
and it is solved by the same `ScalarTransportSolver`. Three solves with unit mean gradients along
$x$, $y$ and $z$ give the columns of the effective tensor as the negative mean flux:

$$
\mathbf{P}_{\mathrm{eff}}\,\mathbf{e}_j = -\langle \mathbf{J}\rangle_\Omega
\quad\text{for}\quad \bar\nabla p = \mathbf{e}_j .
$$

Normalized by the matrix permeability, $\mathbf{P}_{\mathrm{eff}}/P_m$ depends only on the
geometry and the crack pattern.

**The coupling is one-way.** Damage changes the permeability; the gas does not act back on the
crack. Permeation is therefore a post-processing step: it can be evaluated at any stored load
increment of a finished fracture run, as often as needed, with different thresholds or contrasts,
and the fracture run is never repeated. `scripts/paper/spr_permeation.py` works this way: it
reads the damage fields from the fracture output, builds $P$, and solves.

## 5. Practical points

The points below come from the paper's study and are implemented in
`scripts/paper/spr_permeation.py`.

**Impermeable fibers.** Carbon fibers are practically impermeable. Setting $P_f = 0$, however,
leaves the pressure inside each fiber undetermined and CG stalls. A floor of $P_f = 10^{-3} P_m$
changes the effective value by less than 1 % and restores convergence. The crack indicator is
applied in the matrix and the interphase only; fibers keep $P_f$ whatever their damage.

**High contrast.** The number of CG iterations grows with the contrast
$P_{\mathrm{cr}}/P_m$: about 200 for the intact cell, more than $10^4$ at a contrast of $10^4$.
Beyond that the direct solve is not practical. For larger contrasts the script uses that the
effective permeability becomes linear in the contrast once the cracks carry the flow,

$$
P_{\mathrm{eff}}(c) \approx P_0 + c\,G, \qquad c = \frac{P_{\mathrm{cr}}}{P_m},
$$

with $P_0$ of the intact cell and the conductance $G$ of the crack network alone. This applies
only in directions along which the cracks connect through the cell; otherwise the polymer
ligaments between crack pieces limit the flow and $P_{\mathrm{eff}}$ saturates.

**Warm start.** The solves form a chain: increasing contrast at one load increment, then the next
increment. Each starts from the solution before it
(`ScalarTransportSolver.solve(..., warm=...)`, `permeation.warm_start`, on by default). This saves
19 % of the run time. The solve at contrast $10^4$ gains little: it is limited by conditioning,
not by its start value.

**Periodic or mirrored cell.** A crack that crosses the cell with its two ends at different
lateral positions does not meet its periodic image. A ligament of matrix remains at the cell
boundary, and the periodic cell reports a saturated permeability although the window is cracked
through. The script can extend the cell by its mirror image along the flow direction
(`permeation.mirror`). The pressure is then uniform on the two faces normal to the flow, as in a
permeation test, and a crack that reaches both faces is a through path.

**Quasi-2D cells.** For a cell one voxel thick along the fibers, the permeability along the
fibers is the arithmetic mean of $P$, as for any property along a prismatic direction.

## Summary

- Intact polymer: solution and diffusion, $\mathbf{J} = -P\nabla p$ with $P = D\,S$. Pressure is
  continuous across interfaces, concentration is not.
- Open crack: viscous flow, written in the same form with a much larger $P_{\mathrm{cr}}$.
- The diffuse crack enters through a shifted smoothstep $h(d)$ that ignores damage below
  $d_{\mathrm{cr}}$. The permeable band has the half-width $\ell_0\ln(1/d_{\mathrm{cr}})$.
- Three steady scalar solves give $\mathbf{P}_{\mathrm{eff}}$ at any stored load step. The
  fracture simulation is not repeated.
- $P_{\mathrm{cr}}$ is a parameter; CG cost grows with the contrast, and beyond about $10^4$ the
  result is extrapolated from the conductance of the crack network.

## Check yourself

<details>
<summary>Why does the crack indicator need a threshold at all? A fully intact voxel has d = 0 anyway.</summary>

In the AT2 model damage starts to grow as soon as there is tensile strain energy, so a loaded
matrix has a small $d$ nearly everywhere. Without a threshold, $h(d) > 0$ in the whole matrix,
and a crack permeability that is many orders above the polymer value would raise the permeability
of uncracked material. The threshold confines the effect to the crack itself.
</details>

<details>
<summary>Halving the length scale of the phase-field model: what happens to the permeable band, and to the effective permeability at fixed crack permeability?</summary>

The band half-width $\ell_0\ln(1/d_{\mathrm{cr}})$ halves. With the same $P_{\mathrm{cr}}$ the
conductance of the band, which is roughly permeability times width, halves too. This is one
reason $P_{\mathrm{cr}}$ has to be understood as an effective value for the smeared band, tied to
the width it is smeared over.
</details>

<details>
<summary>A cell has cracks that do not connect from one side to the other. How does the effective permeability across the cell behave when the crack permeability goes to infinity?</summary>

It stays finite. The gas has to pass the polymer ligaments between the crack pieces, which act as
resistors in series with the cracks. Only a connected path makes $P_{\mathrm{eff}}$ grow in
proportion to $P_{\mathrm{cr}}$.
</details>

<details>
<summary>Why can permeation be evaluated after the fracture run, and not only during it?</summary>

The coupling is one-way: the pressure field does not enter the mechanical or the damage
equation. The stored damage field of an increment contains everything the permeation solve
needs.
</details>

## Further reading

- J. G. Wijmans, R. W. Baker (1995). The solution-diffusion model: a review. *J. Membr. Sci.* 107.
- I. Katsivalis et al. (2024). Hydrogen permeability of
  thin-ply composites after mechanical loading. *Compos. Part A* 176.
- J. Koord, H. Kumazawa, A. Fischer, T. Ebina, O. Völkerink, C. Hühne (2026). Investigation of
  permeability and leakage in composite materials for application in cryogenic storage systems.
  *Compos. Part B* 316.
- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  Section 4.6 reviews multi-physics couplings in FFT solvers.

Next: [Structure-Property Surrogates](../data-driven/surrogates.md) learns the map from fiber
arrangement to properties such as the ones computed here.
