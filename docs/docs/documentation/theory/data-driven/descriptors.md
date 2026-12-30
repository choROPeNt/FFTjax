# Microstructure Descriptors

:::info[What you will learn]
- how a voxel image is condensed into a few statistical functions, and what each one measures,
- why the two-point correlation costs only one FFT pair on a periodic grid,
- what the two-point correlation cannot see, and which descriptors add connectedness,
- how principal component analysis turns a correlation curve into a handful of numbers,
- how large a volume has to be to be representative, and how many smaller ones replace it.
:::

Two microstructures with the same fiber volume fraction can behave differently, because the
fibers are arranged differently. To compare arrangements, or to feed them to a
[surrogate model](surrogates.md), the arrangement itself has to be turned into numbers. This page
introduces the statistical descriptors FFTjax computes for that purpose.

## 1. The descriptors at a glance

The `descriptors` package (`src/fftjax/descriptors/`) characterizes a phase-index field on the same
periodic voxel grid the solvers use (2-D with `nz = 1`, or 3-D), to compare generated RVEs with
each other or with imaged microstructures. The definitions follow [Torquato (2002)](../references.mdx#torquato-2002), *Random Heterogeneous Materials*. With the indicator $I_i(\mathbf{x}) = 1$ in phase $i$ and $0$ elsewhere, and
$\langle\cdot\rangle$ the average over $\mathbf{x}$:

| Descriptor | Definition | Function |
|---|---|---|
| Phase fraction | $\phi_i = \langle I_i \rangle$ | `volume_fractions` |
| Interface density | interface area per volume $s$ | `interface_density` |
| Two-point correlation | $S_2^{ij}(\mathbf{r}) = \langle I_i(\mathbf{x})\,I_j(\mathbf{x}+\mathbf{r}) \rangle$ | `two_point_correlation` |
| Two-point cluster function | $C_2(\mathbf{r})$: $\mathbf{x}$ and $\mathbf{x}+\mathbf{r}$ in the *same* cluster of phase $i$ | `two_point_cluster_function` |
| Lineal path | $L(r)$: a segment of length $r$ along an axis lies entirely in phase $i$ | `lineal_path` |
| Chord lengths | lengths of the phase-$i$ intercepts along an axis | `chord_lengths` |
| Three-point correlation | $S_3(\mathbf{r}_1,\mathbf{r}_2) = \langle I(\mathbf{x})\,I(\mathbf{x}+\mathbf{r}_1)\,I(\mathbf{x}+\mathbf{r}_2) \rangle$ | `three_point_correlation` |
| Principal components | scores of an ensemble of descriptors on its first $k$ SVD modes | `pca` |
| Integral range | $A$ in $D^2_\phi(V) = \phi(1-\phi)(A/V)^\alpha$; RVE / SVE size | `integral_range_covariance`, `window_variance`, `rve_volume` |

Maps over offsets $\mathbf{r}$ come back on the grid ($\mathbf{r} = 0$ at index 0, negative
offsets wrapped); `radial_average` turns them into $f(|\mathbf{r}|)$ for isotropic media.

## 2. Two-point correlation

By the Wiener-Khinchin theorem $S_2$ is one FFT pair on the periodic grid,

$$
S_2^{ij}(\mathbf{r}) = \frac{1}{N}\,\mathcal{F}^{-1}\!\left[\,\overline{\hat I_i}\;\hat I_j\,\right](\mathbf{r}),
$$

with $S_2^{ii}(0) = \phi_i$, $S_2^{ii} \to \phi_i^2$ for $|\mathbf{r}| \to \infty$ without
long-range order, and the mean over all $\mathbf{r}$ exactly $\phi_i\phi_j$. Its slope at the
origin gives the interface density, $S_2'(0) = -s/4$ in 3-D and $-s/\pi$ in 2-D; the oscillations
at intermediate $r$ show the packing (nearest-neighbor distance, exclusion).

## 3. Connectedness: $C_2$, $L$, chords

$S_2$ cannot tell touching from separate inclusions. $C_2 \le S_2$ only counts pairs in the same
cluster (face-connected, joined across the periodic faces) and is computed as one FFT per cluster,
$C_2 = \sum_k S_2[I_{(k)}]$. $C_2$ stays short-ranged for dispersed inclusions and grows long-ranged
near percolation. The lineal path $L$ ($L(0^+) = \phi_i$) and the chord-length distribution carry
the same "how far can I go inside phase $i$" information along a line; their mean is the Cauchy
relation $\bar\ell = 4\phi_i/s$ in 3-D and $\pi\phi_i/s$ in 2-D.

## 4. Higher order

$S_2$ does not determine a microstructure: different packings share it. The three-point
correlation adds the first non-pair information. Over all $(\mathbf{r}_1,\mathbf{r}_2)$ it is a
$2d$-dimensional object, so `three_point_correlation` returns the $d$-dimensional slice for one
fixed $\mathbf{r}_1$, again with one FFT:
$S_3(\mathbf{r}_1,\cdot) = \langle J(\mathbf{x})\, I(\mathbf{x}+\cdot)\rangle$ with
$J = I\cdot I(\cdot+\mathbf{r}_1)$, and $S_3(0,\mathbf{r}) = S_2(\mathbf{r})$. Further
higher-order descriptors (surface-surface and surface-void correlations, $n$-point functions) are
not implemented.

## 5. Dimension reduction

A descriptor map has as many entries as the grid, too many to compare the realizations
of an ensemble by eye or to use as input to a surrogate model. `pca` stacks $N$ descriptors as rows
of $X \in \mathbb{R}^{N\times F}$ and takes the thin SVD of the centered matrix,

$$
X - \bar{\mathbf{x}} = U\,\Sigma\,V^\top, \qquad Z = U_k\Sigma_k ,
$$

so each realization is reduced to $k$ scores $Z$ on the orthonormal components $V_k^\top$, with
the share $\sigma_m^2/\sum\sigma^2$ of the ensemble variance per component
(`explained_variance_ratio`). `PCA.transform` projects new realizations onto a fitted basis, and
`inverse_transform` rebuilds the descriptors from $k$ scores. The full maps over offsets
need equal grids. For isotropic cells of different sizes, interpolate the `radial_average`
curves onto a common $r$ grid instead.

Radial $S_2(r)$ for $r \le 8R$ of 18 random fiber RVEs ($\phi$ = 0.4, 0.5, 0.6, six seeds each):
the first component carries 99.9 % of the variance and follows $\phi$ (correlation 0.998), and the
three groups do not overlap. At fixed $\phi = 0.5$, the first component separates the hexagonal
start packing ($K = 0$) from the fully random one ($K = 15$), which $\phi$ alone cannot.

## 6. Representative size: integral range

How large must a volume be for its fiber fraction (or an effective property) to be close to the
ensemble value? For a statistically homogeneous medium, the variance of $\phi$ averaged over a
window $V$ falls as (Matheron; Kanit et al., IJSS 40 (2003) 3647)

$$
D^2_\phi(V) = \phi(1-\phi)\left(\frac{A}{V}\right)^{\alpha}, \qquad
A = \frac{1}{\phi(1-\phi)} \int \left(S_2(\mathbf{r}) - \phi^2\right) d\mathbf{r},
$$

with $\alpha = 1$ when $A$ is finite. The integral range $A$ is the area (in 3-D, volume) over
which the indicator stays correlated. `integral_range_covariance` integrates the $S_2$ map over
$|\mathbf{r}| \le R$: read $A$ off the plateau, because the tail adds noise, and over all offsets of a periodic
$S_2$ the integral is exactly 0. `window_variance` and `fit_integral_range` instead fit
$D^2_\phi(V)$ over non-overlapping windows, which is Kanit's estimator. With $\alpha$ left free,
the fit detects $\alpha < 1$, that is, fluctuations on scales larger than the windows.

With $n$ realizations of size $V$, the mean has the relative error
$\varepsilon = 2 D_Z(V)/(\bar Z\sqrt n)$ (about 95 %). `rve_volume` solves this for $V$, and
`n_realizations` solves it for $n$:

$$
V_\text{RVE}(\varepsilon, n) = A \left(\frac{4 D^2_Z}{\varepsilon^2 \bar Z^2\, n}\right)^{1/\alpha}.
$$

$n = 1$ gives a single RVE. For $n > 1$ each volume is a *statistical volume element* (SVE): it
is smaller than the RVE, its apparent property is a random variable, and only the ensemble mean
over $n$ SVEs reaches the accuracy $\varepsilon$. With $\alpha = 1$ the trade-off is exact,
$V_\text{RVE}(n) = V_\text{RVE}(1)/n$. The SVE size itself is a modeling choice (the scale of the
fluctuations to be resolved). $A$ then fixes how many SVEs are needed.

:::note
The phase fraction gives a lower bound: elastic, thermal, and especially strength properties have
their own, usually larger, $A_Z$ and point variance $D^2_Z$, which come from solves on windows of
increasing size. For micrographs, which are not periodic, use
`two_point_correlation(..., periodic=False)`: only pairs inside the image count.
Kanit's covariance is $S_2$, not the cluster function $C_2$.
:::

For a Boolean model of disks ($\phi = 0.39$, radius 10 px, 2048² px), the exact
$A = 272\,\text{px}^2$. The window fit gives 265, and the covariance integral 277–300 for
$R$ = 2.5–8 radii.

## 7. Example

Random fiber RVE (`make_random_composite_rve`, $\phi = 0.50$, 672 fibers of radius $R$, 518×523
voxels, 8 per radius):

| Quantity | Value |
|---|---|
| $S_2(0)$, mean of $S_2$ | 0.501, 0.251 $= \phi^2$ |
| $S_2(r)$ at $r/R$ = 1, 2, 4 | 0.269, 0.234, 0.245 (exclusion dip below $\phi^2$, then $\to \phi^2$) |
| Clusters of the voxel image | 387 for 672 fibers: touching fibers connect, the largest spans ~12 fibers |
| $C_2$ vs. $S_2$ at $r = 2R$ | 0.072 vs. 0.234 |
| Interface density (voxel faces) | 1.21 × the exact circle perimeter |
| Mean chord along $x$ | $0.83 \cdot 2R$ (single disk: $\pi R/2 = 0.785 \cdot 2R$) |

```python
from fftjax.descriptors import pca, radial_average, two_point_cluster_function, two_point_correlation

S2 = two_point_correlation(phase, n)          # fiber phase 1, map over offsets
r, S2_r = radial_average(S2, L)
C2 = two_point_cluster_function(phase, n)

basis, Z = pca(S2_curves, n_components=3)   # rows: radial S2 of N RVEs on a common r grid
basis.explained_variance_ratio, basis.transform(new_curves)
```

:::note
`interface_density` counts voxel faces between phases: exact for the voxel geometry, but a
staircase measure of a smooth interface (up to 4/π for circles, 3/2 for spheres). $C_2$ costs one
FFT per cluster (0.9 s for the RVE above); the other descriptors one or two FFTs or a pass over
the grid.
:::

## Summary

- Descriptors are averages of the phase indicator over the grid: the phase fraction uses one
  point, $S_2$ two, $S_3$ three.
- On the periodic grid $S_2$ is one FFT pair. It carries the phase fraction, the interface density
  and the packing, but not connectedness.
- $C_2$, the lineal path and the chord lengths measure how far one can go inside a phase.
- PCA reduces a set of descriptor curves to a few scores per microstructure, the inputs of a
  surrogate model.
- The integral range $A$ converts a target accuracy into a volume, or into a number of smaller
  statistical volume elements.

## Check yourself

<details>
<summary>What are the values of the two-point correlation of one phase at zero offset and at large offsets?</summary>

$S_2(0) = \phi$: both points coincide, so the probability is that of one point lying in the phase.
For large offsets without long-range order the two points are independent and
$S_2 \to \phi^2$.
</details>

<details>
<summary>Two microstructures have the same two-point correlation. Are they the same?</summary>

No. $S_2$ does not determine a microstructure, and in particular it cannot tell touching from
separate inclusions. The cluster function $C_2$ or the three-point correlation can separate them.
</details>

<details>
<summary>The integral over all offsets of a periodic S2 minus the squared phase fraction is exactly zero. How is the integral range obtained then?</summary>

By integrating only up to a radius $R$ and reading $A$ off the plateau, or by fitting the variance
of the phase fraction over non-overlapping windows of increasing size (Kanit's estimator).
</details>

<details>
<summary>With an exponent of 1, how does the required volume change if 16 statistical volume elements are simulated instead of one representative volume?</summary>

Each of the 16 volumes can be 16 times smaller: $V_\text{RVE}(n) = V_\text{RVE}(1)/n$. The
accuracy $\varepsilon$ then holds for the mean over the 16 results, not for a single one.
</details>

## Further reading

- S. Torquato (2002). *Random Heterogeneous Materials.* Springer.
- T. Kanit, S. Forest, I. Galliet, V. Mounoury, D. Jeulin (2003). Determination of the size of the
  representative volume element for random composites: statistical and numerical approach.
  *Int. J. Solids Struct.* 40(13-14), 3647.
- Grid and FFT conventions: [Grid Discretization](../foundations/discretization.mdx).

Next: [Structure-Property Surrogates](surrogates.md) uses the reduced descriptors as inputs of a
regression model.
