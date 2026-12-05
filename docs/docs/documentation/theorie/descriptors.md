# Microstructure Descriptors

The `descriptors` package (`src/descriptors/`) characterizes a phase-index field on the same
periodic voxel grid the solvers use (2-D with `nz = 1`, or 3-D), to compare generated RVEs with
each other or with imaged microstructures. The definitions follow Torquato, *Random Heterogeneous Materials*
(Springer, 2002). With the indicator $I_i(\mathbf{x}) = 1$ in phase $i$ and $0$ elsewhere, and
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

Maps over offsets $\mathbf{r}$ come back on the grid ($\mathbf{r} = 0$ at index 0, negative
offsets wrapped); `radial_average` turns them into $f(|\mathbf{r}|)$ for isotropic media.

## Two-point correlation

By the Wiener-Khinchin theorem $S_2$ is one FFT pair on the periodic grid,

$$
S_2^{ij}(\mathbf{r}) = \frac{1}{N}\,\mathcal{F}^{-1}\!\left[\,\overline{\hat I_i}\;\hat I_j\,\right](\mathbf{r}),
$$

with $S_2^{ii}(0) = \phi_i$, $S_2^{ii} \to \phi_i^2$ for $|\mathbf{r}| \to \infty$ without
long-range order, and the mean over all $\mathbf{r}$ exactly $\phi_i\phi_j$. Its slope at the
origin gives the interface density, $S_2'(0) = -s/4$ in 3-D and $-s/\pi$ in 2-D; the oscillations
at intermediate $r$ show the packing (nearest-neighbor distance, exclusion).

## Connectedness: $C_2$, $L$, chords

$S_2$ cannot tell touching from separate inclusions. $C_2 \le S_2$ only counts pairs in the same
cluster (face-connected, joined across the periodic faces) and is computed as one FFT per cluster,
$C_2 = \sum_k S_2[I_{(k)}]$. $C_2$ stays short-ranged for dispersed inclusions and grows long-ranged
near percolation. The lineal path $L$ ($L(0^+) = \phi_i$) and the chord-length distribution carry
the same "how far can I go inside phase $i$" information along a line; their mean is the Cauchy
relation $\bar\ell = 4\phi_i/s$ in 3-D and $\pi\phi_i/s$ in 2-D.

## Higher order

$S_2$ does not determine a microstructure: different packings share it. The three-point
correlation adds the first non-pair information. Over all $(\mathbf{r}_1,\mathbf{r}_2)$ it is a
$2d$-dimensional object, so `three_point_correlation` returns the $d$-dimensional slice for one
fixed $\mathbf{r}_1$, again with one FFT:
$S_3(\mathbf{r}_1,\cdot) = \langle J(\mathbf{x})\, I(\mathbf{x}+\cdot)\rangle$ with
$J = I\cdot I(\cdot+\mathbf{r}_1)$, and $S_3(0,\mathbf{r}) = S_2(\mathbf{r})$. Further
higher-order descriptors (surface-surface and surface-void correlations, $n$-point functions) are
not implemented.

## Example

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
from descriptors import two_point_correlation, two_point_cluster_function, radial_average

S2 = two_point_correlation(phase, n)          # fiber phase 1, map over offsets
r, S2_r = radial_average(S2, L)
C2 = two_point_cluster_function(phase, n)
```

:::note
`interface_density` counts voxel faces between phases: exact for the voxel geometry, but a
staircase measure of a smooth interface (up to 4/π for circles, 3/2 for spheres). $C_2$ costs one
FFT per cluster (0.9 s for the RVE above); the other descriptors one or two FFTs or a pass over
the grid.
:::
