# Grid Discretization

:::info[What you will learn]
- how a microstructure becomes a voxel grid, and which three numbers define that grid,
- what the discrete Fourier transform does to a field on this grid, and why a derivative turns
  into a multiplication,
- why FFTjax offers two ways to take that derivative (`standard` and `rotated`), and when to use
  which,
- the one frequency that needs special care (Nyquist),
- how fine a grid has to be.
:::

Every solver in FFTjax works on the same kind of mesh: a regular box of equally sized voxels. There
are no elements to generate, no nodes to number and no boundary to mesh. This page explains that
grid from the ground up. Everything later in the theory part, from the Green's operator to the
phase-field crack, is built on the few ideas introduced here.

## 1. From microstructure to voxels

Take a periodic cell $\Omega$ with edge lengths $L = (L_x, L_y, L_z)$ and cut every edge into
$n_i$ equal pieces. The result is a grid of

$$
N_v = n_x\, n_y\, n_z \quad \text{voxels of size} \quad h_i = \frac{L_i}{n_i}.
$$

Each voxel carries exactly one material. The microstructure is therefore nothing more than an
integer array `phase` of shape `(nx, ny, nz)` that says which material sits in which voxel, plus a
list of material models, one per phase.

![A fiber in a matrix and its 12 x 12 voxel grid](/img/theory/discretization_grid.png)

*Left: a fiber in a matrix. Right: the same cell on a 12 × 12 grid. Each voxel takes the phase found
at its center (white dots). The round interface becomes a staircase.*

A grid is fully described by **two of these three** quantities; the third follows:

| Symbol | Meaning | In the code |
|---|---|---|
| $n = (n_x, n_y, n_z)$ | voxels per direction | `n` |
| $L = (L_x, L_y, L_z)$ | physical size of the cell | `L` |
| $h = (h_x, h_y, h_z)$ | voxel size, $h_i = L_i/n_i$ | `dx` |

:::tip[Images are already grids]
A segmented micrograph or CT scan *is* a voxel grid. It can be used as it comes, with one material
per gray-value class, and no geometry has to be reconstructed. If the image is finer than the
simulation needs, coarsen it by majority vote (`fftjax.generation.instances.coarsen_labels`), as
done for the 576 × 576 micrograph windows in the paper.
:::

**Two-dimensional problems** use a grid that is one voxel thick, `n = (nx, ny, 1)`. All tensors
keep their three-dimensional shape, so plane strain and generalized plane strain are a matter of
boundary conditions, not of a different code path.

**Where the unknowns live.** All fields (strain, stress, temperature gradient, damage) are stored
as one value per voxel. A strain field has the shape `(3, 3, Nv)`: the tensor indices first, then
all voxels in one flat axis, with $x$ as the slowest and $z$ as the fastest index.
`fftjax.post.fields.field_to_grid` turns this back into `(nx, ny, nz, 3, 3)` for plotting and
writing.

## 2. Periodicity and the split into mean and fluctuation

The FFT assumes that the cell repeats forever in every direction. This is the natural setting for
homogenization: a field in the cell is split into a prescribed mean and a periodic fluctuation,

$$
\varepsilon(\mathbf{x}) = \bar\varepsilon + \tilde\varepsilon(\mathbf{x}),
\qquad \langle \tilde\varepsilon \rangle_\Omega = 0 .
$$

Because all voxels have the same volume, the volume average is a plain arithmetic mean,

$$
\langle q \rangle_\Omega = \frac{1}{|\Omega|}\int_\Omega q \,\mathrm{d}V = \frac{1}{N_v}\sum_{I=1}^{N_v} q_I .
$$

This is the homogenization formula used everywhere in FFTjax (`fftjax.post.fields.homogenize`).
It needs no quadrature weights and no element volumes.

:::note[No boundary conditions in the usual sense]
There is no boundary on a periodic grid, so there is nothing to clamp or load. The load enters
only through the mean: a macroscopic strain $\bar\varepsilon$, a macroscopic stress, or a mix of
both. See [Mixed Boundary Conditions](../mechanics/mixed-bc.md).
:::

## 3. The discrete Fourier transform

A periodic field on $n$ points can be written exactly as a sum of $n$ waves. In one dimension,

$$
f_I = \sum_{k} \hat f_k \, e^{\,i \xi_k x_I},
\qquad
\xi_k = \frac{2\pi k}{L},
\qquad
k = -\frac{n}{2}, \dots, \frac{n}{2}-1 .
$$

The integer $k$ counts how many full waves fit into the cell, and $\xi_k$ is the matching angular
frequency. Three of these waves deserve a name:

- $k = 0$ is the constant. Its coefficient $\hat f_0$ is the **mean** of the field. This is why
  the macroscopic load lives in a single Fourier coefficient, and why every operator on the
  [operators page](operators.md) is "zero at $\boldsymbol\xi = 0$": the mean is prescribed, not
  solved for.
- $k = \pm 1$ is the longest wave, one period over the whole cell.
- $k = -n/2$ is the **Nyquist** wave, the shortest one the grid can hold. It alternates
  $+,-,+,-$ from voxel to voxel. Section 5 comes back to it.

In three dimensions the same holds per direction, and the frequency becomes a vector
$\boldsymbol\xi = (\xi_x, \xi_y, \xi_z)$. `fftjax.operators.green.build_freq_grid(n, L)` returns it
for all voxels at once, in the ordering of `jax.numpy.fft.fftn`.

### Why this is useful: derivatives become products

Differentiating a wave only multiplies it by a constant:

$$
\frac{\partial}{\partial x}\, e^{\,i\xi x} = i\xi\, e^{\,i\xi x}
\qquad\Longrightarrow\qquad
\widehat{\nabla f} = i\boldsymbol\xi\, \hat f .
$$

This single line is the reason FFT-based solvers exist. A gradient, a divergence, even the
solution of a constant-coefficient differential equation is a voxel-by-voxel multiplication in
Fourier space. One operator application costs a forward and an inverse FFT, $\mathcal{O}(N_v \log
N_v)$, and no matrix is ever assembled.

The division of labor in every FFTjax solver follows from it:

| Step | Where | Why there |
|---|---|---|
| Material law, $\sigma = \mathbb{C}(\mathbf{x}) : \varepsilon$ | real space | local in $\mathbf{x}$: one voxel at a time |
| Derivatives, Green's operator, projection | Fourier space | local in $\boldsymbol\xi$: one frequency at a time |

## 4. Two ways to differentiate: `standard` and `rotated`

The formula $\widehat{\nabla f} = i\boldsymbol\xi \hat f$ is exact for smooth fields. Fields in a
composite are not smooth: the strain jumps at every fiber-matrix interface, and that jump runs
along a staircase. The exact spectral derivative reacts to such jumps with oscillations that do
not decay with distance (Gibbs phenomenon), visible as a checkerboard pattern in the stress field
next to stiff inclusions.

The remedy is to differentiate the way a finite-element or finite-difference code would, but still
in Fourier space. The Lippmann-Schwinger and Fourier-Galerkin solvers offer both variants through
their `scheme` argument.

**`scheme="standard"`** (Moulinec and Suquet). The derivative uses the frequency as it is,
$\boldsymbol\xi$. Highest formal accuracy for smooth fields, oscillations at sharp interfaces.

**`scheme="rotated"`** ([Willot 2015](../references.mdx#willot-2015)). The displacement is thought of at the voxel *corners* and
the strain at the voxel *center*, taken from differences along the voxel diagonals. In Fourier
space this replaces $\boldsymbol\xi$ by an effective frequency,

$$
\xi_i^{\mathrm{eff}} = \frac{2}{h_i}\,\sin\!\Big(\frac{\xi_i h_i}{2}\Big)\,
\prod_{j \neq i} \cos\!\Big(\frac{\xi_j h_j}{2}\Big),
$$

and leaves everything else in the solver untouched (`fftjax.operators.green.build_willot_freq`).
The scheme is equivalent to trilinear hexahedral finite elements with one integration point per
voxel.

![Effective frequency of the standard and the rotated scheme](/img/theory/discretization_frequencies.png)

*Left: effective against true frequency. Both schemes agree for long waves ($|\xi| h \ll 1$), so
they converge to the same solution. For short waves the rotated scheme sees a smaller frequency:
it damps exactly the wavelengths that carry the Gibbs oscillations. Right: $|\xi^{\mathrm{eff}}|$
on a 16 × 16 grid. It is zero at $k = 0$ and again in the corner, where both components sit at
Nyquist.*

:::note[The corner of the frequency map]
A wave that alternates in sign in two or more directions at once has zero strain at every voxel
center in the rotated scheme. These are the hourglass modes known from reduced-integration finite
elements. FFTjax sets the operators to zero there, exactly as at $\boldsymbol\xi = 0$, so such a
mode can neither be excited nor grow.
:::

| | `standard` | `rotated` |
|---|---|---|
| Derivative | exact spectral, $i\boldsymbol\xi$ | finite difference on the voxel diagonals, $i\boldsymbol\xi^{\mathrm{eff}}$ |
| Fields near interfaces | oscillate | smooth |
| CG iterations at high stiffness contrast | more | fewer |
| Use it for | smooth fields, comparison with the literature | **everything else; the default** |

For phase-field fracture the choice matters twice: a fully damaged voxel is an almost infinite
contrast, and the standard scheme adds a directional bias to the crack path.

:::note[Solvers without a `scheme` argument]
The displacement-based mechanical solver and the scalar solvers (transport, damage) take the
gradient with the plain frequency $i\boldsymbol\xi$ and have no `scheme` switch. They are the
ones that need the Nyquist rule of the next section.
:::

## 5. The Nyquist frequency

On a grid with an even number of points, the shortest wave $k = -n/2$ has no partner at $+n/2$.
All other frequencies come in pairs $\pm k$, and the pair together makes a real cosine or sine. The
Nyquist wave stands alone, so its coefficient must be real for the field to be real.

Now multiply by $i\xi$ to take a derivative. A real number times an imaginary one is imaginary,
and the transform back is no longer a real field:

```python
import fftjax.utils.precision  # noqa: F401
import jax.numpy as jnp
import numpy as np
from fftjax.operators.green import build_freq_grid, nyquist_safe_xi

n, L = (8,), (1.0,)
f = jnp.asarray(np.random.default_rng(0).standard_normal(8))    # any real field
xi = build_freq_grid(n, L)

df_raw  = jnp.fft.ifft(1j * xi[0] * jnp.fft.fft(f))
df_safe = jnp.fft.ifft(1j * nyquist_safe_xi(xi, n)[0] * jnp.fft.fft(f))
print(jnp.abs(df_raw.imag).max(), jnp.abs(df_safe.imag).max())   # 0.79  0.0
```

The fix is the standard one: set $\xi$ to zero at the Nyquist bin of every even direction
(`nyquist_safe_xi`). The rule of thumb for which operator needs it:

- **Even powers of $\boldsymbol\xi$** (Green's operator, Galerkin projector, Laplacian): products
  such as $\xi_i \xi_j$ are real, and FFTjax applies no correction. One caveat remains for the
  `standard` scheme on even grids, see the note below.
- **Odd powers of $\boldsymbol\xi$** (a plain gradient or divergence, as in the displacement-based
  mechanical solver, the transport solver and the damage solver with heterogeneous
  $\mathcal{G}_c$): zero the Nyquist bin first.

:::note[The standard scheme on an even grid]
A frequency that sits at Nyquist in one direction and not in the others, say $k = (-n/2, 1, 0)$,
is paired by the transform with $(-n/2, -1, 0)$. The two directions are not opposite to each
other, so an operator built from the direction $\boldsymbol\xi/|\boldsymbol\xi|$ takes two
different values where a real field needs the same one. The result is still real, because the
imaginary part is dropped, but on these frequencies the Galerkin projector of the `standard`
scheme is no longer an exact projector: applied twice to a random symmetric field on an 8³ grid it
differs from one application by 14 %. On a 9³ grid, and with the `rotated` scheme on either grid,
the difference is at round-off. The `rotated` frequencies do not have the problem, since
$\boldsymbol\xi^{\mathrm{eff}}$ points along a single axis on a Nyquist plane. This is one more
reason to prefer `rotated`; with `standard`, use odd grid sizes when exactness matters.
:::

:::warning[When you write your own operator]
If a new operator contains a single gradient or a single divergence, pass the frequencies through
`nyquist_safe_xi` before using them. A forgotten Nyquist bin does not raise an error. It shows up
as an imaginary part that is silently dropped, and the operator is then no longer symmetric,
which CG relies on.
:::

## 6. How fine does the grid have to be?

The grid has to resolve two things: the geometry and the shortest length in the physics.

**Geometry.** The staircase in the figure of Section 1 is the main discretization error of an
elastic or transport solve. Count voxels across the smallest feature that matters, usually a fiber
diameter or the gap between two fibers. The micrograph study in the paper uses about 47 voxels per
fiber diameter and a minimum gap of four voxels between neighboring fibers.

**Physics.** A phase-field crack has a width set by the length scale $\ell_0$, and the grid has to
resolve its profile. The paper uses $\ell_0 = 4h$. A transient thermal or diffusion problem brings
its own length in the same way.

**Shape of the voxels.** Nothing requires cubes: $h_x$, $h_y$ and $h_z$ may differ, and both
schemes take the spacing into account. Strongly stretched voxels resolve the coarse direction
poorly, so keep the aspect ratio moderate.

**Memory and devices.** All fields scale linearly with $N_v$, and the stiffness is stored per
phase, not per voxel, so memory is dominated by a handful of strain-sized work arrays. A grid too
large for one device is split into slabs along $x$ and solved on several devices without any change
to the model; the number of devices then has to divide $n_x$ and $n_y$
(see [Batching and Domain Decomposition](../data-driven/batching-decomposition.md)).

:::tip[A convergence check costs little]
The cheapest way to trust a grid is to solve the same cell at $n$ and at $2n$ and compare the
quantity you care about. With a geometry generator this is one changed argument; with an image,
coarsen by a factor of two instead.
:::

## Summary

- A grid is `n`, `L` and the phase array. Each voxel has one material and equal volume, so
  averages are arithmetic means.
- The cell is periodic. The mean of a field is its zero-frequency coefficient and carries the load;
  the solver computes the fluctuation.
- In Fourier space a derivative is a multiplication by $i\boldsymbol\xi$. Material laws are
  applied in real space, differential operators in Fourier space, with an FFT in between.
- `rotated` replaces $\boldsymbol\xi$ by a finite-difference frequency that damps the shortest
  waves. Use it unless there is a reason not to.
- Operators with a single gradient or divergence need the Nyquist bin zeroed.
- Resolve the smallest geometric feature and the smallest physical length, and confirm with one
  finer grid.

## Check yourself

<details>
<summary>A cell of 50 µm is discretized with 200 voxels per edge. What are the voxel size and the shortest wavelength on the grid?</summary>

$h = 50/200 = 0.25$ µm. The Nyquist wave alternates from voxel to voxel, so its wavelength is
$2h = 0.5$ µm.
</details>

<details>
<summary>Why is the Green's operator set to zero at ξ = 0?</summary>

The zero frequency is the mean of the field. The mean strain is prescribed by the load case, so the
operator must not change it: it acts on the fluctuation only.
</details>

<details>
<summary>The rotated scheme gives a different effective frequency than the standard one. Why do both converge to the same answer?</summary>

For $\xi h \to 0$, $\sin(\xi h/2) \to \xi h/2$ and $\cos(\xi h/2) \to 1$, hence
$\xi^{\mathrm{eff}} \to \xi$. Refining the grid moves every fixed physical wavelength toward this
limit; the schemes differ only in the waves close to the grid resolution.
</details>

<details>
<summary>Does a grid with an odd number of voxels need the Nyquist fix?</summary>

No. For odd $n$ the frequencies run from $-(n-1)/2$ to $(n-1)/2$ and every one has its partner.
`nyquist_safe_xi` leaves odd directions unchanged.
</details>

## Further reading

- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  Section 2.1 treats the discrete Fourier transform and discrete derivatives in detail.
- H. Moulinec, P. Suquet (1998). A numerical method for computing the overall response of nonlinear
  composites with complex microstructure. *Comput. Methods Appl. Mech. Engrg.* 157, 69-94.
- F. Willot (2015). Fourier-based schemes for computing the mechanical response of composites with
  accurate local fields. *C. R. Mécanique* 343, 232-245.
- M. Schneider (2021). A review of nonlinear FFT-based computational homogenization methods.
  *Acta Mech.* 232, 2051-2100.

Next: [Frequency-Space Operators](operators.md) builds the Green's operator and the Galerkin projector
from the frequencies introduced here.
