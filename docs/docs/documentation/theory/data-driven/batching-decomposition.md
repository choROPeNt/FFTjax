# Batching and Domain Decomposition

:::info[What you will learn]
- the two kinds of parallelism in FFTjax and which question each one answers,
- how `jax.vmap` turns one solve into many without touching the solver,
- how a batch is spread over several devices,
- how one grid that is too large for a device is cut into slabs, and where the devices have to
  talk to each other,
- how FFTjax decides on the number of devices, and how to overrule it.
:::

A homogenization study rarely consists of one solve. Six load cases give a stiffness tensor, a
hundred realizations give a scatter band, and an active-learning loop asks for a new batch every
round. At the other end of the scale, a single weave cell from a CT scan can be larger than the
memory of one GPU. These are two different problems, and FFTjax has one tool for each.

| | Batching | Domain decomposition |
|---|---|---|
| Situation | many problems, each fits on one device | one problem, too large for one device |
| What is split | the list of problems | the grid |
| Communication between devices | none | twice per FFT, plus the CG sums |
| JAX tools | `jax.vmap`, `jax.shard_map` over the batch | `jax.shard_map` over $x$-slabs |
| In FFTjax | `solvers/batch.py` | `solvers/slabs.py`, `operators/fft_distributed.py` |

## 1. Many problems at once: `vmap`

A solver in FFTjax is written for one problem. It has no batch axis anywhere. `jax.vmap` adds one:
it traces the function once and returns a new function in which every array carries an extra
leading axis.

```python
import jax
from fftjax.problems.elastic import solve_elastic

def solve_one(eps_bar):                       # one load case
    inc = solve_elastic(n, L, phase, materials, eps_bar, scheme="rotated")[-1].solution
    return inc.eps, inc.sigma, inc.converged

solve_batch = jax.jit(jax.vmap(solve_one))
eps_b, sigma_b, conv_b = solve_batch(eps_bar_batch)   # (B, 3, 3) in, (B, 3, 3, Nv) out
```

Two things can sit on the batch axis:

- **the load**, $\bar\varepsilon$: a load path or the six unit strains of a stiffness tensor on
  one microstructure,
- **the microstructure**, `phase`: an ensemble of realizations on one grid under one load.

Why is this faster than a loop? The FFT, the tensor contractions and the material law of all
members run as one large array operation, so the device is busy with arithmetic and not with the
overhead between many small calls. On one Nvidia H100 the batched solve is about 2.7 times faster
than the sequential loop for batch sizes above 8 (see [Benchmark](../../benchmark.mdx)).

:::note[The slowest member sets the pace]
The CG loop is a `jax.lax.while_loop`. Under `vmap` it keeps iterating until every member of the
batch has converged; members that are done are held fixed. A batch of similar problems wastes
little. One hard problem among many easy ones makes all of them wait.
:::

:::warning[Memory grows with the batch]
A batch of $B$ members needs $B$ times the work arrays of one solve. `vmap` trades memory for
speed. If the batch does not fit, make it smaller or spread it over devices (next section).
:::

## 2. A batch over several devices

With more than one device, the batch is first dealt out to the devices and then vmapped on each:

$$
\underbrace{B \text{ members}}_{\text{batch}}
\;\longrightarrow\;
\underbrace{n_d \text{ devices}}_{\texttt{shard\_map}}
\times
\underbrace{\lceil B/n_d \rceil \text{ members each}}_{\texttt{vmap}} .
$$

This is `fftjax.solvers.batch.run_batched(fn, batched, shared, n_devices)`. The members never
exchange data, so the devices work independently. If $B$ is not a multiple of the device count,
the last member is repeated to fill the gap and the copies are dropped from the result.

For elastic problems the wrapper is ready to use:

```python
from fftjax.problems.elastic import solve_elastic_batch

inc = solve_elastic_batch(n, L, phases, materials, eps_bar)   # phases: (B, Nv)
inc.sigma                                                     # (B, 3, 3, Nv)
```

Every member is solved on one device and is never cut into slabs. The default formulation of
`solve_elastic_batch` is the displacement-based one. The Lippmann-Schwinger solver with mixed
strain/stress control cannot be batched, because its outer stress correction is a Python loop on a
concrete residual; use `displacement` or `fourier_galerkin` for mixed control in a batch.

:::tip[Pass arrays as arguments]
`run_batched` takes arrays that are the same for all members in `shared`. Do not capture them from
the enclosing scope instead: a captured array is baked into the compiled program as a constant.
:::

## 3. One grid on several devices: slabs

Now the opposite case: a single grid that does not fit on one device. Batching cannot help, since
there is only one problem. The grid itself has to be cut.

FFTjax cuts it along $x$ into $n_d$ slabs of $n_x / n_d$ planes each, the slab decomposition known
from MPI-based FFT codes ([Grimm-Strele and Kabel 2019](../references.mdx#grimm-strele-kabel-2019)). Recall from
[Grid Discretization](../foundations/discretization.mdx) that all fields are stored flat with $x$
as the slowest index. A slab is therefore a contiguous block of every field vector, and the cut
costs no reordering.

What can each device do alone, and where does it need the others?

| Operation | Needs other devices? |
|---|---|
| Material law, $\sigma = \mathbb{C}(\mathbf{x}) : \varepsilon$ | no: one voxel at a time |
| Multiplication with a Fourier-space operator | no: one frequency at a time |
| FFT along $y$ and $z$ | no: these directions lie inside a slab |
| FFT along $x$ | **yes**: $x$ runs across all slabs |
| Dot products and norms in CG | **yes**: a sum over all voxels |

Only the last two rows communicate.

### The distributed FFT

A three-dimensional FFT is three one-dimensional FFTs in a row, one per direction. Two of them are
local. For the third, the data is rearranged so that $x$ becomes local:

1. FFT along $y$ and $z$ on every slab,
2. transpose: every device sends a part of its slab to every other device, after which the grid is
   split along $y$ and complete along $x$,
3. FFT along $x$,
4. transpose back to the $x$-slabs.

![Ownership of the grid during the distributed FFT on four devices](/img/theory/datadriven_slabs.png)

*Which device owns which part of the grid, for $n_d = 4$ (one color per device, seen along $z$).
The two transposes are the only communication of the FFT.*

In the code this is `pfft3d` and `pifft3d` in `fftjax.operators.fft_distributed`, with
`jax.lax.all_to_all` as the transpose. Because step 2 splits the grid along $y$, **both $n_x$ and
$n_y$ must be divisible by the number of devices**.

### The distributed CG

CG needs two scalars per iteration, both sums over the whole grid. Every device computes its part
and the parts are added with `jax.lax.psum`. All devices then hold the same scalars, take the same
step and stop in the same iteration. The stiffness field, the operators and all CG vectors stay
distributed for the whole solve and are never gathered on one device, so the memory per device
falls roughly as $1/n_d$.

:::note[One solver body for both layouts]
A solver does not know how many devices it runs on. It is written against a small interface
(`Slab` in `fftjax.solvers.slabs`: `fft`, `ifft`, `cg`, `psum`), and `run_on_slabs` hands it either
plain FFTs on one device or the distributed ones under `jax.shard_map`. All mechanical
formulations and the scalar damage and transport solvers use this path, and the test suite compares
each against its single-device result.
:::

## 4. How many devices?

The devices are JAX's local devices: the GPUs if JAX sees any, otherwise virtual CPU devices. The
CPU is split by the environment variable `FFTJAX_CPU_DEVICES` (default `auto`: the largest power
of two up to 8 that the CPU count allows), so the decomposition also runs, and can be tested, on a
laptop.

A solver called with `n_devices=None` follows the process-wide policy of `fftjax.utils.devices`:

| Policy | Devices used for one grid |
|---|---|
| `auto` (default) | all local devices, but at least 512 voxels per device |
| `off` | one |
| `N` | at most `N` |

From that cap, `choose_device_count` takes the largest number that divides both $n_x$ and $n_y$.
It never fails: if nothing fits, the solve runs on one device. Scripts set the policy from their
config file,

```yaml
devices:
  decompose: auto      # auto | off | N
```

through `fftjax.utils.devices.configure_devices(cfg, n)`, which also returns a one-line
description of the split that will be used. Set the policy once, before the first solve.

:::tip[Generate grids that divide]
A grid of 1000 × 1000 voxels on 8 devices splits in 8. A grid of 1021 × 1021 (a prime) runs on one
device, without an error. When you generate a geometry for a multi-device run, make $n_x$ and $n_y$ multiples of
the device count (`fftjax.utils.devices.grid_multiple()`).
:::

## 5. Limits

- **One node.** The slabs live on the devices of one machine. Runs across several nodes and pencil
  decompositions (cutting two directions) are not implemented.
- **Communication grows with the device count.** The two transposes per FFT move the whole field.
  For small grids the exchange costs more than it saves, which is what the 512-voxel rule of
  `auto` guards against. Measured scaling is on the [Benchmark](../../benchmark.mdx) page.
- **Gradients.** Derivatives of the homogenized response through the decomposed solve are not
  supported yet. Material-model derivatives are evaluated voxel by voxel and are unaffected. See
  [Differentiating Through a Solve](differentiation.md).
- **Not both at once.** A batch member is solved on one device. Batching and slab decomposition
  are alternatives, chosen by whether one problem fits on a device.

## Summary

- Many problems that each fit on a device: batch them. `jax.vmap` adds the batch axis,
  `run_batched` spreads the batch over devices, and the members never communicate.
- One problem that does not fit: cut the grid into $x$-slabs. Material law and Fourier-space
  multiplications stay local; only the FFT along $x$ and the CG sums communicate.
- The device count for one grid must divide $n_x$ and $n_y$. The policy (`auto`, `off`, `N`) is
  set once per process; `auto` falls back to one device when nothing fits.
- The solver code is the same in all cases.

## Check yourself

<details>
<summary>You need the full stiffness tensor of one 128³ cell that fits on one GPU. Batching or domain decomposition?</summary>

Batching. The six unit load cases are independent problems on the same grid: `vmap` over
$\bar\varepsilon$. On several GPUs, spread the six cases over them.
</details>

<details>
<summary>A grid has 600 × 450 × 300 voxels and the machine has 4 GPUs. On how many devices does the solve run under the auto policy?</summary>

The cap is 4. 600 is divisible by 4, 450 is not, so 4 is rejected. 3 divides both 600 and 450, so
the grid is split into 3 slabs of 200 planes.
</details>

<details>
<summary>Why does the distributed CG take exactly the same iterations on every device?</summary>

Its step lengths and its stopping test depend only on dot products over the whole grid. These are
summed over all devices with `psum`, so every device holds the same numbers and makes the same
decisions.
</details>

<details>
<summary>In a vmapped batch, 15 members converge in 40 CG iterations and one needs 400. How many iterations are run?</summary>

400. The loop runs until the slowest member has converged; the others are held fixed in the
meantime. Sorting problems of similar difficulty into the same batch avoids this.
</details>

## Further reading

- H. Grimm-Strele, M. Kabel (2019). Runtime optimization of a memory efficient CG solver for
  FFT-based homogenization: implementation details and scaling results for linear elasticity.
  *Comput. Mech.* 64, 1339-1345.
- JAX documentation: `jax.vmap`, and `jax.shard_map` under "Distributed arrays and automatic
  parallelization".
- Example: [Batched RVE Solves via `jax.vmap`](../../examples/lin-elastic-strain-vmap.md).

Next: [Differentiating Through a Solve](differentiation.md) uses the same idea of transforming a
solver, this time to obtain gradients.
