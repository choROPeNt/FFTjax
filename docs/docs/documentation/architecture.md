# Code Architecture

This page is the map of the package: which module does what, which types travel between them,
and the conventions every script follows. For the mathematics behind the modules see the
[Theory](theory/index.mdx) part.

## Layers

FFTjax is one installable package, `fftjax`. A simulation passes through four layers, from the
physical question at the top to the FFT at the bottom.

| Layer | Package | Role |
|---|---|---|
| Problem | `fftjax.problems` | Thin wiring per physical problem: `elastic`, `inelastic`, `transport`, `cure`, `phasefield_fracture`. Assembles the material field, picks a solver, steps the load. |
| Material | `fftjax.materialmodels` | Constitutive laws per phase (`elastic/`, `inelastic/`, `phasefield/`, `thermal/`, `diffusion/`, `cure/`), their assembly into voxel fields (`assembly.py`, `stiffness.py`), and construction from YAML (`factory.py`). |
| Solver | `fftjax.solvers` | The FFT schemes: `elliptic/vector/` (Lippmann-Schwinger, Fourier-Galerkin, displacement-based, mixed boundary conditions), `elliptic/scalar.py` (transport, damage), `parabolic/` (transient), `krylov/` (CG, BiCGSTAB), `fixed_point/` (Anderson, NGMRES), `slabs.py` and `batch.py` (devices). |
| Operator | `fftjax.operators` | Frequency grids, Green's operator, Galerkin projector, distributed FFT. |

Around these sit the packages that prepare input and use output:

| Package | Role |
|---|---|
| `fftjax.generation` | RVE, SVE, weave and CT-specimen geometry |
| `fftjax.descriptors` | Statistical microstructure descriptors |
| `fftjax.learning` | Property extractors and the Gaussian-process surrogate |
| `fftjax.calibration` | Parameter calibration of a differentiable forward model |
| `fftjax.post` | Fields from solver layout to grid layout, Voigt notation, homogenization, J-integral |
| `fftjax.utils` | Precision, devices, configuration, monitor, plotting, input and output |

A new physical problem reuses the operator and solver layers and adds only its material response
and a problem function.

## Types that travel between the layers

**`EllipticSolution`** (`fftjax.solvers.types`) is what every elliptic solver returns, for
elasticity and for transport alike: the gradient field `grad`, the flux field `flux`, the
correction `delta` found by the linear solve, the macroscopic gradient `grad_bar` (with
flux-controlled entries filled in), and a `status`.

**`SolveStatus(converged, iterations, residual)`** is reported by every iterative solve: CG,
Newton, the staggered loop, the outer boundary-condition correction.

**Increment classes** give the physics its names. Each problem wraps its solution in a class of
its own (`ElasticIncrement`, `InelasticIncrement`, `TransportIncrement`,
`PhaseFieldFractureIncrement`) that exposes the fields under physical names (`eps`, `sigma`,
`d`, ...), the homogenized response `macroscopic()`, and the grid fields for the writer,
`fields(n, L)`.

**`IncrementResult`** (`fftjax.problems.utils.incremental`) is one accepted load or time
increment: `step`, the load parameter `t`, the increment size `dt`, the `solution` and the wall
time. Problem functions return a list of them.

All of these are JAX pytrees and pass through `jit`, `grad` and `vmap`.

```python
results = solve_elastic(n, L, phase, materials, eps_bar)   # list of IncrementResult
inc = results[-1].solution                                  # ElasticIncrement
inc.eps, inc.sigma                                          # (3, 3, Nv) fields
inc.solution.status.iterations                              # CG iterations of this solve
inc.macroscopic()                                           # homogenized response
```

## Field layout

Solvers store a field as tensor indices first and one flat voxel axis last, for example
`(3, 3, Nv)` for a strain, with $x$ as the slowest index. Post-processing and files use the grid
layout `(nx, ny, nz, ...)`. `fftjax.post.fields` converts between the two (`field_to_grid`,
`vector_field_to_grid`) and to Voigt notation (`to_voigt`, order 11, 22, 33, 12, 13, 23, tensor
shear components without a factor of two).

## Load stepping and observers

`fftjax.problems.utils.incremental` wraps any function `solve_fn(t)` that solves one increment:

| Function | Stepping |
|---|---|
| `solve_fixed` | equal increments |
| `solve_path` | a prescribed list of load values |
| `solve_automatic` | adaptive: the step grows after a converged increment and is cut back after a failed one |

The loop knows nothing about the physics. Writing results and collecting statistics are done by
*observers*, objects passed as `observers=[...]` and called once per accepted increment. The two
standard ones are `IncrementalWriter` (fields) and `StatsTable` (one row per increment with every
`SolveStatus` and the homogenized response). Progress is printed by the active
`fftjax.utils.monitor.Monitor`, in the same format for all problems.

## Input and output

Field data is always written as XDMF with an HDF5 file next to it, through `IncrementalWriter`:

```python
from fftjax.post.fields import to_voigt
from fftjax.utils.io.xdmf_writer import IncrementalWriter

with IncrementalWriter("output/myrun", grid_shape=n, grid_length=L) as w:
    w.write_increment(0, {"stress": to_voigt(sigma_grid), "damage": d_grid})
# writes output/myrun.h5 and output/myrun.xdmf (open with Xdmf3ReaderT in ParaView)
```

Reading goes through `fftjax.utils.io.reader`:

| Function | Reads |
|---|---|
| `read_xdmf` | a simulation result: grid shape, size and all fields |
| `read_vtu` | a voxel geometry (TexGen or `generate_weave` output): phase, orientations, yarn index |
| `read_npz` | an archive passed between two scripts |

## Precision and devices

`fftjax.utils.precision` must be the first import of every entry point, before `jax`:

```python
import fftjax.utils.precision  # noqa: F401
```

It enables double precision on CPU and GPU, keeps single precision on TPU, disables the GPU memory
preallocation of JAX, and splits the CPU into virtual devices so that the domain decomposition
also runs without a GPU. An explicit `JAX_ENABLE_X64` in the environment takes precedence.

How many devices a solve uses follows one process-wide policy (`fftjax.utils.devices`), set in a
configuration file by

```yaml
devices:
  decompose: auto   # auto | off | N
```

Solvers called with `n_devices=None` follow this policy; an explicit `n_devices` overrides it.
See [Batching and Domain Decomposition](theory/data-driven/batching-decomposition.md).

## Scripts and configurations

| Folder | Content |
|---|---|
| `scripts/` | Command-line entry points: `generation/`, `simulation/`, `postprocessing/`, `paper/` |
| `configs/` | YAML files for them: `generation/`, `materials/`, `simulation/` |
| `examples/` | Standalone scripts behind the [Examples](examples/index.mdx) pages and the theory figures |
| `notebooks/` | The same examples as Colab notebooks |
| `benchmark/` | The benchmarks of the paper, numbered in its order, and scaling studies |
| `test/` | `pytest` suite, one file per module |
