# FFTjax

<p align="center">
  <img src="docs/static/img/fftjax_logo_banner.png" width="320" alt="FFTjax logo">
</p>


<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-FFTjax-181717?logo=github&logoColor=white)](https://github.com/choROPeNt/FFTjax)&nbsp;
[![Docs](https://img.shields.io/badge/Docs-Documentation-4CAF50?logo=readthedocs&logoColor=white)](https://choROPeNt.github.io/FFTjax/)
[![arXiv](https://img.shields.io/badge/arXiv-coming-B31B1B.svg)]()&nbsp;
[![DOI](https://img.shields.io/badge/DOI-coming-0A7BBB.svg)]()&nbsp;

</div>

<p align="center">
  <b>
    ⚡ GPU-accelerated &nbsp; &nbsp;
    🔁 Fully differentiable &nbsp; &nbsp;
    📐 Spectral methods &nbsp; &nbsp;
    🧠 ML-ready &nbsp; &nbsp;
    🧩 Voxel-based simulations &nbsp; &nbsp;
    🔍 Inverse material identification
  </b>
</p>

## What is FFTjax?

FFT-based homogenization of periodic microstructures in JAX: fully differentiable, GPU-accelerated, and split across multiple GPUs or CPU cores by domain decomposition. Built to compute process–structure–property relationships in active-learning loops.

FFTjax is inspired by classical FFT homogenization codes such as FFTMAD and rebuilt in JAX. It solves mechanical, thermal and multi-physics problems on voxelized periodic unit cells with spectral methods.

Built for modern computational mechanics, FFTjax bridges:

- 🏗 FFT-based homogenization
- ⚙️ JIT-compiled, hardware-accelerated execution
- 🧩 Domain decomposition across multiple GPUs or CPU cores
- 🔁 End-to-end automatic differentiation
- 🧠 Process–structure–property relationships and active learning
- 🎯 Inverse material calibration
- 📊 Bayesian optimization & uncertainty quantification

## News

- **v0.1.0**: one installable package. Every import is now `from fftjax.<package> import ...`
  (previously `from solvers...`, `from utils...`). Solver arguments are unified (`toler_lin` /
  `maxiter_lin`, `stress_goal`, `dt_step`, `n_devices`), and plasticity and phase-field models share
  one call, `stress(eps, state, d=None)`.

## Getting Started

FFTjax isn't on PyPI yet — install it from source in editable mode:

```bash
git clone https://github.com/choROPeNt/FFTjax.git
cd FFTjax
pip install -e .
```

GPU (CUDA 12 or 13), TPU, AMD (ROCm), and Apple GPU (MPS, experimental) install variants, plus a smoke test to verify the install, are in
the [Getting Started guide](https://choROPeNt.github.io/FFTjax/documentation/installation).

A minimal example — solving mechanical equilibrium on a two-phase composite RVE under a prescribed
macroscopic strain:

```python
import jax.numpy as jnp
from fftjax.generation.rve import make_square_composite_rve
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.problems.elastic import solve_elastic

# Square-packed glass-fiber/epoxy RVE
phase_np, n, L, phi_act = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=32, nz=1)
phase = jnp.array(phase_np.reshape(-1))
materials = [
    LinearElasticIsotropic(E=3.0e3, nu=0.35, name="epoxy matrix"),
    LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass fiber"),
]

# Prescribed macroscopic shear strain
eps_bar = jnp.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])

results = solve_elastic(n, L, phase, materials, eps_bar)
sol = results[0].solution
print("converged:", bool(sol.converged))
print("tau_xy (avg):", float(jnp.mean(sol.sigma[0, 1])))
```

More worked examples (mixed boundary conditions, `jax.vmap` batching, J2 plasticity, gradient-based
inverse calibration) live in the [Example Gallery](https://choROPeNt.github.io/FFTjax/documentation/examples)
and as runnable notebooks under [`notebooks/`](notebooks/), each with an "Open in Colab" link.
