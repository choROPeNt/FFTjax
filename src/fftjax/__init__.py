"""
FFTjax: differentiable, GPU-accelerated FFT-based homogenization of periodic
microstructures in JAX.

Subpackages are imported on demand, e.g. ``from fftjax.problems.elastic import
solve_elastic``. Entry points import ``fftjax.utils.precision`` first, before
``jax`` (float64 and device setup).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fftjax")
except PackageNotFoundError:   # run from a checkout without installing
    __version__ = "0.0.0+unknown"
