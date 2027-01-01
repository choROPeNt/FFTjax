"""
One solver body for both device layouts: ``run_on_slabs`` calls it with a
``Slab`` of plain FFTs on one device, or under one ``shard_map`` with the
slab-decomposed FFTs, psum-reduced CG and the DC bin on device 0.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from math import prod
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

from fftjax.operators.fft import irfftn_flat, rfftn_flat
from fftjax.operators.fft_distributed import (
    AXIS, choose_device_count, pfft3d_flat, pifft3d_flat, spectral_slabs, x_slab_shard_map, x_slab_spec,
)
from fftjax.solvers.krylov.cg import cg_solve, cg_solve_pmap


class Spectral(NamedTuple):
    """``in_ndims`` entry of a Fourier-space array (half spectrum, last axis the bins) of rank ``ndim``."""

    ndim: int


class Slab(NamedTuple):
    """What a solver body needs from the layout; every field acts on the local voxels."""

    fft:   Callable[[jnp.ndarray], jnp.ndarray]   # real (*lead, Nv_local) -> half spectrum (operators.fft)
    ifft:  Callable[[jnp.ndarray], jnp.ndarray]   # real result
    cg:    Callable[..., Any]                     # cg_solve signature
    psum:  Callable[[Any], Any]                   # sum over devices (identity on one)
    on_dc: Any                                    # True where local index 0 is the global DC bin
    axis_name: str | None                         # shard_map axis, None on one device
    nv:    int                                    # local voxels (the half spectrum holds fewer bins)


def single_slab(n: tuple[int, ...]) -> Slab:
    """The whole grid on one device."""
    return Slab(lambda v: rfftn_flat(v, n), lambda v: irfftn_flat(v, n), cg_solve, lambda x: x, True, None, prod(n))


def _sharded_slab(n_local: tuple[int, ...]) -> Slab:
    """Inside ``shard_map`` over ``AXIS``."""
    return Slab(
        lambda v: pfft3d_flat(v, n_local, AXIS),
        lambda v: pifft3d_flat(v, n_local, AXIS),
        partial(cg_solve_pmap, axis_name=AXIS),
        lambda x: lax.psum(x, AXIS),
        lax.axis_index(AXIS) == 0,
        AXIS,
        prod(n_local),
    )


def run_on_slabs(
    fn: Callable[..., Any],
    n: tuple[int, ...],
    n_devices: int | None,
    args: Sequence[Any],
    in_ndims: Sequence[Any],
    out_ndims: Any,
) -> Any:
    """
    ``fn(*args, slab)`` on ``choose_device_count(n, n_devices)`` devices.

    ``in_ndims``/``out_ndims`` give each array's rank, its last axis the voxel
    axis split into x-slabs; ``None`` = replicated (no voxel axis, or a value
    every device computes alike); a pytree argument (StiffnessField) passes its
    own ``partition_spec()``. ``out_ndims`` mirrors fn's output pytree.
    Sharded outputs stay sharded.

    A Fourier-space argument (frequencies, anything built from them) is marked
    ``Spectral(rank)``: it is reordered to the y-slabs the sharded transforms
    work in (``spectral_slabs``). Unmarked, it would pair bins with the wrong
    frequencies.
    """
    nd = choose_device_count(n, n_devices)
    if nd == 1:
        return fn(*args, single_slab(n))
    n_local = (n[0] // nd, n[1], n[2])

    def spec(d):
        if d is None:
            return P()
        if isinstance(d, Spectral):
            return x_slab_spec(d.ndim)
        return x_slab_spec(d) if isinstance(d, int) else d

    args = tuple(spectral_slabs(a, n, nd) if isinstance(d, Spectral) else a for a, d in zip(args, in_ndims))

    def local(*a):
        return fn(*a, _sharded_slab(n_local))

    out_specs = jax.tree_util.tree_map(spec, out_ndims, is_leaf=lambda x: x is None)
    return x_slab_shard_map(local, nd, in_specs=tuple(spec(d) for d in in_ndims),
                            out_specs=out_specs)(*args)
