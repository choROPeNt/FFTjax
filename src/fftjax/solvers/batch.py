"""
Independent solves of a batch (e.g. RVE realizations) spread over devices:
``shard_map`` over the batch axis, ``vmap`` over each device's share. No
communication between members, unlike the slab decomposition of one grid
(solvers.slabs), so it scales with the device count as long as one member
fits on a device.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from fftjax.utils.devices import device_limit

BATCH_AXIS = "batch"


def batch_layout(batch: int, n_devices: int | None = None) -> tuple[int, int]:
    """
    (devices, members per device) for ``batch`` members: the fewest devices
    that keep the rounds at ceil(batch / cap), so padding is minimal. The cap
    is ``min(local devices, n_devices)``, or the process policy
    (``utils.devices.device_limit``) when ``n_devices`` is None.
    """
    cap = device_limit() if n_devices is None else min(jax.local_device_count(), n_devices)
    per_device = -(-batch // max(1, cap))
    return -(-batch // per_device), per_device


def run_batched(
    fn: Callable[..., Any],
    batched: Sequence[Any],
    shared: Sequence[Any] = (),
    n_devices: int | None = None,
) -> Any:
    """
    ``fn(*member, *shared)`` for every member of ``batched``, stacked.

    Parameters
    ----------
    fn        : single-device solve of one member; must be traceable (no
                Python control flow on traced values) and return a pytree
    batched   : pytrees with a common leading batch axis B
    shared    : pytrees passed whole to every member (pass arrays here rather
                than closing over them: closed-over arrays become constants)
    n_devices : device cap (None = the process policy)

    Returns
    -------
    fn's output pytree with a leading batch axis B on every leaf
    """
    leaves = jax.tree_util.tree_leaves(batched)
    if not leaves:
        raise ValueError("run_batched needs at least one batched array")
    B = int(leaves[0].shape[0])
    nd, per_device = batch_layout(B, n_devices)
    pad = nd * per_device - B
    if pad:
        # Repeat the last member; the copies are solved and dropped.
        batched = jax.tree_util.tree_map(
            lambda x: jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)]), batched)

    def local(b, s):
        return jax.vmap(lambda *m: fn(*m, *s))(*b)

    if nd == 1:
        out = jax.jit(local)(tuple(batched), tuple(shared))
    else:
        mesh = Mesh(np.array(jax.local_devices()[:nd]), (BATCH_AXIS,))
        # check_vma off: lax.custom_linear_solve (the CG) rejects mixed varying
        # axes among its operands; the members never communicate, so nothing to check.
        out = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(P(BATCH_AXIS), P()),
                                    out_specs=P(BATCH_AXIS), check_vma=False)
                      )(tuple(batched), tuple(shared))
    return jax.tree_util.tree_map(lambda x: x[:B], out) if pad else out
