"""
Per-voxel stiffness ``C(x)`` as an operator ``sigma = C : eps`` instead of a
dense (3, 3, 3, 3, Nv) array (81 floats per voxel).

Compact variants store Mandel 6x6 matrices (shear rows/columns scaled by
sqrt(2)), so ``C6`` stays symmetric and CG stays SPD. ``apply`` uses sym(eps):
equal to the dense contraction for any minor-symmetric C.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from abc import ABC, abstractmethod
from typing import Any
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from fftjax.materialmodels.tensors import (mandel_to_tensor2, mandel_to_tensor4, rotation_field_from_directions,
                                    tensor2_to_mandel, tensor4_to_mandel)
from fftjax.operators.fft_distributed import shard_x_slabs, x_slab_spec
from fftjax.operators.general_functions import ddot42


def _spec(ndim: int | None) -> Any:
    """A leaf of ``partition_spec()``: x-slab spec of an ndim array, P() if replicated."""
    return P() if ndim is None else x_slab_spec(ndim)


class StiffnessField(ABC):
    """``sigma = C(x) : eps`` on a flat voxel grid."""

    @abstractmethod
    def apply(self, eps: jnp.ndarray) -> jnp.ndarray:
        """(3, 3, Nv) -> (3, 3, Nv)."""

    @abstractmethod
    def mean(self) -> jnp.ndarray:
        """(3, 3, 3, 3) voxel mean, e.g. for the reference medium."""

    @abstractmethod
    def dense(self) -> jnp.ndarray:
        """(3, 3, 3, 3, Nv); tests and debugging only."""

    @abstractmethod
    def shard(self, n_devices: int) -> "StiffnessField":
        """Per-voxel leaves placed as x-slabs, per-phase leaves left replicated."""

    @abstractmethod
    def partition_spec(self) -> "StiffnessField":
        """Same pytree with a PartitionSpec per leaf, for ``shard_map`` in_specs."""


def as_stiffness(C: "StiffnessField | jnp.ndarray") -> StiffnessField:
    """A raw (3, 3, 3, 3, Nv) array as DenseStiffness; a StiffnessField unchanged."""
    return C if isinstance(C, StiffnessField) else DenseStiffness(jnp.asarray(C))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DenseStiffness(StiffnessField):
    """Full (3, 3, 3, 3, Nv) tensor; the uncompressed baseline."""

    C: jnp.ndarray

    def apply(self, eps):
        return ddot42(self.C, eps)

    def mean(self):
        return jnp.mean(self.C, axis=-1)

    def dense(self):
        return self.C

    def shard(self, n_devices):
        return DenseStiffness(shard_x_slabs(self.C, n_devices))

    def partition_spec(self):
        return DenseStiffness(_spec(5))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PhaseStiffness(StiffnessField):
    """
    One Mandel matrix per phase, picked by a phase index, optionally scaled and
    rotated per voxel:

        C(x) = scale(x) * R(x) * C_stack[phase(x)],   R e_z = direction(x)

    ``R * C`` is the 4th-order rotation ``R_ia R_jb R_kc R_ld C_abcd``, applied
    as ``R (C : (R^T eps R)) R^T``. A zero direction leaves the voxel unrotated,
    so isotropic and constant-direction phases put their final tensor in
    ``C_stack`` and 0 in ``direction``.

    R is fixed by the direction alone (materialmodels.tensors.rotation_from_direction),
    so ``direction`` is only valid for phases invariant under rotation about
    their local z axis (transverse isotropy), as TransverseIsotropic is; an
    orthotropic phase would get an arbitrary spin about its fiber.
    assemble_C_field checks this (tensors.check_spin_invariant).

    C_stack   : (n_phase, 6, 6) Mandel, local frame (fiber along z) where oriented
    phase     : (Nv,) int
    scale     : (Nv,) or None
    direction : (3, Nv) or None, not necessarily normalized
    """

    C_stack:   jnp.ndarray
    phase:     jnp.ndarray
    scale:     jnp.ndarray | None = None
    direction: jnp.ndarray | None = None

    @classmethod
    def from_tensors(cls, C4_list, phase, scale=None, direction=None) -> "PhaseStiffness":
        """From (3, 3, 3, 3) tensors, one per phase (0-based)."""
        C_stack = jnp.stack([tensor4_to_mandel(jnp.asarray(C)) for C in C4_list])
        return cls(C_stack, jnp.asarray(phase), scale, direction)

    def _apply_local(self, eps):
        e6 = tensor2_to_mandel(eps)                                   # (6, Nv)
        # Masked sum over phases, not C_stack[phase]: XLA materializes that
        # gather as a (6, 6, Nv) temporary (measured on CPU: 3.5x the memory, 2x slower).
        s6 = jnp.zeros_like(e6)
        for p in range(self.C_stack.shape[0]):
            s6 = jnp.where(self.phase == p, self.C_stack[p] @ e6, s6)
        if self.scale is not None:
            s6 = s6 * self.scale
        return mandel_to_tensor2(s6)

    def apply(self, eps):
        if self.direction is None:
            return self._apply_local(eps)
        R = rotation_field_from_directions(self.direction)           # (3, 3, Nv), recomputed per call
        # Elementwise products and sums (no einsum): XLA fuses them without a
        # layout copy of the (3, 3, Nv) fields.
        RT_eps = jnp.sum(R[:, :, None, :] * eps[:, None, :, :], axis=0)          # R^T eps
        eps_loc = jnp.sum(RT_eps[:, :, None, :] * R[None, :, :, :], axis=1)     # R^T eps R
        sig_loc = self._apply_local(eps_loc)
        R_sig = jnp.sum(R[:, :, None, :] * sig_loc[None, :, :, :], axis=1)      # R sig
        return jnp.sum(R_sig[:, None, :, :] * R[None, :, :, :], axis=2)         # R sig R^T

    def _mandel_columns(self, reduce):
        """``reduce(C6 e_J)`` for the six Mandel unit strains, stacked as columns."""
        Nv = self.phase.shape[0]
        E = jnp.eye(6, dtype=self.C_stack.dtype)
        cols = [reduce(tensor2_to_mandel(self.apply(
                    jnp.broadcast_to(mandel_to_tensor2(E[J])[..., None], (3, 3, Nv)))))
                for J in range(6)]
        return jnp.stack(cols, axis=1)

    def mean(self):
        if self.direction is not None:
            return mandel_to_tensor4(
                _blockwise_column_sum(self.C_stack, self.phase, self.scale, self.direction)
                / self.phase.shape[0])
        n_phase = self.C_stack.shape[0]
        w = self.scale if self.scale is not None else jnp.ones(self.phase.shape, self.C_stack.dtype)
        weight = jax.ops.segment_sum(w, self.phase, num_segments=n_phase) / self.phase.shape[0]
        return mandel_to_tensor4(jnp.einsum("p,pij->ij", weight, self.C_stack))

    def dense(self):
        if self.direction is not None:
            return mandel_to_tensor4(self._mandel_columns(lambda c: c))
        C6 = jnp.moveaxis(self.C_stack[self.phase], 0, -1)            # (6, 6, Nv)
        if self.scale is not None:
            C6 = C6 * self.scale
        return mandel_to_tensor4(C6)

    def shard(self, n_devices):
        def opt(x):
            return None if x is None else shard_x_slabs(x, n_devices)
        return replace(self, phase=shard_x_slabs(self.phase, n_devices),
                       scale=opt(self.scale), direction=opt(self.direction))

    def partition_spec(self):
        return PhaseStiffness(_spec(None), _spec(1),
                              None if self.scale is None else _spec(1),
                              None if self.direction is None else _spec(2))


# Voxels per block of the oriented mean: bounds its temporaries (about 30 floats
# per voxel in apply) to a few hundred MB, independent of the grid size.
_MEAN_BLOCK = 1 << 20


@jax.jit
def _blockwise_column_sum(C_stack, phase, scale, direction):
    """
    Sum over voxels of the rotated Mandel stiffness, (6, 6), block by block.

    Evaluating all voxels at once keeps (3, 3, 3, Nv) temporaries alive on one
    device. That set the peak memory of the reference-medium solvers before
    the domain is decomposed, independent of the device count. The last
    block is shifted back to end at Nv, and its voxels already summed are
    masked with phase -1, which matches no phase and adds zero.
    """
    Nv = phase.shape[0]
    block = min(_MEAN_BLOCK, Nv)
    n_blocks = -(-Nv // block)

    def body(i, acc):
        start = jnp.minimum(i * block, Nv - block)
        sl = lambda x: jax.lax.dynamic_slice_in_dim(x, start, block, axis=-1)
        fresh = start + jnp.arange(block) >= i * block
        part = PhaseStiffness(C_stack, jnp.where(fresh, sl(phase), -1),
                              None if scale is None else sl(scale), sl(direction))
        return acc + part._mandel_columns(lambda c: jnp.sum(c, axis=-1))

    return jax.lax.fori_loop(0, n_blocks, body, jnp.zeros((6, 6), C_stack.dtype))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MandelStiffness(StiffnessField):
    """
    Per-voxel Mandel matrix, e.g. a consistent tangent: 36 floats per voxel
    instead of 81. Need not be symmetric (non-associated flow).

    C6 : (6, 6, Nv)
    """

    C6: jnp.ndarray

    def apply(self, eps):
        e6 = tensor2_to_mandel(eps)
        return mandel_to_tensor2(jnp.sum(self.C6 * e6[None, :, :], axis=1))   # elementwise: no layout copy

    def mean(self):
        return mandel_to_tensor4(jnp.mean(self.C6, axis=-1))

    def dense(self):
        return mandel_to_tensor4(self.C6)

    def shard(self, n_devices):
        return MandelStiffness(shard_x_slabs(self.C6, n_devices))

    def partition_spec(self):
        return MandelStiffness(_spec(3))
