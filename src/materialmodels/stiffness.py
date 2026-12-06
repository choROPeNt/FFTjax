"""
Per-voxel stiffness ``C(x)`` as an operator ``sigma = C : eps`` instead of a
dense (3, 3, 3, 3, Nv) array (81 floats per voxel).

Compact variants store Mandel 6x6 matrices (shear rows/columns scaled by
sqrt(2)), so ``C6`` stays symmetric and CG stays SPD. ``apply`` uses sym(eps):
equal to the dense contraction for any minor-symmetric C.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from materialmodels.tensors import (mandel_to_tensor2, mandel_to_tensor4,
                                    tensor2_to_mandel, tensor4_to_mandel)
from operators.fft_distributed import shard_x_slabs, x_slab_spec
from operators.general_functions import ddot42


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
        return DenseStiffness(x_slab_spec(5))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PhaseStiffness(StiffnessField):
    """
    One Mandel matrix per phase, picked by a phase index, optionally scaled per
    voxel: ``C(x) = scale(x) * C_stack[phase(x)]``.

    C_stack : (n_phase, 6, 6) Mandel
    phase   : (Nv,) int
    scale   : (Nv,) or None
    """

    C_stack: jnp.ndarray
    phase:   jnp.ndarray
    scale:   jnp.ndarray | None = None

    @classmethod
    def from_tensors(cls, C4_list, phase, scale=None) -> "PhaseStiffness":
        """From (3, 3, 3, 3) tensors, one per phase (0-based)."""
        C_stack = jnp.stack([tensor4_to_mandel(jnp.asarray(C)) for C in C4_list])
        return cls(C_stack, jnp.asarray(phase), scale)

    def apply(self, eps):
        e6 = tensor2_to_mandel(eps)                                   # (6, Nv)
        # Masked sum over phases, not C_stack[phase]: XLA materializes that
        # gather as a (6, 6, Nv) temporary (measured on CPU: 3.5x the memory, 2x slower).
        s6 = jnp.zeros_like(e6)
        for p in range(self.C_stack.shape[0]):
            s6 = jnp.where(self.phase == p, self.C_stack[p] @ e6, s6)
        if self.scale is not None:
            s6 = s6 * self.scale
        return mandel_to_tensor2(s6)

    def mean(self):
        n_phase = self.C_stack.shape[0]
        w = self.scale if self.scale is not None else jnp.ones(self.phase.shape, self.C_stack.dtype)
        weight = jax.ops.segment_sum(w, self.phase, num_segments=n_phase) / self.phase.shape[0]
        return mandel_to_tensor4(jnp.einsum("p,pij->ij", weight, self.C_stack))

    def dense(self):
        C6 = jnp.moveaxis(self.C_stack[self.phase], 0, -1)            # (6, 6, Nv)
        if self.scale is not None:
            C6 = C6 * self.scale
        return mandel_to_tensor4(C6)

    def shard(self, n_devices):
        scale = None if self.scale is None else shard_x_slabs(self.scale, n_devices)
        return replace(self, phase=shard_x_slabs(self.phase, n_devices), scale=scale)

    def partition_spec(self):
        return PhaseStiffness(P(), x_slab_spec(1), None if self.scale is None else x_slab_spec(1))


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
        return MandelStiffness(x_slab_spec(3))
