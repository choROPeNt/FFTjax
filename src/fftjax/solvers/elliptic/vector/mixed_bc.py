"""
Mixed strain/stress macroscopic BC: the ``control``/``sv``/``sm`` helpers and
the DC-bin identity scheme (Kabel et al 2016; Lucarini & Segurado 2019a;
derivation in notes/controll.md).
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from math import prod
from typing import Tuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from fftjax.operators.base import LinearOperator
from fftjax.operators.fft_distributed import (
    choose_device_count, pfft3d_flat, pifft3d_flat, x_slab_shard_map, x_slab_spec,
)
from fftjax.operators.green import FrequencyOperator
from fftjax.operators.projection import Gamma0Operator
from fftjax.materialmodels.stiffness import StiffnessField, as_stiffness
from fftjax.solvers.krylov.cg import cg_solve, cg_solve_pmap
from fftjax.solvers.types import SolveStatus

_ZERO_CONTROL = ((0, 0, 0), (0, 0, 0), (0, 0, 0))




def _active_pairs(control: Tuple[Tuple[int, ...], ...]) -> Tuple[Tuple[int, int], ...]:
    """Stress-controlled pairs (i, j), i <= j, where control[i][j] == 1."""
    return tuple(
        (i, j)
        for i in range(3)
        for j in range(i, 3)
        if control[i][j]
    )


def sv2sm(sv: jnp.ndarray, pairs: Tuple[Tuple[int, int], ...]) -> jnp.ndarray:
    """(K,) values at ``pairs`` -> symmetric (3, 3), zero elsewhere."""
    sm = jnp.zeros((3, 3), dtype=sv.dtype)
    for k, (i, j) in enumerate(pairs):
        sm = sm.at[i, j].set(sv[k])
        sm = sm.at[j, i].set(sv[k])
    return sm


def sm2sv(sm: jnp.ndarray, pairs: Tuple[Tuple[int, int], ...]) -> jnp.ndarray:
    """
    (3, 3) -> (K,) values at ``pairs``: sm[i, i] on the diagonal, sm[i, j] + sm[j, i] off it.

    The adjoint of sv2sm, not its inverse: sv2sm writes a shear unknown into
    both (i, j) and (j, i), so its conjugate stress is the sum. Taking
    sm[i, j] alone makes the bordered displacement operator non-symmetric,
    which CG does not tolerate.
    """
    if not pairs:
        return jnp.zeros((0,), dtype=sm.dtype)
    return jnp.stack([sm[i, j] if i == j else sm[i, j] + sm[j, i] for i, j in pairs])


def macro_block_preconditioner(C0_ref: jnp.ndarray, pairs: Tuple[Tuple[int, int], ...],
                               Nv: int, dtype) -> jnp.ndarray:
    """
    Macro-strain block ``P = +Nv sm2sv . C0 . sv2sm`` of the bordered
    displacement system's preconditioner (``z_sv = solve(P, r_sv)``).

    POSITIVE on purpose: A = -E^H C E is negative semidefinite on both blocks
    and the displacement block of M is +K0^-1, so CG works on the SPD -A only
    with M positive definite. The former ``-Nv`` sign made M indefinite and CG
    2.5-3x slower (24^3 plastic fiber cell: 826 -> 275 iterations;
    CODE_REVIEW.md R1).

    Parameters
    ----------
    C0_ref : (3, 3, 3, 3) reference stiffness
    pairs  : active (i, j) pairs (non-empty)
    Nv     : voxel count (the macro rows are voxel sums)
    dtype  : dtype of the unknowns
    """
    basis = jnp.eye(len(pairs), dtype=dtype)
    return jnp.stack([
        Nv * sm2sv(jnp.einsum("ijkl,kl->ij", C0_ref, sv2sm(basis[k], pairs)), pairs)
        for k in range(len(pairs))
    ], axis=1)


def _isotropic_stiffness(lam, mu) -> jnp.ndarray:
    """(3, 3, 3, 3) isotropic stiffness from Lame parameters.

    Duplicates LinearElasticIsotropic.elastic_stiffness_tensor on purpose:
    solvers/ must not depend on materialmodels/.
    """
    d = jnp.eye(3)
    return (lam * jnp.einsum('ij,kl->ijkl', d, d)
            + mu * (jnp.einsum('ik,jl->ijkl', d, d)
                    + jnp.einsum('il,jk->ijkl', d, d)))


def apply_dc_identity(
    out: jnp.ndarray,
    x: jnp.ndarray,
    control: Tuple[Tuple[int, ...], ...],
    on_dc: bool | jnp.ndarray = True,
) -> jnp.ndarray:
    """
    DC bin (flat index 0) of ``out = G : x`` replaced by the control-masked
    symmetric identity, ``control_ij * sym(x)_ij``: stress-controlled
    components pass unprojected and become solved-for macroscopic unknowns.
    All-zero ``control`` is a no-op (``G`` is zero at DC). ``on_dc`` masks it to
    the device holding the DC bin in the sharded path.

    Parameters
    ----------
    out, x  : (3, 3, Nv) Fourier-space fields
    control : (3, 3) 0/1 mask, 1 = stress-controlled
    """
    if not _active_pairs(control):
        return out
    control_arr = jnp.asarray(control, dtype=out.real.dtype)
    x0 = x[:, :, 0]
    patch = control_arr * 0.5 * (x0 + x0.T)
    return out.at[:, :, 0].set(jnp.where(on_dc, patch, out[:, :, 0]))


class _DCPatchedOperator(LinearOperator):
    """``x -> apply_dc_identity(op(x), x, control)``; self-adjoint like ``op``."""

    def __init__(self, op: FrequencyOperator, control: Tuple[Tuple[int, ...], ...]):
        self.op, self.control = op, control

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return apply_dc_identity(self.op(x), x, self.control)

    @property
    def T(self) -> LinearOperator:
        return self


def solve_mixed_bc_dc_identity(
    n:                Tuple[int, ...],
    C_field:          StiffnessField | jnp.ndarray,
    elastic_op:       FrequencyOperator,
    control:          Tuple[Tuple[int, ...], ...],
    eps_bar:          jnp.ndarray,
    macro_stress_goal: jnp.ndarray,
    toler_lin:        float = 1e-4,
    maxiter:          int = 1000,
    n_devices:      int | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """
    Mixed strain/stress macroscopic BC in a single CG solve (DC-bin identity).

    Kabel et al (2016) for a Green operator, Lucarini & Segurado (2019a) for a
    Galerkin projector; same code. Solves G*(C:eps - sigma_goal) = 0 for the
    full strain: strain-controlled components are fixed in ``eps0``,
    stress-controlled ones are solved jointly with the fluctuation. All-zero
    ``control`` reproduces solve_lippmann_schwinger exactly.

    Parameters
    ----------
    n                 : grid shape (nx, ny, nz)
    C_field           : StiffnessField or (3, 3, 3, 3, Nv) stiffness or tangent
    elastic_op        : GreenOperatorBasic/Willot or GalerkinProjector
    control           : (3, 3) 0/1 mask, 1 = stress-controlled
    eps_bar           : (3, 3) macroscopic strain; stress-controlled entries ignored
    macro_stress_goal : (3, 3) target stress; only stress-controlled entries used
    toler_lin, maxiter: CG tolerance and iteration cap
    n_devices         : device cap for domain decomposition (None = all)

    Returns
    -------
    eps, sigma, delta : (3, 3, Nv) strain, stress, strain correction
    eps_bar_out       : (3, 3) macroscopic strain, stress-controlled entries solved
    status            : SolveStatus of the CG solve
    """
    C = as_stiffness(C_field)
    resolved_n_devices = choose_device_count(n, n_devices)
    if resolved_n_devices > 1:
        return _solve_mixed_bc_dc_identity_sharded(
            tuple(int(v) for v in n), C, elastic_op,
            tuple(tuple(int(c) for c in row) for row in control),
            jnp.asarray(eps_bar), jnp.asarray(macro_stress_goal),
            float(toler_lin), int(maxiter), resolved_n_devices,
        )

    return _solve_mixed_bc_dc_identity_local(
        C, elastic_op, jnp.asarray(eps_bar), jnp.asarray(macro_stress_goal), toler_lin,
        tuple(int(v) for v in n), tuple(tuple(int(c) for c in row) for row in control),
        int(maxiter),
    )


# Jitted for the same reason as the sharded body below: run eagerly, the CG
# while_loop is retraced and recompiled on every call (FG slower on GPU than CPU,
# benchmark_4 job 4657146). toler_lin stays traced.
@partial(jax.jit, static_argnames=("n", "control", "maxiter"))
def _solve_mixed_bc_dc_identity_local(C, elastic_op, eps_bar, macro_stress_goal, toler_lin,
                                      n, control, maxiter):
    """Single-device body of ``solve_mixed_bc_dc_identity``."""
    Nv = prod(n)
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)

    patched_op = _DCPatchedOperator(elastic_op, control)
    gamma0 = Gamma0Operator(n, patched_op)

    def A_op(v_flat):
        v = v_flat.reshape(3, 3, Nv)
        Cv = C.apply(v)
        return gamma0(Cv).reshape(-1)

    eps0 = jnp.ones((3, 3, Nv)) * (eps_bar * (1.0 - control_arr))[:, :, None]
    sg = jnp.ones((3, 3, Nv)) * macro_stress_goal[:, :, None]
    sigma0 = C.apply(eps0)
    bb = -gamma0(sigma0 - sg).reshape(-1)

    x0 = jnp.zeros_like(bb)
    delta_flat, status = cg_solve(A_op, bb, x0, toler_lin, maxiter)

    delta = delta_flat.reshape(3, 3, Nv)
    eps = eps0 + delta
    sigma = C.apply(eps)
    eps_bar_out = jnp.mean(eps, axis=-1)

    return eps, sigma, delta, eps_bar_out, status


# Jitted like _ls_sharded_jit: an eager shard_map runs op by op (~25x slower,
# 9 s vs 0.4 s per Galerkin solve at 250^2 on 2 CPU devices).
@partial(jax.jit, static_argnames=("n", "control", "toler_lin", "maxiter", "n_devices"))
def _solve_mixed_bc_dc_identity_sharded(
    n:                 Tuple[int, ...],
    C_field:           StiffnessField,
    elastic_op:        FrequencyOperator,
    control:           Tuple[Tuple[int, ...], ...],
    eps_bar:           jnp.ndarray,
    macro_stress_goal: jnp.ndarray,
    toler_lin:         float,
    maxiter:           int,
    n_devices:         int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """
    ``n_devices > 1`` body of solve_mixed_bc_dc_identity: the whole CG under one
    ``jax.shard_map``, fields kept sharded.

    The DC bin is local index 0 on device 0, so the DC patch is masked to that
    device; the mean strain is a cross-device psum.
    """
    Nv = prod(n)
    n_local = (n[0] // n_devices, n[1], n[2])
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)

    C_sharded = C_field.shard(n_devices)
    op_sharded = elastic_op.shard(n_devices)

    def solve_local(C_local, op_local):
        Nv_local = prod(n_local)
        on_dc = jax.lax.axis_index("i") == 0

        def fft_(x):
            return pfft3d_flat(x, n_local, "i")

        def ifft_(x):
            return pifft3d_flat(x, n_local, "i")

        def gamma0_local(x_local):
            x_hat = fft_(x_local)
            return ifft_(apply_dc_identity(op_local(x_hat), x_hat, control, on_dc))

        def A_op(v_flat):
            v = v_flat.reshape(3, 3, Nv_local)
            Cv = C_local.apply(v)
            return gamma0_local(Cv).reshape(-1)

        eps0_local = jnp.ones((3, 3, Nv_local)) * (eps_bar * (1.0 - control_arr))[:, :, None]
        sg_local = jnp.ones((3, 3, Nv_local)) * macro_stress_goal[:, :, None]
        sigma0_local = C_local.apply(eps0_local)
        bb = -gamma0_local(sigma0_local - sg_local).reshape(-1)

        x0 = jnp.zeros_like(bb)
        delta_flat, status = cg_solve_pmap(A_op, bb, x0, toler_lin, maxiter, axis_name="i")

        delta_local = delta_flat.reshape(3, 3, Nv_local)
        eps_local = eps0_local + delta_local
        sigma_local = C_local.apply(eps_local)
        eps_bar_out_local = jax.lax.psum(jnp.sum(eps_local, axis=-1), "i") / Nv
        return eps_local, sigma_local, delta_local, eps_bar_out_local, status

    return x_slab_shard_map(
        solve_local, n_devices,
        in_specs=(C_field.partition_spec(), elastic_op.partition_spec()),
        out_specs=(x_slab_spec(3), x_slab_spec(3), x_slab_spec(3), P(), P()),
    )(C_sharded, op_sharded)
