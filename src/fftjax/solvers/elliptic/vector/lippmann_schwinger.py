"""Lippmann-Schwinger (reference-medium) elastic solves and their mixed-BC variants."""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from typing import Tuple, final
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.stiffness import StiffnessField, as_stiffness
from fftjax.operators.base import LinearOperator
from jax.sharding import PartitionSpec as P

from fftjax.operators.fft_distributed import (
    choose_device_count, pfft3d_flat, pifft3d_flat, shard_x_slabs, x_slab_shard_map, x_slab_spec,
)
from fftjax.operators.green import FrequencyOperator, GreenOperatorBasic
from fftjax.operators.projection import Gamma0Operator
from fftjax.solvers.elliptic.base import EllipticSolver
from fftjax.solvers.fixed_point.anderson import AndersonAccelerator
from fftjax.solvers.elliptic.vector.mixed_bc import (
    _ZERO_CONTROL, _active_pairs, sm2sv, solve_mixed_bc_dc_identity, sv2sm,
)
from fftjax.solvers.krylov.cg import cg_solve, cg_solve_pmap
from fftjax.solvers.types import EllipticSolution, SolveStatus


def solve_lippmann_schwinger(
    n:           Tuple[int, ...],
    C_field:     StiffnessField | jnp.ndarray,
    green_op:    LinearOperator,
    eps_bar:     jnp.ndarray,
    prestress: jnp.ndarray | None = None,
    toler_lin:   float = 1e-4,
    maxiter_lin:     int = 1000,
    n_devices: int | None = None,
    delta0:      jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """
    Krylov Lippmann-Schwinger CG solve (pure strain BC):

        A(d_eps) = Gamma0(C : d_eps),   b = -Gamma0(C : eps0 - tau),   eps0 = eps_bar

    Shards the whole CG across devices when more than one is available.

    Parameters
    ----------
    n           : grid shape (nx, ny, nz)
    C_field     : StiffnessField or (3, 3, 3, 3, Nv) stiffness or tangent
    green_op    : GreenOperatorBasic or GreenOperatorWillot for this grid
    eps_bar     : (3, 3) macroscopic strain
    prestress   : (3, 3, Nv) tau in sigma = C : eps - tau (None = 0)
    toler_lin, maxiter_lin : CG tolerance and iteration cap
    n_devices   : device cap for domain decomposition (None = all)
    delta0      : (3, 3, Nv) CG start, a compatible fluctuation such as an earlier
                  solve's ``delta`` (None = 0); the stopping test stays |r| <= tol |b|

    Returns
    -------
    eps, sigma, delta : (3, 3, Nv) strain, stress, strain correction
    status            : SolveStatus of the CG solve
    """
    Nv = prod(n)
    C = as_stiffness(C_field)
    x0 = jnp.zeros((3, 3, Nv)) if delta0 is None else delta0
    resolved_n_devices = choose_device_count(n, n_devices)
    if resolved_n_devices > 1:
        return _solve_lippmann_schwinger_sharded(
            n, C, green_op, eps_bar, prestress, toler_lin, maxiter_lin, resolved_n_devices, x0,
        )

    return _ls_local_jit(C, green_op, jnp.asarray(eps_bar), prestress, toler_lin,
                         tuple(int(v) for v in n), int(maxiter_lin), x0)


# Jitted like _ls_sharded_jit: run eagerly, the CG while_loop is retraced and
# recompiled on every call, which made LS slower on GPU than on CPU
# (benchmark_4, job 4657146). toler_lin stays traced: no recompile per tolerance.
@partial(jax.jit, static_argnames=("n", "maxiter_lin"))
def _ls_local_jit(C, green_op, eps_bar, prestress, toler_lin, n, maxiter_lin, delta0):
    """Single-device body of ``solve_lippmann_schwinger``."""
    Nv = prod(n)
    gamma0 = Gamma0Operator(n, green_op)

    def A_op(v_flat):
        v = v_flat.reshape(3, 3, Nv)
        Cv = C.apply(v)
        return gamma0(Cv).reshape(-1)

    sg     = jnp.zeros((3, 3, Nv)) if prestress is None else prestress
    eps0   = jnp.ones((3, 3, Nv)) * eps_bar[:, :, None]
    sigma0 = C.apply(eps0)
    bb     = -gamma0(sigma0 - sg).reshape(-1)

    delta_flat, status = cg_solve(A_op, bb, delta0.reshape(-1), toler_lin, maxiter_lin)

    delta = delta_flat.reshape(3, 3, Nv)
    eps   = eps0 + delta
    sigma = C.apply(eps)

    return eps, sigma, delta, status


def _solve_lippmann_schwinger_sharded(
    n:           Tuple[int, ...],
    C_field:     StiffnessField | jnp.ndarray,
    green_op:    LinearOperator,
    eps_bar:     jnp.ndarray,
    prestress: jnp.ndarray | None,
    toler_lin:   float,
    maxiter_lin:     int,
    n_devices:   int,
    delta0:      jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """``n_devices > 1`` body of solve_lippmann_schwinger: one ``shard_map``, fields kept sharded."""
    sg = jnp.zeros((3, 3, prod(n))) if prestress is None else prestress
    return _ls_sharded_jit(C_field, green_op, jnp.asarray(eps_bar), sg, delta0,
                           tuple(int(v) for v in n), float(toler_lin), int(maxiter_lin), n_devices)


# Jitted at module level: an eager shard_map of a fresh closure is retraced and
# recompiled on every call (~4 s at 100^2 on CPU, more than the solve itself).
@partial(jax.jit, static_argnames=("n", "toler_lin", "maxiter_lin", "n_devices"))
def _ls_sharded_jit(C_field, green_op, eps_bar, sg, delta0, n, toler_lin, maxiter_lin, n_devices):
    n_local = (n[0] // n_devices, n[1], n[2])

    def solve_local(C_local, op_local, sg_local, x0_local, eps_bar):
        Nv_local = prod(n_local)

        def fft_(x):
            return pfft3d_flat(x, n_local, "i")

        def ifft_(x):
            return pifft3d_flat(x, n_local, "i")

        def gamma0_local(x_local):
            return ifft_(op_local(fft_(x_local)))

        def A_op(v_flat):
            v = v_flat.reshape(3, 3, Nv_local)
            Cv = C_local.apply(v)
            return gamma0_local(Cv).reshape(-1)

        eps0_local = jnp.ones((3, 3, Nv_local)) * eps_bar[:, :, None]
        sigma0_local = C_local.apply(eps0_local)
        bb = -gamma0_local(sigma0_local - sg_local).reshape(-1)

        delta_flat, status = cg_solve_pmap(A_op, bb, x0_local.reshape(-1), toler_lin, maxiter_lin,
                                           axis_name="i")

        delta_local = delta_flat.reshape(3, 3, Nv_local)
        eps_local = eps0_local + delta_local
        sigma_local = C_local.apply(eps_local)
        return eps_local, sigma_local, delta_local, status

    return x_slab_shard_map(
        solve_local, n_devices,
        in_specs=(C_field.partition_spec(), green_op.partition_spec(), x_slab_spec(3),
                  x_slab_spec(3), P()),
        out_specs=(x_slab_spec(3), x_slab_spec(3), x_slab_spec(3), P()),
    )(C_field.shard(n_devices), green_op.shard(n_devices),
      shard_x_slabs(sg, n_devices), shard_x_slabs(delta0, n_devices), eps_bar)


def solve_lippmann_schwinger_dc(
    n:                 Tuple[int, ...],
    C_field:           StiffnessField | jnp.ndarray,
    green_op:          FrequencyOperator,
    eps_bar:           jnp.ndarray,
    control:           Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal: jnp.ndarray | None = None,
    toler_lin:         float = 1e-4,
    maxiter_lin:           int = 1000,
    n_devices:       int | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """
    Mixed BC in one CG solve via the DC-bin identity (Kabel et al 2016); see
    ``solve_mixed_bc_dc_identity``. A cross-check for the primary route,
    ``solve_lippmann_schwinger_mixed_bc``.
    """
    control = control if control is not None else _ZERO_CONTROL
    stress_goal = jnp.zeros((3, 3)) if stress_goal is None else stress_goal
    return solve_mixed_bc_dc_identity(
        n, C_field, green_op, control, eps_bar, stress_goal, toler_lin, maxiter_lin,
        n_devices=n_devices,
    )


def solve_lippmann_schwinger_mixed_bc(
    n:                 Tuple[int, ...],
    C_field:           StiffnessField | jnp.ndarray,
    green_op:          GreenOperatorBasic,
    control:           Tuple[Tuple[int, ...], ...],
    eps_bar_guess:     jnp.ndarray,
    stress_goal: jnp.ndarray,
    toler_lin:         float = 1e-4,
    maxiter_lin:           int = 1000,
    toler_outer:       float = 1e-6,
    maxiter_outer:     int = 50,
    C0:                jnp.ndarray | None = None,
    n_devices:       int | None = None,
    prestress:         jnp.ndarray | None = None,
    delta0:            jnp.ndarray | None = None,
    accel_outer:       bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus, int]:
    """
    Mixed strain/stress BC by outer correction of ``eps_bar`` (Michel et al 1999).

    Repeats ``solve_lippmann_schwinger`` and corrects the stress-controlled
    entries with ``M dx = sigma_goal - <sigma>``, where M is ``C0`` restricted
    to those entries. The step is undamped: a poor ``C0`` can diverge rather
    than converge slowly. All-zero ``control`` is a single plain solve.

    Parameters
    ----------
    n, C_field, green_op : as solve_lippmann_schwinger
    control              : (3, 3) 0/1 mask, 1 = stress-controlled
    eps_bar_guess        : (3, 3) start; strain-controlled entries stay fixed
    stress_goal    : (3, 3) target, stress-controlled entries only
    toler_lin, maxiter_lin   : inner CG tolerance and iteration cap
    toler_outer, maxiter_outer : outer relative tolerance and iteration cap
    accel_outer          : Anderson-accelerate the outer correction of the free strains
    C0                   : (3, 3, 3, 3) stiffness for M; default the
                           anisotropic voxel mean of C_field
    n_devices            : device cap for domain decomposition (None = all)
    prestress            : (3, 3, Nv) tau in sigma = C : eps - tau, e.g. C : eps*
                           of an eigenstrain (None = 0)

    Returns
    -------
    eps, sigma, delta : from the last inner solve
    eps_bar_out       : (3, 3) macroscopic strain, stress-controlled entries solved
    status            : SolveStatus; converged = inner CG and outer residual, CG
                        iterations summed over the outer corrections
    n_iter_outer      : outer iterations run
    """
    pairs = _active_pairs(control)

    # The inner solve's field stress goal is exactly the prestress: Gamma0(C : eps - tau) = 0.
    # Warm mode (delta0 given): every inner CG starts from the last fluctuation,
    # the caller's first, then the previous outer correction's. An outer step
    # moves eps_bar a little, and a cold CG repeats the whole solve for it
    # (cracked 288^2 SVE: 6 outer x 1000 it per staggered sweep).
    warm = delta0 is not None

    def inner(eps_bar, d0=None):
        eps, sigma, delta, status = solve_lippmann_schwinger(
            n, C_field, green_op, eps_bar, prestress=prestress, toler_lin=toler_lin,
            maxiter_lin=maxiter_lin, n_devices=n_devices, delta0=d0,
        )
        return eps, sigma if prestress is None else sigma - prestress, delta, status

    if not pairs:
        eps, sigma, delta, status = inner(eps_bar_guess, delta0)
        return eps, sigma, delta, eps_bar_guess, status, 1

    # The anisotropic voxel mean, not green_op's isotropized reference medium:
    # with that, this undamped step diverged (eps_bar ~1e21) on a carbon/epoxy RVE.
    C0_ref = as_stiffness(C_field).mean() if C0 is None else C0
    basis = jnp.eye(len(pairs), dtype=eps_bar_guess.dtype)
    M = jnp.stack(
        [sm2sv(jnp.einsum("ijkl,kl->ij", C0_ref, sv2sm(basis[k], pairs)), pairs)
         for k in range(len(pairs))],
        axis=1,
    )

    eps_bar = eps_bar_guess
    converged_outer = False
    cg_iterations = 0
    delta = delta0
    # The mean-stress residual is affine in the free strains (at most 5 unknowns),
    # so Anderson of that depth ends the linear ~0.8/iteration convergence of the
    # fixed reference step in about len(pairs) + 1 corrections.
    accel = AndersonAccelerator(depth=len(pairs) + 1, bounds=None) if accel_outer else None

    it = 0
    while True:
        it += 1
        eps, sigma, delta, status = inner(eps_bar, delta if warm else None)
        cg_iterations = cg_iterations + status.iterations
        sigma_mean = jnp.mean(sigma, axis=-1)
        resid = sm2sv(stress_goal - sigma_mean, pairs)
        # Relative to the current mean stress, not the target: a traction-free
        # target has norm 0, which would make the tolerance unreachable.
        scale = jnp.linalg.norm(sigma_mean) + 1e-30
        if float(jnp.linalg.norm(resid)) < toler_outer * float(scale):
            converged_outer = True
            break
        step = jnp.linalg.solve(M, resid)
        if accel is not None:
            # The unknowns as sv2sm writes them (eps_bar[i, j] itself): sm2sv is its
            # adjoint and doubles the shears, which would corrupt the history.
            x = np.asarray([eps_bar[i, j] for i, j in pairs], dtype=float)
            step = jnp.asarray(accel.step(x, x + np.asarray(step)) - x, dtype=eps_bar.dtype)
        eps_bar = eps_bar + sv2sm(step, pairs)
        if it >= maxiter_outer:
            break

    status = SolveStatus(jnp.logical_and(status.converged, converged_outer), cg_iterations, status.residual)
    return eps, sigma, delta, eps_bar, status, it


@final
class LippmannSchwingerSolver(EllipticSolver):
    """EllipticSolver for ``solve_lippmann_schwinger_mixed_bc``; all-zero
    ``control`` (default) is one plain ``solve_lippmann_schwinger``."""

    def __init__(
        self,
        n:             Tuple[int, ...],
        green_op:      GreenOperatorBasic,
        control:       Tuple[Tuple[int, ...], ...] | None = None,
        toler_lin:     float = 1e-4,
        maxiter_lin:       int = 1000,
        toler_outer:   float = 1e-6,
        maxiter_outer: int = 50,
        C0:            jnp.ndarray | None = None,
        n_devices:     int | None = None,
        accel_outer:   bool = False,
    ):
        self.accel_outer = accel_outer
        self.n = n
        self.green_op = green_op
        self.control = control if control is not None else _ZERO_CONTROL
        self.toler_lin = toler_lin
        self.maxiter = maxiter_lin
        self.toler_outer = toler_outer
        self.maxiter_outer = maxiter_outer
        self.C0 = C0
        self.n_devices = n_devices

    def solve(
        self,
        K_field:   StiffnessField | jnp.ndarray,
        grad_bar:  jnp.ndarray,
        flux_goal: jnp.ndarray | None = None,
        prestress: jnp.ndarray | None = None,
        warm:      Tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> EllipticSolution:
        """``prestress``: (3, 3, Nv) tau in sigma = C : eps - tau (None = 0).
        ``warm``: (delta, grad_bar) of an earlier solve of a nearby problem: the CG
        starts from delta, the stress-controlled entries of the mean from grad_bar."""
        sg = jnp.zeros((3, 3)) if flux_goal is None else flux_goal
        delta0 = None
        if warm is not None:
            delta0, bar0 = warm
            ctrl = jnp.asarray(self.control, dtype=bool)
            grad_bar = jnp.where(ctrl, bar0, grad_bar)
        eps, sigma, delta, eps_bar_out, status, _ = solve_lippmann_schwinger_mixed_bc(
            self.n, K_field, self.green_op, self.control, grad_bar, sg,
            toler_lin=self.toler_lin, maxiter_lin=self.maxiter,
            toler_outer=self.toler_outer, maxiter_outer=self.maxiter_outer, C0=self.C0,
            n_devices=self.n_devices, prestress=prestress, delta0=delta0,
            accel_outer=self.accel_outer,
        )
        return EllipticSolution(eps, sigma, delta, eps_bar_out, status)
