"""
Thin wiring layer for the mechanical (elasticity) problem: pick a
formulation, build C(x), pick a reference medium (lippmann_schwinger) or a
mixed-BC control mask (displacement), solve, return the fields.

Scope of this first pass, matching what's actually built on the operators/
and solvers/ stacks so far:
- Reference-medium averaging (lippmann_schwinger only) is a plain arithmetic
  mean of the materials' Lame parameters (matches what
  notebooks/mechanics/lin-elastic_strain.ipynb already does by hand). This is a
  placeholder for materialmodels/averaging.py's VoxelAveraging ABC, which
  doesn't exist yet either -- swap it in here once built, this function's
  signature shouldn't need to change.
- Builds a solver (LippmannSchwingerSolver or DisplacementBasedSolver, both
  ElasticitySolver) and calls .solve() -- not the plain solve_* functions --
  so the ABC actually gets exercised by its real callers.
- ``control`` (mixed macroscopic strain/stress BC) only has meaning for
  formulation="displacement" -- lippmann_schwinger's reference-medium
  approach can't do stress-controlled macroscopic directions, so a nonzero
  control there raises a clear error rather than silently ignoring it.
- One public entry point, ``solve_mechanics``: its ``stepping`` argument
  picks a single full-eps_bar solve or a load-stepped one (Abaqus-*STATIC
  style, via problems.incremental) -- it always returns list[IncrementResult]
  regardless of ``stepping``, so callers (including a jax.vmap/jax.jit'd
  one, see notebooks/mechanics/lin-elastic_strain_vmap.ipynb) have one consistent
  return shape and don't need to special-case "single" against the two
  load-stepped modes.

``solve_displacement_based_nonlinear`` (bottom of this file) is a second,
separate entry point: a Newton-outer/CG-inner driver for a nonlinear local
constitutive law (e.g. materialmodels.inelastic.plasticity_j2.J2Plasticity),
where the tangent depends on the unknown strain and can't be assembled once
up front the way solve_mechanics's C_field is. It lives here rather than in
solvers/ for the same reason problems.fracture's staggered loop does (see
that module's docstring): it's an iterative scheme built by repeatedly
calling solvers/ primitives (here, one linear CG solve per Newton
iteration), not itself a reusable numerical algorithm the way
solvers.krylov.cg.cg_solve is -- keeping it here keeps solvers/ to its usual
habit (operate on prepared arrays, no outer-loop control flow of its own).
Unlike solve_mechanics, it does NOT go through materialmodels.assembly
(the caller's own ``local_update`` callable already resolves materials/phase
into a per-voxel stress+tangent). It supports the same mixed strain/stress
``control``/``stress_goal`` convention as solve_displacement_based, ported
into the Newton loop: the macroscopic strain on stress-controlled
directions is its own Newton unknown (``eps_bar_free``), accumulated across
iterations separately from the fluctuation ``delta`` -- see
solve_displacement_based_nonlinear's own docstring for why that separation
matters.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from typing import Any, Callable, Tuple, cast
from math import prod

from jax import jit, lax
import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import assemble_C_field
from operators.fft_distributed import choose_device_count, distributed_fft_flat, distributed_ifft_flat
from operators.galerkin import build_galerkin_projector
from operators.green import build_freq_grid, build_reference_green_operator, nyquist_safe_xi
from operators.mandel import (
    MANDEL_IJ, MANDEL_OF, SQRT2, mandel_to_sym, mandel_to_tangent, sym_to_mandel, tangent_to_mandel,
)
from post.fields import compute_displacement, field_to_grid, to_voigt, von_mises
from problems.incremental import IncrementResult, solve_automatic, solve_fixed, solve_path
from solvers.elliptic.vector.displacement_based import DisplacementBasedSolver
from solvers.elliptic.vector.fourier_galerkin import FourierGalerkinSolver
from solvers.elliptic.vector.lippmann_schwinger import LippmannSchwingerMixedBCSolver, LippmannSchwingerSolver
from solvers.elliptic.vector.mixed_bc import (
    _ZERO_CONTROL, _active_pairs, macro_block_preconditioner, sv2sm as _sv2sm, sm2sv as _sm2sv,
)
from solvers.krylov.cg import cg_solve, cg_solve_best
from jax.scipy.sparse.linalg import gmres as _jax_gmres
from solvers.solution import ElasticitySolution
from utils.io.xdmf_writer import IncrementalWriter
from utils.monitor import get_monitor


def _solve_mechanics_step(
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    phase:       jnp.ndarray,
    materials:   list,
    eps_bar:     jnp.ndarray,
    formulation: str = "lippmann_schwinger",
    scheme:      str = "rotated",
    control:     Tuple[Tuple[int, ...], ...] = _ZERO_CONTROL,
    stress_goal: jnp.ndarray | None = None,
    toler_lin:   float = 1e-6,
    maxiter:     int = 1000,
    n_devices: int | None = None,
) -> ElasticitySolution:
    """
    One mechanical equilibrium solve at a fixed macroscopic strain (no
    load-stepping) -- the per-increment building block solve_mechanics
    closes over as its ``solve_fn``. See solve_mechanics's docstring for
    all parameters.
    """
    control_nonzero = any(any(row) for row in control)

    # n=n opts assemble_C_field into building C_field directly as x-slabs
    # when n_devices resolves to >1, instead of materializing the full
    # (3,3,3,3,Nv) tensor on one device first -- this project's single
    # largest per-voxel array, and what OOMs first on a large grid
    # regardless of formulation (see assemble_C_field's own docstring and
    # benchmark/benchmark_3/elastic_solve.py's investigation). Every
    # formulation below resolves the identical device count from this same
    # (n, n_devices) pair via its own choose_device_count call, so this
    # stays in lockstep with whichever solver consumes C_field next.
    C_field = assemble_C_field(materials, phase, n=n, n_devices=n_devices)

    if formulation == "lippmann_schwinger":
        # Reference medium + Green's operator: see module docstring for why
        # this isn't materialmodels/averaging.py yet. n_devices=n_devices
        # shards green_op.G's own construction the same way C_field's is
        # above -- an equally large (3,3,3,3,Nv) tensor that OOMed on its
        # own once C_field no longer did (benchmark_3's weave grids).
        green_op = build_reference_green_operator(n, L, materials, scheme=scheme, n_devices=n_devices)

        # Every branch here ultimately calls operators.projection.Gamma0Operator
        # for its FFT-heavy inner apply, which auto-decomposes across
        # jax.local_device_count() devices on its own -- n_devices only
        # caps that auto-detection, it doesn't opt in/out of a separate
        # formulation; on a single-device machine (n_devices=None, the
        # default) this is the exact original single-device solve.
        if control_nonzero:
            solver = LippmannSchwingerMixedBCSolver(
                n, green_op, control, toler_lin, maxiter, n_devices=n_devices,
            )
            return solver.solve(C_field, eps_bar, stress_goal)
        else:
            # stress_goal here (if given) is in LippmannSchwingerMixedBCSolver's
            # macroscopic (3,3) convention, NOT the plain LippmannSchwingerSolver's
            # unrelated per-voxel (3,3,Nv) one -- forwarding it unconditionally
            # would either silently mean something different or (differing shape)
            # crash inside solve_lippmann_schwinger's broadcasting. With no active
            # stress-controlled direction there's nothing for it to apply to
            # anyway, so it's correctly ignored here, matching
            # problems.fracture._staggered_loop's equivalent dispatch.
            solver = LippmannSchwingerSolver(n, green_op, toler_lin, maxiter, n_devices=n_devices)
            return solver.solve(C_field, eps_bar)
    elif formulation == "displacement":
        xi_flat = build_freq_grid(n, L)
        solver = DisplacementBasedSolver(n, xi_flat, control, toler_lin, maxiter, n_devices=n_devices)
        return solver.solve(C_field, eps_bar, stress_goal)
    elif formulation == "fourier_galerkin":
        galerkin_op = build_galerkin_projector(n, L, scheme=scheme, n_devices=n_devices)

        solver = FourierGalerkinSolver(n, galerkin_op, control, toler_lin, maxiter, n_devices=n_devices)
        return solver.solve(C_field, eps_bar, stress_goal)
    else:
        raise ValueError(
            f"unknown formulation {formulation!r}, expected 'lippmann_schwinger', "
            f"'displacement', or 'fourier_galerkin'"
        )


def solve_mechanics(
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    phase:       jnp.ndarray,
    materials:   list,
    eps_bar:     jnp.ndarray,
    stepping:    str = "single",
    formulation: str = "lippmann_schwinger",
    scheme:      str = "rotated",
    control:     Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal: jnp.ndarray | None = None,
    toler_lin:   float = 1e-6,
    maxiter:     int = 1000,
    n_devices: int | None = None,
    dt:          float | None = None,
    dt_init:     float = 0.1,
    dt_min:      float = 1e-4,
    dt_max:      float = 0.5,
    factor_inc:  float = 1.5,
    factor_dec:  float = 0.5,
    max_cutbacks: int = 5,
    max_steps:   int = 1000,
    writer:       IncrementalWriter | None = None,
    orientation:  jnp.ndarray | None = None,
    on_increment: Callable[[IncrementResult, float], None] | None = None,
) -> list[IncrementResult]:
    """
    Solve the mechanical equilibrium problem on a phase-labelled periodic
    voxel grid under a prescribed macroscopic strain (and, for
    formulation="displacement", optionally mixed strain/stress control),
    optionally load-stepped up to eps_bar (Abaqus-*STATIC style).

    Parameters
    ----------
    n, L        : grid shape and physical domain size
    phase       : (Nv,) int      phase index per voxel (0-based)
    materials   : list           each implements .elastic_stiffness_tensor(), .lam, .mu
                  (see materialmodels.elastic.isotropic.LinearElasticIsotropic)
    eps_bar     : (3, 3)         macroscopic strain at t=1 (the full load);
                  entries where ``control == 1`` are ignored (solved for
                  instead)
    stepping    : "single"    -- one solve at the full eps_bar (default).
                  "fixed"     -- equal load-fraction increments of size ``dt``
                                 (problems.incremental.solve_fixed).
                  "automatic" -- adaptive load-fraction step, grown on
                                 convergence, cut back and retried on
                                 non-convergence (problems.incremental.
                                 solve_automatic; dt_init/_min/_max,
                                 factor_inc/_dec, max_cutbacks, max_steps all
                                 forwarded to it).
    formulation : "lippmann_schwinger" (reference-medium; mixed BC via an
                  outer iterative correction, Michel et al 1999, see
                  solvers.elliptic.vector.lippmann_schwinger.
                  solve_lippmann_schwinger_mixed_bc and notes/controll.md),
                  "displacement" (true heterogeneous tangent, supports mixed
                  BC via a bordered CG system), or "fourier_galerkin"
                  (Vondrejc et al 2014 -- no reference medium, supports mixed
                  BC via the DC-bin identity scheme, Lucarini & Segurado
                  2019a; see operators.galerkin.GalerkinProjector and
                  solvers.elliptic.vector.mixed_bc)
    scheme      : "standard" (GreenOperatorBasic / GalerkinProjector, standard) or
                  "rotated" (GreenOperatorWillot / GalerkinProjector, rotated)
                  -- used by formulation="lippmann_schwinger" and "fourier_galerkin"
    control     : (3, 3) 0/1 mask, 1 = stress-controlled, 0 = strain-controlled.
                  None (default) = pure strain BC (all zero). Supported by
                  all three formulations.
    stress_goal : formulation-specific -- see ElasticitySolver.solve's
                  docstring. lippmann_schwinger (control all-zero only):
                  (3, 3, Nv) per-voxel target stress field or None (zero).
                  Otherwise (any formulation with nonzero ``control``,
                  displacement, fourier_galerkin): (3, 3) macroscopic target
                  stress, used only on ``control``-marked entries.
    toler_lin, maxiter : CG tolerance / iteration cap
    n_devices : caps the device count every formulation auto-detects for
                  domain-decomposing its FFT calls -- "lippmann_schwinger"
                  (any control) and "fourier_galerkin" via
                  operators.projection.Gamma0Operator, "displacement" via
                  operators.fft_distributed.distributed_fft_flat (see
                  solvers.elliptic.vector.displacement_based). None
                  (default) uses whatever jax.local_device_count() reports;
                  on a single-device machine (the common case) this is a
                  no-op, the exact original single-device solve for every
                  formulation.
    dt, dt_init, dt_min, dt_max, factor_inc, factor_dec, max_cutbacks, max_steps :
                  load-stepping controls, forwarded to solve_fixed/
                  solve_automatic -- see problems.incremental. ``dt`` is
                  required for stepping="fixed"; the rest are only used by
                  stepping="automatic".
    writer        : if given, gets one write_increment(step, fields, time=t)
                  call per *accepted* increment (never for a failed cutback
                  attempt -- see problems.incremental's on_increment docs) --
                  strain/stress/von_mises/displacement, plus phase (and
                  orientation, if given). This is the only part of this
                  function that knows about XDMF/HDF5 output; the caller
                  still owns opening/closing the writer (its file path is a
                  script/config concern, not this problem-wiring layer's).
    orientation   : (3, Nv) float, only used for the ``writer`` output
                  (constant across increments); pass None to omit it from
                  the fields.
    on_increment  : an additional, caller-supplied callback
                  ``(result, write_time) -> None`` invoked once per accepted
                  increment (after the writer, if any) -- e.g. a print/log
                  callback, so progress is reported live as each increment
                  converges rather than only after the whole solve returns.
                  ``write_time`` is the wall-clock seconds spent in this
                  function's own post-processing + write_increment call (0.0
                  if ``writer`` is None) -- kept separate from
                  ``result.wall_time`` (which is the solve alone, measured
                  in problems.incremental) so a caller can tell solve cost
                  and write cost apart instead of only seeing their sum.

    Returns
    -------
    list[IncrementResult] -- always a list, even for stepping="single" (one
    element, t=1.0), so callers have one consistent return shape regardless
    of the stepping choice. Each element's ``.solution`` is an
    ElasticitySolution; its ``.eps_bar`` is None unless
    formulation="displacement", in which case it's the macroscopic strain
    with any stress-controlled entries filled in.
    """
    control = control if control is not None else _ZERO_CONTROL

    def solve_fn(t: float) -> ElasticitySolution:
        return _solve_mechanics_step(
            n, L, phase, materials, t * eps_bar,
            formulation=formulation, scheme=scheme, control=control,
            stress_goal=stress_goal, toler_lin=toler_lin, maxiter=maxiter,
            n_devices=n_devices,
        )

    def _on_increment(result: IncrementResult) -> None:
        write_time = 0.0
        if writer is not None:
            with get_monitor().stage("write") as st_write:
                sol = cast(ElasticitySolution, result.solution)
                eps_grid   = field_to_grid(sol.eps, n)
                sigma_grid = field_to_grid(sol.sigma, n)
                sigma_vm   = von_mises(sigma_grid)
                # sol.eps_bar (displacement formulation only) is the *solved*
                # macroscopic strain -- stress-controlled entries filled in with
                # their actual result, e.g. Poisson contraction under a free
                # lateral surface. The prescribed eps_bar has zeros there instead,
                # so falling back to it would silently drop that contraction from
                # the displacement field's macroscopic part (sol.eps itself is
                # unaffected -- the solver embeds the true mean directly in its
                # DC frequency mode, so stress/modulus are correct either way).
                eps_bar_u  = sol.eps_bar if sol.eps_bar is not None else result.t * eps_bar
                u_grid     = compute_displacement(sol.eps, eps_bar_u, n, L)
                fields = {
                    "phase":        np.asarray(phase).reshape(n).astype(np.float32),
                    "strain":       to_voigt(eps_grid).astype(np.float64),
                    "stress":       to_voigt(sigma_grid).astype(np.float64),
                    "von_mises":    sigma_vm.astype(np.float64),
                    "displacement": u_grid.astype(np.float64),
                }
                if orientation is not None:
                    fields["orientation"] = np.asarray(orientation).T.reshape(*n, 3).astype(np.float64)
                writer.write_increment(result.step, fields, time=result.t)
            write_time = st_write.elapsed
        if on_increment is not None:
            on_increment(result, write_time)

    if stepping == "single":
        return solve_path(solve_fn, [1.0], on_increment=_on_increment)
    elif stepping == "fixed":
        if dt is None:
            raise ValueError("stepping='fixed' requires dt")
        return solve_fixed(solve_fn, dt, on_increment=_on_increment)
    elif stepping == "automatic":
        return solve_automatic(
            solve_fn, dt_init=dt_init, dt_min=dt_min, dt_max=dt_max,
            factor_inc=factor_inc, factor_dec=factor_dec,
            max_cutbacks=max_cutbacks, max_steps=max_steps,
            on_increment=_on_increment,
        )
    else:
        raise ValueError(
            f"unknown stepping {stepping!r}, expected 'single', 'fixed', or 'automatic'"
        )


_LINEAR_SOLVERS = ("cg", "cg_best", "gmres")
_MATVECS = ("fourier", "lean", "full")
_DEFAULT_MATVEC = "fourier"  # on a single device; several devices always use "full"


class NewtonKernels:
    """
    The compiled pieces of solve_displacement_based_nonlinear, built ONCE by
    ``build_newton_kernels`` and reused across calls.

    ``jax.jit`` caches per function object. The three jitted functions here
    close over ``local_update`` and the static configuration only; everything
    that changes between calls (strain, state, the extra ``local_args`` such
    as a damage field, the frequency grid, tolerances) is an argument. A
    caller that solves many times with the same constitutive callable --
    load stepping, or the staggered sweeps of problems.fracture -- therefore
    compiles once, where building them inside the solve (as it used to) traced
    and compiled afresh on every call: at 24^3 with a Drucker-Prager matrix
    that was 3.5 s of every staggered sweep, 44 % of its time, and 22 s (83 %)
    with a tabulated + exponential hardening law (FINDINGS.md F20).

    ``matvec`` is how the operator and preconditioner of the correction are
    evaluated ("fourier", "lean" or "full", see build_newton_kernels). The
    tangent that ``residual`` returns is in the form ``correction`` takes --
    (6, 6, Nv) Mandel for "fourier" and "lean", (3, 3, 3, 3, Nv) for "full" --
    and is meant to be handed from the one to the other, nothing else.

    ``linear_system`` is always the pair on the REAL packed unknown
    (displacement fluctuation, macroscopic strain). With matvec="fourier" the
    correction does not iterate on that pair but on ``spectral_system``'s,
    the same two maps on the unknown in Fourier space; ``to_spectral`` and
    ``from_spectral`` take a packed vector there and back. All three are None
    for the other two settings.
    """

    __slots__ = ("local_update", "config", "zero_mean", "residual", "correction",
                 "linear_system", "matvec", "spectral_system", "to_spectral", "from_spectral")

    def __init__(self, local_update, config, zero_mean, residual, correction, linear_system,
                 matvec="full", spectral_system=None, to_spectral=None, from_spectral=None):
        self.local_update = local_update
        self.config = config
        self.zero_mean = zero_mean
        self.residual = residual
        self.correction = correction
        self.linear_system = linear_system     # not jitted: (C_tan, iq, C0) -> (A_op, M)
        self.matvec = matvec
        self.spectral_system = spectral_system  # not jitted: (C_tan, iq, C0) -> (A_hat, M_hat)
        self.to_spectral = to_spectral
        self.from_spectral = from_spectral

    def check(self, local_update, config) -> None:
        """Raise if these kernels were built for a different problem than the
        call that is about to use them."""
        if local_update is not self.local_update:
            raise ValueError(
                "kernels were built for a different local_update callable than "
                "the one passed to this solve")
        if config != self.config:
            names = ("n", "control", "maxiter_lin", "n_devices", "linear_solver")
            diff = [f"{k}: built with {a!r}, called with {b!r}"
                    for k, a, b in zip(names, self.config, config) if a != b]
            raise ValueError("kernels do not match this solve -- " + "; ".join(diff))


def _kernel_config(n, control, maxiter_lin, n_devices, linear_solver):
    return (tuple(int(v) for v in n), tuple(tuple(int(c) for c in row) for row in control),
            int(maxiter_lin), n_devices, linear_solver)


def build_newton_kernels(
    n:             Tuple[int, ...],
    local_update:  Callable[..., Tuple[jnp.ndarray, jnp.ndarray, Any]],
    control:       Tuple[Tuple[int, ...], ...] | None = None,
    maxiter_lin:   int = 1000,
    n_devices:     int | None = None,
    linear_solver: str = "cg",
    matvec:        str | None = None,
) -> NewtonKernels:
    """
    Compile the residual evaluation and the linearized correction of
    solve_displacement_based_nonlinear for one constitutive callable, grid and
    boundary-condition mask. Pass the result as that function's ``kernels``
    to reuse it across calls; see NewtonKernels for what that saves.

    ``local_update(eps_field, state, *local_args)`` must be a PURE function of
    its arguments: whatever it closes over is baked into the compiled code at
    the first call. Anything that changes from call to call (a damage field)
    has to come in through ``local_args``.

    Parameters are solve_displacement_based_nonlinear's own; they must match
    the call the kernels are used in (checked there). The one exception:

    matvec : "fourier", "lean", "full" or None -- how the operator and the
             preconditioner of the Newton correction are evaluated; they are
             the same linear maps either way
             (test/test_problems_mechanics_lean_matvec.py: equal to
             round-off), so this is a cost setting, not a model one.
             "full": complex FFTs of the whole spectrum, strain and stress as
             (3, 3) fields, the tangent as (3, 3, 3, 3, Nv). "lean": real FFTs
             (half spectrum), strain and stress as 6 Mandel components, the
             tangent as (6, 6, Nv). "fourier": as "lean", and the Krylov
             solver iterates on the Fourier coefficients of the displacement
             instead of the field, which leaves 12 of lean's 24 transforms per
             iteration (see spectral_system below). "lean" and "fourier" need
             a single device, since the slab-decomposed FFT is
             complex-to-complex. None (default): _DEFAULT_MATVEC on one
             device, "full" on several. The Krylov solver itself is the same
             in all three.
    """
    if linear_solver not in _LINEAR_SOLVERS:
        raise ValueError(
            f"linear_solver must be one of {_LINEAR_SOLVERS}, got {linear_solver!r}")
    if matvec is not None and matvec not in _MATVECS:
        raise ValueError(f"matvec must be one of {_MATVECS} or None, got {matvec!r}")
    control = control if control is not None else _ZERO_CONTROL
    config = _kernel_config(n, control, maxiter_lin, n_devices, linear_solver)
    n = config[0]
    Nv = prod(n)
    pairs = _active_pairs(control)
    single_device = choose_device_count(n, n_devices) == 1
    if matvec is None:
        matvec = _DEFAULT_MATVEC if single_device else "full"
    elif matvec != "full" and not single_device:
        raise ValueError(f"matvec={matvec!r} needs a single device: the slab-decomposed FFT "
                         "has no real-to-complex transform")
    fourier = matvec == "fourier"
    lean = matvec in ("lean", "fourier")     # real FFTs, Mandel tangent: both

    def fft_(x):
        return distributed_fft_flat(x, n, n_devices=n_devices)

    def ifft_(x):
        return distributed_ifft_flat(x, n, n_devices=n_devices)

    # Real transforms of the lean matvec. The spectrum of a real field is
    # Hermitian, so the half with k_z >= 0 holds all of it: rfftn returns
    # that half, (.., n0, n1, n2 // 2 + 1), and irfftn takes it back. Every
    # symbol applied in between (i xi, K0^-1) is the same array as in the
    # full path, cut to that half, zero frequency and Nyquist planes included.
    n2h = n[2] // 2 + 1

    def rfft_(x):
        return jnp.fft.rfftn(x.reshape(x.shape[:-1] + n), axes=(-3, -2, -1))

    def irfft_(x_hat):
        return jnp.fft.irfftn(x_hat, s=n, axes=(-3, -2, -1)).reshape(x_hat.shape[:-3] + (Nv,))

    def half(symbol):
        return symbol.reshape(symbol.shape[:-1] + n)[..., :n2h]

    # matvec="fourier": the displacement block of the Krylov unknown is not
    # the field du but y = S * rfftn(du), stored as a REAL vector
    # [Re y, Im y, sv]. S = sqrt(w / Nv), with w the number of coefficients of
    # the full spectrum that a coefficient of the half spectrum stands for: 1
    # on the planes k_z = 0 and (even n_z) k_z = n_z / 2, which are their own
    # mirror images, 2 on every other. With that scaling the map T: du -> y
    # is an isometry (Parseval): the plain dot product of two such vectors IS
    # the dot product of the two fields, and its adjoint is its inverse,
    # T^T y = irfftn(y / S). So T A T^T and T M T^T are symmetric where A and
    # M are, a Krylov solver that knows nothing of any of this takes the same
    # steps on them as on A and M, and its stopping test compares the same
    # two norms.
    w_half = np.full(n2h, 2.0)
    w_half[0] = 1.0
    if n[2] % 2 == 0:
        w_half[-1] = 1.0
    S_h   = jnp.asarray(np.sqrt(w_half / Nv))     # (n2h,): broadcasts over (.., n0, n1, n2h)
    S_inv = jnp.asarray(np.sqrt(Nv / w_half))
    shape_h = (3, n[0], n[1], n2h)
    n_h = 3 * n[0] * n[1] * n2h

    def unpack_h(y):
        return y[:n_h].reshape(shape_h), y[n_h:2 * n_h].reshape(shape_h), y[2 * n_h:]

    def pack_h(re, im, sv):
        return jnp.concatenate([re.reshape(-1), im.reshape(-1), sv])

    def to_spectral(x_flat):
        du, sv = unpack(x_flat)
        y = rfft_(du) * S_h
        return pack_h(jnp.real(y), jnp.imag(y), sv)

    def from_spectral(y_flat):
        re, im, sv = unpack_h(y_flat)
        return pack(irfft_(lax.complex(re, im) * S_inv), sv)

    # ── mixed-BC bookkeeping, same convention as solve_displacement_based
    #    (shared implementation, see solvers.elliptic.vector.mixed_bc) --
    #    pairs=() (pure strain) makes every one of these a no-op.
    sv2sm = partial(_sv2sm, pairs=pairs)
    sm2sv = partial(_sm2sv, pairs=pairs)

    def unpack(x_flat):
        du = x_flat[: 3 * Nv].reshape(3, Nv)
        sv = x_flat[3 * Nv:]
        return du, sv

    def pack(du, sv):
        return jnp.concatenate([du.reshape(-1), sv])

    def strain_from_correction(dU, iq):
        """Pure-fluctuation strain from a displacement-like unknown -- zero
        mean (DC bin) unconditionally. Used to extract delta's own update
        from a Newton correction's du block: the macroscopic-strain update
        (mixed BC) is carried entirely by eps_bar_free instead (see
        strain_from_u below), so this stays exactly as before regardless of
        whether control is active -- delta's zero-mean invariant is
        untouched by turning mixed BC on."""
        dU_hat   = fft_(dU)
        grad_hat = jnp.einsum("im,jm->ijm", dU_hat, iq)
        eps_hat  = 0.5 * (grad_hat + jnp.transpose(grad_hat, (1, 0, 2)))
        eps_hat  = eps_hat.at[:, :, 0].set(0.0)
        return ifft_(eps_hat)

    def strain_from_u(du, deps_bar_free, iq):
        """Like strain_from_correction, but embeds deps_bar_free into the DC
        bin instead of zeroing it -- used only inside a Newton iteration's
        own linearized CG sub-solve, where the fluctuation and macroscopic
        corrections are coupled through the same tangent and must be solved
        for jointly. Reduces to strain_from_correction exactly when
        deps_bar_free is zero (in particular whenever pairs=())."""
        du_hat   = fft_(du)
        grad_hat = jnp.einsum("im,jm->ijm", du_hat, iq)
        eps_hat  = 0.5 * (grad_hat + jnp.transpose(grad_hat, (1, 0, 2)))
        eps_hat  = eps_hat.at[:, :, 0].set(Nv * deps_bar_free.astype(eps_hat.dtype))
        return ifft_(eps_hat)

    # Every nested jax.pmap call inside fft_/ifft_ (n_devices > 1) needs to be
    # reached through tracers from an enclosing jax.jit, not concrete,
    # already-device-committed arrays -- true of every OTHER distributed
    # solver in this project (solve_displacement_based, solve_thermal_conduction,
    # solve_damage_helmholtz_cg(_het), all @jax.jit-wrapped as a whole), but the
    # Newton loop needs real Python control flow (its toler_nr early exit) and
    # so can't be jit-compiled as one piece. Pushing jit down to the FFT-heavy
    # per-iteration pieces -- the residual evaluation and the CG correction --
    # gives pmap the trace boundary it needs without touching the outer loop's
    # control flow. Reproduces and fixes a real 2-GPU failure: a bare eager
    # jax.pmap call here raises "Sharding passed to jit does not match the
    # sharding on the respective arg" against JAX's default multi-device mesh,
    # since the array flowing into it is already committed to a (replicated)
    # sharding rather than an abstract jit tracer pmap can shard itself.
    @jit
    def zero_mean(eps_field):
        eps_hat = fft_(eps_field)
        eps_hat = eps_hat.at[:, :, 0].set(0.0)
        return ifft_(eps_hat)

    @jit
    def residual(eps_k, state, local_args, iq, stress_goal):
        sigma_k, C_tan_k, new_state = local_update(eps_k, state, *local_args)
        sigma_hat      = fft_(sigma_k)
        residual_div   = ifft_(jnp.einsum("ijm,jm->im", sigma_hat, iq))   # div(sigma), (3, Nv) -- want 0
        sigma_sum      = jnp.real(sigma_hat[:, :, 0])                     # DC bin = sum over voxels
        residual_extra = sm2sv(sigma_sum) - Nv * sm2sv(stress_goal)       # want 0
        resid_norm = jnp.sqrt(jnp.sum(residual_div ** 2) + jnp.sum(residual_extra ** 2))
        ref_norm   = jnp.linalg.norm(sigma_k) + 1e-30
        if lean:
            # The tangent leaves this function only to go into ``correction``:
            # hand it over as the (6, 6, Nv) array the lean operator contracts
            # with, so the (3, 3, 3, 3, Nv) one does not outlive this call
            # (36 instead of 81 numbers per voxel held during the CG solve).
            C_tan_k = tangent_to_mandel(C_tan_k)
        return sigma_k, C_tan_k, new_state, residual_div, residual_extra, resid_norm, ref_norm

    def linear_system(C_tan_k, iq, C0):
        """(A_op, M): the bordered operator of one Newton correction and its
        preconditioner, as functions of the packed unknown. A_op is negative
        semidefinite, M positive definite -- test_problems_mechanics_nonlinear
        checks exactly that on these two. C_tan_k is the tangent as
        (3, 3, 3, 3, Nv), or with matvec="lean" also as (6, 6, Nv) Mandel
        (what ``residual`` returns then)."""
        if lean:
            C66 = C_tan_k if C_tan_k.ndim == 3 else tangent_to_mandel(C_tan_k)
            return lean_system(C66, iq, C0)

        def A_op(x_flat):
            du, sv      = unpack(x_flat)
            eps_trial   = strain_from_u(du, sv2sm(sv), iq)
            sigma_trial = jnp.einsum("ijklm,klm->ijm", C_tan_k, eps_trial)
            sigma_hat   = fft_(sigma_trial)
            div_flat    = ifft_(jnp.einsum("ijm,jm->im", sigma_hat, iq))
            # Negated, exactly as solve_displacement_based's A_op does it --
            # the minus is what makes the bordered operator SYMMETRIC, not a
            # convention that can be re-derived per solver. div is -B^H
            # (the symmetric-gradient's adjoint, up to sign), so the du row's
            # coupling to sv is -B^H C S while the sv row's coupling to du is
            # +/- S^H C B; only the negated form is that block's transpose.
            # Unnegated, the operator is asymmetric (2e-1 relative on a 4^3
            # test grid, against 2e-16 negated) and its symmetric part gains
            # one positive eigenvalue per stress-controlled pair, i.e. turns
            # indefinite -- both of the assumptions cg_solve rests on. The
            # SOLUTION is unaffected either way (negating a row together with
            # its RHS entry is an identity, see bb in correction), so this is
            # purely about whether CG can find it: unnegated, check 6's load ramp
            # diverges outright at toler_lin=1e-8 (sigma33 -> -4.8e3 after 50
            # Newton iterations) and only finishes at 1e-6/300; negated, the
            # same ramp converges at 1e-8 in 6 Newton iterations.
            extra_out   = -sm2sv(jnp.real(sigma_hat[:, :, 0]))
            return pack(div_flat, extra_out)

        C0_ref  = jnp.mean(C_tan_k, axis=-1) if C0 is None else C0
        K0_hat  = jnp.einsum("jm,ijkl,lm->ikm", iq.imag, C0_ref, iq.imag)
        null_pt = jnp.all(iq.imag == 0.0, axis=0)
        K0_hat  = jnp.where(null_pt[None, None, :], jnp.eye(3)[:, :, None], K0_hat)
        K0_inv  = jnp.moveaxis(jnp.linalg.inv(jnp.moveaxis(K0_hat, -1, 0)), 0, -1)

        # "extra" block preconditioner: self-coupling of the macroscopic-
        # strain unknowns at the reference medium. A_op is negative
        # semidefinite on both blocks (it is -E^H C E) and the displacement
        # block of M is +K0^-1, so this block must be POSITIVE as well:
        # preconditioned CG on (A, M) is CG on an SPD system only for a
        # positive definite M. See macro_block_preconditioner -- until
        # 2026-11-12 this block had A_op's own (negative) sign, which made M
        # indefinite and cost CG a factor 2.5-3 in iterations.
        if pairs:
            P_extra = macro_block_preconditioner(C0_ref, pairs, Nv, C0_ref.dtype)

        def M(x_flat):
            du, sv = unpack(x_flat)
            r_hat  = fft_(du)
            z_hat  = jnp.einsum("ikm,km->im", K0_inv, r_hat)
            z_du   = ifft_(z_hat)
            z_sv   = jnp.linalg.solve(P_extra, sv) if pairs else sv
            return pack(z_du, z_sv)

        return A_op, M

    def lean_system(C66, iq, C0):
        """linear_system's (A_op, M) for matvec="lean": the same two linear
        maps of the same packed real unknown, evaluated with real FFTs on 6
        Mandel components. Line by line the counterpart of the full path above,
        whose comments (the sign of A_op, the sign of P_extra) apply unchanged.

        Per application of A_op: rfft of 3 + irfft of 6 + rfft of 6 + irfft of
        3 real fields, against fft of 3 + ifft of 9 + fft of 9 + ifft of 3
        complex ones."""
        iq_h, K0_inv, P_extra = half_symbols(C66, iq, C0)
        iq_s = iq_h * (1.0 / SQRT2)           # i xi_j with the Mandel weight of a shear component

        def A_op(x_flat):
            du, sv = unpack(x_flat)
            u_hat  = rfft_(du)
            # sym. gradient: eps_ii = u_i (i xi_i); sqrt2 eps_ij = (u_i (i xi_j) + u_j (i xi_i)) / sqrt2
            e6_hat = jnp.stack([u_hat[i] * iq_h[i] if i == j else
                                u_hat[i] * iq_s[j] + u_hat[j] * iq_s[i]
                                for i, j in MANDEL_IJ])
            e6_hat = e6_hat.at[:, 0, 0, 0].set(Nv * sym_to_mandel(sv2sm(sv)).astype(e6_hat.dtype))
            s6_hat = rfft_(jnp.einsum("abm,bm->am", C66, irfft_(e6_hat)))
            # div: sum_j sigma_ij (i xi_j), sigma_ij = s6 / sqrt2 off the diagonal
            div_hat = jnp.stack([
                sum(s6_hat[MANDEL_OF[i][j]] * (iq_h[j] if i == j else iq_s[j]) for j in range(3))
                for i in range(3)])
            extra_out = -sm2sv(mandel_to_sym(jnp.real(s6_hat[:, 0, 0, 0])))
            return pack(irfft_(div_hat), extra_out)

        def M(x_flat):
            du, sv = unpack(x_flat)
            z_du   = irfft_(jnp.einsum("ikxyz,kxyz->ixyz", K0_inv, rfft_(du)))
            z_sv   = jnp.linalg.solve(P_extra, sv) if pairs else sv
            return pack(z_du, z_sv)

        return A_op, M

    def half_symbols(C66, iq, C0):
        """What the lean and the fourier system share, on the half spectrum:
        i xi (3, n0, n1, n2h), the inverse acoustic tensor of the reference
        medium K0^-1 (3, 3, n0, n1, n2h) with the identity at the modes where
        xi vanishes, and the macroscopic block P_extra of the preconditioner
        (None without stress-controlled components)."""
        iq_h    = half(iq)
        C0_ref  = mandel_to_tangent(jnp.mean(C66, axis=-1)) if C0 is None else C0
        q       = iq_h.imag
        K0_hat  = jnp.einsum("jxyz,ijkl,lxyz->ikxyz", q, C0_ref, q)
        null_pt = jnp.all(q == 0.0, axis=0)
        K0_hat  = jnp.where(null_pt[None, None], jnp.eye(3)[:, :, None, None, None], K0_hat)
        K0_inv  = jnp.moveaxis(jnp.linalg.inv(jnp.moveaxis(K0_hat, (0, 1), (-2, -1))), (-2, -1), (0, 1))
        P_extra = macro_block_preconditioner(C0_ref, pairs, Nv, C0_ref.dtype) if pairs else None
        return iq_h, K0_inv, P_extra

    def strain6_hat(re, im, gq):
        """Mandel strain spectrum (real part, imaginary part) of a displacement
        spectrum re + i im: eps_ii = u_i (i q_i), sqrt2 eps_ij = (u_i (i q_j)
        + u_j (i q_i)) / sqrt2, with the real symbol q = gq. Multiplying by
        i q swaps the parts: Re = -q Im(u), Im = q Re(u)."""
        gs = gq * (1.0 / SQRT2)
        e_re = jnp.stack([-(gq[i] * im[i]) if i == j else -(gs[j] * im[i] + gs[i] * im[j])
                          for i, j in MANDEL_IJ])
        e_im = jnp.stack([gq[i] * re[i] if i == j else gs[j] * re[i] + gs[i] * re[j]
                          for i, j in MANDEL_IJ])
        return e_re, e_im

    def spectral_system(C_tan_k, iq, C0):
        """(A_hat, M_hat) for matvec="fourier": T A T^T and T M T^T of the
        lean pair (A, M), on the real vector [Re y, Im y, sv] (see the comment
        at S_h above). The two transforms of the displacement that open and
        close A, and both of M, cancel against T^T and T:

            A_hat: strain spectrum from y -> irfft of 6 -> C : eps -> rfft of 6
                   -> divergence spectrum                    (12 transforms)
            M_hat: K0^-1 y, coefficient by coefficient        (none)

        The scaling S is folded into the two symbols. Both maps take
        Hermitian-consistent spectra to such spectra, so the iteration never
        leaves the image of T. A component outside it (the planes k_z = 0 and
        n_z / 2 hold twice the numbers a real field needs) can only arise as
        round-off; irfftn ignores it, so it never reaches the strain."""
        C66 = C_tan_k if C_tan_k.ndim == 3 else tangent_to_mandel(C_tan_k)
        iq_h, K0_inv, P_extra = half_symbols(C66, iq, C0)
        q    = iq_h.imag
        gq   = q * S_inv                       # gradient symbol, un-scaling y
        dq   = q * S_h                         # divergence symbol, scaling the result
        dq_s = dq * (1.0 / SQRT2)

        def A_hat(y_flat):
            re, im, sv   = unpack_h(y_flat)
            e_re, e_im   = strain6_hat(re, im, gq)
            e_re         = e_re.at[:, 0, 0, 0].set(Nv * sym_to_mandel(sv2sm(sv)))
            s6_hat       = rfft_(jnp.einsum("abm,bm->am", C66, irfft_(lax.complex(e_re, e_im))))
            s_re, s_im   = jnp.real(s6_hat), jnp.imag(s6_hat)
            # div: sum_j sigma_ij (i q_j); again Re = -q Im, Im = q Re
            sym = lambda i, j: (dq[j] if i == j else dq_s[j])
            div_re = jnp.stack([-sum(s_im[MANDEL_OF[i][j]] * sym(i, j) for j in range(3)) for i in range(3)])
            div_im = jnp.stack([sum(s_re[MANDEL_OF[i][j]] * sym(i, j) for j in range(3)) for i in range(3)])
            extra_out = -sm2sv(mandel_to_sym(s_re[:, 0, 0, 0]))
            return pack_h(div_re, div_im, extra_out)

        def M_hat(y_flat):
            re, im, sv = unpack_h(y_flat)
            z_re = jnp.einsum("ikxyz,kxyz->ixyz", K0_inv, re)
            z_im = jnp.einsum("ikxyz,kxyz->ixyz", K0_inv, im)
            z_sv = jnp.linalg.solve(P_extra, sv) if pairs else sv
            return pack_h(z_re, z_im, z_sv)

        return A_hat, M_hat

    @jit
    def correction(C_tan_k, residual_div, residual_extra, iq, C0, toler_lin):
        # The extra block enters as +residual_extra, not -: A_op's extra row
        # is negated (see linear_system), so its RHS is negated with it, which
        # leaves the equation it encodes -- mean(sigma_k + C_tan : deps) =
        # stress_goal -- exactly as it was.
        if fourier:
            # The same system, seen through T (see S_h): right-hand side
            # T b, unknown T x. Everything below this branch is unchanged.
            y_b  = rfft_(-residual_div) * S_h
            bb   = pack_h(jnp.real(y_b), jnp.imag(y_b), residual_extra)
            A_op, M = spectral_system(C_tan_k, iq, C0)
        else:
            bb = pack((-residual_div).reshape(-1), residual_extra)
            A_op, M = linear_system(C_tan_k, iq, C0)

        x0 = jnp.zeros_like(bb)
        if linear_solver == "gmres":
            # Left preconditioning done HERE, not via gmres(M=...): JAX's
            # restart loop compares the PRECONDITIONED residual ||M r|| with
            # tol * ||b|| (UNpreconditioned), mixing units. On a 0.1 mm cell
            # ||M b|| = 8e-4 < 1e-7 * ||b|| = 1.5e-2, so it returned x0 = 0
            # without a single iteration. With M folded into the operator and
            # the right-hand side, every norm it compares is the same one.
            restart = 50
            x_flat, _ = _jax_gmres(lambda x: M(A_op(x)), M(bb), x0, tol=toler_lin,
                                   restart=restart,
                                   maxiter=max(1, -(-maxiter_lin // restart)),
                                   solve_method="batched")
            cg_converged = None
        else:
            # "cg_best": the smallest-residual iterate when the cap is hit,
            # instead of the last one (solvers.krylov.cg.cg_solve_best).
            solve = cg_solve_best if linear_solver == "cg_best" else cg_solve
            x_flat, cg_converged = solve(A_op, bb, x0, toler_lin, maxiter_lin, M=M)
        # The relative residual CG actually reached -- a miss at 2e-7 and a
        # miss at 1e-1 both read "not converged" otherwise, and CG stopped at
        # its iteration cap can return relres > 1, a correction worse than
        # none. One extra matvec per Newton iteration.
        cg_relres = (jnp.linalg.norm(bb - A_op(x_flat))
                     / (jnp.linalg.norm(bb) + 1e-30))
        if cg_converged is None:             # gmres reports no usable flag
            cg_converged = cg_relres <= toler_lin

        # du_sol's symmetric gradient IS delta's own update
        # (strain_from_correction), same as A_op's own eps_trial above; sv_sol
        # is the macroscopic-strain correction, applied by the caller via
        # sv2sm (that part has no FFT in it, safe to stay outside the trace).
        if fourier:
            # The strain of the solution straight from its spectrum, mean
            # zeroed as strain_from_correction does.
            re, im, sv_sol = unpack_h(x_flat)
            e_re, e_im = strain6_hat(re, im, half(iq).imag * S_inv)
            e6_hat = lax.complex(e_re, e_im).at[:, 0, 0, 0].set(0.0)
            delta_update = mandel_to_sym(irfft_(e6_hat))
        else:
            du_sol, sv_sol = unpack(x_flat)
            delta_update = strain_from_correction(du_sol, iq)
        return delta_update, sv_sol, cg_converged, cg_relres

    return NewtonKernels(local_update, config, zero_mean, residual, correction, linear_system,
                         matvec=matvec,
                         spectral_system=spectral_system if fourier else None,
                         to_spectral=to_spectral if fourier else None,
                         from_spectral=from_spectral if fourier else None)


def solve_displacement_based_nonlinear(
    n:                 Tuple[int, ...],
    xi_flat:           jnp.ndarray,
    eps_bar:           jnp.ndarray,
    local_update:      Callable[[jnp.ndarray, Any], Tuple[jnp.ndarray, jnp.ndarray, Any]],
    state_init:        Any,
    toler_lin:         float = 1e-6,
    maxiter_lin:       int = 1000,
    toler_nr:          float = 1e-8,
    maxiter_nr:        int = 50,
    C0:                jnp.ndarray | None = None,
    delta_init:        jnp.ndarray | None = None,
    control:           Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:       jnp.ndarray | None = None,
    eps_bar_free_init: jnp.ndarray | None = None,
    n_devices:       int | None = None,
    line_search:       int = 0,
    return_residual:   bool = False,
    linear_solver:     str = "cg",
    local_args:        Tuple = (),
    kernels:           NewtonKernels | None = None,
    state_on_failure:  str = "initial",
):
    """
    Newton-outer / CG-inner solve for a nonlinear local constitutive law:
    div(sigma(eps)) = 0 on a periodic voxel grid, prescribed macroscopic
    strain ``eps_bar``, optionally with mixed strain/stress macroscopic BC
    via ``control``/``stress_goal`` (same convention as
    solve_displacement_based); ``control`` omitted or all-zero (default) is
    pure strain BC.

    Same FFT-based grad/div machinery as solve_displacement_based (frequency
    grid, Nyquist-safe xi, strain-from-fluctuation via the DC-bin trick),
    reused directly rather than re-derived, to avoid a second, possibly
    inconsistent implementation of the same operator. The difference is what
    drives each linear CG solve: solve_displacement_based solves once
    against a FIXED C_field; this solves repeatedly, at each outer (Newton)
    iteration evaluating the actual nonlinear stress and its tangent at the
    CURRENT trial strain via ``local_update``, using CG only for the
    *linearized correction* -- true Newton, not a fixed-point/secant scheme.
    Mixed BC folds in the same way solve_displacement_based's bordered
    system does: the CG unknown at each Newton iteration is
    ``pack(du, sv)`` (fluctuation correction, macroscopic-stress-controlled
    strain correction), solved jointly against the current tangent.

    ``local_update(eps_field, state) -> (sigma_field, C_tan_field, new_state)``
    is any per-voxel nonlinear stress/tangent/state map, already
    vmapped/materials-resolved by the caller (e.g. a per-phase combination of
    materialmodels.inelastic.plasticity_j2.J2Plasticity.stress_and_tangent_field
    for a plastic phase and a plain einsum against a constant elastic C for
    others -- see notebooks/mechanics/in-elastic_J2.ipynb, section 4). ``state`` is
    caller-defined; this driver only carries it from iteration to iteration.

    Parameters
    ----------
    n            : grid shape (nx, ny, nz)
    xi_flat      : (3, Nv)  angular-frequency grid (operators.green.build_freq_grid)
    eps_bar      : (3, 3)   prescribed macroscopic strain; entries where
                   ``control == 1`` are ignored (solved for instead)
    local_update : eps_field (3,3,Nv), state -> (sigma_field (3,3,Nv),
                   C_tan_field (3,3,3,3,Nv), new_state)
    state_init   : initial per-voxel state (caller-defined; e.g. (eps_p, alpha)
                   from the end of the previous load increment)
    toler_lin, maxiter_lin : CG tolerance/cap for each Newton iteration's
                   linearized correction
    toler_nr, maxiter_nr   : Newton relative-residual tolerance and iteration cap
    delta_init   : (3,3,Nv) or None -- initial strain-fluctuation guess (i.e.
                   eps - eps_bar broadcast). None starts from zero fluctuation
                   (a uniform-strain guess) -- fine for a single, isolated
                   solve, but a genuinely bad starting point once far enough
                   into load-stepping that the true fluctuation field is
                   large (e.g. deep in a plastic regime): Newton then needs
                   many more iterations, or fails to converge in maxiter_nr,
                   purely from a poor initial guess, not a solver defect.
                   Load-stepping callers should warm-start each step with the
                   PREVIOUS step's converged full strain field minus this
                   step's new eps_bar broadcast -- see
                   notebooks/mechanics/in-elastic_J2.ipynb, section 4, for the pattern.
                   Projected to zero mean internally regardless of what's
                   passed in (see below) -- the macroscopic strain is always
                   carried by eps0 + eps_bar_free, never by delta.
    C0           : (3,3,3,3) or None -- fixed reference stiffness for the CG
                   preconditioner; None re-derives it from the CURRENT tangent
                   field every Newton iteration (voxel-mean of C_tan), matching
                   solve_displacement_based's default. Passing a fixed elastic
                   C0 avoids rebuilding/inverting the preconditioner each
                   iteration -- standard practice for FFT-based Newton-Krylov
                   plasticity, not yet benchmarked either way in this project.
    control      : (3, 3) 0/1 mask, 1 = stress-controlled, 0 = strain-controlled.
                   None (default) = pure strain BC (all zero), reproducing
                   this function's original behavior exactly -- every
                   pack/unpack/sv helper below degenerates to a no-op when
                   there are no active (i, j) pairs, so this is a strict
                   superset of the pure-strain code, not a separate path.
    stress_goal  : (3, 3) macroscopic target stress; only entries where
                   ``control == 1`` are used. None = zeros.
    eps_bar_free_init : (3, 3) or None -- initial guess for the macroscopic
                   strain correction on stress-controlled directions (i.e.
                   the ``sv``/``deps_bar_free`` unknown, accumulated across
                   Newton iterations the same way ``delta`` accumulates its
                   own correction -- see below). None starts from zero.
                   Warm-starting this across load steps is the mixed-BC
                   analogue of ``delta_init`` (e.g. the previous, smaller
                   load level's converged lateral contraction is a much
                   better starting guess than 0 for the next level).
    n_devices  : caps the device count every FFT call in this driver
                   auto-detects for domain decomposition (see
                   operators.fft_distributed.distributed_fft_flat, same
                   mechanism solve_displacement_based uses) -- None
                   (default) uses whatever jax.local_device_count() reports;
                   on a single-device machine this is a no-op, the exact
                   original single-device solve. ``local_update`` itself
                   needs no changes either way -- it's already a per-voxel
                   map with no cross-voxel reduction.
    line_search  : int -- max step halvings of a backtracking line search on
                   the residual norm; 0 (default) takes every full Newton
                   step, i.e. this function's original behavior exactly.
    return_residual : bool -- also return the relative residual of the
                   returned strain as a sixth value (default False keeps the
                   five-value return every existing caller unpacks).
    linear_solver : "cg" (default), "cg_best" or "gmres" -- the Krylov method
                   for each Newton correction. "cg_best" is CG that returns its
                   smallest-residual iterate when it stops at maxiter_lin
                   unconverged (solvers.krylov.cg.cg_solve_best); identical to
                   "cg" whenever CG converges. CG assumes a symmetric positive definite
                   tangent. A phase-field Drucker-Prager tangent is neither once
                   a crack forms: non-associated flow (a_g != a_f) makes every
                   plastic voxel ~7% asymmetric, and a cracked voxel under
                   compression is asymmetric AND indefinite even for associated
                   flow. CG can then return a correction with relative residual
                   > 1 -- worse than none. GMRES (restart 50, ~maxiter_lin
                   iterations in total) cannot; ~1.8x the cost per Newton
                   iteration. No gain on the uni cells; on the bi cell loaded
                   out of plane it got Newton to 1-8x toler_nr at the crack's
                   snap-through where CG stayed at 10-300x, and that increment
                   was accepted. See sim/sim/13_small_rve (not in git) and
                   FINDINGS.md. NOTE (2026-11-12): all of that was measured
                   with the mixed-BC preconditioner still indefinite
                   (macro_block_preconditioner); with it fixed, CG is as fast
                   on this tangent as on its symmetric part, and relres > 1
                   means CG stopped at maxiter_lin far from converged, not
                   that the tangent defeated it. Raise maxiter_lin first.
    local_args   : tuple of extra arguments handed to ``local_update`` after
                   ``(eps_field, state)``, e.g. the damage field a staggered
                   fracture sweep holds fixed. They are traced arguments of
                   the compiled residual, so changing their VALUES between
                   calls costs no recompilation -- which closing over them in
                   a fresh ``local_update`` per call does.
    kernels      : NewtonKernels from ``build_newton_kernels`` for this
                   ``local_update``, grid, ``control``, ``maxiter_lin``,
                   ``n_devices`` and ``linear_solver`` (checked), to reuse the
                   compiled residual and correction across calls. None
                   (default) builds them for this call alone, i.e. compiles on
                   every call; fine for a single solve, wasteful in a loop.
    state_on_failure : what ``state`` is when the solve did NOT converge.
                   "initial" (default): ``state_init``, so a caller that
                   ignores the flag resumes from a consistent state. "trial":
                   the state return-mapped from ``state_init`` at the returned
                   strain -- what a caller needs that goes on to use that
                   strain anyway (problems.fracture's driving force).

    Returns
    -------
    eps       : (3, 3, Nv)
    sigma     : (3, 3, Nv)  stress at ``eps``, return-mapped from ``state_init``
    state     : final per-voxel state (see ``state_on_failure``)
    converged : bool -- True if the residual of the returned strain is below
                toler_nr; that includes the strain produced by the last of
                the maxiter_nr corrections
    n_iter    : int  -- Newton iterations actually run
    residual  : float, only with ``return_residual`` -- relative residual of
                the returned strain

    The resolved macroscopic strain (only meaningful when ``control`` has
    active entries) is recoverable as ``jnp.mean(eps, axis=-1)`` -- not
    returned separately, to keep this function's return signature identical
    for every existing pure-strain caller.
    """
    if linear_solver not in _LINEAR_SOLVERS:
        raise ValueError(
            f"linear_solver must be one of {_LINEAR_SOLVERS}, got {linear_solver!r}")
    if state_on_failure not in ("initial", "trial"):
        raise ValueError(
            f"state_on_failure must be 'initial' or 'trial', got {state_on_failure!r}")
    control = control if control is not None else _ZERO_CONTROL
    if kernels is None:
        kernels = build_newton_kernels(n, local_update, control=control, maxiter_lin=maxiter_lin,
                                       n_devices=n_devices, linear_solver=linear_solver)
    else:
        kernels.check(local_update,
                      _kernel_config(n, control, maxiter_lin, n_devices, linear_solver))
    n = kernels.config[0]
    Nv = prod(n)
    iq = 1j * nyquist_safe_xi(xi_flat, n)  # (3, Nv)

    pairs = _active_pairs(control)
    sv2sm = partial(_sv2sm, pairs=pairs)
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)
    stress_goal = jnp.zeros((3, 3), dtype=eps_bar.dtype) if stress_goal is None else stress_goal
    local_args = tuple(local_args)

    eps0  = jnp.ones((3, 3, Nv)) * (eps_bar * (1.0 - control_arr))[:, :, None]
    delta = jnp.zeros((3, 3, Nv)) if delta_init is None else delta_init
    eps_bar_free = jnp.zeros((3, 3), dtype=eps_bar.dtype) if eps_bar_free_init is None else eps_bar_free_init
    # The macroscopic strain is carried entirely by eps0 (strain-controlled
    # directions) + eps_bar_free (stress-controlled directions, solved for);
    # delta must be a zero-mean fluctuation on top of that, or the true
    # average strain silently drifts away from eps_bar. Newton's own
    # corrections are always zero-mean by construction (strain_from_correction
    # zeros the DC bin), but a caller-supplied delta_init has no such
    # guarantee -- e.g. a naive load-stepping warm start using the previous
    # step's full field minus THIS step's new baseline has a nonzero mean
    # whenever eps_bar changed, and in the worst case that alone can satisfy
    # div(sigma)=0 trivially (e.g. at eps=0) well short of the actual target
    # strain, reporting false convergence. Project unconditionally rather
    # than trusting the caller to have gotten this right.
    delta = kernels.zero_mean(delta)

    def evaluate(delta, eps_bar_free):
        """Strain of the current iterate, and its stress, tangent, state and
        residual. The state argument is ALWAYS state_init: see the comment at
        the update below."""
        eps_k = eps0 + jnp.ones((3, 3, Nv)) * eps_bar_free[:, :, None] + delta
        return eps_k, kernels.residual(eps_k, state_init, local_args, iq, stress_goal)

    converged = False
    n_iter = 0
    mon = get_monitor()
    for n_iter in range(1, maxiter_nr + 1):
        # One monitored stage per iteration (shown at log level "newton"):
        # residual and CG outcome, timed. Both float(resid) and bool(cg) force
        # the iteration's result to the host, so the time is this iteration's.
        with mon.stage("newton", n_iter) as it:
            eps_k, (sigma_k, C_tan_k, new_state, residual_div, residual_extra,
                    resid_norm_j, ref_norm_j) = evaluate(delta, eps_bar_free)

            resid_norm = float(resid_norm_j)
            ref_norm   = float(ref_norm_j)
            it.note(f"res={resid_norm / ref_norm:.3e}")
            if resid_norm / ref_norm < toler_nr:
                converged = True
                break

            delta_update, sv_sol, cg_converged, cg_relres = kernels.correction(
                C_tan_k, residual_div, residual_extra, iq, C0, toler_lin)
            it.note(("cg=ok" if bool(cg_converged) else "cg=NOT converged")
                    + f"  cg_res={float(cg_relres):.1e}")

            d_ebf = sv2sm(sv_sol)
            step = 1.0
            if line_search:
                # Backtracking on the residual norm. The full step is tried first
                # and kept whenever it reduces the residual at all, so a Newton
                # iteration that already converges is untouched; otherwise the
                # step is halved up to ``line_search`` times and the trial with
                # the smallest residual is taken (never a larger residual than
                # the full step's). Each trial costs one local update and one
                # divergence, against up to maxiter_lin CG matvecs for the step.
                best = (float("inf"), 1.0)
                for _ in range(int(line_search) + 1):
                    r_try = float(evaluate(delta + step * delta_update,
                                           eps_bar_free + step * d_ebf)[1][5])
                    if r_try < best[0]:
                        best = (r_try, step)
                    if r_try < resid_norm:
                        break
                    step *= 0.5
                step = best[1]
                if step != 1.0:
                    it.note(f"step={step:g}")

            delta = delta + step * delta_update
            eps_bar_free = eps_bar_free + step * d_ebf
            # The state every iterate is return-mapped FROM is deliberately not
            # advanced here. It is the state at the last CONVERGED load
            # increment, and a return mapping is defined relative to exactly
            # that -- it must stay frozen for every Newton iteration of this
            # increment, with only ``delta``/``eps_bar_free`` (the unknowns)
            # moving. Advancing it per iteration instead makes each iteration's
            # return start from the previous iterate's already-updated plastic
            # strain, so plastic flow ratchets up once per iteration and sigma
            # drifts under Newton's feet. Hardening masks it -- the drift
            # self-limits as sigma_y grows, so the residual still falls, just to
            # a stalled ~1e-7 floor instead of ~1e-10, at a fixed ~10 iterations
            # per step regardless of the load. Push the load far enough (a
            # confined DP matrix past eps_11 ~ 0.03) and it stops being masked:
            # Newton descends about five iterations, turns around and diverges
            # geometrically to a garbage fixed point, with the inner CG
            # reporting success throughout and the step size making no
            # difference. Verified on a 152^3 tangled-fibre RVE -- freezing
            # state here took that step from divergence to convergence in 8
            # iterations, and cut every earlier step from ~10 to ~6 (see
            # test/test_problems_mechanics_nonlinear.py, check 4).
    else:
        # maxiter_nr corrections taken without the residual test passing. The
        # strain the LAST correction produced has not been evaluated yet: do
        # it now. That gives the stress, state and residual of the strain
        # actually returned, and it is a convergence test like any other -- a
        # solve whose final correction lands below toler_nr is converged, not
        # failed (it used to be reported failed, and its sweep repeated).
        eps_k, (sigma_k, _, new_state, _, _, resid_norm_j, ref_norm_j) = evaluate(
            delta, eps_bar_free)
        resid_norm = float(resid_norm_j)
        ref_norm   = float(ref_norm_j)
        converged  = bool(resid_norm / ref_norm < toler_nr)

    # eps_k / sigma_k / new_state are one consistent evaluation at the returned
    # strain -- on convergence the very one whose residual passed the test, so
    # nothing is recomputed here. A failed solve hands back state_init unless
    # the caller asked for the trial state: a caller that ignores the flag then
    # resumes from a consistent state rather than a half-converged iterate's.
    state = new_state if (converged or state_on_failure == "trial") else state_init
    if return_residual:
        # Relative residual of the RETURNED strain, same measure as the
        # convergence test above -- for a failed solve, how far it got.
        return eps_k, sigma_k, state, converged, n_iter, resid_norm / ref_norm
    return eps_k, sigma_k, state, converged, n_iter
