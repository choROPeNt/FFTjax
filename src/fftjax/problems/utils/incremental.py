"""
Abaqus-*STATIC-style load stepping around a per-increment solve: fixed
(equal increments), automatic (grown on convergence, cut back and retried
otherwise) or a prescribed path (any order, e.g. load/unload/reload).

``solve_fn(t)`` returns any object with a ``.converged`` (a ``Solution``);
``t`` is the load parameter the caller's closure scales its load by.

Observers
---------
Everything that happens per accepted increment besides solving -- writing
fields, collecting stats -- is an *observer*: a callable ``f(result)`` or an
object with ``on_increment(result)``, called in order inside the
increment's monitor stage. An observer with an ``observer_stage`` attribute
runs as a timed child stage of that kind (``IncrementalWriter``: "write").
Built-in: ``utils.io.xdmf_writer.IncrementalWriter`` (the solution's
``fields()``) and ``utils.io.stats.StatsTable`` (per-increment rows).

Progress is not an observer: every accepted increment of every problem is
reported to the active monitor (``Monitor.report_increment``, before the
observers, so their notes follow). A ``Monitor`` passed in ``observers`` is
only activated for the run, unless it already is.

``IncrementResult.wall_time`` is the solve time from the monitor's "solve"
stages (all attempts of the increment), the one clock every report uses.

``.converged`` is read by attribute, not ``getattr(sol, "converged", True)``:
the getattr default path is ~30x slower on a JAX-pytree NamedTuple. Under
jit/vmap it is a tracer with no host value: "single" stepping (``solve_path``)
then runs without a verdict, fixed/automatic stepping raise.
"""

from __future__ import annotations

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Generic, Iterator, Protocol, Sequence, TypeVar, runtime_checkable

import jax
from jax.core import Tracer

from jax.errors import ConcretizationTypeError

from fftjax.utils.monitor import Monitor, format_status, get_monitor


@runtime_checkable
class _Boolable(Protocol):
    def __bool__(self) -> bool: ...


@runtime_checkable
class Solution(Protocol):
    """What ``solve_fn(t)`` returns. A read-only property, so an Array-typed
    NamedTuple field matches structurally."""
    @property
    def converged(self) -> _Boolable: ...


S = TypeVar("S", bound=Solution)


# A generic dataclass, not a NamedTuple (generic only from Python 3.11); a
# pytree like one, so results still leave jit/vmap.
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class IncrementResult(Generic[S]):
    step:      int       # increment number, from first_step (default 1)
    t:         float     # load parameter reached (solve_path: the path value)
    dt:        float     # this increment's size (solve_path: signed)
    solution:  S         # what solve_fn(t) returned
    wall_time: float     # solve seconds, all attempts of this increment


Observer = Callable[[IncrementResult], None] | Any


def _kept(result: IncrementResult) -> IncrementResult:
    """
    ``result`` with its solution copied to host memory, for the returned list.

    Every increment's fields stay referenced until the run returns; on the GPU
    that ran a 4 GB card out of memory at increment 173 of a 256^2 fracture run
    (~20 MB of eps/sigma/d/H per increment). Observers still see the device
    arrays. Left alone under jit/vmap, where the leaves are tracers.
    """
    if any(isinstance(x, Tracer) for x in jax.tree_util.tree_leaves(result)):
        return result
    return jax.device_get(result)


@contextmanager
def _run(observers: Sequence[Observer]) -> Iterator[Monitor]:
    """The run's monitor: the first ``Monitor`` among ``observers``, activated
    unless already active, else the active one."""
    mon = next((o for o in observers if isinstance(o, Monitor)), None)
    if mon is None or get_monitor() is mon:
        yield get_monitor()
    else:
        with mon:
            yield mon


def _accept(mon: Monitor, observers: Sequence[Observer], result: IncrementResult,
            converged: bool | None) -> None:
    """Report an accepted increment to the monitor (unless traced), then run the observers."""
    if converged is not None:
        mon.report_increment(result)
    for obs in observers:
        if isinstance(obs, Monitor):
            continue
        hook = getattr(obs, "on_increment", obs)
        kind = getattr(obs, "observer_stage", None)
        if kind is None:
            hook(result)
        else:
            with mon.stage(kind):
                hook(result)


def _solve_attempt(mon: Monitor, solve_fn: Callable[[float], S], t: float, dt: float,
                   attempt: int) -> tuple[S, bool | None, float]:
    """One ``solve_fn`` call as a "solve" stage; ``bool(sol.converged)`` forces
    the result to the host, so the stage time is the solve's. ``converged`` is
    None when traced (jit/vmap)."""
    with mon.stage("solve", attempt, start=f"t={t:.5f}  dt={dt:.5f}") as st:
        sol = solve_fn(t)
        try:
            converged = bool(sol.converged)
        except ConcretizationTypeError:
            converged = None
        if mon.enabled("solve"):
            get_statuses = getattr(sol, "statuses", None)
            statuses = get_statuses() if converged is not None and get_statuses is not None else {}
            st.note("  ".join(format_status(k, v) for k, v in statuses.items())
                    or f"converged={converged}")
    return sol, converged, st.elapsed


def _require_concrete(converged: bool | None, stepping: str) -> bool:
    if converged is None:
        raise TypeError(f"{stepping} stepping needs a concrete .converged; "
                        "under jit/vmap use stepping='single'")
    return converged


def solve_fixed(
    solve_fn:  Callable[[float], S],
    dt_step:   float,
    observers: Sequence[Observer] = (),
) -> list[IncrementResult[S]]:
    """
    ``round(1/dt_step)`` equal increments from 0 to 1 (dt_step=0.3 gives 3 steps of
    1/3). Raises RuntimeError on the first non-converged increment.
    """
    if not (0.0 < dt_step <= 1.0):
        raise ValueError(f"dt_step must be in (0, 1], got {dt_step}")

    n_steps = max(1, round(1.0 / dt_step))
    dt_actual = 1.0 / n_steps
    results = []
    with _run(observers) as mon:
        for step in range(1, n_steps + 1):
            t = step * dt_actual
            with mon.stage("increment", step):
                sol, converged, wall_time = _solve_attempt(mon, solve_fn, t, dt_actual, 1)
                if not _require_concrete(converged, "fixed"):
                    raise RuntimeError(f"Increment {step}/{n_steps} (t={t:.4f}) did not converge")
                result = IncrementResult(step, t, dt_actual, sol, wall_time)
                results.append(_kept(result))
                _accept(mon, observers, result, converged)
    return results


def solve_path(
    solve_fn:   Callable[[float], S],
    path:       Sequence[float],
    observers:  Sequence[Observer] = (),
    first_step: int = 1,
) -> list[IncrementResult[S]]:
    """
    One increment per entry of ``path``, in order, with ``t`` the path value
    (any sign, may reverse) and ``dt`` the signed change from the previous
    entry (from 0). No cutback: the path is prescribed.

    A non-converged increment ends the path without raising; it is returned
    last and observed too (it is the diagnostic), so read
    ``results[-1].solution.converged``.
    """
    if len(path) == 0:
        raise ValueError("path is empty")

    results = []
    t_prev = 0.0
    with _run(observers) as mon:
        for step, t in enumerate(path, start=first_step):
            t = float(t)
            with mon.stage("increment", step):
                sol, converged, wall_time = _solve_attempt(mon, solve_fn, t, t - t_prev, 1)
                result = IncrementResult(step, t, t - t_prev, sol, wall_time)
                results.append(_kept(result))
                _accept(mon, observers, result, converged)
            if converged is False:
                break
            t_prev = t
    return results


def solve_automatic(
    solve_fn:     Callable[[float], S],
    dt_init:      float = 0.1,
    dt_min:       float = 1e-4,
    dt_max:       float = 0.5,
    factor_inc:   float = 1.5,
    factor_dec:   float = 0.5,
    max_cutbacks: int   = 5,
    max_steps:    int   = 1000,
    observers:    Sequence[Observer] = (),
    t_start:      float = 0.0,
    first_step:   int   = 1,
) -> list[IncrementResult[S]]:
    """
    Adaptive step from ``t_start`` to 1: grown by ``factor_inc`` after a
    converged increment (capped at ``dt_max``), cut by ``factor_dec`` and
    retried up to ``max_cutbacks`` times otherwise (floored at ``dt_min``; a
    failure at the floor is not retried).
    Only accepted increments are observed. Raises RuntimeError when the
    cutbacks or ``max_steps`` (increments taken in this call) run out.

    A restart from written increment k passes ``t_start`` = its t and
    ``first_step`` = k + 1, with solve_fn already holding its state; to
    resume the original step sequence exactly, also ``dt_init =
    min(dt_k * factor_inc, dt_max)``.
    """
    if not (0.0 <= t_start < 1.0):
        raise ValueError(f"t_start must be in [0, 1), got {t_start}")
    if not (0.0 < dt_min <= dt_init <= dt_max):
        raise ValueError(
            f"require 0 < dt_min <= dt_init <= dt_max, got {dt_min}, {dt_init}, {dt_max}"
        )

    results = []
    t, dt, step = float(t_start), dt_init, first_step - 1
    with _run(observers) as mon:
        while t < 1.0:
            if step - first_step + 1 >= max_steps:
                raise RuntimeError(f"Exceeded max_steps={max_steps} before reaching t=1 (t={t:.4f})")
            step += 1
            dt = min(dt, dt_max, 1.0 - t)

            with mon.stage("increment", step):
                converged = False
                wall_time = 0.0
                attempt = 0
                while True:
                    t_trial = t + dt
                    sol, converged, elapsed = _solve_attempt(mon, solve_fn, t_trial, dt, attempt + 1)
                    wall_time += elapsed
                    if _require_concrete(converged, "automatic"):
                        break
                    dt_failed, dt = dt, max(dt * factor_dec, dt_min)
                    # A retry at the floor is the same solve again (solve_fn restarts
                    # from the accepted state): it cannot converge either.
                    at_floor = dt_failed <= dt_min
                    # At the default level: otherwise a run of cutbacks reads
                    # as one very slow increment.
                    mon.log("increment", f"cutback: t={t_trial:.5f} not converged, "
                                         + ("dt at the floor" if at_floor else
                                            f"retrying dt {dt_failed:.5f} -> {dt:.5f}"
                                            if attempt < max_cutbacks else "no cutbacks left"))
                    if at_floor or attempt >= max_cutbacks:
                        break
                    attempt += 1

                if not converged:
                    raise RuntimeError(
                        f"Increment {step} did not converge after {attempt} cutbacks "
                        f"at t={t:.4f} (dt floored at {dt_min})"
                    )

                t = t_trial
                result = IncrementResult(step, t, dt, sol, wall_time)
                results.append(_kept(result))
                _accept(mon, observers, result, converged)
            dt = min(dt * factor_inc, dt_max)

    return results


def solve_stepping(
    solve_fn:  Callable[[float], S],
    stepping:  str,
    observers: Sequence[Observer] = (),
    *,
    dt_step:   float | None = None,
    **automatic,
) -> list[IncrementResult[S]]:
    """
    Dispatch on ``stepping``: "single" (one increment at t = 1), "fixed"
    (``solve_fixed`` with ``dt_step``) or "automatic" (``solve_automatic`` with
    the ``automatic`` keywords) -- the problems' shared ``stepping`` argument.
    """
    if stepping == "single":
        return solve_path(solve_fn, [1.0], observers)
    if stepping == "fixed":
        if dt_step is None:
            raise ValueError("stepping='fixed' requires dt_step")
        return solve_fixed(solve_fn, dt_step, observers)
    if stepping == "automatic":
        return solve_automatic(solve_fn, observers=observers, **automatic)
    raise ValueError(f"unknown stepping {stepping!r}, expected 'single', 'fixed', or 'automatic'")
