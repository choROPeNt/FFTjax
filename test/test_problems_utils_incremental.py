"""
problems/utils/incremental.py: prescribed-path and fixed load stepping. Pure
bookkeeping with a stub solve_fn, no solve.

1. One solve_fn call per path entry, in order, including a reversing path.
2. step counts from first_step, t is the path value, dt the signed change.
3. A non-converged entry ends the path, is returned last, and observers see it.
4. An empty path is rejected.
5. Observers run in order; an ``observer_stage`` one runs as a child stage; a
   Monitor observer is active during the run and prints its increment line.
6. Under jax.jit a traced .converged is fine for "single" stepping; fixed and
   automatic stepping raise a TypeError.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import io
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import pytest

from fftjax.problems.utils.incremental import solve_automatic, solve_fixed, solve_path, solve_stepping
from fftjax.utils.monitor import Monitor, get_monitor


class _Sol(NamedTuple):
    t:         float
    converged: bool


def _stub(fail_at=None):
    calls = []

    def solve_fn(t):
        calls.append(t)
        return _Sol(t=t, converged=(fail_at is None or len(calls) != fail_at))
    return solve_fn, calls


path = [0.0, 0.01, 0.02, 0.0, -0.02, 0.01]


def test_one_call_per_entry():
    solve_fn, calls = _stub()
    seen = []
    results = solve_path(solve_fn, path, observers=[seen.append])
    assert calls == path
    assert seen == results


def test_step_t_dt_bookkeeping():
    results = solve_path(_stub()[0], path)
    assert [r.step for r in results] == list(range(1, len(path) + 1))
    assert [r.t for r in results] == path
    expected_dt = [b - a for a, b in zip([0.0] + path[:-1], path)]
    assert all(abs(r.dt - d) < 1e-15 for r, d in zip(results, expected_dt))
    assert all(r.solution.t == r.t for r in results)
    # first_step=0 numbers the reference entry step 0 (solve_inelastic's virgin state)
    assert [r.step for r in solve_path(_stub()[0], path, first_step=0)] == list(range(len(path)))


def test_failed_entry_ends_path():
    solve_fn, calls = _stub(fail_at=4)
    seen = []
    results = solve_path(solve_fn, path, observers=[seen.append])
    assert calls == path[:4]
    assert len(results) == 4 and seen == results
    assert not results[-1].solution.converged and all(r.solution.converged for r in results[:-1])


def test_empty_path_rejected():
    with pytest.raises(ValueError):
        solve_path(_stub()[0], [])


def test_observers():
    order = []

    class _Recorder:
        observer_stage = "write"

        def on_increment(self, r):
            order.append(("recorder", r.step))

    stream = io.StringIO()
    mon = Monitor(level="increment", stream=stream)
    active = []

    def solve_fn(t):
        active.append(get_monitor() is mon)
        return _Sol(t=t, converged=True)

    results = solve_fixed(solve_fn, 0.5, [lambda r: order.append(("fn", r.step)), _Recorder(), mon])
    assert order == [("fn", 1), ("recorder", 1), ("fn", 2), ("recorder", 2)]
    assert all(active), "a Monitor observer must be the active monitor during the run"
    assert get_monitor() is not mon, "and deactivated afterwards"
    out = stream.getvalue()
    assert out.startswith("Started:") and "write=" in out and "converged=True" in out, out
    assert "bound method" not in out, "a Monitor (whose .stage is a method) must not run as a stage"
    assert all(r.wall_time >= 0.0 for r in results)


def test_traced_converged():
    traced = jax.jit(lambda x: solve_stepping(lambda t: _Sol(t=t, converged=x > 0), "single")[0].solution.converged)
    assert bool(traced(jnp.array(1.0))) and not bool(traced(jnp.array(-1.0)))
    cases: list[tuple[str, dict[str, Any]]] = [("fixed", {"dt_step": 0.5}), ("automatic", {})]
    for stepping, kw in cases:
        with pytest.raises(TypeError, match="concrete"):
            jax.jit(lambda x: solve_stepping(lambda t: _Sol(t=t, converged=x > 0), stepping, **kw))(jnp.array(1.0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_automatic_no_retry_at_dt_floor():
    """A failure at dt_min is not retried: the retry would be the same solve."""
    calls = []

    def solve_fn(t):
        calls.append(t)
        return _Sol(t=t, converged=False)

    with pytest.raises(RuntimeError, match="dt floored"):
        solve_automatic(solve_fn, dt_init=0.1, dt_min=0.025, dt_max=0.1,
                        factor_dec=0.5, max_cutbacks=5)
    # 0.1 -> 0.05 -> 0.025 (floor), then stop: 3 attempts, not 6.
    assert calls == pytest.approx([0.1, 0.05, 0.025])
