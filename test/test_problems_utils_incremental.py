"""
Standalone test for problems/utils/incremental.py's solve_path -- the prescribed-
path load stepping that scripts/simulation/solve_inelastic.py drives its
load / unload / reload cycle through.

Pure bookkeeping, no solve: solve_fn is a stub that records what it was
called with and returns a canned .converged, so the test costs milliseconds.

Checks
------
1. One solve_fn call per path entry, in order, with the path value itself
   -- including a reversing path, which solve_fixed/solve_automatic (load
   fraction running monotonically to 1) cannot express.
2. IncrementResult bookkeeping: step counts from 1 (or first_step), t is
   the path value, dt the SIGNED change from the previous entry (from 0 for
   the first).
3. A non-converged entry ends the path without raising: the results up to
   and including it are returned, it is last, and the observers saw it
   too (the caller writes it out as the diagnostic) -- but nothing after it
   was solved.
4. An empty path is rejected rather than returning an empty list, which
   every caller would index with results[-1].
5. Observers: callables and on_increment objects run in order; one with an
   ``observer_stage`` runs as a child stage of the increment; a Monitor observer is
   activated for the run (get_monitor() inside solve_fn) and prints its
   increment line; wall_time is the solve stage's time.
6. Under jax.jit a traced .converged gives "single" stepping no verdict,
   while fixed/automatic stepping raise a TypeError.

Usage
-----
    python -m pytest test/test_problems_utils_incremental.py
"""

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import io
from typing import NamedTuple

import jax
import jax.numpy as jnp

from problems.utils.incremental import solve_fixed, solve_path, solve_stepping
from utils.monitor import Monitor, get_monitor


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

# ── [1] one call per entry, in order, path values passed through ────────────
solve_fn, calls = _stub()
seen = []
results = solve_path(solve_fn, path, observers=[seen.append])
assert calls == path, f"solve_fn called with {calls}, expected {path}"
assert seen == results, "an observer must fire once per increment, in order"
print("[1] PASSED")

# ── [2] step / t / dt bookkeeping ───────────────────────────────────────────
assert [r.step for r in results] == list(range(1, len(path) + 1))
assert [r.t for r in results] == path
expected_dt = [b - a for a, b in zip([0.0] + path[:-1], path)]
assert all(abs(r.dt - d) < 1e-15 for r, d in zip(results, expected_dt)), \
    f"dt {[r.dt for r in results]} != {expected_dt}"
assert all(r.solution.t == r.t for r in results)
assert [r.step for r in solve_path(_stub()[0], path, first_step=0)] == list(range(len(path))), \
    "first_step=0 numbers the reference entry step 0 (solve_inelastic's virgin state)"
print("[2] PASSED")

# ── [3] a failed entry ends the path, is returned last, and is reported ─────
solve_fn, calls = _stub(fail_at=4)
seen = []
results = solve_path(solve_fn, path, observers=[seen.append])
assert calls == path[:4], f"nothing after the failed entry may be solved, got {calls}"
assert len(results) == 4 and seen == results
assert not results[-1].solution.converged and all(r.solution.converged for r in results[:-1])
print("[3] PASSED")

# ── [4] empty path rejected ─────────────────────────────────────────────────
try:
    solve_path(_stub()[0], [])
except ValueError:
    pass
else:
    raise AssertionError("expected a ValueError for an empty path")
print("[4] PASSED")

# ── [5] observers ────────────────────────────────────────────────────────────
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
assert order == [("fn", 1), ("recorder", 1), ("fn", 2), ("recorder", 2)], order
assert all(active), "a Monitor observer must be the active monitor during the run"
assert get_monitor() is not mon, "and deactivated afterwards"
out = stream.getvalue()
assert out.startswith("Started:") and "write=" in out and "converged=True" in out, out
assert "bound method" not in out, "a Monitor (whose .stage is a method) must not run as a stage"
assert all(r.wall_time >= 0.0 for r in results)
print("[5] PASSED")

# ── [6] traced .converged (jit/vmap) ────────────────────────────────────────
traced = jax.jit(lambda x: solve_stepping(lambda t: _Sol(t=t, converged=x > 0), "single")[0].solution.converged)
assert bool(traced(jnp.array(1.0))) and not bool(traced(jnp.array(-1.0)))
for stepping, kw in (("fixed", {"dt": 0.5}), ("automatic", {})):
    try:
        jax.jit(lambda x: solve_stepping(lambda t: _Sol(t=t, converged=x > 0), stepping, **kw))(jnp.array(1.0))
    except TypeError as e:
        assert "concrete" in str(e)
    else:
        raise AssertionError(f"{stepping} stepping must reject a traced .converged")
print("[6] PASSED")

print("\ntest_problems_utils_incremental: all checks passed")
