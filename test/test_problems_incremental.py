"""
Standalone test for problems/incremental.py: solve_path -- the prescribed-
path load stepping that scripts/simulation/solve_inelastic.py drives its
load / unload / reload cycle through -- and solve_automatic's effort rules.

Pure bookkeeping, no solve: solve_fn is a stub that records what it was
called with and returns a canned .converged, so the test costs milliseconds.

solve_path
----------
1. One solve_fn call per path entry, in order, with the path value itself
   -- including a reversing path, which solve_fixed/solve_automatic (load
   fraction running monotonically to 1) cannot express.
2. IncrementResult bookkeeping: step counts from 1 (or first_step), t is
   the path value, dt the SIGNED change from the previous entry (from 0 for
   the first).
3. A non-converged entry ends the path without raising: the results up to
   and including it are returned, it is last, and on_increment fired for it
   too (the caller writes it out as the diagnostic) -- but nothing after it
   was solved.
4. An empty path is rejected rather than returning an empty list, which
   every caller would index with results[-1].

solve_automatic, the two rules for attempts that run out of their budget
(stub: a stretch of the load path that only small steps get into)
----------------------------------------------------------------------
5. With ``effort`` given but no rule set, the step sequence is the plain
   stepper's.
6. ``factor_dec_exhausted`` replaces factor_dec after an attempt that ran
   out of its budget (effort >= 1), and only then.
7. ``hold_until_passed``: the step is not grown before the load of the
   last rejected attempt is passed, and is grown again after it.
8. ``factor_dec_exhausted`` needs ``effort``, and outside (0, 1) it is
   rejected.

Usage
-----
    python test/test_problems_incremental.py
"""

import sys
sys.path.insert(0, "src")

from typing import NamedTuple

from problems.incremental import solve_path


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
results = solve_path(solve_fn, path, on_increment=seen.append)
assert calls == path, f"solve_fn called with {calls}, expected {path}"
assert seen == results, "on_increment must fire once per increment, in order"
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
results = solve_path(solve_fn, path, on_increment=seen.append)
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



# ═════════════════════════════════════════════════════════════════════════════
# solve_automatic's rules for attempts that run out of their budget
# (factor_dec_exhausted, hold_until_passed). Same stub idea: the "solve" is a
# rule on (t, dt) and reports how much of its budget it used.
# ═════════════════════════════════════════════════════════════════════════════
from problems.incremental import solve_automatic, solve_fixed  # noqa: E402


class _ESol(NamedTuple):
    converged: bool
    effort:    float


def _auto(rule, **kw):
    """Run solve_automatic on ``rule(t_prev, t) -> (converged, effort)``; returns
    (accepted (t, dt) pairs, every attempt as (t_trial, converged))."""
    state = {"t": 0.0}
    attempts = []

    def solve_fn(t):
        ok, eff = rule(state["t"], t)
        attempts.append((round(t, 12), ok))
        return _ESol(converged=ok, effort=eff)

    def on_inc(res):
        state["t"] = res.t

    res = solve_automatic(solve_fn, dt_init=0.1, dt_min=1e-4, dt_max=0.1, on_increment=on_inc,
                          effort=lambda sol: sol.effort, **kw)
    return [(round(r.t, 12), round(r.dt, 12)) for r in res], attempts


def _in_stretch(t):
    return 0.3 + 1e-9 < t <= 0.5 + 1e-9


def _hard_stretch(t_prev, t):
    """A stretch 0.3 < t <= 0.5 that only steps <= 0.03 get into: a larger one
    runs out of its budget (effort 1), a small one uses half of it."""
    if not _in_stretch(t):
        return True, 0.05
    small = (t - t_prev) <= 0.03 + 1e-12
    return small, (0.5 if small else 1.0)


def _early_fail(t_prev, t):
    """The same stretch, but a too-large step fails EARLY (effort 0.2)."""
    ok, _ = _hard_stretch(t_prev, t)
    return ok, 0.2


def _first_retry_factor(att):
    """dt of the attempt after the first rejected one, over that one's dt."""
    i = next(k for k, (_, ok) in enumerate(att) if not ok)
    t_acc = max([t for t, ok in att[:i] if ok], default=0.0)
    return (att[i + 1][0] - t_acc) / (att[i][0] - t_acc)


# ── [5] defaults: with no rule set, the step sequence is the old one ────────
base, base_att = _auto(_hard_stretch)
plain_state = {"t": 0.0}


def _plain(t):
    ok, _ = _hard_stretch(plain_state["t"], t)
    return _Sol(t=t, converged=ok)


plain = solve_automatic(_plain, dt_init=0.1, dt_min=1e-4, dt_max=0.1,
                        on_increment=lambda r: plain_state.update(t=r.t))
assert [(round(r.t, 12), round(r.dt, 12)) for r in plain] == base, \
    "effort alone (no rule set) must not change the step sequence"
n_rej_base = sum(not ok for _, ok in base_att)
assert n_rej_base >= 4, f"the stub is meant to cost the plain stepper several rejections, got {n_rej_base}"
assert abs(_first_retry_factor(base_att) - 0.5) < 1e-9
print(f"[5] PASSED  (plain stepper: {len(base)} increments, {n_rej_base} rejected attempts)")

# ── [6] factor_dec_exhausted: the larger cut, only after an exhausted attempt
_, att = _auto(_hard_stretch, factor_dec_exhausted=0.25)
assert abs(_first_retry_factor(att) - 0.25) < 1e-9, \
    "an attempt that ran out of its budget must be retried at factor_dec_exhausted * dt"
_, att = _auto(_early_fail, factor_dec_exhausted=0.25)
assert abs(_first_retry_factor(att) - 0.5) < 1e-9, \
    "an attempt that failed BEFORE its budget ran out keeps the plain factor_dec"
print("[6] PASSED")

# ── [7] hold_until_passed: no growth before the rejected load is passed ─────
acc, att = _auto(_hard_stretch, factor_dec_exhausted=0.25, hold_until_passed=True)
n_rej = sum(not ok for _, ok in att)
assert n_rej < n_rej_base, f"holding the step must save rejections here: {n_rej} vs {n_rej_base}"
t_acc, t_hold, dt_cut, n_held = 0.0, None, None, 0
for t, ok in att:
    if not ok:
        t_hold, dt_cut = (t if t_hold is None else max(t_hold, t)), None
        continue
    dt = t - t_acc
    if t_hold is not None:
        dt_cut = dt if dt_cut is None else dt_cut      # the first step after the cut
        assert dt <= dt_cut + 1e-12, f"step grew to {dt} at t={t}, rejected load {t_hold} not passed"
        n_held += 1
        if t >= t_hold - 1e-12:
            t_hold = None
    t_acc = t
assert n_held >= 4 and abs(acc[-1][0] - 1.0) < 1e-12
grown_after = any(b[1] > a[1] + 1e-12 for a, b in zip(acc, acc[1:]))
assert grown_after, "the step must grow again once the rejected load is passed"
print(f"[7] PASSED  ({n_rej} rejected attempts against {n_rej_base})")

# ── [8] factor_dec_exhausted needs effort; a bad factor is rejected ─────────
try:
    solve_automatic(lambda t: _Sol(t=t, converged=True), factor_dec_exhausted=0.25)
except ValueError:
    pass
else:
    raise AssertionError("expected a ValueError for factor_dec_exhausted without effort")
try:
    solve_automatic(lambda t: _Sol(t=t, converged=True), effort=lambda s: 0.0, factor_dec_exhausted=1.5)
except ValueError:
    pass
else:
    raise AssertionError("expected a ValueError for factor_dec_exhausted >= 1")
print("[8] PASSED")

# ── [9] keep_solutions=False: only the last solution is held ────────────────
# Default: every increment keeps its solution. With keep_solutions=False the
# list has the same increments (step, t, dt), every solution but the last is
# None, and on_increment still sees each increment's own solution.
for stepper, kw in ((solve_fixed, dict(dt=0.25)), (solve_automatic, dict(dt_init=0.25, dt_max=0.25))):
    full = stepper(lambda t: _Sol(t=t, converged=True), **kw)
    assert all(r.solution is not None for r in full), "default must keep every solution"
    seen = []
    lean = stepper(lambda t: _Sol(t=t, converged=True), keep_solutions=False,
                   on_increment=lambda r: seen.append(r.solution.t), **kw)
    assert [(r.step, r.t, r.dt) for r in lean] == [(r.step, r.t, r.dt) for r in full]
    assert all(r.solution is None for r in lean[:-1]) and lean[-1].solution.t == full[-1].solution.t
    assert seen == [r.t for r in full], "on_increment must get each increment's solution"
print("[9] PASSED")

print("\ntest_problems_incremental: all checks passed")
