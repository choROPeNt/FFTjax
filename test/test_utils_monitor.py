"""
utils/monitor.py and its wiring into problems/utils/incremental.py: the
run-log output contract. Stub solves, output to a StringIO.

1. No active monitor prints nothing; get_monitor() is silent again after a run.
2. A stage gets its own line only at or above the level; deeper stages still
   appear in the parent's solve=/write=/total= breakdown.
3. Line layout: label + index, HH:MM:SS, notes in order, timing last.
4. "Started:" banner and the Timing summary.
5. solve_automatic cutbacks: one "solve" child per attempt, attempt lines only
   at level "solve".
6. An unknown level is rejected.
7. Problem step report: statuses and scalar macroscopic() entries on the step
   line, arrays under it, and the "Solver :" totals before "Timing :".
"""

import io
import re
import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import NamedTuple

import numpy as np
import pytest

from fftjax.problems.utils.incremental import solve_automatic, solve_path
from fftjax.solvers.types import SolveStatus
from fftjax.utils.monitor import Monitor, get_monitor

STAMP = r"\d\d:\d\d:\d\d"


class _Sol(NamedTuple):
    converged: bool


class _Inc(NamedTuple):
    converged: bool

    def statuses(self):
        return {"outer": SolveStatus(True, 3, 2e-3), "cg": SolveStatus(True, 19, 4.2e-7)}

    def macroscopic(self):
        return {"eps_bar": np.arange(6.0), "sigma_bar": np.ones(6), "mises_stress": 6.133}


def _run(level, body):
    out = io.StringIO()
    with Monitor(level=level, stream=out):
        body()
    return out.getvalue().splitlines()


def _body(level, body):
    return [l for l in _run(level, body) if not l.startswith(("Started:", "Timing :"))]


def _nested():
    mon = get_monitor()
    with mon.stage("increment", 1):
        with mon.stage("solve", 1, start="t=1"):
            with mon.stage("newton", 1) as it:
                it.note("res=1e-3")
        with mon.stage("write"):
            pass
        mon.note("gamma= 0.0100", kind="increment")
        mon.detail("           sigma_bar = [...]", kind="increment")


def _cutback_run():
    calls = []

    def solve_fn(t):
        calls.append(t)
        return _Sol(converged=len(calls) != 1)      # first attempt fails
    solve_automatic(solve_fn, dt_init=0.5, dt_min=0.1, dt_max=0.5, factor_inc=1.0)


def test_silent_without_monitor(capsys):
    _nested()
    solve_path(lambda t: _Sol(True), [0.5, 1.0])
    assert capsys.readouterr().out == ""
    with Monitor(level="newton", stream=io.StringIO()) as m:
        assert get_monitor() is m
    assert get_monitor() is not m


def test_level_filtering():
    body = _body("increment", _nested)
    assert len(body) == 2, f"default level: one step line + its detail, got {body}"
    assert re.search(r"solve=\d+\.\d\ds  write=\d+\.\d\ds  total=\d+\.\d\ds$", body[0]), body[0]
    assert not any("newton" in l for l in body)
    kinds = [l.split()[0] for l in _body("newton", _nested)]
    assert kinds == ["solve", "newton", "solve", "step", "sigma_bar"], kinds


def test_line_layout():
    body = _body("increment", _nested)
    assert re.fullmatch(rf"  step   1  {STAMP}  gamma= 0\.0100  solve=\S+  write=\S+  total=\S+", body[0]), body[0]
    assert body[1] == "           sigma_bar = [...]"
    newton = next(l for l in _run("newton", _nested) if l.lstrip().startswith("newton"))
    assert re.fullmatch(rf"      newton   1  {STAMP}  res=1e-3  \(\d+\.\d\ds\)", newton), newton
    start = next(l for l in _run("solve", _nested) if l.endswith("..."))
    assert re.fullmatch(rf"    solve   1  {STAMP}  t=1  \.\.\.", start), start


def test_banner_and_summary():
    lines = _run("increment", _nested)
    assert re.match(r"Started: \d{4}-\d\d-\d\d \d\d:\d\d:\d\d", lines[0]), lines[0]
    assert lines[-1].startswith("Timing : ")
    for part in ("1 increment", "1 solve", "1 newton", "1 write", "wall"):
        assert part in lines[-1], (part, lines[-1])


def test_cutbacks():
    lines = _run("increment", _cutback_run)
    assert any(re.fullmatch(rf"    {STAMP}  cutback: t=0\.50000 not converged, retrying dt 0\.50000 -> 0\.25000", l)
               for l in lines), lines
    steps = [l for l in lines if l.lstrip().startswith("step")]
    assert len(steps) == 4 and "solve=2x" in steps[0], steps
    assert not any(l.lstrip().startswith("solve") for l in lines)
    attempts = [l for l in _run("solve", _cutback_run) if l.lstrip().startswith("solve")]
    assert len(attempts) == 2 * 5, f"start + end line for each of 5 attempts, got {attempts}"
    assert "converged=False" in attempts[1] and "converged=True" in attempts[3]


def test_unknown_level_rejected():
    with pytest.raises(ValueError):
        Monitor(level="verbose")


def test_problem_step_report():
    lines = _run("increment", lambda: solve_path(lambda t: _Inc(True), [0.5, 1.0]))
    steps = [l for l in lines if l.lstrip().startswith("step")]
    assert len(steps) == 2, lines
    assert re.search(r"t=0\.5000  dt=0\.5000  outer=ok 3it 2\.0e-03  cg=ok 19it 4\.2e-07  "
                     r"mises=6\.133  solve=", steps[0]), steps[0]
    under = lines[lines.index(steps[0]) + 1: lines.index(steps[0]) + 3]
    assert re.fullmatch(r" {15}eps_bar   = \[ 0\.0000e\+00 .*\]", under[0]), under
    assert re.fullmatch(r" {15}sigma_bar = \[ 1\.0000e\+00 .*\]", under[1]), under
    assert lines[-2] == "Solver : outer 6 it | cg 38 it", lines[-2]
    assert lines[-1].startswith("Timing : ")
    attempts = [l for l in _run("solve", lambda: solve_path(lambda t: _Inc(True), [1.0]))
                if l.lstrip().startswith("solve") and not l.endswith("...")]
    assert "outer=ok 3it" in attempts[0] and "converged=" not in attempts[0], attempts


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
