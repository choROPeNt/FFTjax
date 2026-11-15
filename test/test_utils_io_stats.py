"""
Standalone test for utils/io/stats.py -- the per-increment stats file (the
homogenized response of a run) -- and for what it is there for: a run that is
killed keeps the rows of every increment it had accepted.

Four checks
-----------
1. write_stats round trip, .npy and .csv, called again and again with a
   growing list of rows the way the scripts call it after every increment:
   after each call the file on disk is complete and holds exactly the rows so
   far (the Voigt subarray intact in .npy, flattened to _11.._23 in .csv), and
   no temporary file is left behind.
2. A write that fails half way leaves the previous file untouched and
   complete: the new content goes to a temporary file first, and only a
   finished one replaces the stats file. Tested by making np.save write half
   a file and raise, and by making the final rename raise.
3. checkpoint_stats, the call the scripts make during a run: an OSError
   becomes a warning and the run goes on (and the next call writes all rows);
   anything else -- a wrong suffix -- is still raised.
4. The three solve scripts (solve_fracture, solve_mechanics, solve_inelastic),
   each as its own process on a 10^3 cell with thousands of small increments:
   the stats file must hold 3 rows while the process is still running, the
   process is then killed with SIGKILL, and the file must load, hold
   consecutive steps from the first one on, and agree with what the script
   printed for those increments. Not vacuous: a script that writes its stats
   only at the end has no file when the wait for 3 rows runs out, and fails
   here. Forced onto the CPU -- this is a test of the file, and a GPU may be
   busy with a long run.

Usage
-----
    python test/test_utils_io_stats.py      (CPU: ~20 s)
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np
import yaml

import utils.io.stats as stats_mod
from utils.io.stats import checkpoint_stats, load_table, write_stats

DTYPE = np.dtype([("step", "i4"), ("t", "f8"), ("converged", "?"), ("sigma_bar_voigt", "f8", (6,))])
rng = np.random.default_rng(0)
ROWS = [(k, 0.1 * k, bool(k % 2), rng.standard_normal(6)) for k in range(1, 8)]

tmp_root = tempfile.TemporaryDirectory()
tmp = Path(tmp_root.name)


def same(a, rows):
    ref = np.array(rows, dtype=DTYPE)
    return a.dtype == ref.dtype and a.shape == ref.shape and all(np.array_equal(a[n], ref[n]) for n in DTYPE.names)


# ── [1] round trip, rewritten after every row ────────────────────────────────
for suffix in (".npy", ".csv"):
    path = tmp / f"job_stats{suffix}"
    for k in range(1, len(ROWS) + 1):
        assert write_stats(path, DTYPE, ROWS[:k]) == path
        assert sorted(p.name for p in tmp.iterdir() if p.name.startswith("job_stats")) == [path.name], \
            "a temporary file was left next to the stats file"
        if suffix == ".npy":
            assert same(np.load(path), ROWS[:k]), f".npy does not hold the first {k} rows"
        else:
            flat = load_table(path)
            assert flat.shape == (k,) and "sigma_bar_voigt_23" in flat.dtype.names
            assert np.array_equal(flat["step"], [r[0] for r in ROWS[:k]])
            # the csv prints 9 significant digits
            assert np.allclose(flat["sigma_bar_voigt_12"], [r[3][3] for r in ROWS[:k]], rtol=1e-8, atol=0)
    path.unlink()
assert same(np.load(write_stats(tmp / "empty_stats.npy", DTYPE, [])), []), "no rows must give an empty table"
print("[1] PASSED")

# ── [2] a failed write leaves the previous file complete ─────────────────────
path = tmp / "atomic_stats.npy"
write_stats(path, DTYPE, ROWS[:3])
before = path.read_bytes()

real_save = np.save
def half_save(fh, arr):                      # what a kill in the middle of a write leaves: half a file
    fh.write(before[: len(before) // 2])
    raise OSError("disk full")
stats_mod.np.save = half_save
try:
    write_stats(path, DTYPE, ROWS[:5])
except OSError:
    pass
else:
    raise AssertionError("the failing write did not raise")
finally:
    stats_mod.np.save = real_save
assert path.read_bytes() == before and same(np.load(path), ROWS[:3]), "a failed write damaged the stats file"

real_replace = os.replace
def no_replace(src, dst):
    raise PermissionError("the file is open in another program")
stats_mod.os.replace = no_replace
try:
    write_stats(path, DTYPE, ROWS[:5])
except PermissionError:
    pass
else:
    raise AssertionError("the failing rename did not raise")
finally:
    stats_mod.os.replace = real_replace
assert path.read_bytes() == before, "a failed rename damaged the stats file"
write_stats(path, DTYPE, ROWS[:5])           # and the next good write goes through, over the stale .tmp
assert same(np.load(path), ROWS[:5]) and not path.with_name(path.name + ".tmp").exists()
print("[2] PASSED")

# ── [3] checkpoint_stats does not stop a run ─────────────────────────────────
stats_mod.os.replace = no_replace
try:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        checkpoint_stats(path, DTYPE, ROWS[:6])                 # must not raise
finally:
    stats_mod.os.replace = real_replace
assert len(caught) == 1 and "not written after increment 6" in str(caught[0].message), [str(w.message) for w in caught]
assert same(np.load(path), ROWS[:5]), "the file must still be the last good one"
with warnings.catch_warnings():
    warnings.simplefilter("error")                              # a good write warns about nothing
    checkpoint_stats(path, DTYPE, ROWS)
assert same(np.load(path), ROWS), "the next call must write all rows"
try:
    checkpoint_stats(tmp / "job_stats.txt", DTYPE, ROWS)
except ValueError:
    pass
else:
    raise AssertionError("a wrong suffix must still raise")
print("[3] PASSED")

# ── [4] the scripts: a killed run keeps its rows ─────────────────────────────
N = 10
x = (np.arange(N) + 0.5) / N - 0.5
phase = ((x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2) < 0.3 ** 2).astype(np.int32)
np.save(tmp / "geom.npy", phase)
GEOM = dict(input=str(tmp / "geom.npy"), input_dx=[0.01, 0.01, 0.01])
X_STRAIN = [[1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
elastic = lambda E, nu, **kw: dict(model="isotropic_elastic", E=E, nu=nu, **kw)

CONFIGS = {
    "solve_fracture": dict(
        fracture=dict(
            **GEOM,
            materials=[elastic(3760.0, 0.39, k_res=1.0e-6, Gc=0.1), elastic(70000.0, 0.2, k_res=1.0e-6, Gc=0.1)],
            eps_bar=X_STRAIN, l0=0.04, formulation="displacement",
            toler_lin=1.0e-6, maxiter_cg=500, toler_helm=1.0e-6, maxiter_helm=200,
            eta=1.0e-6, d_thres=0.95, toler_st_abs=1.0e-3, toler_st_rel=1.0e-4, maxiter_st=50,
            stepping=dict(mode="fixed", dt_step=2.5e-4)),
        output=str(tmp), jobname="frac"),
    "solve_mechanics": dict(
        mechanics=dict(
            **GEOM, materials=[elastic(3760.0, 0.39), elastic(70000.0, 0.2)],
            eps_bar=X_STRAIN, formulation="displacement", toler_lin=1.0e-6, maxiter=500,
            stepping=dict(mode="fixed", dt=2.5e-4)),
        output=str(tmp), jobname="mech"),
    "solve_inelastic": dict(
        inelastic=dict(
            **GEOM,
            materials=[dict(model="j2_plasticity", E=3760.0, nu=0.39, sigma_y0=50.0, H=1000.0), elastic(70000.0, 0.2)],
            loading=dict(component=[0, 1], gamma_max=0.02, n_load=4000, n_unload=15, n_reload=15),
            toler_lin=1.0e-7, maxiter_lin=500, toler_nr=1.0e-7, maxiter_nr=50),
        output=str(tmp), jobname="inel"),
}
STEP_RE = re.compile(r"^\s*step\s+(\d+)\s")
SIGMA_RE = re.compile(r"^\s*sigma_bar\s+voigt = \[(.*)\]")
TAU_RE = re.compile(r"tau_avg=\s*(-?[\d.]+) MPa")


def logged(text, script):
    """{step: what the script printed for it}: sigma_bar (6,) or, for solve_inelastic, tau_avg."""
    out, cur = {}, None
    for line in text.splitlines():
        m = STEP_RE.match(line)
        if m:
            cur = int(m[1])
            if script == "solve_inelastic":
                out[cur] = float(TAU_RE.search(line)[1])
            continue
        m = SIGMA_RE.match(line)
        if m and cur is not None:
            out[cur] = np.array([float(v) for v in m[1].split()])
    return out


env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONUNBUFFERED="1", TF_CPP_MIN_LOG_LEVEL="3")
for script, cfg in CONFIGS.items():
    job = cfg["jobname"]
    cfg_path, log_path, stats_path = tmp / f"{job}.yaml", tmp / f"{job}.log", tmp / f"{job}_stats.npy"
    cfg_path.write_text(yaml.safe_dump(cfg))
    with open(log_path, "w") as log:
        proc = subprocess.Popen([sys.executable, f"scripts/simulation/{script}.py", str(cfg_path)],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        t0, rows_alive = time.time(), 0
        while time.time() - t0 < 300:
            if stats_path.exists():
                rows_alive = len(np.load(stats_path))        # never a truncated file: it is replaced in one step
                if rows_alive >= 3:
                    break
            assert proc.poll() is None, (f"{script} ended (code {proc.returncode}) before 3 rows were on disk:\n"
                                         + log_path.read_text()[-3000:])
            time.sleep(0.05)
        assert rows_alive >= 3, f"{script}: no stats file with 3 rows within 300 s of a running process"
        assert proc.poll() is None, f"{script} had already ended: the test needs a longer load path"
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait()
    assert proc.returncode == -signal.SIGKILL

    table = np.load(stats_path)                               # after the kill: loads, complete
    steps = table["step"]
    assert len(table) >= rows_alive and np.array_equal(steps, steps[0] + np.arange(len(steps))), steps
    assert steps[0] in (0, 1), steps[0]
    assert not list(tmp.glob(f"{job}_stats.npy.tmp")) or len(np.load(stats_path)) == len(table)
    printed = logged(log_path.read_text(), script)
    assert len(printed) >= 2, f"{script}: fewer than 2 increments in its log:\n{log_path.read_text()[-2000:]}"
    # A row is written before its line is printed, so the file may be one increment ahead of the log,
    # never behind it.
    assert set(printed) <= set(steps.tolist()), f"{script}: printed {sorted(printed)[-3:]}, file ends at {steps[-1]}"
    for k, val in printed.items():
        row = table[steps == k][0]
        if script == "solve_inelastic":
            assert abs(row["tau_avg"] - val) <= 6e-5, (script, k, row["tau_avg"], val)          # printed with 4 decimals
        else:
            ref = row["sigma_bar_voigt"]
            assert np.allclose(val, ref, rtol=1e-4, atol=1e-4 * np.abs(ref).max()), (script, k, val, ref)  # 5 digits
    last = table[-1]
    load = last["gamma"] if script == "solve_inelastic" else last["t"]
    print(f"    {script:16s} killed with {rows_alive} rows on disk, file holds {len(table)} "
          f"(steps {steps[0]}-{steps[-1]}, load {load:.4g}), {len(printed)} of them printed and equal")
print("[4] PASSED")

tmp_root.cleanup()
print("\ntest_utils_io_stats: all checks passed")
