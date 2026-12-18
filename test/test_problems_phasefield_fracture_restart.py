"""
Checkpoint/restart of a phase-field fracture run: IncrementalWriter(checkpoint=True)
observing solve_phasefield_fracture_incremental, the reader
utils.io.reader.read_phasefield_fracture_checkpoint, and the restart arguments
state_init / eps_init / t_start / first_step.

1. Reader layout: non-symmetric fields on a non-cubic grid round-trip
   bit-for-bit (z-y-x on disk, Voigt 12 in slot 3, 23 in slot 5, checked by
   hand-computed index); a file held open by another process is still readable.
2. A checkpointed run (production Drucker-Prager card, pre-cracked seed,
   free surfaces, NGMRES, growing automatic steps): every increment carries
   history, eps_p, time and dt, and increment K read back is the in-memory
   state. Increment K is plastic, softening, has voxels above d_thres and an
   H that differs from psi+ (history the strain cannot give back).
3. Restart from increment K matches the original run to round-off, step
   numbers continue, and the output files agree. Control: H rebuilt from the
   written psi+ gives the same increment but a clearly different state.
4. Guard rails: t_start / first_step without automatic stepping, t_start = 1,
   a missing or non-checkpoint increment and a grid mismatch raise.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import subprocess
import warnings

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, cast
import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.phasefield.drucker_prager import PhaseFieldDruckerPrager
from fftjax.post.fields import field_to_grid, to_voigt
from fftjax.problems.phasefield_fracture import solve_phasefield_fracture_incremental
from fftjax.problems.utils.incremental import solve_automatic
from fftjax.problems.utils.loadcases import free_surface_control
from fftjax.utils.io.reader import read_phasefield_fracture_checkpoint, read_increment
from fftjax.utils.io.xdmf_writer import IncrementalWriter

# layout case (1, 4)
n1 = (5, 6, 7)
Nv1 = int(np.prod(n1))

# checkpointed run (2-4)
n = (8, 10, 12)                     # non-cubic: an axis mix-up cannot pass
h = 0.1
L = tuple(ni * h for ni in n)
Nv = int(np.prod(n))
l0 = 4.0 * h
# The production card of sim/sim/14_root_cause (Gc/l0 = 4 N/mm^2).
mat = PhaseFieldDruckerPrager(E=1400.0, nu=0.39, sigma_y0=17.0, H=250.0, a_f=0.13, a_g=0.05,
                              a_tip=5.61, Gc=4.0 * l0, sigma_crit=22.0, beta_p=3.0, k_res=1e-6)
phase = jnp.zeros(Nv, dtype=int)
_idx = np.indices(n)
_c = np.array([3.0, 4.0, 5.0])      # off-center
_seed = np.linalg.norm(np.stack([_idx[i] + 0.5 - _c[i] for i in range(3)]).reshape(3, -1), axis=0) <= 1.6
# A pre-crack above d_thres with a large history: hybrid irreversibility keeps
# H there at max(H, D), so H carries memory no strain field can give back.
d0 = jnp.asarray(_seed * 0.96)
H0 = jnp.asarray(_seed * 20.0)
eps_bar = jnp.zeros((3, 3)).at[0, 0].set(0.03)
D_THRES, DT_MAX, F_INC = 0.95, 0.35, 1.5
KW: dict[str, Any] = dict(stepping="automatic", formulation="displacement",
          control=free_surface_control(0, 0), stress_goal=jnp.zeros((3, 3)),
          toler_lin=1e-6, maxiter_lin=600, toler_helm=1e-6, maxiter_helm=300,
          eta=0.05, d_thres=D_THRES, toler_st_abs=1e-3, toler_st_rel=1e-4, maxiter_st=60,
          toler_nr=1e-5, maxiter_nr=40, accelerator="ngmres", accel_depth=5, d_cap=0.975,
          dt_min=1e-3, dt_max=DT_MAX, factor_inc=F_INC, factor_dec=0.5,
          max_cutbacks=4, max_steps=50)
K = 2
FIELDS = ("d", "H", "sigma", "eps", "eps_p", "alpha", "W_p")


def _sym(a):
    return 0.5 * (a + np.swapaxes(a, 0, 1))


@pytest.fixture(scope="module")
def tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("restart")


@pytest.fixture(scope="module")
def layout(tmp):
    """Random fields written the way solve_phasefield_fracture_incremental writes them."""
    rng = np.random.default_rng(0)
    truth = {
        "d": rng.random(Nv1), "H": 10.0 * rng.random(Nv1),
        "eps": _sym(rng.normal(size=(3, 3, Nv1))), "sigma": _sym(rng.normal(size=(3, 3, Nv1))),
        "eps_p": _sym(rng.normal(size=(3, 3, Nv1))),
        "alpha": rng.random(Nv1), "W_p": rng.random(Nv1),
    }
    fields = {
        "phase":        (rng.random(Nv1) > 0.5).reshape(n1).astype(np.float32),
        "strain":       to_voigt(field_to_grid(truth["eps"], n1)).astype(np.float64),
        "stress":       to_voigt(field_to_grid(truth["sigma"], n1)).astype(np.float64),
        "damage":       truth["d"].reshape(n1),
        "history":      truth["H"].reshape(n1),
        "strain_p":     truth["alpha"].reshape(n1),
        "plastic_work": truth["W_p"].reshape(n1),
        "eps_p":        to_voigt(field_to_grid(truth["eps_p"], n1)).astype(np.float64),
    }
    with IncrementalWriter(str(tmp / "layout"), grid_shape=n1, grid_length=(0.5, 0.6, 0.7)) as w:
        w.write_increment(3, fields, time=0.4375, attrs={"dt": 0.125})
        # an increment written WITHOUT the checkpoint, for the guard rails
        w.write_increment(4, {k: v for k, v in fields.items() if k != "history"}, time=0.5)
    return tmp / "layout.h5", truth, fields


@pytest.fixture(scope="module")
def run_a(tmp):
    with IncrementalWriter(str(tmp / "run_a"), grid_shape=n, grid_length=L, checkpoint=True) as w:
        res = solve_phasefield_fracture_incremental(n, L, phase, [mat], eps_bar, l0, None, d0, H0,
                                                    dt_init=0.15, observers=[w], **KW)
    return res, read_phasefield_fracture_checkpoint(tmp / "run_a.h5", K, n)


def test_reader_layout(layout):
    path, truth, fields = layout
    ck = read_phasefield_fracture_checkpoint(path, 3, n1)
    for key, ref in truth.items():
        assert ck[key].shape == ref.shape and np.array_equal(ck[key], ref), key
    for got, ref in zip(ck["state"], (truth["eps_p"], truth["alpha"], truth["W_p"])):
        assert np.array_equal(got, ref)
    assert (ck["step"], ck["t"], ck["dt"], ck["n"]) == (3, 0.4375, 0.125, n1)
    assert np.array_equal(ck["phase"], fields["phase"].ravel())
    fields_back, attrs = read_increment(path, 3)
    assert all(np.array_equal(fields_back[k], v) for k, v in fields.items())
    assert attrs == {"time": 0.4375, "dt": 0.125}

    # By hand, independent of the writer's and the reader's code: on disk
    # the axes are (z, y, x) and the Voigt slots [11, 22, 33, 12, 13, 23].
    ix, iy, iz = 4, 1, 6
    v = (ix * n1[1] + iy) * n1[2] + iz
    with h5py.File(path, "r") as f:
        raw_d = cast(h5py.Dataset, f["increment_000003/damage"])[...]
        raw_eps = cast(h5py.Dataset, f["increment_000003/strain"])[...]
    assert raw_d.shape == n1[::-1] and raw_eps.shape == (*n1[::-1], 6)
    assert raw_d[iz, iy, ix] == truth["d"][v] == ck["d"][v]
    assert raw_eps[iz, iy, ix, 3] == truth["eps"][0, 1, v] == ck["eps"][1, 0, v]
    assert raw_eps[iz, iy, ix, 5] == truth["eps"][1, 2, v] == ck["eps"][2, 1, v]
    assert not np.array_equal(raw_d.ravel(), truth["d"]), "vacuous: no axis reversal needed"


def test_reader_opens_file_held_by_another_process(layout):
    # A run in progress keeps its file open and HDF5 locks it: the reader must
    # fall back to an unlocked read (with a warning) rather than fail.
    path, truth, _ = layout
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import h5py, sys, time; f = h5py.File(sys.argv[1], 'a'); "
         "print('open', flush=True); time.sleep(60)", str(path)],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "open"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ck = read_phasefield_fracture_checkpoint(path, 3, n1)
        assert np.array_equal(ck["H"], truth["H"])
    finally:
        holder.kill()
        holder.wait()


def test_checkpointed_run(tmp, run_a):
    res, ck = run_a
    assert [r.step for r in res] == list(range(1, len(res) + 1)) and len(res) >= 4, [r.step for r in res]
    with h5py.File(tmp / "run_a.h5", "r") as f:
        for r in res:
            grp = cast(h5py.Group, f[f"increment_{r.step:06d}"])
            assert "history" in grp and "eps_p" in grp, f"increment {r.step}: no checkpoint fields"
            assert grp.attrs["time"] == r.t and grp.attrs["dt"] == r.dt, f"increment {r.step}: time/dt"

    sol_k = res[K - 1].solution
    for key in FIELDS:
        assert np.array_equal(ck[key], np.asarray(getattr(sol_k, key))), f"checkpoint {key} != in-memory state"
    assert ck["t"] == res[K - 1].t and ck["dt"] == res[K - 1].dt

    # increment K must exercise every piece of state the restart has to carry
    sig11 = [float(jnp.mean(r.solution.sigma[0, 0])) for r in res]
    assert float(jnp.max(sol_k.alpha)) > 0.0, "increment K is not plastic"
    assert (np.asarray(sol_k.d) >= D_THRES).any(), "no voxel above d_thres"
    assert float(jnp.max(jnp.abs(sol_k.H - sol_k.psi_pos))) > 1.0, "H == psi+: H is recomputable"
    assert sig11[K] < sig11[K - 1], "no softening in increment K+1"
    assert float(jnp.max(jnp.abs(sol_k.eps - jnp.swapaxes(sol_k.eps, 0, 1)))) == 0.0
    assert float(jnp.max(jnp.abs(sol_k.eps_p - jnp.swapaxes(sol_k.eps_p, 0, 1)))) == 0.0


def test_restart_matches_original(tmp, run_a):
    res_a, ck = run_a
    dt_restart = min(ck["dt"] * F_INC, DT_MAX)   # the step the original tried next
    restart: dict[str, Any] = dict(state_init=ck["state"], eps_init=ck["eps"], t_start=ck["t"], first_step=K + 1,
                   dt_init=dt_restart)
    with IncrementalWriter(str(tmp / "run_b"), grid_shape=n, grid_length=L, checkpoint=True) as w:
        res_b = solve_phasefield_fracture_incremental(
            n, L, phase, [mat], eps_bar, l0, None, jnp.asarray(ck["d"]), jnp.asarray(ck["H"]),
            observers=[w], **restart, **KW)
    assert [r.step for r in res_b] == [r.step for r in res_a[K:]]

    for ra, rb in zip(res_a[K:], res_b):
        a, b = ra.solution, rb.solution
        assert rb.t == ra.t and rb.dt == ra.dt, f"increment {ra.step}: t/dt differ"
        assert b.staggered.iterations == a.staggered.iterations, f"increment {ra.step}: sweep count"
        for key in FIELDS:
            x, y = np.asarray(getattr(a, key)), np.asarray(getattr(b, key))
            assert float(np.max(np.abs(x - y))) <= 1e-10 * max(float(np.max(np.abs(x))), 1e-300), \
                f"increment {ra.step}: {key}"

    for r in res_b:
        fa, aa = read_increment(tmp / "run_a.h5", r.step)
        fb, ab = read_increment(tmp / "run_b.h5", r.step)
        assert aa == ab and fa.keys() == fb.keys(), f"increment {r.step}"
        for key in fa:
            scale = max(float(np.max(np.abs(fa[key]))), 1e-300)
            assert float(np.max(np.abs(fa[key] - fb[key]))) <= 1e-10 * scale, f"increment {r.step}: {key}"

    # Control: H rebuilt from the written driving force psi+ (all a restart had
    # before the history was written). Same increment, visibly different state.
    ctrl = []
    H_old = read_increment(tmp / "run_a.h5", K)[0]["strain_energy_pos"].ravel()
    with pytest.raises(RuntimeError, match="max_steps"):           # stop after increment K+1
        solve_phasefield_fracture_incremental(
            n, L, phase, [mat], eps_bar, l0, None, jnp.asarray(ck["d"]), jnp.asarray(H_old),
            observers=[ctrl.append], **restart, **dict(KW, max_steps=1))
    a, c = res_a[K].solution, ctrl[0].solution
    assert ctrl[0].t == res_a[K].t and bool(c.converged)
    d_a = np.asarray(a.d)
    assert float(np.max(np.abs(d_a - np.asarray(c.d)))) / float(np.max(np.abs(d_a))) > 1e-3, \
        "restarting without the history changed nothing: H is not tested"


def test_guard_rails(layout):
    path = layout[0]
    args = (n, L, phase, [mat], eps_bar, l0, None, d0, H0)
    with pytest.raises(ValueError, match="needs stepping='automatic'"):
        solve_phasefield_fracture_incremental(*args, stepping="fixed", dt_step=0.5, t_start=0.5,
                                              formulation="displacement")
    with pytest.raises(ValueError, match="needs stepping='automatic'"):
        solve_phasefield_fracture_incremental(*args, stepping="single", first_step=3, formulation="displacement")
    with pytest.raises(ValueError, match=r"t_start must be in \[0, 1\)"):
        solve_automatic(lambda t: None, t_start=1.0)  # type: ignore[arg-type] -- raises before any solve
    with pytest.raises(KeyError, match=r"available: \[3, 4\]"):
        read_phasefield_fracture_checkpoint(path, 9, n1)
    with pytest.raises(KeyError, match="checkpoint writer"):
        read_phasefield_fracture_checkpoint(path, 4, n1)
    with pytest.raises(ValueError, match="not the expected"):
        read_phasefield_fracture_checkpoint(path, 3, n1[::-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
