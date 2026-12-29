"""
Phase-field fracture of a CFRP cell with a plastic matrix.

The cell and the load path of the phase-field example (docs: examples/phase-field): a random
carbon fiber cell at 55 % fiber content with an interphase shell around every fiber, pulled across
the fibers with free lateral surfaces, automatic stepping, warm start and a snap step at ``dt_min``.
Here the matrix is run three ways:

    brittle              PhaseFieldIsotropic, no plasticity
    plastic, beta_p = 0  PhaseFieldDruckerPrager: a brittle crack in a yielding matrix
    plastic, beta_p > 0  the plastic work also drives the crack (ductile)

Interphase (brittle, lower toughness) and fiber are the same in all three. A stateful material
needs ``formulation="displacement"`` (Newton on the heterogeneous tangent); the brittle case uses
it too so the three runs differ in the matrix model only.

Each case writes its fields to output/notebooks/pff_dp_<case>.h5/.xdmf (damage, stress, strain,
and for the plastic cases plastic_strain and plastic_work) and its load curve to
output/notebooks/pff_dp_<case>.csv. The figure goes to output/notebooks/pff_dp_damage.png.

Run from the repo root: python examples/pff_dp_damage.py [case ...]   (cases: brittle dp0 dp2)
"""
import fftjax.utils.precision  # noqa: F401 -- configures JAX before it is imported

import csv
import os
import sys
import time
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from fftjax.generation.rve import make_random_composite_rve
from fftjax.materialmodels.assembly import describe_materials
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.materialmodels.phasefield.drucker_prager import PhaseFieldDruckerPrager
from fftjax.materialmodels.phasefield.isotropic import PhaseFieldIsotropic
from fftjax.problems.phasefield_fracture import PhaseFieldFractureIncrement, solve_phasefield_fracture_incremental
from fftjax.problems.utils.loadcases import free_surface_control
from fftjax.utils.io.xdmf_writer import IncrementalWriter
from fftjax.utils.plotting import plasma_colors, save_figure, use_style

print("JAX backend:", jax.default_backend())
print("Devices:", jax.devices())

# ── cell: the phase-field example's ─────────────────────────────────────────
R_FIBER, VOX, L0_VOXELS = 0.0035, 0.0002, 3     # [mm]; 35 voxels per fiber diameter
phase_raw, n, L, _, _ = make_random_composite_rve(
    phi=0.55, r_fiber=R_FIBER, dx=VOX, size_in_r=15, nz=1, K=15, seed=67,
    interphase_thickness=L0_VOXELS * VOX, min_gap=4 * VOX)
# generator: 0 matrix, 1 fiber, 2 interphase -> here: 0 matrix, 1 interphase, 2 fiber
phase_np = np.where(phase_raw == 1, 2, np.where(phase_raw == 2, 1, 0)).astype(np.uint8).reshape(-1)
phase = jnp.array(phase_np)
Nv = int(np.prod(n))
l0 = L0_VOXELS * L[0] / n[0]
print(f"grid n : {n}   phi = {float((phase_np == 2).mean()):.4f}   l0 = {l0 * 1e3:.2f} um")


def toughness(strength: float, E: float) -> float:
    """Effective Gc [N/mm] of the AT2 model for a tensile strength [MPa] at l0."""
    return 3.0 * l0 * (16.0 * strength / 9.0) ** 2 / E


# ── materials ───────────────────────────────────────────────────────────────
E_M, NU_M = 2890.0, 0.34
GC_M, GC_I = toughness(95.0, E_M), toughness(43.0, E_M)
SY, H_LIN, A_F, A_G = 56.1, 1.0e3, 0.13, 0.05   # yield stress, hardening, friction, dilatancy
BETA_P = 2.0

interphase = PhaseFieldIsotropic(E=E_M, nu=NU_M, Gc=GC_I, k_res=1.0e-4, name="interphase")
fiber = TransverseIsotropic(E_L=242.0e3, E_T=15.0e3, G_LT=15.0e3, nu_LT=0.2, nu_TT=0.0714,
                            k_res=1.0, Gc=GC_I, name="carbon fiber")


def plastic_matrix(beta_p: float) -> PhaseFieldDruckerPrager:
    return PhaseFieldDruckerPrager(E=E_M, nu=NU_M, Gc=GC_M, sigma_y0=SY, H=H_LIN, a_f=A_F, a_g=A_G,
                                   beta_p=beta_p, k_res=1.0e-4, name=f"epoxy matrix (plastic, beta_p={beta_p:g})")


CASES = {
    "brittle": ("brittle", PhaseFieldIsotropic(E=E_M, nu=NU_M, Gc=GC_M, k_res=1.0e-4, name="epoxy matrix")),
    "dp0": ("plastic, beta_p=0", plastic_matrix(0.0)),
    "dp2": (f"plastic, beta_p={BETA_P:g}", plastic_matrix(BETA_P)),
}

EPS_MAX = 3.0e-2      # strain at t = 1, a ceiling: a run stops when the cell has failed
STOP_RATIO = 0.1      # stop below this share of the peak stress
OUT = "output/notebooks"
os.makedirs(OUT, exist_ok=True)
COLUMNS = ("step", "eps11", "sigma11", "d_max", "alpha_max", "sweeps", "mech_converged")


class Failed(Exception):
    """Raised by the observer to end the load path."""


class LoadCurve:
    """Observer: one row per accepted increment, the last fields, stop after failure."""

    def __init__(self, t0: float):
        self.rows, self.d, self.alpha, self.peak, self.t0 = [], None, None, 0.0, t0

    def __call__(self, r):
        sol = cast(PhaseFieldFractureIncrement, r.solution)
        sig = float(jnp.mean(sol.sigma[0, 0]))
        al = 0.0 if sol.alpha is None else float(jnp.max(jnp.where(phase == 0, sol.alpha, 0.0)))
        sweeps, ok = int(sol.staggered.iterations), bool(sol.mechanics.converged)
        self.rows.append((r.step, r.t * EPS_MAX, sig, float(jnp.max(sol.d)), al, sweeps, int(ok)))
        self.d = np.asarray(sol.d)
        self.alpha = None if sol.alpha is None else np.asarray(sol.alpha)
        if r.step % 10 == 0 or sweeps > 1 or not ok:
            print(f"step {r.step:3d}  eps11={r.t * EPS_MAX:.4e}  sigma11={sig:7.3f} MPa  max(d)={self.rows[-1][3]:.3f}  "
                  f"alpha_max={al:.3e}  sweeps={sweeps}  mech={ok}  {time.time() - self.t0:6.0f} s", flush=True)
        self.peak = max(self.peak, sig)
        if sig < STOP_RATIO * self.peak:
            raise Failed


def run(key: str) -> None:
    label, matrix = CASES[key]
    materials = [matrix, interphase, fiber]
    print(f"\n=== {label} ===")
    describe_materials(materials)
    curve = LoadCurve(time.time())
    with IncrementalWriter(f"{OUT}/pff_dp_{key}", grid_shape=n, grid_length=L,
                           static_fields={"phase": phase_np.reshape(n).astype(np.float32)},
                           write_every=10, dtype="float32") as writer:
        try:
            solve_phasefield_fracture_incremental(
                n, L, phase, materials, jnp.zeros((3, 3)).at[0, 0].set(EPS_MAX), l0, None,
                jnp.zeros(Nv), jnp.zeros(Nv),
                formulation="displacement",                  # Newton path of the plastic matrix
                control=free_surface_control(0, 0),          # free lateral surfaces
                stepping="automatic", dt_init=0.0025, dt_max=0.0025, dt_min=1.0e-4,
                factor_dec=0.25, max_cutbacks=5, max_steps=600,
                toler_lin=1.0e-4, toler_outer=1.0e-4, maxiter_lin=1000,
                toler_helm=1.0e-4, maxiter_helm=300,
                toler_nr=1.0e-6, maxiter_nr=40,
                eta=0.0, d_thres=0.95,
                maxiter_st=10, rise_abort=4,                 # fail fast at the crack onset, then cut back
                snap_maxiter_st=300,                         # the increment at dt_min runs the crack to arrest
                warm_start=True, accel_outer=True, accelerator="anderson",
                observers=[writer, curve],
            )
        except Failed:
            print("The cell has failed: stress below 10 % of the peak.")
        except RuntimeError as err:
            # A snap step that does not settle in its sweep budget: keep the path up to there.
            print(f"Load path ended early: {err}")
    with open(f"{OUT}/pff_dp_{key}.csv", "w", newline="") as f:
        csv.writer(f).writerows([COLUMNS, *curve.rows])
    np.savez(f"{OUT}/pff_dp_{key}_last.npz", d=curve.d, alpha=np.zeros(Nv) if curve.alpha is None else curve.alpha)
    sig = np.array([r[2] for r in curve.rows])
    i = int(np.argmax(sig))
    print(f"{label}: strength {sig[i]:.1f} MPa at {curve.rows[i][1] * 100:.3f} % strain, {len(sig)} increments, "
          f"{time.time() - curve.t0:.0f} s -> {OUT}/pff_dp_{key}.xdmf")


def figure() -> None:
    """Load curves of the finished cases; damage and plastic strain of the last plastic case, fibers gray."""
    done = [k for k in CASES if os.path.exists(f"{OUT}/pff_dp_{k}.csv")]
    if not done:
        return
    use_style()
    extent = [0, L[0] * 1e3, 0, L[1] * 1e3]
    fib = phase_np.reshape(n)[:, :, 0].T == 2
    gray = ListedColormap(["#b8b8b8"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for k, c, ls in zip(CASES, plasma_colors(3), ("--", "-", "-")):
        if k in done:
            a = np.genfromtxt(f"{OUT}/pff_dp_{k}.csv", delimiter=",", names=True)
            axes[0].plot(np.r_[0.0, a["eps11"]] * 100, np.r_[0.0, a["sigma11"]], ls, color=c, label=CASES[k][0])
    axes[0].set_xlabel(r"$\bar\varepsilon_{11}$ [%]")
    axes[0].set_ylabel(r"$\bar\sigma_{11}$ [MPa]")
    axes[0].set_title("Macroscopic response")
    axes[0].legend()
    show = next((k for k in ("dp0", "dp2", "brittle") if k in done))
    z = np.load(f"{OUT}/pff_dp_{show}_last.npz")
    al = z["alpha"].reshape(n)[:, :, 0].T
    panels = ((z["d"].reshape(n)[:, :, 0].T, 1.0, "damage [-]", f"Damage, {CASES[show][0]}"),
              (al, float(np.percentile(al[~fib], 99.5)) or 1.0, "accumulated plastic strain [-]",
               f"Plastic strain, {CASES[show][0]}"))
    for ax, (field, vmax, label, title) in zip(axes[1:], panels):
        im = ax.imshow(np.ma.masked_where(fib, field), origin="lower", extent=extent, cmap="plasma", vmin=0, vmax=vmax)
        ax.imshow(np.ma.masked_where(~fib, np.ones_like(field)), origin="lower", extent=extent, cmap=gray,
                  interpolation="nearest")
        ax.grid(False)
        ax.set_xlabel("x [µm]")
        ax.set_ylabel("y [µm]")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(label)
    save_figure(fig, f"{OUT}/pff_dp_damage.png")
    print(f"Saved plot to {OUT}/pff_dp_damage.png")


if __name__ == "__main__":
    for key in (sys.argv[1:] or list(CASES)):
        run(key)
    figure()
