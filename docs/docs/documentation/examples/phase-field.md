# Phase-Field Fracture (AT2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/choROPeNt/FFTjax/blob/main/notebooks/damage_fracture/pff-damage.ipynb)

A minimal walkthrough of FFTjax's staggered phase-field fracture solver (`fftjax.problems.phasefield_fracture.solve_phasefield_fracture`)
on a **randomly-packed circular carbon-fiber composite** with three phases (matrix, interphase,
fiber), generated with `fftjax.generation.rve.make_random_composite_rve`
([Catalanotti 2016](https://doi.org/10.1016/j.compstruct.2015.11.039)) at a target fiber volume
fraction of 55 %, loaded in transverse tension until it fails in a **sharp snap-through**.

Two coupled PDEs are solved, staggered: mechanical equilibrium with a damage-degraded stress,

$$
\nabla \cdot \sigma(\mathbf{x}) = 0, \qquad
\sigma = \frac{\partial \psi}{\partial \varepsilon} = g(d)\,\frac{\partial \psi^+}{\partial \varepsilon} + \frac{\partial \psi^-}{\partial \varepsilon}, \qquad
\varepsilon = \tfrac12\big(\nabla u + \nabla u^\top\big),
$$

and the AT2 damage evolution equation — stationarity of the regularized fracture energy
$\Pi = \int_\Omega \psi(\varepsilon, d)\,dV + G_c\!\int_\Omega\!\big[\tfrac{d^2}{2\ell_0} + \tfrac{\ell_0}{2}|\nabla d|^2\big]\,dV$
with respect to $d$:

$$
\frac{G_c}{\ell_0}\,d \;-\; G_c\,\ell_0\,\Delta d \;=\; -g'(d)\,H, \qquad d \ge d_{\text{prev}} \ \text{(irreversibility)}.
$$

Here $g(d) = (1-k_{res})(1-d)^2 + k_{res}$ is the AT2 degradation function, $\psi^+$ is the tensile
part of the elastic strain energy density
([Amor, Marigo & Maurini 2009](https://doi.org/10.1016/j.jmps.2009.04.011) volumetric-deviatoric
split), and $H$ is a history variable enforcing irreversibility via the *hybrid* scheme
([Steinke & Kaliske 2019](https://doi.org/10.1007/s00466-018-1635-0)) rather than
$H=\max_{s\le t}\psi^+(s)$, which over-widens the diffuse process zone. Full derivation:
[Damage & Fracture Solvers](../theory/coupled/fracture.md).

The setup follows the application study of the FFTjax paper, scaled down to a synthetic cell of
315 × 312 voxels (0.2 µm, 35 voxels per fiber diameter):

| Ingredient | Setting | Why |
|---|---|---|
| Toughness from strength | matrix 95 MPa, interphase 43 MPa; $G_c = 3\,\ell_0\,(16\,\sigma_c/9)^2/E$ | the AT2 strength of a homogeneous bar at the chosen $\ell_0$ = 3 voxels = 0.6 µm |
| Interphase | shell of thickness $\ell_0$ around each fiber, matrix stiffness | debonding starts there |
| Fiber | `k_res=1.0`, toughness of the interphase | unbreakable, and the damage field is not pinned at its surface |
| Free lateral surfaces | `control=free_surface_control(0, 0)` | only $\bar\varepsilon_{11}$ is driven, all other mean stresses are zero: a through crack unloads the cell |
| No viscosity | `eta=0.0` | nothing delays the crack |
| Snap step | `maxiter_st=10`, `snap_maxiter_st=300`, automatic stepping down to `dt_min` | cutbacks locate the onset; the increment at `dt_min` lets the crack run to arrest at fixed load |
| Warm start | `warm_start=True`, `accel_outer=True` | each mechanical solve and each zero-stress correction starts from the previous one |

The matrix and interphase use `fftjax.materialmodels.phasefield.isotropic.PhaseFieldIsotropic`,
which derives $\sigma$ and the tangent as automatic derivatives of $\psi$, so the compressive
branch $\psi^-$ is never degraded. The fiber stays `TransverseIsotropic`. The toughness differs
between the phases, so `solve_phasefield_fracture` uses the heterogeneous-$G_c$ damage solve.

```python
import os
import fftjax.utils.precision  # side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np

from fftjax.generation.rve import make_random_composite_rve

phi_target = 0.55           # target fiber volume fraction
r_fiber    = 0.0035         # fiber radius [mm]
vox        = 0.0002         # target voxel size [mm]: 35 voxels per fiber diameter
L0_VOXELS  = 3              # phase-field length scale in voxels
interphase_thickness = L0_VOXELS * vox   # shell of thickness l0 [mm]

phase_raw, n, L, phi_fiber_act, centres = make_random_composite_rve(
    phi=phi_target,
    r_fiber=r_fiber,
    dx=vox,
    size_in_r=15,   # domain side ~ 15*r_fiber (Catalanotti 2016 convention)
    nz=1,
    K=15,           # perturbation iterations (K>10 -> fully randomised)
    seed=67,
    interphase_thickness=interphase_thickness,
    min_gap=4 * vox,   # smallest gap between fiber surfaces
)

# remap 0=matrix,1=fiber,2=interphase (generator's own labeling) -> 0=matrix,
# 1=interphase,2=fiber (this notebook's convention, see markdown above)
phase_np = np.where(phase_raw == 1, 2, np.where(phase_raw == 2, 1, 0)).astype(np.uint8).reshape(-1)

Nv = int(np.prod(n))
dx = tuple(Li / ni for Li, ni in zip(L, n))

phi = float((phase_np == 2).mean())  # fiber volume fraction

from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.materialmodels.assembly import describe_materials
from fftjax.materialmodels.phasefield.isotropic import PhaseFieldIsotropic

l0 = L0_VOXELS * dx[0]   # length scale [mm]

def toughness(strength, E):
    """Effective Gc [N/mm] of the AT2 model for a tensile strength [MPa] at l0."""
    return 3.0 * l0 * (16.0 * strength / 9.0) ** 2 / E

E_m, nu_m = 2890.0, 0.34
Gc_matrix = toughness(95.0, E_m)
Gc_interphase = toughness(43.0, E_m)

matrix = PhaseFieldIsotropic(E=E_m, nu=nu_m, Gc=Gc_matrix, k_res=1.0e-4, name="epoxy matrix")
interphase = PhaseFieldIsotropic(E=E_m, nu=nu_m, Gc=Gc_interphase, k_res=1.0e-4, name="interphase")
fiber = TransverseIsotropic(
    E_L=242.0e3, E_T=15.0e3, G_LT=15.0e3, nu_LT=0.2, nu_TT=0.0714,   # G_TT = 7 GPa
    k_res=1.0, Gc=Gc_interphase, name="carbon fiber",
)
materials = [matrix, interphase, fiber]

phase = jnp.array(phase_np)

print(f"l0 = {l0 * 1e3:.2f} um, Gc matrix = {Gc_matrix:.3e} N/mm, Gc interphase = {Gc_interphase:.3e} N/mm")
describe_materials(materials)

from typing import cast

from fftjax.problems.phasefield_fracture import PhaseFieldFractureIncrement, solve_phasefield_fracture_incremental
from fftjax.problems.utils.loadcases import free_surface_control
from fftjax.utils.io.xdmf_writer import IncrementalWriter

EPS_MAX = 3.0e-2      # strain at t = 1, a ceiling: the run stops when the cell has failed
STOP_RATIO = 0.1      # stop below this share of the peak stress

eps_bar_target = jnp.zeros((3, 3)).at[0, 0].set(EPS_MAX)

output_dir = "output/notebooks"
os.makedirs(output_dir, exist_ok=True)


class Failed(Exception):
    """Raised by the observer to end the load path."""


class LoadCurve:
    """Observer: one row per accepted increment, the last damage field, stop after failure."""

    def __init__(self):
        self.rows, self.d, self.peak = [], None, 0.0

    def __call__(self, r):
        sol = cast(PhaseFieldFractureIncrement, r.solution)
        sig = float(jnp.mean(sol.sigma[0, 0]))
        sweeps = int(sol.staggered.iterations)
        self.rows.append((r.step, r.t * EPS_MAX, sig, float(jnp.max(sol.d)), sweeps))
        self.d = np.asarray(sol.d)
        if r.step % 10 == 0 or sweeps > 1:
            print(f"step {r.step:3d}  eps11={r.t * EPS_MAX:.4e}  sigma11={sig:7.3f} MPa  "
                  f"max(d)={float(jnp.max(sol.d)):.3f}  sweeps={sweeps}")
        self.peak = max(self.peak, sig)
        if sig < STOP_RATIO * self.peak:
            raise Failed


curve = LoadCurve()
with IncrementalWriter(f"{output_dir}/pff_damage_patch", grid_shape=n, grid_length=L,
                       static_fields={"phase": phase_np.reshape(n).astype(np.float32)},
                       write_every=10, dtype="float32") as writer:
    try:
        solve_phasefield_fracture_incremental(
            n, L, phase, materials, eps_bar_target, l0, None, jnp.zeros(Nv), jnp.zeros(Nv),
            control=free_surface_control(0, 0),          # free lateral surfaces
            stepping="automatic", dt_init=0.0025, dt_max=0.0025, dt_min=1.0e-4,
            factor_dec=0.25, max_cutbacks=5, max_steps=600,
            toler_lin=1.0e-4, toler_outer=1.0e-4, maxiter_lin=1000,
            toler_helm=1.0e-4, maxiter_helm=300,
            eta=0.0, d_thres=0.95,
            maxiter_st=10, rise_abort=4,                 # fail fast at the crack onset, then cut back
            snap_maxiter_st=300,                         # the increment at dt_min runs the crack to arrest
            warm_start=True, accel_outer=True, accelerator="anderson",
            observers=[writer, curve],
        )
    except Failed:
        print("\nThe cell has failed: stress below 10 % of the peak.")

step, eps11, sigma11, d_max, sweeps = (np.array(c) for c in zip(*curve.rows))
i_peak = int(np.argmax(sigma11))
print(f"strength {sigma11[i_peak]:.1f} MPa at {eps11[i_peak] * 100:.3f} % strain, "
      f"{len(step)} increments, largest sweep count {sweeps.max()}")
print(f"Fields: {output_dir}/pff_damage_patch.xdmf (ParaView, reader 'Xdmf3ReaderT')")
```

```text title="Output"
grid n : (315, 312, 1)
domain L [mm]: (0.06292, 0.06228, 0.0002)
phi (fiber volume fraction): 0.5502
phase fractions -- matrix: 0.2480  interphase: 0.2017  fiber: 0.5502
l0 = 0.60 um, Gc matrix = 1.774e-02 N/mm, Gc interphase = 3.635e-03 N/mm
phase 0: PhaseFieldIsotropic (epoxy matrix): E=2.89e+03, nu=0.34, Gc=0.0177, k_res=0.0001, split=amor
phase 1: PhaseFieldIsotropic (interphase): E=2.89e+03, nu=0.34, Gc=0.00364, k_res=0.0001, split=amor
phase 2: TransverseIsotropic (carbon fiber): E_L=2.42e+05  E_T=1.5e+04  G_LT=1.5e+04  G_TT=7e+03  nu_LT=0.2  nu_TT=0.0714
Solver : staggered accelerator = AndersonAccelerator(depth=5, reg=1.0e-10, steps=0, accelerated=0, rejected=0)
step  10  eps11=7.5000e-04  sigma11=  5.030 MPa  max(d)=0.002  sweeps=1
step  20  eps11=1.5000e-03  sigma11= 10.045 MPa  max(d)=0.007  sweeps=1
step  30  eps11=2.2500e-03  sigma11= 15.028 MPa  max(d)=0.016  sweeps=1
step  40  eps11=3.0000e-03  sigma11= 19.961 MPa  max(d)=0.029  sweeps=1
step  50  eps11=3.7500e-03  sigma11= 24.828 MPa  max(d)=0.046  sweeps=1
step  60  eps11=4.5000e-03  sigma11= 29.608 MPa  max(d)=0.068  sweeps=1
step  70  eps11=5.2500e-03  sigma11= 34.282 MPa  max(d)=0.096  sweeps=1
step  80  eps11=6.0000e-03  sigma11= 38.826 MPa  max(d)=0.131  sweeps=1
step  90  eps11=6.7500e-03  sigma11= 43.213 MPa  max(d)=0.176  sweeps=1
step 100  eps11=7.5000e-03  sigma11= 47.411 MPa  max(d)=0.235  sweeps=1
step 110  eps11=8.2500e-03  sigma11= 51.377 MPa  max(d)=0.316  sweeps=1
step 112  eps11=8.4000e-03  sigma11= 52.050 MPa  max(d)=0.345  sweeps=2
step 115  eps11=8.6250e-03  sigma11= 53.157 MPa  max(d)=0.383  sweeps=2
step 117  eps11=8.7750e-03  sigma11= 53.875 MPa  max(d)=0.413  sweeps=2
step 119  eps11=8.9250e-03  sigma11= 54.578 MPa  max(d)=0.447  sweeps=2
step 120  eps11=9.0000e-03  sigma11= 54.914 MPa  max(d)=0.470  sweeps=2
step 121  eps11=9.0750e-03  sigma11= 55.251 MPa  max(d)=0.494  sweeps=2
step 122  eps11=9.1500e-03  sigma11= 55.551 MPa  max(d)=0.542  sweeps=3
step 123  eps11=9.2250e-03  sigma11= 55.863 MPa  max(d)=0.592  sweeps=3
step 125  eps11=9.2719e-03  sigma11= 55.989 MPa  max(d)=0.810  sweeps=4
step 126  eps11=9.2749e-03  sigma11= 55.382 MPa  max(d)=1.000  sweeps=19
step 130  eps11=9.3114e-03  sigma11= 55.568 MPa  max(d)=1.000  sweeps=1
step 138  eps11=9.4770e-03  sigma11= 53.929 MPa  max(d)=1.000  sweeps=59
step 140  eps11=9.4883e-03  sigma11= 53.982 MPa  max(d)=1.000  sweeps=1
step 146  eps11=9.6968e-03  sigma11= 54.970 MPa  max(d)=1.000  sweeps=2
step 147  eps11=9.7718e-03  sigma11= 55.271 MPa  max(d)=1.000  sweeps=2
step 150  eps11=9.8217e-03  sigma11= 55.424 MPa  max(d)=1.000  sweeps=1
step 152  eps11=9.8292e-03  sigma11=  3.307 MPa  max(d)=1.000  sweeps=128

The cell has failed: stress below 10 % of the peak.
strength 56.3 MPa at 0.947 % strain, 152 increments, largest sweep count 128
Fields: output/notebooks/pff_damage_patch.xdmf (ParaView, reader 'Xdmf3ReaderT')
```

![Phase-field fracture of a CFRP cell: phases, macroscopic response with the snap-through, damage field](/img/examples/pff_damage_cfrp.png)

The response is almost linear up to the strength of 56.3 MPa at 0.947 % strain. Damage grows in
the interphase shells from the start (`max(d)` reaches 0.5 at 0.91 % strain), which bends the
curve slightly. Then three things happen:

1. **First debonds** (increments 126 and 138). A crack opens along single interphase shells and
   arrests; the stress drops by 0.6 and 2.4 MPa. Each of these increments is a snap step at
   `dt_min` (19 and 59 sweeps).
2. **Reloading.** The cell carries load again, up to about 55.4 MPa.
3. **Snap-through** (increment 152). At 0.983 % strain the debonds link up through the matrix
   ligaments into one crack across the whole cell. Within this single increment of
   $3\cdot10^{-6}$ strain the stress falls from 55.4 to 3.3 MPa (128 sweeps).

The drop is vertical in the response curve because the load is held while the crack runs. With
all strain components prescribed (`control=None`) the cell could not contract laterally and
would keep carrying load after the crack; with a viscosity `eta > 0` the drop would be spread
over many increments.

The run takes about 15 minutes on a laptop CPU; roughly two thirds of that is the last snap step.
The path up to the first debond is reproducible to the printed digits. After it the increment
sequence varies slightly from run to run: in three runs the final snap fell at 0.975 to 0.983 %
strain, with a residual stress of 3.2 to 3.3 MPa.

:::note[Reproducing]
Code, output and figure of this page come from
[`notebooks/damage_fracture/pff-damage.ipynb`](https://github.com/choROPeNt/FFTjax/blob/main/notebooks/damage_fracture/pff-damage.ipynb)
(Colab badge above); there is no separate `examples/` script. If the notebook changes, run it
again and update the pasted output and the image.
:::

## Next steps

- Try a different `seed` or `phi_target`: packing and fiber content shift where the crack starts
  and the strength.
- Set `control=None` and compare the post-peak response.
- Switch `warm_start` off and compare the run time of the snap step.
- Theory: [Phase-field fracture](../theory/coupled/fracture.md), in particular the staggered loop
  and its warm start.
- The paper's full chain (cure, fracture, permeation on micrograph windows):
  `scripts/paper/spr_simulate.py` with `configs/simulation/spr_simulate.yaml`.
