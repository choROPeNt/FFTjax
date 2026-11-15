# CLAUDE.md

Project guidance for Claude Code sessions in this repo. Keep entries here
short and factual; the long-form reasoning lives in the per-study handoffs
under `sim/sim/*/HANDOFF.md`. Solver findings for DP + phase-field fracture
(what converges, what was tried and failed) are logged in `FINDINGS.md`; code
defects and performance issues of that solver path, with their status, in
`CODE_REVIEW.md`.

## Running things

- Scripts and tests are run **from the repo root** with `.venv/bin/python`
  (they do `sys.path.insert(0, "src")`).
- Tests are plain scripts, not pytest: `.venv/bin/python test/<name>.py`.
- Long GPU jobs must be launched detached — `setsid nohup ... < /dev/null &`.
  A Claude session ending has twice killed every GPU job it had started.

## Phase-field fracture: the eta viscosity

**eta is a MODELLING parameter in load-fraction units, not a free solver
knob. Its numerical value only means something together with the config's
target strain.**

eta enters the damage solve only as `eta/dt`
(`eta_dt` in `src/solvers/elliptic/scalar.py`), and `dt` there is the **load fraction**
`t` in `[0, 1]` — not strain, and not physical time. Two configs with
different `eps_bar` at `t = 1` therefore need different eta for the same
physics.

Two quantities must be preserved when porting eta between configs:

| invariant | expression | why |
|---|---|---|
| stabilization | `eta / dt` | sets the staggered map's gain; what a cutback raises |
| damage lag, in strain | `eta / (Gc/l0) * eps_target` | the rate-dependence eta introduces |

They scale differently, so **a single eta satisfies both only if the configs
use the same strain per step** (`dt_max * eps_target`). Keep new configs at
**0.05% strain per step** and the conversion stays a single factor.

**Pinned values** (Gc/l0 = 4.0 N/mm², 0.05% strain per step; the step was
0.2% until 2026-11-14, eta is unchanged):

| config | eps_target | dt_max | eta | eta/dt | lag |
|---|---|---|---|---|---|
| `fracture_mini_eta_sweep.yaml` | 10% | 0.005 | **0.025** | 5 | 0.0625% |
| BD-Z 60^3 (`sim/sim/16_snap_cost/configs/z_cap1000_dt01.yaml`) | 5% | 0.01 | **0.05** | 5 | 0.0625% |
| `fracture_uni_transverse_pp.yaml`, `fracture_drucker_prager_example.yaml` | 2% | 0.025 | **0.125** | 5 | 0.0625% |

**eta** was pinned by the 10-run sweep in `sim/sim/12_mini_eta/` (uni/bi/tri
× eta, 2026-09-19), run at 0.2% strain per step. There the error is linear in
eta; at 0.025 mini units it is +0.5 to +0.9% on peak stress and dissipated
work against the eta → 0 limit, versus +2 to +3.6% at 4× that eta. Full
evidence and method: section 00 of `sim/sim/12_mini_eta/HANDOFF.md`.

**The step** was pinned by `sim/sim/16_snap_cost/` (BD-Z 60^3, `FINDINGS.md`
F33). At 0.2% per step a crack crosses the section inside one increment and
the crack pattern changes (one crack instead of two, 29% less post-peak
work), with the pinned eta and with 4× eta. At 0.05% and below the peak and
the pattern are converged, with eta/4 as well. The curve between the peak and
the end of the snap is not: half the step raises the work in that interval by
8%, a quarter of eta lowers it by 14%. **Quote that interval as
regularization-dependent.**

**Two traps:**

1. **Changing a config's target strain silently changes the model.** Raise
   `eps_bar` and leave eta alone, and the damage lag scales with it while
   `eta/dt` shifts — a different constitutive response, a probably-less-stable
   run, and nothing in the log to say so. Rescale eta and `dt_max` together.
2. **`eta: 1.0e-6` in an older config means eta is inert, not "small".** It
   does not regularize anything; an unstable softening increment diverges at
   any dt. Any new fracture run needs the pinned value for its target strain.

The durable fix is to divide by the strain increment rather than the
load-fraction increment, so eta transfers 1:1 between configs. That is a model
change — decide it before tuning further production values.

## Phase-field fracture: other settings that are not free

- **`maxiter_st: 1000`** is a safety net, not a budget. An attempt that runs
  out of sweeps is discarded and re-run from scratch, and cutting the step
  does not shorten a jump (`FINDINGS.md` F30). At 40 the rejected attempts
  took 58-76% of wall time, at 20 the runs entered a cutback death spiral, at
  200 BD-Z 60^3 spent 1,000 of its 1,727 sweeps on them. At 0.05% strain per
  step the longest increment of BD-Z 60^3 took 79 sweeps. **Not a way through
  a snap at a larger step:** at 0.2% the snap is one increment of 250 sweeps
  and ends in a different crack pattern (F31, F33).
- **`toler_st_abs: 3e-3`** on the 3D cells. On identical steps through the
  BD-Z 60^3 snap it gives the curve of 1e-3 within 0.05 MPa after the snap and
  0.5% in work, in 30% fewer sweeps, at 0.2% and at 0.05% strain per step; at
  24^3, 3e-4 / 1e-3 / 3e-3 agree within 0.23 MPa (`FINDINGS.md` F34). It is a
  threshold on the damage change per sweep and can stop a slowly running
  crack: one burst at 60^3 came one step late (1.0 MPa at one load point).
  **Not for the 2D example config**, which keeps `1e-4`: there both bursts
  came a step late with 3e-3 (10 MPa at one load point), while 1e-3 agrees
  with 1e-4 within 0.13 MPa. Check a new kind of cell before relying on it.
- **`toler_lin: 1e-3`, `maxiter_cg: 4000`, `newton_line_search: 4`** for a
  Drucker-Prager matrix (the Newton path), all three together. `toler_lin` is
  there only the accuracy of each Newton correction; equilibrium is set by
  `toler_nr`. With `1e-7` / `500` and full steps BD-Z 60^3 had a failed Newton
  in 97 of 761 sweeps, with these in 0 of 2,397, at the same cost per sweep
  (`FINDINGS.md` F25, F27). **Not for a brittle (linear-path) config:** there
  `toler_lin` is the accuracy of the mechanics solve itself.
- **`d_cap: 0.975`** is a conditioning regularization and a deliberate
  modelling change. Quote it alongside any result — a crack never fully opens
  and dissipated energy is slightly under-counted.
- **`Gc` is tied to `l0`.** Changing `l0` requires rescaling `Gc` with it;
  what controls AT2 damage growth is the ratio `Gc/l0`. See the header of
  `configs/simulation/fracture_tangled_pp.yaml`.
- **Shear-free (uniaxial stress) BC** needs off-diagonal `control` entries set
  to 1, e.g. `[[0,1,1],[1,1,1],[1,1,1]]` for X loading. Holding shear *strain*
  at zero instead locks an inclined crack band and props up the softening
  tail. This path depends on `sm2sv` returning the adjoint of `sv2sm`
  (`src/solvers/elliptic/vector/mixed_bc.py`) — without it the bordered CG operator is
  asymmetric whenever shear is stress-controlled.

## Git

- No commit attribution: no `Co-Authored-By` or "Generated with Claude Code"
  lines on commits or PRs. Enforced in `settings.json`.
- `sim/` is a symlink to a Windows drive and is **not in git**.
