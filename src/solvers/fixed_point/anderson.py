"""
Accelerators for a fixed point x = G(x), used on the staggered
mechanics<->damage loop (x the damage field, G one sweep). Picard staggering
converges linearly and stalls near snap-through (measured on a 94x98 plastic
RVE: 2 3 5 7 7 8 12 16 32 44 sweeps per increment). Both reuse the (x_k,
G(x_k)) pairs the loop produces anyway: no extra sweep, no Jacobian.

- AndersonAccelerator: Anderson mixing, Type-II (Walker & Ni 2011),
  unconstrained least squares on residual differences, damped by beta.
- NGMRESAccelerator: constrained least squares on the residuals
  (sum alpha = 1), a recombination of past map values; DAMASK's outer
  ``-snes_type ngmres`` (Schneider & Kaestner 2025). Robust to collinear
  residuals and exact at a fixed point.

Usage: ``acc.reset(floor=d_n)`` once per increment, then ``x = acc.step(x,
G(x))`` per sweep; the first step returns G(x), so depth 1 is Picard.

Beyond the textbook versions:

- The iterate is clamped to ``bounds`` and to ``floor`` (the increment's
  starting damage): extrapolation may otherwise leave [0, 1] or un-crack
  voxels and converge to the wrong state.
- Retrospective safeguard: if the residual an accelerated step produced
  exceeds ``safeguard_factor`` times the previous one, fall back to Picard
  and restart (``n_rejected``). A prospective step-length test is wrong --
  it rejected 497 of 499 good steps on a linear fixed point with spectral
  radius 0.97. Do not reintroduce it.

NumPy, not JAX, on purpose: O(depth^2) work on host vectors the loop pulls
anyway (~0.1% of a sweep at depth 5 on 3.5M voxels), and no jit boundary.
"""

from __future__ import annotations

import numpy as np


class Accelerator:
    """
    History, clamping and safeguard shared by both accelerators; subclasses
    implement ``_extrapolate(x, g)`` (None falls back to Picard).
    """

    def __init__(self, depth: int = 5, reg: float = 1e-10,
                 bounds: tuple[float, float] | None = (0.0, 1.0),
                 safeguard_factor: float = 2.0):
        if depth < 1:
            raise ValueError(f"depth={depth} must be >= 1 (depth 1 is plain Picard)")
        if reg < 0.0:
            raise ValueError(f"reg={reg} must be >= 0")
        if safeguard_factor <= 1.0:
            raise ValueError(
                f"safeguard_factor={safeguard_factor} must be > 1 -- it is the "
                "factor by which the residual may GROW after an accelerated "
                "step before that step is judged harmful, so <= 1 restarts on "
                "any step that is not monotonically improving, which Anderson "
                "legitimately is not"
            )
        self.depth = int(depth)
        self.reg = float(reg)
        self.bounds = bounds
        self.safeguard_factor = float(safeguard_factor)
        self.reset()

    def reset(self, floor: np.ndarray | None = None) -> None:
        """
        Drop the history; once per load increment (the fixed point moves with the
        load). ``floor`` is the increment's starting damage (None: no floor).
        """
        self._X: list[np.ndarray] = []
        self._G: list[np.ndarray] = []
        self._F: list[np.ndarray] = []
        self._floor = None if floor is None else np.asarray(floor, dtype=float).copy()
        self._norm_f_prev: float | None = None
        self._last_accelerated = False
        self.n_steps = 0
        self.n_rejected = 0
        self.n_accelerated = 0

    # ── clamping ────────────────────────────────────────────────────────
    def _clamp(self, x: np.ndarray) -> np.ndarray:
        if self._floor is not None:
            x = np.maximum(x, self._floor)
        if self.bounds is not None:
            x = np.clip(x, self.bounds[0], self.bounds[1])
        return x

    # ── the shared driver ───────────────────────────────────────────────
    def step(self, x, g):
        """
        One update from x (the sweep's start) and g = G(x) (its output), both (Nv,).
        Returns the next iterate, clamped to ``bounds`` and ``floor``; g itself on
        the first call, on a degenerate least-squares solve and when the safeguard
        rejects.
        """
        x = np.asarray(x, dtype=float).ravel()
        g = np.asarray(g, dtype=float).ravel()
        f = g - x
        norm_f = float(np.linalg.norm(f))
        self.n_steps += 1
        picard = self._clamp(g)

        # Retrospective safeguard: this residual judges the PREVIOUS accelerated step.
        if (self._last_accelerated and self._norm_f_prev is not None
                and norm_f > self.safeguard_factor * self._norm_f_prev):
            self.n_rejected += 1
            self._X, self._G, self._F = [x.copy()], [g.copy()], [f.copy()]
            self._norm_f_prev = norm_f
            self._last_accelerated = False
            return picard

        self._X.append(x.copy())
        self._G.append(g.copy())
        self._F.append(f.copy())
        if len(self._X) > self.depth:
            self._X.pop(0)
            self._G.pop(0)
            self._F.pop(0)
        self._norm_f_prev = norm_f

        if len(self._X) < 2:
            self._last_accelerated = False
            return picard        # nothing to extrapolate from yet

        cand = self._extrapolate()
        if cand is None or not np.all(np.isfinite(cand)):
            self.n_rejected += 1
            self._flush()
            self._last_accelerated = False
            return picard

        self.n_accelerated += 1
        self._last_accelerated = True
        return self._clamp(cand)

    def _flush(self) -> None:
        """Keep only the newest pair -- a rejected step means the window is
        misleading, but the latest sweep is still valid information."""
        self._X = self._X[-1:]
        self._G = self._G[-1:]
        self._F = self._F[-1:]

    def _extrapolate(self):
        raise NotImplementedError

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(depth={self.depth}, reg={self.reg:.1e}, "
                f"steps={self.n_steps}, accelerated={self.n_accelerated}, "
                f"rejected={self.n_rejected})")


class AndersonAccelerator(Accelerator):
    """
    Anderson mixing, Type-II (Walker & Ni 2011).

    Parameters
    ----------
    depth : history window (1 = Picard)
    beta  : damping in (0, 1]; lower trades rate for robustness at snap-through
    reg   : Tikhonov parameter, relative to trace(dF^T dF)/m
    bounds, safeguard_factor : see Accelerator
    """

    def __init__(self, depth: int = 5, beta: float = 1.0, reg: float = 1e-10,
                 bounds: tuple[float, float] | None = (0.0, 1.0),
                 safeguard_factor: float = 2.0):
        if not 0.0 < beta <= 1.0:
            raise ValueError(f"beta={beta} must be in (0, 1]")
        self.beta = float(beta)
        super().__init__(depth=depth, reg=reg, bounds=bounds,
                         safeguard_factor=safeguard_factor)

    def _extrapolate(self):
        # Successive differences, columns oldest -> newest.
        dX = np.stack([self._X[i + 1] - self._X[i]
                       for i in range(len(self._X) - 1)], axis=1)
        dF = np.stack([self._F[i + 1] - self._F[i]
                       for i in range(len(self._F) - 1)], axis=1)
        f_k = self._F[-1]
        x_k = self._X[-1]

        # Regularizer relative to the mean diagonal: the residual is O(1e-3) damage,
        # so an absolute value would be inert or dominant depending on the stage.
        A = dF.T @ dF
        m = A.shape[0]
        scale = float(np.trace(A)) / m if m else 0.0
        if not np.isfinite(scale) or scale <= 0.0:
            return None
        A = A + self.reg * scale * np.eye(m)
        b = dF.T @ f_k
        try:
            gamma = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return None
        # x_{k+1} = x_k + beta*f_k - (dX + beta*dF) gamma
        return x_k + self.beta * f_k - (dX + self.beta * dF) @ gamma


class NGMRESAccelerator(Accelerator):
    """
    Nonlinear GMRES: alpha = argmin ||F alpha||^2 s.t. 1^T alpha = 1, i.e.
    alpha = (F^T F + reg I)^-1 1 / 1^T (F^T F + reg I)^-1 1, next iterate
    sum_i alpha_i g_i.

    Parameters
    ----------
    depth : history window (1 = Picard)
    reg   : Tikhonov parameter, relative to trace(F^T F)/m
    bounds, safeguard_factor : see Accelerator
    """

    def _extrapolate(self):
        F = np.stack(self._F, axis=1)          # residuals, not differences
        G = np.stack(self._G, axis=1)          # the map values to recombine
        A = F.T @ F
        m = A.shape[0]
        scale = float(np.trace(A)) / m if m else 0.0
        if not np.isfinite(scale) or scale <= 0.0:
            return None
        A = A + self.reg * scale * np.eye(m)
        ones = np.ones(m)
        try:
            y = np.linalg.solve(A, ones)
        except np.linalg.LinAlgError:
            return None
        denom = float(ones @ y)
        if not np.isfinite(denom) or abs(denom) < 1e-300:
            return None
        alpha = y / denom                       # sums to 1 by construction
        return G @ alpha


_ACCELERATORS = {
    "anderson": AndersonAccelerator,
    "ngmres":   NGMRESAccelerator,
}


def build_accelerator(kind: str | None, **kwargs) -> Accelerator | None:
    """
    Accelerator by name, for configs: None/"none"/"picard" -> None (plain
    staggering), "anderson" -> AndersonAccelerator, "ngmres" ->
    NGMRESAccelerator, with ``kwargs``.
    """
    if kind is None or str(kind).lower() in ("none", "picard", ""):
        return None
    key = str(kind).lower()
    if key not in _ACCELERATORS:
        raise ValueError(
            f"unknown staggered accelerator {kind!r}, expected one of "
            f"{list(_ACCELERATORS)} or 'none'"
        )
    return _ACCELERATORS[key](**kwargs)
