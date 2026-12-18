"""
Isotropic hardening laws sigma_y(alpha) for the plasticity models. Every
return mapping reduces to the same scalar equation for the multiplier,

    A - B dlam = sigma_y(alpha_prev + dlam)                              [*]

    J2 radial return   A = q_trial                    B = 3 mu
    DP cone            A = q_trial + 3 a_f p_trial    B = 3 mu + 9 K a_f a_g
    DP apex            A = 3 a_f p_trial              B = 9 K a_f a_g

so [*] is the whole interface: the models own the yield surface, a law owns
sigma_y. With sigma_y non-decreasing [*] has exactly one root; laws without
a closed form (Voce, the exponential tail) use the safeguarded Newton in
IsotropicHardening.solve_return.

Autodiff (inside jacfwd and vmap): discarded branches must stay finite
(hence the floored denominators); the segment selection of a table has zero
derivative, which is correct -- the tangent is exact within a segment and
kinked at breakpoints.
"""

import jax.numpy as jnp
import numpy as np

_EPS_TINY = 1e-12

# Generic solve_return iterations, unrolled (a batched while_loop runs to the
# worst voxel anyway). 32: the doubled bracket can need one bisection per
# halving, and 8 left the non-dilatant apex O(0.5 MPa) off the surface.
_NEWTON_ITERS = 32

# Geometric doublings allowed when bracketing that solve from above -- same
# device, and same count, as plasticity_drucker_prager._BRACKET_DOUBLINGS.
_BRACKET_DOUBLINGS = 8


class IsotropicHardening:
    """
    Base of a law: subclasses define traced ``sigma_y(alpha)``,
    ``dsigma_y(alpha)`` and static ``sigma_y0``, ``sigma_y_max`` (inf if
    unbounded); they may override ``solve_return`` (closed form) and
    ``affine_segments``.
    """

    sigma_y0: float
    # Ceiling of sigma_y (inf unless saturating): with no dilatancy a finite
    # ceiling limits the hydrostatic tension DruckerPrager can reach.
    sigma_y_max: float = float("inf")

    def sigma_y(self, alpha) -> jnp.ndarray:
        raise NotImplementedError

    def dsigma_y(self, alpha) -> jnp.ndarray:
        raise NotImplementedError

    def affine_segments(self) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None:
        """
        Static ``(alpha_lo, sigma_lo, H, alpha_hi)`` of the intervals where
        sigma_y is affine, or None. No longer required by DruckerPrager's rounded
        tip; kept as a property of the law.
        """
        return None

    def solve_return(self, A, B, alpha_prev):
        """
        Solve [*] for dlam >= 0 by safeguarded Newton. R(0) <= 0 is exactly the
        elastic condition, giving dlam = 0 without a branch.

        The upper bracket is found by doubling a linearized seed, not as
        max(R(0), 0)/B: the apex return calls this with B = 0 for a non-dilatant
        material, where that bound is 1e12 too wide and the fixed iteration count
        left the apex stress O(0.5 MPa) off the surface (drucker_prager check 14).
        With B = 0 a root exists only if A <= sigma_y_max; otherwise this is the
        state DruckerPrager._unreachable NaNs out.
        """
        def residual(dlam) -> jnp.ndarray:
            return A - B * dlam - self.sigma_y(alpha_prev + dlam)

        r0 = A - self.sigma_y(alpha_prev)
        # Linearized first step: right to first order, usually no doubling needed.
        seed_slope = jnp.maximum(B + self.dsigma_y(alpha_prev), _EPS_TINY)
        hi = jnp.maximum(jnp.maximum(r0, 0.0) / seed_slope, _EPS_TINY)
        for _ in range(_BRACKET_DOUBLINGS):
            hi = jnp.where(residual(hi) > 0.0, 2.0 * hi, hi)
        # Elastic: r0 <= 0, no doubling fires, the result stays at ~0.
        hi = jnp.where(r0 > 0.0, hi, jnp.zeros_like(hi))
        lo = jnp.zeros_like(hi)
        dlam = 0.5 * (lo + hi)
        best = _BestIterate(dlam)

        for _ in range(_NEWTON_ITERS):
            r = residual(dlam)
            best.offer(dlam, r)
            dr: jnp.ndarray = -B - self.dsigma_y(alpha_prev + dlam)
            # R decreasing: r > 0 means the root lies ABOVE dlam.
            lo = jnp.where(r > 0.0, dlam, lo)
            hi = jnp.where(r <= 0.0, dlam, hi)
            slope = jnp.where(jnp.abs(dr) > _EPS_TINY, dr, -1.0)
            dlam_newton = dlam - r / slope
            # Closed bracket test (see DruckerPrager._solve_q_hyperbolic).
            take = (dlam_newton >= lo) & (dlam_newton <= hi)
            dlam = jnp.where(take, dlam_newton, 0.5 * (lo + hi))
        best.offer(dlam, residual(dlam))

        return jnp.maximum(best.x, 0.0)


class _BestIterate:
    """
    The iterate with the smallest |residual| so far, returned by the fixed-count
    safeguarded Newton loops here and in plasticity_drucker_prager. After
    convergence, round-off (or, under jit, two fusions rounding differently)
    can reject the Newton step and bisect AWAY from the found root: the rounded
    tabulated return left f = 0.04 at 1 of 2160 jitted states (check 12). Every
    residual here has one root in its bracket, so the best is the closest.
    """

    def __init__(self, x):
        self.x = x
        self.r = jnp.full_like(x, jnp.inf)

    def offer(self, x, r):
        better = jnp.abs(r) < self.r
        self.x = jnp.where(better, x, self.x)
        self.r = jnp.where(better, jnp.abs(r), self.r)


class LinearHardening(IsotropicHardening):
    """
    sigma_y = sigma_y0 + H alpha, the models' default; solve_return is their
    original closed form, same float grouping (bit for bit).

    Parameters
    ----------
    sigma_y0 : initial yield stress, > 0
    H        : hardening modulus, >= 0 (0 = perfectly plastic)
    """

    def __init__(self, sigma_y0: float, H: float):
        self.sigma_y0 = float(sigma_y0)
        self.H = float(H)
        # H > 0 hardens without bound; H = 0 is perfectly plastic, so the
        # virgin yield stress is also the ceiling.
        self.sigma_y_max = float("inf") if self.H > 0.0 else self.sigma_y0
        if self.sigma_y0 <= 0.0:
            raise ValueError(
                f"LinearHardening: sigma_y0={self.sigma_y0} must be > 0 -- a "
                "material that yields at zero stress has no elastic range"
            )
        if self.H < 0.0:
            raise ValueError(
                f"LinearHardening: H={self.H} < 0 -- softening is not supported "
                "(it makes the return mapping's residual non-monotone, and the "
                "global problem localizes with no regularization in this solver)"
            )

    def sigma_y(self, alpha) -> jnp.ndarray:
        return self.sigma_y0 + self.H * alpha

    def dsigma_y(self, alpha) -> jnp.ndarray:
        return jnp.full_like(jnp.asarray(alpha, dtype=float), self.H)

    def solve_return(self, A, B, alpha_prev):
        # max(f_trial, 0): dlam exactly 0 below yield.
        return jnp.maximum(A - self.sigma_y(alpha_prev), 0.0) / jnp.maximum(
            B + self.H, _EPS_TINY
        )

    def affine_segments(self) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None:
        # One segment covering everything -- affine, and NOT plateauing.
        return (
            jnp.array([0.0]),
            jnp.array([self.sigma_y0]),
            jnp.array([self.H]),
            jnp.array([jnp.inf]),
        )

    def __repr__(self) -> str:
        return f"linear(sigma_y0={self.sigma_y0:.4g}, H={self.H:.4g})"


class PiecewiseLinearHardening(IsotropicHardening):
    """
    Tabulated sigma_y(alpha), linear between rows, perfectly plastic past the
    last one (Abaqus ``*PLASTIC``; ``tail: ideal``; see
    PiecewiseLinearExponentialHardening for ``tail: exponential``).

    Each segment inverts [*] in closed form, dlam_j = (A - sig_j - H_j
    (alpha_prev - alpha_j)) / (B + H_j), and exactly one is self-consistent:
    no iteration.

    Cover the strains you will reach: on the plateau the global Newton
    converges much worse (as for H = 0). Compare the driver's max accumulated
    plastic strain with the last row.

    Parameters
    ----------
    table : ``(plastic_strain, yield_stress)`` rows, at least two, the first at 0
    """

    def __init__(self, table):
        tab = np.asarray([[float(a), float(s)] for a, s in table], dtype=float)
        if tab.ndim != 2 or tab.shape[1] != 2:
            raise ValueError(
                f"PiecewiseLinearHardening: table must be (plastic_strain, "
                f"yield_stress) pairs, got shape {tab.shape}"
            )
        if tab.shape[0] < 2:
            raise ValueError(
                f"PiecewiseLinearHardening: table has {tab.shape[0]} row(s), "
                "needs at least 2 -- a single row is perfect plasticity, which "
                "is LinearHardening(sigma_y0, H=0)"
            )
        a, s = tab[:, 0], tab[:, 1]
        # A transposed table (stress where strain belongs) is still numbers; real
        # yield stresses are never 0, so this catches it.
        if a[0] != 0.0:
            raise ValueError(
                f"PiecewiseLinearHardening: first row is at plastic strain "
                f"{a[0]}, must be 0.0. Columns are (plastic_strain, "
                "yield_stress) -- plastic strain FIRST; a table entered as "
                "(yield_stress, plastic_strain) fails exactly here"
            )
        if np.any(np.diff(a) <= 0.0):
            raise ValueError(
                "PiecewiseLinearHardening: plastic strain column must be "
                f"strictly increasing, got {a.tolist()}"
            )
        if np.any(s <= 0.0):
            raise ValueError(
                f"PiecewiseLinearHardening: yield stresses must be > 0, got {s.tolist()}"
            )
        if np.any(np.diff(s) < 0.0):
            raise ValueError(
                "PiecewiseLinearHardening: yield stress column must be "
                f"non-decreasing, got {s.tolist()} -- softening is not supported "
                "(it makes the return mapping's residual non-monotone, so the "
                "segment containing the root is no longer unique, and the global "
                "problem localizes with no regularization in this solver)"
            )

        # n rows -> n segments: n-1 interpolated plus a final plateau (H = 0), so a
        # voxel past the data cannot harden into extrapolation.
        H = np.zeros_like(s)
        H[:-1] = np.diff(s) / np.diff(a)
        alpha_hi = np.concatenate([a[1:], [np.inf]])

        self.table = tab
        self.sigma_y0 = float(s[0])
        # The plateau makes every table saturate: past the last row sigma_y is
        # frozen at that row's value, which is therefore the ceiling.
        self.sigma_y_max = float(s[-1])
        self._alpha_lo = jnp.asarray(a)
        self._sigma_lo = jnp.asarray(s)
        self._H = jnp.asarray(H)
        self._alpha_hi = jnp.asarray(alpha_hi)
        self.n_segments = int(tab.shape[0])

    def _segment_index(self, alpha):
        """Index of the segment containing ``alpha`` (clamped at both ends)."""
        idx = jnp.searchsorted(self._alpha_lo, alpha, side="right") - 1
        return jnp.clip(idx, 0, self.n_segments - 1)

    def sigma_y(self, alpha) -> jnp.ndarray:
        j = self._segment_index(alpha)
        return self._sigma_lo[j] + self._H[j] * (alpha - self._alpha_lo[j])

    def dsigma_y(self, alpha) -> jnp.ndarray:
        return self._H[self._segment_index(alpha)]

    def solve_return(self, A, B, alpha_prev):
        # Floored for the tangent: every segment's candidate is evaluated.
        denom = jnp.maximum(B + self._H, _EPS_TINY)
        dlam = (A - self._sigma_lo - self._H * (alpha_prev - self._alpha_lo)) / denom
        alpha_new = alpha_prev + dlam

        # Closed bounds: a root exactly on a breakpoint belongs to both neighbours
        # (same dlam); an open test can reject every segment there.
        valid = (
            (alpha_new >= jnp.maximum(self._alpha_lo, alpha_prev))
            & (alpha_new <= self._alpha_hi)
        )
        j = jnp.argmax(valid)

        # Elastic states have no admissible segment: select the elastic answer.
        f_trial = A - self.sigma_y(alpha_prev)
        return jnp.where(f_trial > 0.0, jnp.maximum(dlam[j], 0.0), 0.0)

    def affine_segments(self) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None:
        return (self._alpha_lo, self._sigma_lo, self._H, self._alpha_hi)

    def __repr__(self) -> str:
        pts = ", ".join(f"({a:.4g}, {s:.4g})" for a, s in self.table)
        return f"piecewise_linear[{self.n_segments} pts: {pts}, then plateau]"


class VoceHardening(IsotropicHardening):
    """
    sigma_y = sigma_y0 + Q (1 - exp(-b alpha)): initial slope Q b, saturating at
    sigma_y0 + Q. Not piecewise affine; DruckerPrager's rounded tip takes its
    general path.

    Parameters
    ----------
    sigma_y0 : initial yield stress, > 0
    Q        : saturation increment, >= 0
    b        : saturation rate, > 0
    """

    def __init__(self, sigma_y0: float, Q: float, b: float):
        self.sigma_y0 = float(sigma_y0)
        self.Q = float(Q)
        self.b = float(b)
        # Bounded: DruckerPrager uses it to decide tensile reachability.
        self.sigma_y_max = self.sigma_y0 + self.Q
        if self.sigma_y0 <= 0.0:
            raise ValueError(
                f"VoceHardening: sigma_y0={self.sigma_y0} must be > 0 -- a "
                "material that yields at zero stress has no elastic range"
            )
        if self.Q < 0.0:
            raise ValueError(
                f"VoceHardening: Q={self.Q} < 0 -- softening is not supported, "
                "for the reason LinearHardening's H < 0 check gives"
            )
        if self.b <= 0.0:
            raise ValueError(
                f"VoceHardening: b={self.b} must be > 0 -- b = 0 leaves "
                "sigma_y identically sigma_y0, which is LinearHardening(H=0); "
                "b < 0 diverges instead of saturating"
            )

    def sigma_y(self, alpha) -> jnp.ndarray:
        return self.sigma_y0 + self.Q * (1.0 - jnp.exp(-self.b * alpha))

    def dsigma_y(self, alpha) -> jnp.ndarray:
        return self.Q * self.b * jnp.exp(-self.b * alpha)

    def __repr__(self) -> str:
        return (f"voce(sigma_y0={self.sigma_y0:.4g}, Q={self.Q:.4g}, "
                f"b={self.b:.4g}, sigma_y_max={self.sigma_y_max:.4g})")


# Exponent cap: exp(30) ~ 1e13 Q is beyond any reachable stress yet finite,
# as its square (float32 for Q < ~1e6); an inf at bracket doublings would
# NaN the discarded branch's tangent (0 * inf).
_EXP_CAP = 30.0


class PiecewiseLinearExponentialHardening(PiecewiseLinearHardening):
    """
    A table that turns exponential past its last row (alpha_t, sigma_t):
    sigma_y = sigma_t + Q (exp(b (alpha - alpha_t)) - 1) there (``tail:
    exponential``). The ideal tail caps the stress, this one caps the plastic
    strain -- what a crack band needs, where linear hardening lets a cracked
    voxel's apex run to several hundred per cent (sim/sim/14_root_cause).

    Parameters
    ----------
    table : as PiecewiseLinearHardening
    b     : steepness, > 0 (slope grows by e every 1/b)
    Q     : tail scale, >= 0; None = H_last/b, slope continuous at alpha_t

    Not piecewise affine: DruckerPrager's rounded tip takes its general path
    (~3x slower per voxel) and solve_return is the generic Newton.
    """

    def __init__(self, table, b: float, Q: float | None = None):
        super().__init__(table)
        self.b = float(b)
        if not self.b > 0.0:
            raise ValueError(
                f"PiecewiseLinearExponentialHardening: b={self.b} must be > 0 -- "
                "b <= 0 does not stiffen the tail")
        H_last = float(self._H[-2])
        if Q is None:
            if H_last <= 0.0:
                raise ValueError(
                    "PiecewiseLinearExponentialHardening: Q not given, and the "
                    "table's last segment is flat, so the slope-continuous "
                    "default Q = H_last/b would be 0 -- the ideal tail. Give Q")
            Q = H_last / self.b
        self.Q = float(Q)
        if self.Q < 0.0:
            raise ValueError(
                f"PiecewiseLinearExponentialHardening: Q={self.Q} < 0 -- softening "
                "is not supported, for the reason LinearHardening's H < 0 check gives")
        self.alpha_t = float(self.table[-1, 0])
        self.sigma_t = float(self.table[-1, 1])
        self.sigma_y_max = float("inf") if self.Q > 0.0 else self.sigma_t

    def sigma_y(self, alpha) -> jnp.ndarray:
        # The table is flat past alpha_t; the clip makes the tail 0 below it.
        x = jnp.clip(self.b * (alpha - self.alpha_t), 0.0, _EXP_CAP)
        return super().sigma_y(alpha) + self.Q * jnp.expm1(x)

    def dsigma_y(self, alpha) -> jnp.ndarray:
        # Right-hand slope at alpha_t, as the table's segment lookup gives at
        # its own breakpoints: Q*b there, not the plateau's 0.
        z = self.b * (alpha - self.alpha_t)
        x = jnp.clip(z, 0.0, _EXP_CAP)
        tail = jnp.where((z >= 0.0) & (z < _EXP_CAP), self.Q * self.b * jnp.exp(x), 0.0)
        return super().dsigma_y(alpha) + tail

    def solve_return(self, A, B, alpha_prev):
        return IsotropicHardening.solve_return(self, A, B, alpha_prev)

    def affine_segments(self) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None:
        return None

    def __repr__(self) -> str:
        pts = ", ".join(f"({a:.4g}, {s:.4g})" for a, s in self.table)
        return (f"piecewise_linear[{self.n_segments} pts: {pts}, then exponential "
                f"Q={self.Q:.4g}, b={self.b:.4g}]")


class OffsetHardening(IsotropicHardening):
    """
    ``base`` shifted up by ``offset``. Not a config law: PhaseFieldDruckerPrager's
    plastic freeze, with a traced per-voxel offset, keeping the return a true
    projection and every slope (so DruckerPrager's static conditioning stays
    valid). sigma_y_max is inf, which switches off the unreachable-state guard.
    """

    sigma_y_max = float("inf")

    def __init__(self, base: IsotropicHardening, offset):
        self.base = base
        self.offset = offset
        self.sigma_y0 = base.sigma_y0

    def sigma_y(self, alpha) -> jnp.ndarray:
        return self.base.sigma_y(alpha) + self.offset

    def dsigma_y(self, alpha) -> jnp.ndarray:
        return self.base.dsigma_y(alpha)

    def solve_return(self, A, B, alpha_prev):
        # A - B*dlam = sigma_y(...) + offset  <=>  (A - offset) - B*dlam = sigma_y(...)
        return self.base.solve_return(A - self.offset, B, alpha_prev)

    def affine_segments(self) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None:
        segs = self.base.affine_segments()
        if segs is None:
            return None
        alpha_lo, sigma_lo, H, alpha_hi = segs
        return alpha_lo, sigma_lo + self.offset, H, alpha_hi


_HARDENING = {
    "linear":           LinearHardening,
    "piecewise_linear": PiecewiseLinearHardening,
    "voce":             VoceHardening,
}


def build_hardening(cfg: dict) -> IsotropicHardening:
    """
    Hardening law from a config dict keyed by a required ``law``::

        {law: linear, sigma_y0: 56.1, H: 1.0e3}
        {law: piecewise_linear, table: [[0.0, 56.1], [0.02, 70.0], [0.1, 78.0]]}
        {law: piecewise_linear, table: [...], tail: exponential, b: 30.0, Q: 8.333}
        {law: voce, sigma_y0: 56.1, Q: 40.0, b: 60.0}

    (``Q`` of the exponential tail optional: default keeps the slope continuous.)
    """
    if not isinstance(cfg, dict):
        raise ValueError(
            f"hardening: expected a mapping with a 'law' key, got {type(cfg).__name__}. "
            "A bare table is not accepted -- write 'law: piecewise_linear' and "
            "put the rows under 'table:'"
        )
    cfg = dict(cfg)
    law = cfg.pop("law", None)
    if law not in _HARDENING:
        raise ValueError(
            f"hardening: unknown law {law!r}, expected one of {list(_HARDENING)}"
        )

    if law == "piecewise_linear":
        table = cfg.pop("table", None)
        if table is None:
            raise ValueError("hardening: law 'piecewise_linear' requires a 'table' key")
        # What the curve does past its last row. 'ideal' (perfectly plastic) is
        # the Abaqus convention and the default; 'exponential' stiffens it.
        tail = cfg.pop("tail", "ideal")
        if tail == "exponential":
            if "b" not in cfg:
                raise ValueError(
                    "hardening: piecewise_linear with tail 'exponential' requires 'b' "
                    "(and optionally 'Q', default: slope-continuous)")
            b = float(cfg.pop("b"))
            Q = cfg.pop("Q", None)
            law_obj = PiecewiseLinearExponentialHardening(
                table, b=b, Q=None if Q is None else float(Q))
        elif tail == "ideal":
            law_obj = PiecewiseLinearHardening(table)
        else:
            raise ValueError(
                f"hardening: piecewise_linear tail {tail!r}, expected 'ideal' or "
                "'exponential'")
        if cfg:
            raise ValueError(
                f"hardening: unexpected key(s) {list(cfg)} for law 'piecewise_linear' "
                f"with tail {tail!r}"
            )
        return law_obj

    # YAML's float regex misses exponents without an explicit sign ("1.0e3"
    # loads as a str), so cast here -- same reason factory.build_material does.
    try:
        return _HARDENING[law](**{k: float(v) for k, v in cfg.items()})
    except TypeError as exc:
        raise ValueError(f"hardening: law {law!r} -- {exc}") from None


def resolve_hardening(hardening, sigma_y0, H, who: str = "") -> IsotropicHardening:
    """
    One IsotropicHardening from a model's ``hardening`` (instance or config
    dict) or its ``sigma_y0``/``H`` pair; both plasticity models use it, so the
    spellings and their mutual-exclusion errors agree.
    """
    tag = f"{who}: " if who else ""

    if hardening is None:
        if sigma_y0 is None or H is None:
            raise ValueError(
                f"{tag}needs a hardening law -- either sigma_y0=... and H=... for "
                "linear hardening, or hardening={'law': ...} (see "
                "materialmodels.inelastic.hardening.build_hardening)"
            )
        return LinearHardening(sigma_y0, H)

    if H is not None:
        raise ValueError(
            f"{tag}H and hardening are mutually exclusive -- H=... IS a hardening "
            "law (linear). Drop H, or drop hardening"
        )

    law = hardening if isinstance(hardening, IsotropicHardening) else build_hardening(hardening)

    if sigma_y0 is not None and float(sigma_y0) != law.sigma_y0:
        raise ValueError(
            f"{tag}sigma_y0={sigma_y0} contradicts the hardening law's virgin yield "
            f"stress {law.sigma_y0} -- they are the same quantity. Drop sigma_y0, or "
            "make the two agree"
        )
    return law
