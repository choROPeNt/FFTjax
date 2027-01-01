"""Frequency grids and the isotropic reference-medium Green's operator."""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from math import prod

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.typing import ArrayLike

from fftjax.materialmodels.stiffness import PhaseStiffness
from fftjax.materialmodels.tensors import isotropic_equivalent_lame
from fftjax.operators.base import LinearOperator
from fftjax.operators.fft import half_axis, spectral_shape
from fftjax.operators.fft_distributed import shard_x_slabs, spectral_slabs, x_slab_spec


def build_freq_grid(
    n: tuple[int, ...],
    L: tuple[float, ...],
    full: bool = False,
) -> jnp.ndarray:
    """
    Angular frequencies ``xi_i = 2 pi k_i / L_i`` on the half spectrum of a
    real field (``operators.fft``), the layout of all solver transforms.

    Parameters
    ----------
    n    : voxel counts per dimension
    L    : domain lengths per dimension
    full : full spectrum instead, as ``jnp.fft.fftn`` orders it

    Returns
    -------
    xi_flat : (len(n), Nh), or (len(n), Nv) for ``full``
    """
    freqs = [jnp.fft.fftfreq(ni, d=Li / ni) * 2.0 * jnp.pi for ni, Li in zip(n, L)]
    if not full:
        # The first bins of fftfreq, not rfftfreq: Nyquist keeps its negative sign,
        # which the standard Green operator sees where two axes sit at Nyquist.
        a = half_axis(n)
        freqs[a] = freqs[a][: n[a] // 2 + 1]
    grids = jnp.meshgrid(*freqs, indexing='ij')
    return jnp.stack([g.ravel() for g in grids])


def nyquist_safe_xi(xi_flat: jnp.ndarray, n: tuple[int, ...]) -> jnp.ndarray:
    """
    ``xi_flat`` with the Nyquist component zeroed along each even dimension.

    Needed by any operator with an odd power of xi (gradient, divergence): the
    Nyquist bin has no negative-frequency partner, so an imaginary factor there
    breaks Hermitian symmetry and corrupts the real-space result. The Green's
    operators use even powers only and don't need it. ``xi_flat`` is on the half
    spectrum of ``n`` or on the full one.
    """
    shape = tuple(n) if xi_flat.shape[-1] == prod(n) else spectral_shape(n)
    grids = jnp.meshgrid(*[jnp.arange(m) for m in shape], indexing="ij")
    masks = [
        (g == ni // 2) if ni % 2 == 0 else jnp.zeros_like(g, dtype=bool)
        for ni, g in zip(n, grids)
    ]
    nyquist_mask = jnp.stack([m.ravel() for m in masks])
    return jnp.where(nyquist_mask, 0.0, xi_flat)


def build_willot_freq(
    xi_flat: jnp.ndarray,
    dx:      tuple[float, ...],
) -> jnp.ndarray:
    """
    Willot (2015) rotated-scheme frequencies, Eq. (36) in real form:

        xi_i^eff = (2/h_i) sin(xi_i h_i / 2) * prod_{j != i} cos(xi_j h_j / 2)

    Willot's ``k_i = (i/4) tan(q_i/2) prod_j (1 + exp(i q_j))`` equals
    ``i P h_i xi_i^eff`` with the common phase ``P = exp(i sum_j q_j / 2)``,
    ``q_j = xi_j h_j``. Every operator here uses products ``k_i conj(k_j)`` only,
    in which ``P`` cancels, so the real vector is equivalent. Matches xi at low
    wavenumbers. Zero where two or more components sit at Nyquist (the hourglass
    modes), where the operators are set to zero as at xi = 0 (Willot Eq. 35).

    Parameters
    ----------
    xi_flat : (ndim, Nh) frequencies from ``build_freq_grid``
    dx      : (ndim,) voxel spacing

    Returns
    -------
    xi_eff : (ndim, Nv)
    """
    h = jnp.array(dx, dtype=xi_flat.dtype)[:, None]
    half = xi_flat * h / 2.0
    s, c = jnp.sin(half), jnp.cos(half)
    # cos(pi/2) is ~eps in floating point: exact zero at Nyquist, so that the
    # hourglass modes give xi_eff = 0 and not a direction made of round-off.
    c = jnp.where(jnp.abs(c) < 4.0 * jnp.finfo(xi_flat.dtype).eps, 0.0, c)
    ndim = xi_flat.shape[0]
    others = jnp.stack([
        jnp.prod(jnp.stack([c[j] for j in range(ndim) if j != i]), axis=0) if ndim > 1
        else jnp.ones_like(c[i])
        for i in range(ndim)
    ])
    return (2.0 / h) * s * others


def build_green_operator(
    xi_flat: jnp.ndarray,
    lam0:    ArrayLike,
    mu0:     ArrayLike,
    scheme:  str = 'standard',
    dx:      tuple[float, ...] | None = None,
) -> jnp.ndarray:
    """
    Dense Green's operator ``G_ijkl`` (81 floats per voxel; reference for
    GreenOperatorBasic's closed form) for an isotropic reference medium (DBFFT convention):

        K_ik     = (d_ik - c n_i n_k) / mu0,   c = (lam0 + mu0) / (lam0 + 2 mu0)
        G_ijkl   = 1/4 (K_ik n_j n_l + 3 symmetric terms)

    Parameters
    ----------
    xi_flat : (3, Nh) frequencies from ``build_freq_grid``
    lam0, mu0 : reference Lame parameters
    scheme  : 'standard' (Moulinec-Suquet) or 'rotated' (Willot 2015; fewer
              Gibbs oscillations and no 45-degree bias, needs ``dx``)
    dx      : voxel spacing, required for 'rotated'

    Returns
    -------
    G : (3, 3, 3, 3, Nh), zero at xi = 0
    """
    if scheme == 'rotated':
        if dx is None:
            raise ValueError("dx must be provided for scheme='rotated'")
        xi = build_willot_freq(xi_flat, dx)
    else:
        xi = xi_flat

    # n_hat, not xi: Gamma0 is degree-0 homogeneous in xi, and using xi would
    # make the operator depend on the domain length L.
    xi_sq = jnp.sum(xi ** 2, axis=0)
    safe  = xi_sq > 0
    xi_s  = jnp.where(safe, xi_sq, 1.0)
    n_hat = xi / jnp.sqrt(xi_s)[None, :]

    c    = (lam0 + mu0) / (lam0 + 2.0 * mu0)
    d    = jnp.eye(3)
    Kinv = (d[:, :, None]
            - c * jnp.einsum('iN,jN->ijN', n_hat, n_hat)) / mu0

    nn    = jnp.einsum('iN,jN->ijN', n_hat, n_hat)
    Gamma = 0.25 * (
        jnp.einsum('ikN,jlN->ijklN', Kinv, nn) +
        jnp.einsum('ilN,jkN->ijklN', Kinv, nn) +
        jnp.einsum('jkN,ilN->ijklN', Kinv, nn) +
        jnp.einsum('jlN,ikN->ijklN', Kinv, nn)
    )
    return jnp.where(safe[None, None, None, None, :], Gamma, 0.0)


def unit_frequencies(
    n:      tuple[int, ...],
    L:      tuple[float, ...],
    scheme: str = 'standard',
) -> jnp.ndarray:
    """
    Unit wave vectors ``n_hat = xi / |xi|`` (Willot-modified for 'rotated'),
    zero at xi = 0: all the Green/Galerkin operators need per voxel.

    Returns
    -------
    n_hat : (3, Nh)
    """
    xi = build_freq_grid(n, L)
    if scheme == 'rotated':
        xi = build_willot_freq(xi, tuple(Li / ni for Li, ni in zip(L, n)))
    elif scheme != 'standard':
        raise ValueError(f"unknown scheme {scheme!r}, expected 'standard' or 'rotated'")
    xi_sq = jnp.sum(xi ** 2, axis=0)
    safe = xi_sq > 0
    return jnp.where(safe, xi / jnp.sqrt(jnp.where(safe, xi_sq, 1.0)), 0.0)


def _sym_contractions(n_hat: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """``x.n + x^T.n``, (3, Nv); elementwise, so XLA fuses it without a layout copy."""
    return jnp.sum(x * n_hat[None, :, :], axis=1) + jnp.sum(x * n_hat[:, None, :], axis=0)


class FrequencyOperator(LinearOperator):
    """
    Fourier-space operator ``x -> G(n_hat) : x`` on (3, 3, Nh) half-spectrum fields,
    evaluated in closed form from ``n_hat`` (3 floats per voxel) instead of a
    stored (3, 3, 3, 3, Nv) tensor. Zero at DC. Self-adjoint.

    A JAX pytree (leaves ``_LEAVES``, static ``_STATIC``), so it passes through
    ``jit`` and ``shard_map``; see ``shard`` / ``partition_spec``.
    """

    _LEAVES: tuple[str, ...] = ("n_hat",)
    _STATIC: tuple[str, ...] = ("n", "L", "scheme")

    n_hat: jnp.ndarray

    @property
    def T(self) -> LinearOperator:
        return self

    def with_n_hat(self, n_hat: jnp.ndarray) -> "FrequencyOperator":
        """Same operator on other wave vectors, e.g. one device's slab."""
        children, aux = self.tree_flatten()
        return self.tree_unflatten(aux, (n_hat,) + tuple(children[1:]))

    def shard(self, n_devices: int) -> "FrequencyOperator":
        """``n_hat`` placed as the y-slabs of the sharded spectrum (``spectral_slabs``); scalar parameters replicated."""
        return self.with_n_hat(shard_x_slabs(spectral_slabs(self.n_hat, self.n, n_devices), n_devices))

    def partition_spec(self) -> "FrequencyOperator":
        """Same pytree with a PartitionSpec per leaf, for ``shard_map`` in_specs."""
        children, aux = self.tree_flatten()
        return self.tree_unflatten(aux, (x_slab_spec(2),) + (P(),) * (len(children) - 1))

    def dense(self) -> jnp.ndarray:
        """(3, 3, 3, 3, Nh) tensor by applying to the unit basis; tests only."""
        Nv = self.n_hat.shape[-1]
        E = jnp.eye(9, dtype=self.n_hat.dtype).reshape(9, 3, 3)
        cols = jnp.stack([self(jnp.broadcast_to(e[..., None], (3, 3, Nv))) for e in E])
        return jnp.moveaxis(cols.reshape(3, 3, 3, 3, Nv), (0, 1), (2, 3))

    def tree_flatten(self):
        return (tuple(getattr(self, k) for k in self._LEAVES),
                tuple(getattr(self, k) for k in self._STATIC))

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        for k, v in zip(cls._LEAVES, children):
            setattr(obj, k, v)
        for k, v in zip(cls._STATIC, aux):
            setattr(obj, k, v)
        return obj


@jax.tree_util.register_pytree_node_class
class GreenOperatorBasic(FrequencyOperator):
    """
    Green's operator of an isotropic reference medium, standard
    (Moulinec-Suquet) scheme; closed form of ``build_green_operator``:

        G : x = 1/4 (K s (x) n + n (x) K s),   s = x.n + x^T.n,
        K = (I - c n (x) n) / mu0,   c = (lam0 + mu0) / (lam0 + 2 mu0)
    """

    _LEAVES = ("n_hat", "lam0", "mu0")
    _STATIC = ("n", "L", "scheme")
    _SCHEME = 'standard'

    def __init__(self, n: tuple[int, ...], L: tuple[float, ...], lam0: ArrayLike, mu0: ArrayLike):
        self.n, self.L, self.scheme = n, L, self._SCHEME
        self.lam0, self.mu0 = jnp.asarray(lam0), jnp.asarray(mu0)
        self.n_hat = unit_frequencies(n, L, self.scheme)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """x, result: (3, 3, Nh) Fourier-space field."""
        n_hat = self.n_hat
        s = _sym_contractions(n_hat, x)
        c = (self.lam0 + self.mu0) / (self.lam0 + 2.0 * self.mu0)
        Ks = (s - c * n_hat * jnp.sum(n_hat * s, axis=0)) / self.mu0
        return 0.25 * (Ks[:, None] * n_hat[None, :] + n_hat[:, None] * Ks[None, :])


@jax.tree_util.register_pytree_node_class
class GreenOperatorWillot(GreenOperatorBasic):
    """Green's operator, Willot (2015) rotated scheme; ``dx`` must equal L / n."""

    _SCHEME = 'rotated'

    def __init__(
        self, n: tuple[int, ...], L: tuple[float, ...], lam0: ArrayLike, mu0: ArrayLike,
        dx: tuple[float, ...],
    ):
        if not all(abs(h - Li / ni) <= 1e-12 * abs(h) for h, Li, ni in zip(dx, L, n)):
            raise ValueError(f"dx={dx} must equal L / n = {tuple(Li / ni for Li, ni in zip(L, n))}")
        super().__init__(n, L, lam0, mu0)


def build_reference_green_operator(
    n: tuple[int, ...],
    L: tuple[float, ...],
    materials: list,
    scheme: str = 'rotated',
) -> GreenOperatorBasic:
    """
    Green's operator for the isotropic reference medium of ``materials``.

    The reference (lam0, mu0) is the isotropic projection of the mean
    stiffness, so anisotropic materials work too; a per-voxel stiffness field
    is averaged over voxels first.

    Parameters
    ----------
    n, L      : grid shape and domain size
    materials : each exposing ``elastic_stiffness_tensor()``
    scheme    : 'standard' (GreenOperatorBasic) or 'rotated' (GreenOperatorWillot)

    Returns
    -------
    green_op : GreenOperatorBasic or GreenOperatorWillot
    """
    def _mean_stiffness(m) -> jnp.ndarray:
        d = getattr(m, "fiber_dir", None)
        if d is not None and jnp.ndim(d) > 1:    # per-voxel: rotated on the fly, not densified
            return PhaseStiffness.from_tensors(
                [m.reference_stiffness_tensor()], jnp.zeros(d.shape[-1], jnp.int32), direction=d).mean()
        return m.elastic_stiffness_tensor()

    C_mean = jnp.mean(jnp.stack([_mean_stiffness(m) for m in materials]), axis=0)
    lam0, mu0 = isotropic_equivalent_lame(C_mean)

    if scheme == 'standard':
        return GreenOperatorBasic(n, L, lam0, mu0)
    elif scheme == 'rotated':
        dx = tuple(Li / ni for Li, ni in zip(L, n))
        return GreenOperatorWillot(n, L, lam0, mu0, dx)
    else:
        raise ValueError(f"unknown scheme {scheme!r}, expected 'standard' or 'rotated'")
