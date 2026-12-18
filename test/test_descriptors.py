"""Exact checks of descriptors on small hand-made grids."""

import sys

sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import cast

import numpy as np

from fftjax.descriptors import (
    chord_lengths, cluster_labels, interface_density, lineal_path, radial_average,
    three_point_correlation, two_point_cluster_function, two_point_correlation, volume_fractions,
)

RNG = np.random.default_rng(0)


def random_grid(n=(12, 10, 8), p=0.4):
    return (RNG.random(n) < p).astype(int)


def test_volume_fractions():
    g = random_grid()
    phi = volume_fractions(g)
    assert np.isclose(phi[1], g.mean()) and np.isclose(phi[0] + phi[1], 1.0)


def test_s2_limits_and_symmetry():
    g = random_grid()
    s2 = two_point_correlation(g.ravel(), g.shape)
    phi = g.mean()
    assert np.isclose(s2[0, 0, 0], phi)
    assert np.isclose(s2.mean(), phi ** 2)                       # sum_r S2 = (sum I)^2 / Nv^2
    assert np.isclose(s2[3, 2, 1], s2[-3, -2, -1])               # S2(r) = S2(-r)
    brute = np.mean(g * np.roll(g, (-3, -2, -1), axis=(0, 1, 2)))
    assert np.isclose(s2[3, 2, 1], brute)


def test_cross_correlation_sums_to_phi():
    g = random_grid()
    s11 = two_point_correlation(g, g.shape, 1)
    s10 = two_point_correlation(g, g.shape, 1, 0)
    assert np.allclose(s11 + s10, g.mean())                     # I_0 = 1 - I_1


def test_periodic_clusters():
    g = np.zeros((8, 8, 1), int)
    g[0, 2:4] = g[-1, 2:4] = 1                                  # one cluster across the x faces
    g[4, 6] = 1                                                 # an isolated voxel
    _, count = cluster_labels(g == 1)
    assert count == 2


def test_c2_single_cluster_equals_s2_and_two_clusters_drop():
    one = np.zeros((10, 10, 1), int)
    one[2:5, 3:7] = 1
    assert np.allclose(two_point_cluster_function(one, one.shape), two_point_correlation(one, one.shape))
    two = one.copy()
    two[7:9, 3:7] = 1                                          # second cluster, 5 rows below
    c2 = two_point_cluster_function(two, two.shape, batch=1)
    s2 = two_point_correlation(two, two.shape)
    assert np.all(c2 <= s2 + 1e-12)
    assert np.isclose(c2[0, 0, 0], s2[0, 0, 0])
    assert s2[5, 0, 0] > 0 and np.isclose(c2[5, 0, 0], 0.0)


def test_s3_reduces_to_s2():
    g = random_grid()
    assert np.allclose(three_point_correlation(g, g.shape, (0, 0, 0)), two_point_correlation(g, g.shape))
    s3 = three_point_correlation(g, g.shape, (1, 2, 0))
    brute = np.mean(g * np.roll(g, (-1, -2, 0), axis=(0, 1, 2)) * np.roll(g, (-2, 0, -3), axis=(0, 1, 2)))
    assert np.isclose(s3[2, 0, 3], brute)


def test_lineal_path_and_chords():
    g = np.zeros((6, 2, 1), int)
    g[1:4, 0] = 1                                               # one run of 3 voxels along x
    g[:, 1] = 1                                                 # one full line
    lp = lineal_path(g, g.shape, axis=0)
    assert np.isclose(lp[0], g.mean())                          # L(1) = phi
    assert np.isclose(lp[2], (1 + 6) / 12)                      # k = 3: 1 start in the run, 6 on the full line
    assert np.isclose(lp[3], 6 / 12)
    assert np.all(np.diff(lp) <= 1e-12)
    assert np.allclose(chord_lengths(g, g.shape, (6.0, 2.0, 1.0), axis=0), [3.0])
    wrap = np.zeros((6, 1, 1), int)
    wrap[[0, 1, 5]] = 1                                         # one run of 3 across the periodic face
    assert np.allclose(chord_lengths(wrap, wrap.shape, (6.0, 1.0, 1.0)), [3.0])


def test_interface_density_cube():
    g = np.zeros((8, 8, 8), int)
    g[2:5, 2:5, 2:5] = 1                                        # 3^3 cube, unit voxels
    assert np.isclose(interface_density(g, g.shape, (8.0, 8.0, 8.0)), 6 * 9 / 512)


def test_radial_average_zero_and_tail():
    g = random_grid((16, 16, 1))
    s2 = two_point_correlation(g, g.shape)
    r, f = radial_average(s2, (16.0, 16.0, 1.0))
    assert r[0] == 0.0 and np.isclose(f[0], g.mean())
    assert abs(f[-1] - g.mean() ** 2) < 0.05                    # uncorrelated noise: S2 -> phi^2


def test_pca_matches_covariance_and_reconstructs():
    from fftjax.descriptors import pca

    X = RNG.standard_normal((20, 3)) @ RNG.standard_normal((3, 50)) + 5.0   # rank 3 + offset
    basis, Z = pca(X)
    assert np.allclose(basis.inverse_transform(Z), X)                      # all components: exact
    assert np.isclose(basis.explained_variance_ratio.sum(), 1.0)
    assert np.allclose(basis.explained_variance_ratio[:3].sum(), 1.0)      # rank 3
    assert np.allclose(basis.components @ basis.components.T, np.eye(len(Z[0])), atol=1e-10)
    lam = np.linalg.eigvalsh(np.cov(X.T, bias=True))[::-1][:3]             # covariance eigenvalues
    assert np.allclose(basis.singular_values[:3] ** 2 / len(X), lam)
    b3, Z3 = pca(X, n_components=3)
    assert np.allclose(b3.inverse_transform(Z3), X) and np.allclose(b3.transform(X), Z3)


def test_pca_separates_s2_of_two_ensembles():
    from fftjax.descriptors import pca

    maps = [two_point_correlation(random_grid((16, 16, 1), p), (16, 16, 1))
            for p in [0.2] * 5 + [0.5] * 5]
    _, Z = pca(maps, n_components=2)
    assert np.max(Z[:5, 0]) < np.min(Z[5:, 0]) or np.min(Z[:5, 0]) > np.max(Z[5:, 0])


def test_s2_nonperiodic_matches_pair_count():
    g = random_grid((13, 10, 1))
    s2 = two_point_correlation(g, g.shape, periodic=False)
    a = g[:, :, 0]
    for dx, dy in [(0, 0), (3, 2), (-4, 1), (6, -5)]:
        x0, x1, y0, y1 = max(0, -dx), min(13, 13 - dx), max(0, -dy), min(10, 10 - dy)
        brute = np.mean(a[x0:x1, y0:y1] * a[x0 + dx:x1 + dx, y0 + dy:y1 + dy])
        assert np.isclose(s2[dx, dy, 0], brute)


def test_integral_range_of_independent_voxels_is_one_voxel():
    from fftjax.descriptors.representative import (
        fit_integral_range, integral_range_covariance, window_variance,
    )

    n = (512, 512, 1)
    g = (RNG.random(n) < 0.3).astype(int)
    phi = g.mean()
    R, A = integral_range_covariance(two_point_correlation(g, n), phi, n)
    assert np.isclose(A[0], 1.0) and abs(A[np.searchsorted(R, 5)] - 1.0) < 0.05
    V, D2, _ = window_variance(g, n, n, [4, 8, 16])
    assert abs(fit_integral_range(V, D2, phi * (1 - phi))[0] - 1.0) < 0.05


def test_rve_volume_and_realizations_are_consistent():
    from fftjax.descriptors.representative import n_realizations, rve_volume

    A, phi, eps = 2.0, 0.5, 0.02
    V1 = rve_volume(A, phi * (1 - phi), phi, eps)
    assert np.isclose(V1, 4 * (1 - phi) * A / (eps ** 2 * phi))          # alpha = 1, Z = phi
    assert n_realizations(V1, A, phi * (1 - phi), phi, eps) == 1
    assert n_realizations(V1 / 10, A, phi * (1 - phi), phi, eps) == 10   # 10 SVEs of V/10
    assert np.isclose(rve_volume(A, phi * (1 - phi), phi, eps, n=10), V1 / 10)



def test_c2_nonperiodic_matches_pair_count():
    from scipy import ndimage

    g = random_grid((14, 11, 1), p=0.5)
    c2 = two_point_cluster_function(g, g.shape, periodic=False)
    lab = cast(tuple[np.ndarray, int], ndimage.label(g[:, :, 0] == 1))[0]
    for dx, dy in [(0, 0), (2, 1), (-3, 2), (5, -4)]:
        x0, x1, y0, y1 = max(0, -dx), min(14, 14 - dx), max(0, -dy), min(11, 11 - dy)
        a, b = lab[x0:x1, y0:y1], lab[x0 + dx:x1 + dx, y0 + dy:y1 + dy]
        assert np.isclose(c2[dx, dy, 0], np.mean((a > 0) & (a == b)))
    s2 = two_point_correlation(g, g.shape, periodic=False)
    assert np.all(c2 <= s2 + 1e-12) and np.isclose(c2[0, 0, 0], s2[0, 0, 0])
