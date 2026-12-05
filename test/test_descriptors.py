"""Exact checks of descriptors on small hand-made grids."""

import sys

sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import numpy as np

from descriptors import (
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
