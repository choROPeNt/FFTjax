"""
Statistical microstructure descriptors on a periodic voxel grid (2-D: nz = 1,
or 3-D), for a phase-index field as the solvers take it ((Nv,) or shape n).
See docs: theory/data-driven/descriptors.

    volume_fractions            phi_i
    interface_density           s, interface area per volume (voxel faces)
    two_point_correlation       S2_ij(r) = <I_i(x) I_j(x + r)>
    two_point_cluster_function  C2(r): x and x + r in the same cluster of phase i
    three_point_correlation     S3(r1, r2) = <I(x) I(x + r1) I(x + r2)> for one r1
    radial_average              f(|r|) of any map over offsets
    lineal_path                 L(r): a segment of length r along an axis lies in phase i
    chord_lengths               lengths of the phase-i runs along an axis
    pca                         PCA (thin SVD) of descriptor maps over an ensemble
    integral_range_covariance   integral range A of phi from S2 (Matheron)
    window_variance             variance of phi over windows of size V
    fit_integral_range          A (and alpha) from D2(V) = phi (1 - phi) (A / V)^alpha
    rve_volume, n_realizations  RVE size / number of SVEs for a relative error (Kanit 2003)
"""

from fftjax.descriptors.basic import interface_density, volume_fractions
from fftjax.descriptors.correlation import (
    cluster_labels, radial_average, three_point_correlation, two_point_cluster_function,
    two_point_correlation,
)
from fftjax.descriptors.lineal import chord_lengths, lineal_path
from fftjax.descriptors.reduction import PCA, feature_matrix, pca
from fftjax.descriptors.representative import (
    fit_integral_range, integral_range_covariance, n_realizations, rve_volume, window_variance,
)

__all__ = [
    "volume_fractions", "interface_density", "two_point_correlation", "cluster_labels",
    "two_point_cluster_function", "three_point_correlation", "radial_average", "lineal_path",
    "chord_lengths", "PCA", "pca", "feature_matrix", "integral_range_covariance",
    "window_variance", "fit_integral_range", "rve_volume", "n_realizations",
]
