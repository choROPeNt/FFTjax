"""
Statistical microstructure descriptors on a periodic voxel grid (2-D: nz = 1,
or 3-D), for a phase-index field as the solvers take it ((Nv,) or shape n).
See docs: theorie/descriptors.

    volume_fractions            phi_i
    interface_density           s, interface area per volume (voxel faces)
    two_point_correlation       S2_ij(r) = <I_i(x) I_j(x + r)>
    two_point_cluster_function  C2(r): x and x + r in the same cluster of phase i
    three_point_correlation     S3(r1, r2) = <I(x) I(x + r1) I(x + r2)> for one r1
    radial_average              f(|r|) of any map over offsets
    lineal_path                 L(r): a segment of length r along an axis lies in phase i
    chord_lengths               lengths of the phase-i runs along an axis
"""

from descriptors.basic import interface_density, volume_fractions
from descriptors.correlation import (
    cluster_labels, radial_average, three_point_correlation, two_point_cluster_function,
    two_point_correlation,
)
from descriptors.lineal import chord_lengths, lineal_path

__all__ = [
    "volume_fractions", "interface_density", "two_point_correlation", "cluster_labels",
    "two_point_cluster_function", "three_point_correlation", "radial_average", "lineal_path",
    "chord_lengths",
]
