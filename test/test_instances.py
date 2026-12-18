"""generation.instances: label coarsening and the minimum gap between fibers."""

import numpy as np
import pytest

from fftjax.generation.instances import coarsen_labels, min_instance_distance, separate_instances


def two_touching(shape=(20, 20)):
    lab = np.zeros(shape, int)
    lab[4:16, 2:10] = 7
    lab[4:16, 10:18] = 3                      # flat contact along a column
    lab[17:19, 17:19] = 5                     # diagonal contact with fiber 3
    return lab


@pytest.mark.parametrize("gap", [1, 2, 3])
@pytest.mark.parametrize("periodic", [True, False])
def test_gap(gap, periodic):
    lab = two_touching()
    out = separate_instances(lab, gap, periodic=periodic)
    assert min_instance_distance(out, periodic=periodic) >= gap + 1
    assert set(np.unique(out[out > 0])) == {1, 2, 3}          # relabeled, none lost
    assert np.all((out > 0) <= (lab > 0))                     # only removes fiber


def test_periodic_wrap():
    lab = np.zeros((10, 10), int)
    lab[3:7, :2] = 1
    lab[3:7, 8:] = 2                          # touch only across the edge
    assert np.array_equal(separate_instances(lab, 1, periodic=False) > 0, lab > 0)
    out = separate_instances(lab, 1, periodic=True)
    assert min_instance_distance(out) >= 2
    assert (out > 0).sum() == (lab > 0).sum() - 4             # one column off the larger (tie: id)


def test_symmetric_for_even_gap():
    lab = np.zeros((8, 12), int)
    lab[:, :6], lab[:, 6:] = 1, 2
    out = separate_instances(lab, 2, periodic=False)
    assert (out[0] == [1, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 2]).all()


def test_coarsen_labels():
    lab = np.zeros((4, 6), int)
    lab[:2, :2] = [[4, 4], [9, 0]]            # 3/4 fiber, mode 4
    lab[2:, 2:4] = [[9, 0], [0, 0]]           # 1/4 fiber: matrix
    lab[:2, 4:] = [[2, 2], [0, 0]]            # 1/2 fiber: fiber (mean >= 0.5)
    assert coarsen_labels(lab, 2).tolist() == [[4, 0, 2], [0, 0, 0]]
