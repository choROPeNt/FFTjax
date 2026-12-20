"""IncrementalWriter as an observer: write_every (last increment always written), dtype, compression."""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from types import SimpleNamespace
from typing import Any, cast

import h5py
import numpy as np
import pytest

from fftjax.utils.io.xdmf_writer import IncrementalWriter

N, L = (4, 3, 2), (1.0, 1.0, 1.0)


class _Solution:
    def __init__(self, step):
        self.step = step

    def fields(self, n, L):
        return {"damage": np.full(n, float(self.step)), "label": np.full(n, self.step, dtype=np.int32)}


def _run(path, steps, **kw):
    with IncrementalWriter(str(path), grid_shape=N, grid_length=L, **kw) as w:
        for s in steps:
            w.on_increment(SimpleNamespace(step=s, t=0.1 * s, dt=0.1, solution=_Solution(s)))
    with cast(Any, h5py.File(str(path) + ".h5", "r")) as f:   # h5py types f[key] too loosely to index
        return {int(k.split("_")[1]): (f[k]["damage"][...], f[k]["label"].dtype, f[k]["damage"].compression,
                                       f[k].attrs["time"]) for k in f}


def test_write_every_keeps_the_last_increment(tmp_path):
    out = _run(tmp_path / "a", range(1, 8), write_every=3)
    assert sorted(out) == [3, 6, 7]
    assert np.all(out[7][0] == 7.0) and out[7][3] == pytest.approx(0.7)
    assert (tmp_path / "a.xdmf").read_text().count("<Time ") == 3
    # last increment on the stride: written once
    assert sorted(_run(tmp_path / "b", range(1, 7), write_every=3)) == [3, 6]
    assert sorted(_run(tmp_path / "c", range(1, 4))) == [1, 2, 3]
    with pytest.raises(ValueError):
        IncrementalWriter(str(tmp_path / "d"), grid_shape=N, grid_length=L, write_every=0)


def test_dtype_and_compression(tmp_path):
    damage, label, compression, _ = _run(tmp_path / "a", [1], dtype="float32", compression=None)[1]
    assert damage.dtype == np.float32 and label == np.int32 and compression is None
    assert 'Precision="4"' in (tmp_path / "a.xdmf").read_text()
    damage, _, compression, _ = _run(tmp_path / "b", [1])[1]
    assert damage.dtype == np.float64 and compression == "gzip"
