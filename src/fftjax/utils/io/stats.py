"""
Per-increment solver stats, one row per accepted increment, written as a
structured .npy or a flat CSV depending on the file extension (same rows).
``StatsTable`` collects them as a problems.utils.incremental observer.
"""

import csv
import io
from pathlib import Path
from typing import Any, Callable, Mapping, cast

import numpy as np

_VOIGT_NAMES = ("11", "22", "33", "12", "13", "23")


def flatten_structured(array: np.ndarray) -> np.ndarray:
    """
    Structured array with subarray fields flattened to scalar columns: Voigt-6
    fields get ``_11 .. _23`` suffixes, others ``_0 .. _n``. The one place the
    column naming lives, shared by .npy and .csv readers.
    """
    names = array.dtype.names or ()
    fields = cast(Mapping[str, Any], array.dtype.fields or {})
    flat_fields: list[tuple] = []
    for name in names:
        field_dtype = fields[name][0]
        shape = field_dtype.shape
        if shape == ():
            flat_fields.append((name, field_dtype))
        elif shape == (6,):
            flat_fields += [(f"{name}_{c}", field_dtype.base) for c in _VOIGT_NAMES]
        else:
            flat_fields += [(f"{name}_{i}", field_dtype.base) for i in range(shape[0])]
    flat_dtype = np.dtype(flat_fields)

    flat = np.empty(array.shape, dtype=flat_dtype)
    for name in names:
        shape = fields[name][0].shape
        if shape == ():
            flat[name] = array[name]
        elif shape == (6,):
            for i, c in enumerate(_VOIGT_NAMES):
                flat[f"{name}_{c}"] = array[name][..., i]
        else:
            for i in range(shape[0]):
                flat[f"{name}_{i}"] = array[name][..., i]
    return flat


def write_stats(
    path: str | Path, dtype: np.dtype, rows: list[tuple], *, comment: str | None = None,
) -> Path:
    """
    Write ``rows`` (matching ``dtype``) as .npy (structured, subarrays kept)
    or .csv (flattened, bools as 0/1), chosen by the extension.

    ``comment`` lines go above the CSV header with a ``#`` prefix (dropped for
    .npy). A comment containing commas breaks ``genfromtxt(comments="#")``;
    use ``load_table``.

    Returns
    -------
    Path(path)
    """
    path = Path(path)
    if path.suffix == ".npy":
        np.save(path, np.array(rows, dtype=dtype))
    elif path.suffix == ".csv":
        flat = flatten_structured(np.array(rows, dtype=dtype))
        with open(path, "w", newline="") as fh:
            if comment:
                for line in comment.splitlines():
                    fh.write(f"# {line}\n" if line else "#\n")
            writer = csv.writer(fh)
            writer.writerow(flat.dtype.names or ())
            for row in flat:
                writer.writerow(
                    f"{v:.8e}" if isinstance(v, (float, np.floating)) else
                    (int(v) if isinstance(v, (bool, np.bool_)) else v)
                    for v in row
                )
    else:
        raise ValueError(f"stats path must end in .npy or .csv, got {path!r}")
    return path


def load_table(path: str | Path) -> np.ndarray:
    """
    .csv or .npy table as a flat structured array; the counterpart of write_stats.

    Unnamed .npy columns become ``col0, col1, ...``. CSV comment lines are
    stripped by hand: genfromtxt miscounts columns when a comment has commas.
    """
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path)
        if arr.dtype.names is None:
            arr = np.atleast_2d(arr)
            dtype = np.dtype([(f"col{i}", arr.dtype) for i in range(arr.shape[1])])
            named = np.empty(arr.shape[0], dtype=dtype)
            for i, name in enumerate(cast(tuple, dtype.names)):
                named[name] = arr[:, i]
            arr = named
        return flatten_structured(arr)
    elif path.suffix == ".csv":
        with open(path) as fh:
            body = "".join(line for line in fh if not line.lstrip().startswith("#"))
        data = np.genfromtxt(io.StringIO(body), delimiter=",", names=True)
        return data.reshape(1) if data.shape == () else data
    else:
        raise ValueError(f"table path must end in .npy or .csv, got {path!r}")


class StatsTable:
    """
    Observer (problems.utils.incremental) collecting one row per increment: step,
    t, dt, converged, wall_time, then ``{name}_converged/_iterations/_residual``
    per entry of the solution's ``statuses()``, its ``macroscopic()`` and
    ``extra(result)``, in that column order. Column types come from the first row.
    """

    def __init__(self, extra: Callable[[Any], dict[str, Any]] | None = None):
        self.extra = extra
        self.rows: list[dict[str, Any]] = []

    def on_increment(self, result) -> None:
        sol = result.solution
        row: dict[str, Any] = {
            "step": result.step, "t": result.t, "dt": result.dt,
            "converged": bool(sol.converged), "wall_time": result.wall_time,
        }
        statuses = getattr(sol, "statuses", None)
        for name, st in (statuses() if statuses else {}).items():
            row[f"{name}_converged"] = bool(st.converged)
            row[f"{name}_iterations"] = int(st.iterations)
            row[f"{name}_residual"] = float(st.residual)
        macroscopic = getattr(sol, "macroscopic", None)
        if macroscopic is not None:
            row.update(macroscopic())
        if self.extra is not None:
            row.update(self.extra(result))
        self.rows.append(row)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype([_column(k, v) for k, v in self.rows[0].items()])

    def array(self) -> np.ndarray:
        """The rows as a structured array (subarray columns kept)."""
        if not self.rows:
            return np.zeros(0, dtype=[("step", "i4")])
        dtype = self.dtype
        return np.array([tuple(np.asarray(r[k]) for k in dtype.names or ()) for r in self.rows], dtype=dtype)

    def write(self, path: str | Path, *, comment: str | None = None) -> Path:
        """``write_stats`` of the rows; .npy or .csv by extension."""
        arr = self.array()
        return write_stats(path, arr.dtype, [tuple(r) for r in arr], comment=comment)


def _column(name: str, value: Any) -> tuple:
    arr = np.asarray(value)
    kind = {"b": "?", "i": "i8", "u": "i8"}.get(arr.dtype.kind, "f8")
    return (name, kind, arr.shape) if arr.shape else (name, kind)
