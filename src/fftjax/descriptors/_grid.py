"""Shared input handling: a phase field as the solvers take it, (Nv,) or shape n."""

import numpy as np


def grid(phase, n) -> np.ndarray:
    return np.asarray(phase).reshape(tuple(n))
