"""
Dimension reduction of descriptors over an ensemble of microstructures:
PCA by a thin SVD of the centered feature matrix (samples x features).
"""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class PCA:
    """Fitted basis: ``X ~ mean + scores @ components``."""

    mean: np.ndarray                      # (F,)
    components: np.ndarray                # (k, F), orthonormal rows
    singular_values: np.ndarray           # (k,)
    explained_variance_ratio: np.ndarray  # (k,), share of the total variance

    def transform(self, features) -> np.ndarray:
        """Scores (N, k) of new samples in this basis."""
        return (feature_matrix(features) - self.mean) @ self.components.T

    def inverse_transform(self, scores) -> np.ndarray:
        """Features (N, F) rebuilt from k scores."""
        return np.asarray(scores) @ self.components + self.mean


def feature_matrix(features) -> np.ndarray:
    """(N, F) from a sequence of N descriptor maps of any equal shape (e.g. S2 over offsets)."""
    X = np.asarray(features, float)
    return X.reshape(X.shape[0], -1)


def pca(features, n_components: int | None = None) -> tuple[PCA, np.ndarray]:
    """``(basis, scores)`` of the N samples; at most min(N, F) components (default all)."""
    X = feature_matrix(features)
    mean = X.mean(axis=0)
    U, s, Vt = (np.asarray(a) for a in jnp.linalg.svd(jnp.asarray(X - mean), full_matrices=False))
    # SVD signs are arbitrary: fix them so the largest loading of each component is positive
    sign = np.sign(Vt[np.arange(len(s)), np.argmax(np.abs(Vt), axis=1)])
    sign[sign == 0] = 1.0
    U, Vt = U * sign, Vt * sign[:, None]
    k = len(s) if n_components is None else min(n_components, len(s))
    total = np.sum(s ** 2)
    ratio = s[:k] ** 2 / total if total > 0 else np.zeros(k)
    basis = PCA(mean=mean, components=Vt[:k], singular_values=s[:k], explained_variance_ratio=ratio)
    return basis, U[:, :k] * s[:k]
