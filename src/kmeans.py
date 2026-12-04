"""Small NumPy implementation of Lloyd's k-means for an educational comparison.

The objective and numerical edge cases are unit tested independently. Agreement
with scikit-learn is a useful diagnostic, not a proof of correctness.
"""

from __future__ import annotations

import numpy as np


class NumpyKMeans:
    """CPU k-means++ followed by Lloyd iterations and multiple restarts.

    Empty clusters are moved to the currently worst represented observations.
    Fewer distinct observations than clusters is allowed: some final clusters
    can remain empty, including the all-identical-observations case.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        *,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = 42,
    ) -> None:
        for name, value in (
            ("n_clusters", n_clusters), ("n_init", n_init), ("max_iter", max_iter)
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state

    @staticmethod
    def _array(X: np.ndarray) -> np.ndarray:
        result = np.asarray(X, dtype=np.float64)
        if result.ndim != 2 or not result.shape[0] or not result.shape[1]:
            raise ValueError("X must be a nonempty two-dimensional array")
        if not np.isfinite(result).all():
            raise ValueError("X must contain only finite numbers")
        return result

    @staticmethod
    def _distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        # Direct differences avoid cancellation for points close to a center.
        return np.square(X[:, None, :] - centers[None, :, :]).sum(axis=2)

    def _initialize(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        chosen = [int(rng.integers(len(X)))]
        nearest = np.square(X - X[chosen[0]]).sum(axis=1)
        for _ in range(1, self.n_clusters):
            total = float(nearest.sum())
            if total > 0:
                index = int(rng.choice(len(X), p=nearest / total))
            else:
                remaining = np.setdiff1d(np.arange(len(X)), chosen)
                index = int(rng.choice(remaining))
            chosen.append(index)
            nearest = np.minimum(nearest, np.square(X - X[index]).sum(axis=1))
        return X[chosen].copy()

    def fit(self, X: np.ndarray) -> "NumpyKMeans":
        X = self._array(X)
        if self.n_clusters > len(X):
            raise ValueError("n_clusters must not exceed the number of observations")
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        for _ in range(self.n_init):
            centers = self._initialize(X, rng)
            distances = self._distances(X, centers)
            labels = distances.argmin(axis=1)
            history = [float(distances[np.arange(len(X)), labels].sum())]
            for iteration in range(1, self.max_iter + 1):
                updated = centers.copy()
                counts = np.bincount(labels, minlength=self.n_clusters)
                for cluster in np.flatnonzero(counts):
                    updated[cluster] = X[labels == cluster].mean(axis=0)
                # Each empty center gets a different row. Retaining all occupied
                # centers means this operation cannot increase the objective.
                worst_first = np.argsort(
                    distances[np.arange(len(X)), labels], kind="stable"
                )[::-1]
                for empty, row in zip(np.flatnonzero(counts == 0), worst_first):
                    updated[empty] = X[row]
                shift = float(np.linalg.norm(updated - centers))
                centers = updated
                distances = self._distances(X, centers)
                new_labels = distances.argmin(axis=1)
                inertia = float(distances[np.arange(len(X)), new_labels].sum())
                history.append(inertia)
                stable = np.array_equal(new_labels, labels)
                labels = new_labels
                if stable or shift <= self.tol:
                    break
            if inertia < best_inertia:
                best_inertia = inertia
                self.cluster_centers_ = centers.copy()
                self.labels_ = labels.copy()
                self.inertia_ = inertia
                self.n_iter_ = iteration
                self.inertia_history_ = np.asarray(history)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("Call fit before predict")
        X = self._array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data")
        return self._distances(X, self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_.copy()
