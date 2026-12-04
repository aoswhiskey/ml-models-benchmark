"""Independent checks of the educational k-means objective and edge cases."""

import unittest

import numpy as np

from src.kmeans import NumpyKMeans


class TestNumpyKMeans(unittest.TestCase):
    def test_known_solution_and_objective(self):
        X = np.array([[-2.0], [-1.0], [0.0], [10.0], [11.0], [12.0]])
        model = NumpyKMeans(2, n_init=10, random_state=7).fit(X)
        np.testing.assert_allclose(np.sort(model.cluster_centers_.ravel()), [-1, 11])
        self.assertAlmostEqual(model.inertia_, 4.0)
        self.assertEqual(len(set(model.labels_[:3])), 1)
        self.assertEqual(len(set(model.labels_[3:])), 1)
        self.assertNotEqual(model.labels_[0], model.labels_[-1])

    def test_duplicate_points_and_empty_clusters(self):
        X = np.array([[0.0, 0.0]] * 4 + [[10.0, 10.0]] * 4)
        model = NumpyKMeans(4, n_init=10, random_state=2).fit(X)
        self.assertTrue(np.isfinite(model.cluster_centers_).all())
        self.assertEqual(model.inertia_, 0.0)
        self.assertEqual(len(set(model.labels_)), 2)
        np.testing.assert_array_equal(model.predict(X), model.labels_)

    def test_all_identical_points(self):
        X = np.full((8, 3), 5.0)
        model = NumpyKMeans(4, n_init=10).fit(X)
        self.assertEqual(model.inertia_, 0.0)
        self.assertEqual(model.n_iter_, 1)
        np.testing.assert_allclose(model.cluster_centers_, 5.0)

    def test_objective_nonincreasing_and_final_assignment_consistent(self):
        rng = np.random.default_rng(16)
        X = np.vstack([rng.normal(loc, 0.8, (50, 2)) for loc in [-4, 0, 4]])
        model = NumpyKMeans(3, n_init=10, random_state=42).fit(X)
        self.assertTrue(np.all(np.diff(model.inertia_history_) <= 1e-9))
        expected = np.square(X - model.cluster_centers_[model.labels_]).sum()
        self.assertAlmostEqual(model.inertia_, float(expected))
        np.testing.assert_array_equal(model.labels_, model.predict(X))

    def test_restarts_cannot_be_worse_than_first_restart(self):
        X = np.random.default_rng(2).normal(size=(80, 4))
        first = NumpyKMeans(5, n_init=1, random_state=9).fit(X)
        repeated = NumpyKMeans(5, n_init=10, random_state=9).fit(X)
        self.assertLessEqual(repeated.inertia_, first.inertia_ + 1e-12)
        same = NumpyKMeans(5, n_init=10, random_state=9).fit(X)
        np.testing.assert_array_equal(repeated.labels_, same.labels_)

    def test_one_iteration_still_has_consistent_labels(self):
        X = np.random.default_rng(3).normal(size=(80, 3))
        model = NumpyKMeans(3, n_init=10, max_iter=1).fit(X)
        self.assertEqual(model.n_iter_, 1)
        np.testing.assert_array_equal(model.predict(X), model.labels_)
        self.assertAlmostEqual(
            model.inertia_, float(np.square(X - model.cluster_centers_[model.labels_]).sum())
        )

    def test_invalid_inputs(self):
        for kw in [{"n_clusters": 0}, {"n_init": 0}, {"max_iter": 0}, {"tol": -1}]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                NumpyKMeans(**kw)
        for X in [[], [1, 2], [[np.nan]], [[np.inf]], np.empty((2, 0))]:
            with self.subTest(X=X), self.assertRaises(ValueError):
                NumpyKMeans(1).fit(X)
        with self.assertRaises(ValueError):
            NumpyKMeans(3).fit([[1], [2]])
        with self.assertRaises(RuntimeError):
            NumpyKMeans().predict([[1]])
        model = NumpyKMeans(1).fit([[1], [2]])
        with self.assertRaises(ValueError):
            model.predict([[1, 2]])


if __name__ == "__main__":
    unittest.main()
