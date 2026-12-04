"""Clustering guards: coverage, label isolation, and independent formula totals.

Synthetic fixtures live only inside these tests. Full-workflow artifacts are
written into automatically removed temporary directories under .work.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import src.clustering as clustering


class TestInternalScores(unittest.TestCase):
    def setUp(self):
        # Two pairs with known within-pair distance 2, plus an excluded outlier.
        self.X = np.array([[0, 0], [0, 2], [10, 0], [10, 2], [200, 200]], dtype=float)

    def assertUndefined(self, scores):
        self.assertFalse(scores["silhouette_defined"])
        # Missing scores must stay unavailable rather than becoming valid zeros.
        for key in ["silhouette", "davies_bouldin", "calinski_harabasz"]:
            self.assertIsNone(scores[key])

    def test_all_noise_has_zero_coverage_and_no_score(self):
        scores = clustering._internal_scores(self.X, np.full(5, -1))
        self.assertEqual(scores["n_clusters"], 0)
        self.assertEqual(scores["n_noise"], 5)
        self.assertEqual(scores["coverage"], 0.0)
        self.assertUndefined(scores)

    def test_one_cluster_is_not_a_defined_silhouette(self):
        scores = clustering._internal_scores(self.X, np.array([0, 0, 0, -1, -1]))
        self.assertEqual(scores["n_clusters"], 1)
        self.assertEqual(scores["n_noise"], 2)
        self.assertAlmostEqual(scores["coverage"], 0.6)
        self.assertUndefined(scores)

    def test_two_clusters_score_only_the_covered_observations(self):
        scores = clustering._internal_scores(self.X, np.array([0, 0, 1, 1, -1]))
        self.assertTrue(scores["silhouette_defined"])
        self.assertEqual(scores["n_clusters"], 2)
        self.assertEqual(scores["n_noise"], 1)
        self.assertAlmostEqual(scores["coverage"], 0.8)
        # For each covered point, a=2 and b=(10 + sqrt(104))/2.
        between = (10 + np.sqrt(104)) / 2
        self.assertAlmostEqual(scores["silhouette"], 1 - 2 / between, places=12)
        self.assertGreater(scores["davies_bouldin"], 0)
        self.assertGreater(scores["calinski_harabasz"], 0)
        self.assertTrue(np.isfinite(scores["davies_bouldin"]))
        self.assertTrue(np.isfinite(scores["calinski_harabasz"]))

    def test_two_singletons_still_have_no_defined_score(self):
        scores = clustering._internal_scores(self.X, np.array([0, 1, -1, -1, -1]))
        self.assertEqual(scores["n_clusters"], 2)
        self.assertAlmostEqual(scores["coverage"], 0.4)
        self.assertUndefined(scores)


class TestLabelIsolation(unittest.TestCase):
    @staticmethod
    def fixture():
        """Ninety nutrition rows with three separated, deliberately artificial groups."""
        rng = np.random.default_rng(108)
        centers = np.array([
            [250, 10, 30, 10, 5, 5, 500, 20, 180],
            [500, 25, 55, 15, 12, 10, 1100, 100, 300],
            [850, 45, 95, 25, 20, 25, 1700, 180, 420],
        ], dtype=float)
        scales = np.array([8, 0.5, 1, 0.3, 0.3, 0.3, 15, 3, 5])
        values = np.vstack([center + rng.normal(size=(30, 9)) * scales for center in centers])
        food = pd.DataFrame(values, columns=clustering.FEATURES)
        food["meal_id"] = np.arange(1, 91)
        food["is_healthy"] = np.repeat([1, 1, 0], 30)
        food["diet_type"] = np.repeat(["fixture_A", "fixture_B", "fixture_C"], 30)
        return food

    def test_labels_do_not_change_clustering_selection_or_stability(self):
        # Consolidate both copies equally so a label edit does not also change
        # the numeric feature block's memory layout and reduction order.
        original = self.fixture().copy(deep=True)
        permuted = original.copy(deep=True)
        order = np.random.default_rng(205).permutation(len(original))
        permuted[["is_healthy", "diet_type"]] = (
            original[["is_healthy", "diet_type"]].iloc[order].to_numpy()
        )
        work = Path(__file__).resolve().parents[1] / ".work"
        work.mkdir(parents=True, exist_ok=True)
        summaries = []
        tables = []
        with TemporaryDirectory(prefix="clustering-test-", dir=work) as temporary:
            for name, fixture in [("original", original), ("permuted", permuted)]:
                root = Path(temporary) / name
                with (
                    patch.object(clustering, "load_food", return_value=fixture),
                    patch.object(clustering, "_plot_selection"),
                    patch.object(clustering, "_plot_formula"),
                    patch.object(clustering, "_plot_pca", return_value={"purpose": "test plot stub"}),
                ):
                    summaries.append(clustering.run_clustering(root))
                tables.append({
                    table: pd.read_csv(root / "results" / "clustering" / f"{table}.csv")
                    for table in ["candidates", "assignments", "stability"]
                })
            for table in ["candidates", "assignments", "stability"]:
                pd.testing.assert_frame_equal(tables[0][table], tables[1][table], check_exact=True)
            self.assertEqual(summaries[0]["selection"], summaries[1]["selection"])
            self.assertEqual(summaries[0]["stability"], summaries[1]["stability"])
            selected = summaries[0]["selection"]["kmeans"]["candidate_id"]
            before, after = [summary["posthoc"][selected] for summary in summaries]
            # The fixture's external labels initially match its visible groups;
            # shuffling them must affect only these descriptive comparisons.
            self.assertGreater(before["ari_diet_type"], 0.9)
            self.assertLess(after["ari_diet_type"], before["ari_diet_type"] - 0.5)
            self.assertNotEqual(before["ari_is_healthy"], after["ari_is_healthy"])


class TestFormulaAudit(unittest.TestCase):
    def test_known_errors_and_strict_selection_boundary(self):
        # Protein alone gives known baseline values [100, 200, 300, 400].
        # The recorded values give residuals [10, -20, 150, -200].
        food = pd.DataFrame({
            "calories": [110, 180, 450, 200],
            "protein_g": [25, 50, 75, 100],
            "carbs_g": [0, 0, 0, 0],
            "fat_g": [0, 0, 0, 0],
            "sugar_g": [0, 0, 0, 0],
            # The second value deliberately disagrees with the threshold label.
            "is_healthy": [1, 0, 1, 1],
        })
        untouched = food.copy(deep=True)
        table, summary, baseline, selected = clustering._formula_audit(food)
        pd.testing.assert_frame_equal(food, untouched)
        np.testing.assert_array_equal(baseline, [100, 200, 300, 400])
        # Exactly 150 is excluded: this explicitly checks the strict boundary.
        np.testing.assert_array_equal(selected, [True, True, False, False])
        full = table.set_index("subset").loc["all_rows"]
        subset = table.set_index("subset").loc["old_residual_lt150_subset"]
        self.assertEqual(full["n_rows"], 4)
        self.assertEqual(subset["n_rows"], 2)
        self.assertEqual(full["fraction_all_rows"], 1.0)
        self.assertEqual(subset["fraction_all_rows"], 0.5)
        self.assertAlmostEqual(full["calorie_baseline_mae"], 95.0)
        self.assertAlmostEqual(full["calorie_baseline_rmse"], np.sqrt(15750))
        self.assertAlmostEqual(full["calorie_baseline_r2"], 1 - 63000 / 66100)
        self.assertAlmostEqual(full["mean_signed_residual"], -15.0)
        self.assertAlmostEqual(subset["calorie_baseline_mae"], 15.0)
        self.assertAlmostEqual(subset["calorie_baseline_rmse"], np.sqrt(250))
        self.assertAlmostEqual(subset["calorie_baseline_r2"], 1 - 500 / 2450)
        self.assertAlmostEqual(subset["mean_signed_residual"], -5.0)
        self.assertEqual(summary["healthy_rule_mismatches"], 1)
        self.assertEqual(summary["healthy_rule_agreement"], 0.75)
        self.assertEqual(summary["healthy_positive_count"], 3)


if __name__ == "__main__":
    unittest.main()
