"""Recompute published metrics and audit the saved split/selection manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score,
    roc_auc_score, root_mean_squared_error,
)

from src.data import load_cars, load_pima

ROOT = Path(__file__).resolve().parents[1]


class SavedArtifactsTests(unittest.TestCase):
    def load_artifacts(self, task):
        directory = ROOT / "results" / task
        required = ["comparison.csv", "cv_comparison.csv", "test_predictions.csv",
                    "cv_fold_metrics.csv", "selection.json", "splits.csv", "folds.json"]
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            self.skipTest(f"Run the {task} experiment first; missing: {', '.join(missing)}")
        return {
            "comparison": pd.read_csv(directory / "comparison.csv"),
            "cv": pd.read_csv(directory / "cv_comparison.csv"),
            "predictions": pd.read_csv(directory / "test_predictions.csv"),
            "fold_metrics": pd.read_csv(directory / "cv_fold_metrics.csv"),
            "selection": json.loads((directory / "selection.json").read_text(encoding="utf-8")),
            "splits": pd.read_csv(directory / "splits.csv"),
            "folds": json.loads((directory / "folds.json").read_text(encoding="utf-8")),
        }

    def check_saved_partition(self, task):
        saved = self.load_artifacts(task)
        splits, record = saved["splits"], saved["folds"]
        loader = load_cars if task == "regression" else load_pima
        _, _, source_meta = loader(ROOT)
        self.assertEqual(len(splits), len(source_meta))
        self.assertTrue(splits.row_id.is_unique)
        self.assertEqual(set(splits.row_id), set(source_meta.row_id))
        self.assertEqual(set(splits.partition), {"development", "test"})
        development = splits[splits.partition == "development"]
        test = splits[splits.partition == "test"]
        self.assertEqual(set(development.row_id) & set(test.row_id), set())
        self.assertEqual(set(record["development_row_ids"]), set(development.row_id))
        self.assertEqual(set(record["test_row_ids"]), set(test.row_id))
        self.assertEqual(len(record["development_row_ids"]), len(development))
        self.assertEqual(len(record["test_row_ids"]), len(test))
        self.assertTrue((test.validation_fold == -1).all())
        self.assertEqual(set(development.validation_fold), set(range(5)))
        self.assertEqual(len(record["folds"]), 5)
        ordered_ids = np.asarray(record["development_row_ids"])
        manifest_by_id = splits.set_index("row_id")
        counts = np.zeros(len(ordered_ids), dtype=int)
        for number, fold in enumerate(record["folds"]):
            fit, validation = np.asarray(fold["train"]), np.asarray(fold["validation"])
            self.assertEqual(set(fit) & set(validation), set())
            self.assertEqual(set(fit) | set(validation), set(range(len(ordered_ids))))
            self.assertEqual(len(np.unique(fit)), len(fit))
            self.assertEqual(len(np.unique(validation)), len(validation))
            counts[validation] += 1
            self.assertTrue((manifest_by_id.loc[ordered_ids[validation], "validation_fold"] == number).all())
            if task == "regression":
                train_groups = set(manifest_by_id.loc[ordered_ids[fit], "group_id"])
                valid_groups = set(manifest_by_id.loc[ordered_ids[validation], "group_id"])
                self.assertEqual(train_groups & valid_groups, set())
        np.testing.assert_array_equal(counts, np.ones(len(ordered_ids), dtype=int))
        if task == "regression":
            self.assertEqual(set(development.group_id) & set(test.group_id), set())
            pd.testing.assert_series_equal(
                manifest_by_id.group_id.sort_index(),
                source_meta.set_index("row_id").group_id.sort_index(),
                check_names=False,
            )
        # The digest must refer to the explicit saved fold arrays, not merely be
        # repeated consistently as an arbitrary string in the tables.
        payload = [[fold["train"], fold["validation"]] for fold in record["folds"]]
        digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(record["fold_sha256"], digest)
        self.assertEqual(saved["selection"]["fold_sha256"], digest)
        self.assertEqual(set(saved["cv"].fold_sha256), {digest})

    def check_cv_selection(self, task):
        saved = self.load_artifacts(task)
        cv, comparison, selection = saved["cv"], saved["comparison"], saved["selection"]
        folds = saved["fold_metrics"]
        self.assertTrue(cv.model.is_unique)
        self.assertTrue(comparison.model.is_unique)
        self.assertGreater(len(cv), 1)
        self.assertEqual(set(cv.model), set(comparison.model))
        self.assertEqual(set(cv.model), set(selection["best_params"]))
        self.assertFalse(selection["test_used_in_selection"])
        primary = "rmse" if task == "regression" else "average_precision"
        self.assertEqual(selection["primary_metric"], primary)
        column = f"cv_{primary}_mean"
        # Select directly from the saved CV evidence, independently of the
        # production choose_champion function and the holdout scores.
        champion = min(cv.itertuples(), key=lambda row: (
            getattr(row, column) if task == "regression" else -getattr(row, column), row.model)).model
        self.assertEqual(selection["champion"], champion)
        self.assertEqual(comparison.model.tolist(), cv.model.tolist())
        differences = np.diff(cv[column].to_numpy())
        self.assertTrue((differences >= 0).all() if task == "regression" else (differences <= 0).all())
        metrics = ["rmse", "mae", "r2"] if task == "regression" else ["average_precision", "roc_auc", "f1"]
        for model in cv.model:
            self.assertEqual(set(folds[folds.model == model].metric), set(metrics))
            for metric in metrics:
                scores = folds[(folds.model == model) & (folds.metric == metric)]
                self.assertEqual(len(scores), 5)
                self.assertEqual(set(scores.fold), set(range(5)))
                expected_mean, expected_sd = scores.value.mean(), scores.value.std(ddof=0)
                for table in (cv, comparison):
                    row = table[table.model == model].iloc[0]
                    self.assertAlmostEqual(row[f"cv_{metric}_mean"], expected_mean, places=10)
                    self.assertAlmostEqual(row[f"cv_{metric}_std"], expected_sd, places=10)

    def check_predictions(self, task):
        saved = self.load_artifacts(task)
        pred, comparison, splits = saved["predictions"], saved["comparison"], saved["splits"]
        loader = load_cars if task == "regression" else load_pima
        _, source_y, meta = loader(ROOT)
        truth_by_id = pd.Series(source_y.to_numpy(), index=meta.row_id)
        test_ids = set(splits.loc[splits.partition == "test", "row_id"])
        self.assertFalse(pred.duplicated(["model", "row_id"]).any())
        self.assertEqual(set(pred.model), set(comparison.model))
        self.assertTrue(np.isfinite(pred[["y_true", "prediction"]].to_numpy()).all())
        for model, records in pred.groupby("model", sort=False):
            with self.subTest(task=task, model=model):
                self.assertEqual(set(records.row_id), test_ids)
                self.assertEqual(len(records), len(test_ids))
                np.testing.assert_array_equal(records.y_true, truth_by_id.loc[records.row_id])
                row = comparison[comparison.model == model].iloc[0]
                y, predictions = records.y_true.to_numpy(), records.prediction.to_numpy()
                if task == "regression":
                    metrics = {"rmse": root_mean_squared_error(y, predictions),
                               "mae": mean_absolute_error(y, predictions), "r2": r2_score(y, predictions)}
                    expected_groups = meta.set_index("row_id").loc[records.row_id, "group_id"]
                    np.testing.assert_array_equal(records.group_id, expected_groups)
                else:
                    self.assertEqual(set(records.y_true), {0, 1})
                    self.assertTrue(set(records.prediction) <= {0, 1})
                    self.assertTrue(np.isfinite(records.score).all())
                    self.assertEqual(records.score_type.nunique(), 1)
                    self.assertEqual(records.threshold.nunique(), 1)
                    if records.score_type.iloc[0] == "probability":
                        self.assertEqual(records.threshold.iloc[0], 0.5)
                        self.assertTrue(records.score.between(0, 1).all())
                        # sklearn's argmax selects class 0 at an exact .5 tie.
                        expected_labels = (records.score.to_numpy() > .5).astype(int)
                    else:
                        self.assertEqual(records.score_type.iloc[0], "decision_margin")
                        self.assertEqual(records.threshold.iloc[0], 0.0)
                        expected_labels = (records.score.to_numpy() > 0).astype(int)
                    np.testing.assert_array_equal(predictions, expected_labels)
                    metrics = {"average_precision": average_precision_score(y, records.score),
                               "roc_auc": roc_auc_score(y, records.score),
                               "f1": f1_score(y, predictions, zero_division=0),
                               "precision": precision_score(y, predictions, zero_division=0),
                               "recall": recall_score(y, predictions, zero_division=0),
                               "balanced_accuracy": balanced_accuracy_score(y, predictions)}
                for metric, expected in metrics.items():
                    self.assertAlmostEqual(row[f"test_{metric}"], expected, places=10)

    def test_regression_saved_splits_and_fold_digest(self):
        self.check_saved_partition("regression")

    def test_classification_saved_splits_and_fold_digest(self):
        self.check_saved_partition("classification")

    def test_regression_cv_metrics_and_champion(self):
        self.check_cv_selection("regression")

    def test_classification_cv_metrics_and_champion(self):
        self.check_cv_selection("classification")

    def test_regression_metrics_from_predictions(self):
        self.check_predictions("regression")

    def test_classification_metrics_and_fixed_threshold_from_predictions(self):
        self.check_predictions("classification")


if __name__ == "__main__":
    unittest.main()
