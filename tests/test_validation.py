"""Independent checks of split ownership, preprocessing and CV-only selection."""
from __future__ import annotations

import copy
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor

from src.data import (
    CAR_CATEGORICAL, CAR_NUMERIC, ZERO_AS_MISSING, load_cars, load_pima,
    load_snapshot, prepare_cars,
)
from src.supervised import (
    car_pipeline, choose_champion, make_plan, pima_pipeline, zero_to_missing,
)

ROOT = Path(__file__).resolve().parents[1]


class SplitOwnershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cars = load_cars(ROOT)
        cls.pima = load_pima(ROOT)

    def assert_partition(self, plan, n_rows):
        train, test = np.asarray(plan.train), np.asarray(plan.test)
        self.assertEqual(len(set(train) & set(test)), 0)
        self.assertEqual(set(train) | set(test), set(range(n_rows)))
        self.assertEqual(len(np.unique(train)), len(train))
        self.assertEqual(len(np.unique(test)), len(test))
        self.assertEqual(len(plan.folds), 5)
        validation_count = np.zeros(len(train), dtype=int)
        for fit, validation in plan.folds:
            fit, validation = np.asarray(fit), np.asarray(validation)
            self.assertEqual(set(fit) & set(validation), set())
            self.assertEqual(set(fit) | set(validation), set(range(len(train))))
            self.assertEqual(set(train[fit]) & set(test), set())
            self.assertEqual(set(train[validation]) & set(test), set())
            validation_count[validation] += 1
        np.testing.assert_array_equal(validation_count, np.ones(len(train), dtype=int))

    def test_car_duplicate_audit_and_group_separation(self):
        x, y, meta = self.cars
        self.assertEqual(len(load_snapshot(ROOT, "cars")), 3685)
        self.assertEqual(len(x), 2859)
        self.assertEqual(meta.group_id.nunique(), 2857)
        self.assertEqual(meta.row_id.nunique(), len(x))
        self.assertNotIn("Price", x.columns)
        self.assertNotIn("Unnamed: 0", x.columns)
        plan = make_plan("regression", y, meta)
        self.assert_partition(plan, len(x))
        groups = meta.group_id.to_numpy()
        self.assertEqual(set(groups[plan.train]) & set(groups[plan.test]), set())
        for fit, validation in plan.folds:
            self.assertEqual(set(groups[plan.train[fit]]) & set(groups[plan.train[validation]]), set())

    def test_dedup_keeps_same_predictors_with_conflicting_prices_in_one_group(self):
        raw = load_snapshot(ROOT, "cars").iloc[[0]].copy()
        duplicate = raw.copy()
        duplicate["Unnamed: 0"] += 100000
        conflict = duplicate.copy()
        conflict["Price"] += 1234
        x, y, meta = prepare_cars(pd.concat([raw, duplicate, conflict], ignore_index=True))
        self.assertEqual(len(x), 2)
        self.assertEqual(y.nunique(), 2)
        self.assertEqual(meta.group_id.nunique(), 1)

    def test_pima_stratification_and_reproducibility(self):
        x, y, meta = self.pima
        self.assertEqual(len(x), 768)
        self.assertNotIn("Outcome", x.columns)
        plan = make_plan("classification", y, meta)
        self.assert_partition(plan, len(x))
        overall_rate = y.mean()
        self.assertLess(abs(y.iloc[plan.test].mean() - overall_rate), 0.02)
        for _, validation in plan.folds:
            self.assertLess(abs(y.iloc[plan.train[validation]].mean() - overall_rate), 0.02)
        again = make_plan("classification", y.copy(), meta.copy())
        np.testing.assert_array_equal(plan.train, again.train)
        np.testing.assert_array_equal(plan.test, again.test)
        self.assertEqual(plan.fold_digest, again.fold_digest)
        for original, repeated in zip(plan.folds, again.folds):
            np.testing.assert_array_equal(original[0], repeated[0])
            np.testing.assert_array_equal(original[1], repeated[1])


class PreprocessingIsolationTests(unittest.TestCase):
    def test_zero_sentinels_are_replaced_without_changing_pregnancies(self):
        x, _, _ = load_pima(ROOT)
        example = x.iloc[:3].copy()
        example.loc[:, "Pregnancies"] = 0
        for column in ZERO_AS_MISSING:
            example.loc[:, column] = 0
        untouched = example.copy(deep=True)
        result = zero_to_missing(example)
        self.assertTrue(result[ZERO_AS_MISSING].isna().all().all())
        self.assertTrue((result.Pregnancies == 0).all())
        self.assertTrue(result.Age.equals(example.Age))
        pd.testing.assert_frame_equal(example, untouched)

    def test_pima_imputer_is_fit_on_each_training_fold_only(self):
        x, y, meta = load_pima(ROOT)
        plan = make_plan("classification", y, meta)
        original = pima_pipeline(DummyClassifier(strategy="prior"))
        full_medians = zero_to_missing(x).median().to_numpy()
        differs_from_full = False
        for fit, _ in plan.folds:
            rows = plan.train[fit]
            fitted = clone(original).fit(x.iloc[rows], y.iloc[rows])
            learned = fitted.named_steps["preprocess"].named_steps["imputer"].statistics_
            expected = zero_to_missing(x.iloc[rows]).median().to_numpy()
            np.testing.assert_allclose(learned, expected)
            differs_from_full |= not np.allclose(learned, full_medians)
        self.assertTrue(differs_from_full, "Fixture should expose fitting medians before the split")
        self.assertFalse(hasattr(original.named_steps["preprocess"].named_steps["imputer"], "statistics_"))

    def test_car_transform_cannot_learn_heldout_extremes_or_categories(self):
        x, y, meta = load_cars(ROOT)
        plan = make_plan("regression", y, meta)
        fit, validation = plan.folds[0]
        fit_rows, validation_rows = plan.train[fit], plan.train[validation]
        model = car_pipeline(DummyRegressor(strategy="mean")).fit(x.iloc[fit_rows], y.iloc[fit_rows])
        preprocess = model.named_steps["preprocess"]
        numeric = preprocess.named_transformers_["numeric"]
        categorical = preprocess.named_transformers_["categorical"]
        imputer = numeric.named_steps["imputer"]
        scaler = numeric.named_steps["scaler"]
        # Compare actual fitted statistics with a direct calculation on the fit rows.
        expected = x.iloc[fit_rows][CAR_NUMERIC].median().to_numpy()
        np.testing.assert_allclose(imputer.statistics_, expected)
        state = copy.deepcopy((imputer.statistics_, scaler.mean_, scaler.scale_))
        encoder = next(step for _, step in categorical.steps if hasattr(step, "categories_"))
        categories = copy.deepcopy(encoder.categories_)
        hostile_validation = x.iloc[validation_rows[:8]].copy()
        for column in CAR_NUMERIC:
            hostile_validation.loc[:, column] = 1e12
        for column in CAR_CATEGORICAL:
            hostile_validation.loc[:, column] = "__NEVER_SEEN_AT_FIT__"
        predictions = model.predict(hostile_validation)
        self.assertTrue(np.isfinite(predictions).all())
        for before, after in zip(state, (imputer.statistics_, scaler.mean_, scaler.scale_)):
            np.testing.assert_array_equal(before, after)
        for before, after in zip(categories, encoder.categories_):
            np.testing.assert_array_equal(before, after)
            self.assertNotIn("__NEVER_SEEN_AT_FIT__", after)


class ChampionSelectionTests(unittest.TestCase):
    def test_regression_champion_is_selected_from_cv_only(self):
        cv = pd.DataFrame({"model": ["honest_cv_winner", "tempting_test_winner"],
                           "cv_rmse_mean": [100.0, 200.0],
                           "test_rmse": [10000.0, 0.0]})
        self.assertEqual(choose_champion(cv, "regression"), "honest_cv_winner")
        cv["test_rmse"] = [0.0, 10000.0]
        self.assertEqual(choose_champion(cv, "regression"), "honest_cv_winner")

    def test_classification_champion_ignores_test_ranking(self):
        cv = pd.DataFrame({"model": ["honest_cv_winner", "tempting_test_winner"],
                           "cv_average_precision_mean": [0.8, 0.6],
                           "test_average_precision": [0.01, 1.0]})
        self.assertEqual(choose_champion(cv, "classification"), "honest_cv_winner")
        cv["test_average_precision"] = [1.0, 0.01]
        self.assertEqual(choose_champion(cv, "classification"), "honest_cv_winner")


if __name__ == "__main__":
    unittest.main()
