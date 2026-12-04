"""Selection sees development data only; final evaluation is a separate step."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".work/matplotlib"))

from catboost import CatBoostRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
# Optuna imports tqdm.auto. Static reports disable its progress bar, so an
# optional notebook widget renderer is deliberately not a project dependency.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r"IProgress not found\..*", module=r"tqdm\.auto")
    import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                            f1_score, mean_absolute_error, precision_recall_curve,
                            precision_score, r2_score, recall_score, roc_auc_score,
                            roc_curve, root_mean_squared_error)
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     StratifiedKFold, cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from src.data import (CAR_CATEGORICAL, CAR_NUMERIC, ZERO_AS_MISSING, load_cars,
                      load_pima, load_snapshot)

SEED = 42
SCORING = {
    "regression": {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
    "classification": {"average_precision": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
}
PRIMARY = {"regression": "rmse", "classification": "average_precision"}


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=_json_value) + "\n", encoding="utf-8")


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


@dataclass
class SplitPlan:
    train: np.ndarray
    test: np.ndarray
    folds: list
    fold_digest: str


def make_plan(task: str, y: pd.Series, meta: pd.DataFrame) -> SplitPlan:
    indices = np.arange(len(y))
    if task == "regression":
        groups = meta["group_id"].to_numpy()
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(indices, y, groups))
        cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(cv.split(indices[train], y.iloc[train], groups[train]))
    elif task == "classification":
        train, test = train_test_split(indices, test_size=.2, stratify=y, random_state=SEED)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(indices[train], y.iloc[train]))
    else:
        raise ValueError(f"Unknown task {task}")
    payload = [[a.tolist(), b.tolist()] for a, b in folds]
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return SplitPlan(train, test, folds, digest)


def zero_to_missing(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x[ZERO_AS_MISSING] = x[ZERO_AS_MISSING].replace(0, np.nan)
    return x


def car_pipeline(model) -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                            ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False))])
    preprocess = ColumnTransformer([("numeric", numeric, CAR_NUMERIC),
                                    ("categorical", categorical, CAR_CATEGORICAL)], sparse_threshold=0)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def pima_pipeline(model) -> Pipeline:
    preprocess = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                           ("scaler", StandardScaler())])
    return Pipeline([("zero_missing", FunctionTransformer(zero_to_missing, validate=False)),
                     ("preprocess", preprocess), ("model", model)])


def model_specs(task):
    if task == "regression":
        cb = dict(iterations=160, depth=6, learning_rate=.05, l2_leaf_reg=3, loss_function="RMSE",
                  random_seed=SEED, thread_count=1, verbose=False, allow_writing_files=False)
        return [
            ("DummyMean", car_pipeline(DummyRegressor(strategy="mean")), {}),
            ("Ridge", car_pipeline(Ridge()), {"model__alpha": [.1, 1, 10, 100]}),
            ("RandomForest", car_pipeline(RandomForestRegressor(n_estimators=200, max_features=1.0, random_state=SEED, n_jobs=1)),
             {"model__min_samples_leaf": [1, 5, 10]}),
            ("CatBoostFixed", car_pipeline(CatBoostRegressor(**cb)), {}),
        ]
    return [
        ("DummyPrior", pima_pipeline(DummyClassifier(strategy="prior")), {}),
        ("LogisticRegression", pima_pipeline(LogisticRegression(max_iter=3000, random_state=SEED)), {"model__C": [.1, 1, 10]}),
        ("SVC", pima_pipeline(SVC(kernel="rbf", probability=False, random_state=SEED)),
         {"model__C": [.1, 1, 10], "model__gamma": ["scale", .01, .1]}),
        ("RandomForest", pima_pipeline(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)),
         {"model__min_samples_leaf": [1, 5], "model__max_depth": [None, 8]}),
    ]


def choose_champion(cv_table: pd.DataFrame, task: str) -> str:
    """No test columns are read, even if a caller has attached them to a table."""
    column = f"cv_{PRIMARY[task]}_mean"
    ordered = cv_table.sort_values([column, "model"], ascending=[task == "regression", True], kind="stable")
    return str(ordered.iloc[0]["model"])


def search_models(x_dev: pd.DataFrame, y_dev: pd.Series, folds, task: str, directory: Path, fold_digest: str):
    """This function has neither test rows nor test labels in its arguments."""
    directory.mkdir(parents=True, exist_ok=True)
    cv_rows, fold_rows, fitted, parameters = [], [], {}, {}
    scorer = SCORING[task]
    primary = PRIMARY[task]
    for name, pipeline, grid in model_specs(task):
        print(f"{task}: CV {name}", flush=True)
        start = time.perf_counter()
        search = GridSearchCV(pipeline, grid, scoring=scorer, refit=primary, cv=folds,
                              n_jobs=1, error_score="raise", return_train_score=False)
        search.fit(x_dev, y_dev)
        elapsed = time.perf_counter() - start
        results, best = search.cv_results_, search.best_index_
        # Full candidate results are retained; signs follow sklearn scorer conventions.
        pd.DataFrame(results).to_csv(directory / f"search_{name}.csv", index=False)
        row = {"model": name, "candidates": len(results["params"]), "cv_fits": 5 * len(results["params"]),
               "search_and_refit_seconds": elapsed, "fold_sha256": fold_digest}
        for metric in scorer:
            sign = -1 if metric in {"rmse", "mae"} else 1
            scores = [sign * float(results[f"split{i}_test_{metric}"][best]) for i in range(len(folds))]
            row[f"cv_{metric}_mean"] = float(np.mean(scores))
            row[f"cv_{metric}_std"] = float(np.std(scores, ddof=0))
            fold_rows.extend({"model": name, "fold": i, "metric": metric, "value": v} for i, v in enumerate(scores))
        cv_rows.append(row)
        fitted[name], parameters[name] = search.best_estimator_, search.best_params_
    if task == "regression":
        name = "CatBoostOptuna"
        print(f"{task}: CV {name}, 8 trials", flush=True)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3))
        start = time.perf_counter()

        def candidate(params):
            return car_pipeline(CatBoostRegressor(iterations=160, loss_function="RMSE", random_seed=SEED,
                                thread_count=1, verbose=False, allow_writing_files=False, **params))

        def objective(trial):
            params = {"depth": trial.suggest_int("depth", 3, 6),
                      "learning_rate": trial.suggest_float("learning_rate", .03, .15, log=True),
                      "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True)}
            scores = cross_validate(candidate(params), x_dev, y_dev, scoring=scorer, cv=folds,
                                    n_jobs=1, error_score="raise")
            for metric in scorer:
                sign = -1 if metric in {"rmse", "mae"} else 1
                trial.set_user_attr(metric, (sign * scores[f"test_{metric}"]).tolist())
            return float(np.mean(trial.user_attrs["rmse"]))

        study.optimize(objective, n_trials=8, n_jobs=1, show_progress_bar=False)
        fitted[name] = candidate(study.best_params).fit(x_dev, y_dev)
        parameters[name] = {"model__" + k: v for k, v in study.best_params.items()}
        row = {"model": name, "candidates": 8, "cv_fits": 40,
               "search_and_refit_seconds": time.perf_counter() - start, "fold_sha256": fold_digest}
        for metric in scorer:
            scores = study.best_trial.user_attrs[metric]
            row[f"cv_{metric}_mean"], row[f"cv_{metric}_std"] = float(np.mean(scores)), float(np.std(scores))
            fold_rows.extend({"model": name, "fold": i, "metric": metric, "value": v} for i, v in enumerate(scores))
        cv_rows.append(row)
        study.trials_dataframe().to_csv(directory / "optuna_trials.csv", index=False)
    cv_table = pd.DataFrame(cv_rows).sort_values(f"cv_{primary}_mean", ascending=task == "regression", kind="stable")
    champion = choose_champion(cv_table, task)
    cv_table.to_csv(directory / "cv_comparison.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(directory / "cv_fold_metrics.csv", index=False)
    # Freeze all selected configurations and champion BEFORE any holdout predictions.
    write_json(directory / "selection.json", {"task": task, "seed": SEED, "primary_metric": primary,
               "champion": champion, "best_params": parameters, "fold_sha256": fold_digest,
               "selection_uses": "development CV only", "test_used_in_selection": False})
    return fitted, cv_table, champion


def classification_metrics(y, scores, predicted):
    return {"average_precision": average_precision_score(y, scores), "roc_auc": roc_auc_score(y, scores),
            "f1": f1_score(y, predicted, zero_division=0), "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted, zero_division=0), "balanced_accuracy": balanced_accuracy_score(y, predicted)}


def evaluate_holdout(fitted, x_test, y_test, meta_test, task):
    rows, predictions = [], []
    for name, model in fitted.items():
        pred = model.predict(x_test)
        frame = meta_test.copy().reset_index(drop=True)
        frame["model"], frame["y_true"], frame["prediction"] = name, y_test.to_numpy(), pred
        if task == "regression":
            metrics = {"rmse": root_mean_squared_error(y_test, pred), "mae": mean_absolute_error(y_test, pred), "r2": r2_score(y_test, pred)}
        else:
            use_margin = not hasattr(model, "predict_proba") and hasattr(model, "decision_function")
            scores = model.decision_function(x_test) if use_margin else model.predict_proba(x_test)[:, 1]
            frame["score"] = scores
            frame["score_type"] = "decision_margin" if use_margin else "probability"
            frame["threshold"] = 0.0 if use_margin else .5
            metrics = classification_metrics(y_test, scores, pred)
        rows.append({"model": name, **{f"test_{key}": value for key, value in metrics.items()}})
        predictions.append(frame)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def save_splits(directory, meta, y, plan, task):
    manifest = meta.copy()
    manifest["partition"], manifest["validation_fold"] = "test", -1
    manifest.loc[plan.train, "partition"] = "development"
    for i, (_, valid) in enumerate(plan.folds):
        manifest.loc[plan.train[valid], "validation_fold"] = i
    manifest.to_csv(directory / "splits.csv", index=False)
    write_json(directory / "folds.json", {"index_space": "positions within development, in saved development order",
               "development_row_ids": meta.iloc[plan.train]["row_id"].tolist(),
               "test_row_ids": meta.iloc[plan.test]["row_id"].tolist(),
               "fold_sha256": plan.fold_digest,
               "folds": [{"train": a.tolist(), "validation": b.tolist()} for a, b in plan.folds]})


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150})


def make_figures(root, task, comparison, predictions, champion):
    _style()
    out = root / "reports/figures"
    out.mkdir(parents=True, exist_ok=True)
    names = comparison["model"].tolist()
    metric = PRIMARY[task]
    cv, test = comparison[f"cv_{metric}_mean"], comparison[f"test_{metric}"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ys = np.arange(len(names))
    ax.barh(ys - .18, cv, height=.34, xerr=comparison[f"cv_{metric}_std"], color="#31688e", label="CV mean ± fold SD")
    ax.barh(ys + .18, test, height=.34, color="#35b779", label="Holdout (once per frozen model)")
    ax.set(yticks=ys, yticklabels=names, xlabel="RMSE, source Price units ↓" if task == "regression" else "Average precision ↑",
           title="Cars regression" if task == "regression" else "Pima classification")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False, fontsize=9)
    ax.set_title("Cars regression" if task == "regression" else "Pima classification", pad=42)
    ax.text(0, -.2, "Order and champion fixed by CV. Fold SD is not a confidence interval.", transform=ax.transAxes, fontsize=9, color="#526475")
    fig.tight_layout()
    fig.savefig(out / f"{task}_comparison.png", bbox_inches="tight")
    plt.close(fig)
    selected = predictions[predictions.model == champion]
    y, pred = selected.y_true.to_numpy(), selected.prediction.to_numpy()
    if task == "regression":
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        axes[0].scatter(y, pred, s=14, alpha=.5, color="#31688e")
        low, high = min(y.min(), pred.min()), max(y.max(), pred.max())
        axes[0].plot([low, high], [low, high], "--", color="#999999")
        axes[0].set(xlabel="Observed Price", ylabel="Predicted Price", title=f"{champion}: heldout predictions")
        axes[1].scatter(y, pred - y, s=14, alpha=.5, color="#31688e")
        axes[1].axhline(0, color="#999999", linestyle="--")
        axes[1].set(xlabel="Observed Price", ylabel="Prediction − observed", title="Descriptive errors; no retuning")
        fig.tight_layout()
        fig.savefig(out / "regression_errors.png")
        plt.close(fig)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
        for name in names:
            data = predictions[predictions.model == name]
            precision, recall, _ = precision_recall_curve(data.y_true, data.score)
            fpr, tpr, _ = roc_curve(data.y_true, data.score)
            axes[0].step(recall, precision, where="post", label=name)
            axes[1].plot(fpr, tpr, label=name)
        axes[0].axhline(y.mean(), color="#888888", linestyle="--", linewidth=1)
        axes[0].set(xlabel="Recall", ylabel="Precision", title="Holdout PR curves", xlim=(0, 1), ylim=(0, 1.03))
        axes[1].plot([0, 1], [0, 1], "--", color="#888888")
        axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Holdout ROC curves", xlim=(0, 1), ylim=(0, 1.03))
        axes[1].legend(fontsize=8, loc="lower right", frameon=False)
        matrix = confusion_matrix(y, pred, labels=[0, 1])
        axes[2].imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            axes[2].text(j, i, str(value), ha="center", va="center", color="white" if value > matrix.max() / 2 else "#243746", fontsize=14)
        axes[2].set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="Observed class", title=f"CV champion: {champion}")
        fig.tight_layout()
        fig.savefig(out / "classification_curves.png")
        plt.close(fig)


def run_supervised(root: Path, task: str) -> dict:
    directory = root / "results" / task
    directory.mkdir(parents=True, exist_ok=True)
    x, y, meta = load_cars(root) if task == "regression" else load_pima(root)
    plan = make_plan(task, y, meta)
    save_splits(directory, meta, y, plan, task)
    with threadpool_limits(limits=1):
        fitted, cv_table, champion = search_models(x.iloc[plan.train], y.iloc[plan.train], plan.folds, task, directory, plan.fold_digest)
        holdout, predictions = evaluate_holdout(fitted, x.iloc[plan.test], y.iloc[plan.test], meta.iloc[plan.test], task)
    comparison = cv_table.merge(holdout, on="model", validate="one_to_one", sort=False)
    comparison.to_csv(directory / "comparison.csv", index=False)
    predictions.to_csv(directory / "test_predictions.csv", index=False)
    make_figures(root, task, comparison, predictions, champion)
    chosen = comparison[comparison.model == champion].iloc[0].to_dict()
    baseline = comparison[comparison.model.str.startswith("Dummy")].iloc[0].to_dict()
    summary = {"task": task, "seed": SEED, "rows": len(x), "development_rows": len(plan.train), "test_rows": len(plan.test),
               "test_row_fraction": len(plan.test) / len(x), "n_features": x.shape[1], "primary_metric": PRIMARY[task],
               "champion_selected_by_cv": champion, "champion": chosen, "baseline": baseline,
               "fold_sha256": plan.fold_digest, "n_folds": 5,
               "test_used_in_selection": False, "cv_std_is_confidence_interval": False,
               "unequal_search_budgets": True, "python": platform.python_version()}
    if task == "regression":
        raw = load_snapshot(root, "cars")
        summary.update(raw_rows=len(raw), duplicates_removed=len(raw) - len(x), predictor_groups=int(meta.group_id.nunique()),
                       conflicting_price_groups=int(meta.group_id.value_counts().gt(1).sum()),
                       test_groups=int(meta.iloc[plan.test].group_id.nunique()), development_groups=int(meta.iloc[plan.train].group_id.nunique()),
                       units="Price units of source; currency not independently verified")
        errors = predictions[predictions.model == champion].copy()
        errors["absolute_error"] = (errors.prediction - errors.y_true).abs()
        errors.sort_values("absolute_error", ascending=False).head(15).to_csv(directory / "largest_errors.csv", index=False)
        errors["observed_price_band"] = pd.cut(errors.y_true, [0, 5000, 10000, 15000, float("inf")],
                                                labels=["0-5000", "5000-10000", "10000-15000", "15000+"])
        segment_rows = []
        for band, records in errors.groupby("observed_price_band", observed=False):
            segment_rows.append({"observed_price_band": str(band), "n_rows": len(records),
                                 "mae": float(records.absolute_error.mean()),
                                 "mean_signed_error": float((records.prediction - records.y_true).mean())})
        pd.DataFrame(segment_rows).to_csv(directory / "error_segments.csv", index=False)
    else:
        summary.update(positive_class=1, development_prevalence=float(y.iloc[plan.train].mean()),
                       test_prevalence=float(y.iloc[plan.test].mean()),
                       confusion_matrix=confusion_matrix(y.iloc[plan.test], predictions[predictions.model == champion].prediction, labels=[0, 1]).tolist(),
                       threshold_policy="sklearn predict: probability > 0.5 (ties class 0); SVC decision boundary 0; fixed before test")
    write_json(directory / "summary.json", summary)
    print(f"{task}: complete, CV champion = {champion}, holdout n={len(plan.test)}", flush=True)
    return summary
