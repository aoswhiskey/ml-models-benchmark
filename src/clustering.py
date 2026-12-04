"""Reproducible, exploratory nutrition clustering and data-generation audits."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".work/matplotlib"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import load_food
from .kmeans import NumpyKMeans


SEED = 42
FEATURES = [
    "calories", "protein_g", "carbs_g", "fat_g", "fiber_g", "sugar_g",
    "sodium_mg", "cholesterol_mg", "serving_size_g",
]


def _internal_scores(X: np.ndarray, labels: np.ndarray) -> dict:
    """For DBSCAN, scores describe covered observations, never the noise."""
    covered = labels != -1
    labels_covered = labels[covered]
    n_clusters = len(np.unique(labels_covered))
    defined = 2 <= n_clusters < int(covered.sum())
    return {
        "n_clusters": n_clusters,
        "n_noise": int((~covered).sum()),
        "coverage": float(covered.mean()),
        "silhouette_defined": bool(defined),
        "silhouette": float(silhouette_score(X[covered], labels_covered)) if defined else None,
        "davies_bouldin": float(davies_bouldin_score(X[covered], labels_covered)) if defined else None,
        "calinski_harabasz": float(calinski_harabasz_score(X[covered], labels_covered)) if defined else None,
    }


def _profiles(food: pd.DataFrame, name: str, labels: np.ndarray) -> pd.DataFrame:
    frame = food[FEATURES].copy()
    frame["cluster"] = labels
    frame["is_healthy"] = food["is_healthy"].to_numpy()
    grouped = frame.groupby("cluster", sort=True)
    result = grouped[FEATURES].mean().add_prefix("mean_")
    result["n_rows"] = grouped.size()
    result["fraction_all_rows"] = result["n_rows"] / len(food)
    result["is_healthy_rate_posthoc"] = grouped["is_healthy"].mean()
    result.insert(0, "candidate_id", name)
    return result.reset_index()


def _formula_audit(food: pd.DataFrame) -> tuple[pd.DataFrame, dict, np.ndarray, np.ndarray]:
    """A deterministic formula audit, with no training or regression validation."""
    target = food["calories"].to_numpy(dtype=float)
    macro = (
        4 * food["protein_g"] + 4 * food["carbs_g"] + 9 * food["fat_g"]
    ).to_numpy(dtype=float)
    residual = target - macro
    selected = np.abs(residual) < 150
    generated_label = (
        (food["calories"] < 700) & (food["fat_g"] < 25) & (food["sugar_g"] < 20)
    ).astype(int)
    mismatch = int((generated_label != food["is_healthy"]).sum())
    rows = []
    for name, mask in [("all_rows", np.ones(len(food), dtype=bool)), ("old_residual_lt150_subset", selected)]:
        actual, predicted = target[mask], macro[mask]
        rows.append({
            "subset": name,
            "n_rows": int(mask.sum()),
            "fraction_all_rows": float(mask.mean()),
            "mean_calories": float(actual.mean()),
            "mean_macro_calories": float(predicted.mean()),
            "calorie_baseline_mae": float(mean_absolute_error(actual, predicted)),
            "calorie_baseline_rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "calorie_baseline_r2": float(r2_score(actual, predicted)),
            "mean_signed_residual": float((actual - predicted).mean()),
            "is_healthy_rate": float(food.loc[mask, "is_healthy"].mean()),
        })
    table = pd.DataFrame(rows)
    summary = {
        "healthy_rule": "calories < 700 and fat_g < 25 and sugar_g < 20",
        "healthy_rule_mismatches": mismatch,
        "healthy_rule_agreement": float(1 - mismatch / len(food)),
        "healthy_positive_count": int(food["is_healthy"].sum()),
        "healthy_positive_fraction": float(food["is_healthy"].mean()),
        "calorie_baseline": "4 * protein_g + 4 * carbs_g + 9 * fat_g",
        "old_filter": "abs(calories - calorie_baseline) < 150",
        "subset_comparison": table.to_dict(orient="records"),
        "interpretation": (
            "The old filter uses the regression target calories and the formula residual; "
            "its lower error is guaranteed by selection, not evidence of generalization. "
            "All observations are retained for clustering. The healthy label is a "
            "deterministic threshold rule in this snapshot, not independent health ground truth."
        ),
    }
    return table, summary, macro, selected


def _plot_selection(candidates: pd.DataFrame, selected: dict, destination: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for algorithm, color in [("kmeans", "#2563eb"), ("ward", "#c2410c")]:
        rows = candidates.loc[candidates["algorithm"] == algorithm]
        axes[0].plot(rows["k"], rows["silhouette"], "o-", label=algorithm, color=color)
        best = selected[algorithm]
        axes[0].scatter([best["k"]], [best["silhouette"]], s=110, facecolors="none", edgecolors=color)
    axes[0].set(xlabel="Number of clusters k", ylabel="Silhouette (all rows)", title="Choose k separately for each method")
    axes[0].set_xticks(range(2, 7))
    axes[0].legend()
    density = candidates.loc[candidates["algorithm"] == "dbscan"]
    scores = pd.to_numeric(density["silhouette"], errors="coerce")
    axes[1].plot(density["eps"], scores, "o-", color="#047857")
    for eps, score in zip(density["eps"], scores):
        if pd.isna(score):
            axes[1].text(eps, .07, "undefined", transform=axes[1].get_xaxis_transform(), ha="center", fontsize=8, color="#526475")
    axes[1].set(xlabel="DBSCAN eps (min_samples=15)", ylabel="Silhouette on non-noise rows", title="Conditional score; undefined if <2 clusters")
    axes[1].set_xticks(density["eps"])
    axes[2].bar(density["eps"].astype(str), density["coverage"], color="#047857", alpha=0.8)
    for i, row in enumerate(density.to_dict(orient="records")):
        axes[2].text(i, row["coverage"] + 0.025, f"{row['n_clusters']} clusters\n{row['n_noise']} noise", ha="center", fontsize=8)
    axes[2].set(xlabel="DBSCAN eps", ylabel="Fraction assigned to a cluster", ylim=(0, 1.2), title="Report coverage alongside the score")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Exploratory internal diagnostics; no cross-method winner")
    fig.tight_layout()
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_pca(X: np.ndarray, assignments: dict, destination: Path) -> dict:
    projection = PCA(n_components=2, random_state=SEED).fit(X)
    coordinates = projection.transform(X)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))
    for ax, (title, labels) in zip(axes, assignments.items()):
        noise = labels == -1
        if noise.any():
            ax.scatter(coordinates[noise, 0], coordinates[noise, 1], c="#b8b8b8", s=10, marker="x", alpha=0.5, label="Noise")
        covered = ~noise
        ax.scatter(coordinates[covered, 0], coordinates[covered, 1], c=labels[covered], cmap="tab10", s=10, alpha=0.55)
        ax.set(title=title, xlabel="Principal component 1", ylabel="Principal component 2")
        if noise.any():
            ax.legend(loc="best", fontsize=8)
    explained = float(projection.explained_variance_ratio_.sum())
    fig.suptitle(f"Full-data exploratory PCA; 2D variance explained {explained:.1%}. DBSCAN eps=2.1 is fixed, not selected.")
    fig.tight_layout()
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"n_components": 2, "explained_variance_ratio_sum": explained, "purpose": "visualization only; no model selection in 2D"}


def _plot_formula(food: pd.DataFrame, macro: np.ndarray, selected: np.ndarray, audit: pd.DataFrame, destination: Path) -> None:
    actual = food["calories"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for mask, label, color in [
        (~selected, "Excluded by old target-based filter", "#9ca3af"),
        (selected, "Selected by old filter", "#2563eb"),
    ]:
        axes[0].scatter(macro[mask], actual[mask], s=10, alpha=0.5, c=color, label=label)
    limits = [0, max(float(macro.max()), float(actual.max()))]
    axes[0].plot(limits, limits, "k--", linewidth=1)
    axes[0].set(xlabel="4 protein + 4 carbs + 9 fat (kcal)", ylabel="Recorded calories (kcal)", title="All rows retained in clustering")
    axes[0].legend(fontsize=7)
    residual = actual - macro
    axes[1].hist(residual, bins=40, color="#9ca3af", label="All rows")
    axes[1].axvline(-150, color="#2563eb", linestyle="--")
    axes[1].axvline(150, color="#2563eb", linestyle="--")
    axes[1].set(xlabel="Recorded minus formula calories", ylabel="Rows", title=f"Old residual filter retains {int(selected.sum())}/{len(food)}")
    x = np.arange(2)
    axes[2].bar(x - 0.18, audit["calorie_baseline_mae"], width=0.36, label="MAE")
    axes[2].bar(x + 0.18, audit["calorie_baseline_rmse"], width=0.36, label="RMSE")
    axes[2].set_xticks(x, ["All rows", "Old selected subset"])
    axes[2].set(ylabel="Calories (kcal)", title="Smaller error follows from the filter itself")
    axes[2].legend()
    fig.suptitle("Formula audit, not a held-out regression benchmark")
    fig.tight_layout()
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


@threadpool_limits.wrap(limits=1)
def run_clustering(root: Path) -> dict:
    """Write reproducible artifacts and return their JSON-serializable summary.

    This is full-data exploratory clustering. There is deliberately no assertion
    that internal scores estimate held-out predictive performance.
    """
    root = Path(root)
    results = root / "results" / "clustering"
    figures = root / "reports" / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    food = load_food(root)
    required = FEATURES + ["is_healthy", "diet_type"]
    missing_columns = sorted(set(required) - set(food.columns))
    if missing_columns:
        raise ValueError(f"Missing food columns: {missing_columns}")
    values = food[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nutrition features must be finite; no rows are silently removed")
    scaler = StandardScaler()
    X = scaler.fit_transform(values)
    candidates = []
    labels_by_id = {}
    kmeans_by_id = {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(X)
        candidate_id = f"kmeans_k{k}"
        labels_by_id[candidate_id] = labels
        kmeans_by_id[candidate_id] = model
        candidates.append({
            "candidate_id": candidate_id, "algorithm": "kmeans", "k": k,
            "eps": None, "min_samples": None, "inertia": float(model.inertia_),
            "silhouette_population": "all_rows", **_internal_scores(X, labels),
        })
        ward_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        candidate_id = f"ward_k{k}"
        labels_by_id[candidate_id] = ward_labels
        candidates.append({
            "candidate_id": candidate_id, "algorithm": "ward", "k": k,
            "eps": None, "min_samples": None, "inertia": None,
            "silhouette_population": "all_rows", **_internal_scores(X, ward_labels),
        })
    for eps in [1.8, 2.1, 2.4]:
        candidate_id = f"dbscan_eps{eps:.1f}"
        labels = DBSCAN(eps=eps, min_samples=15).fit_predict(X)
        labels_by_id[candidate_id] = labels
        candidates.append({
            "candidate_id": candidate_id, "algorithm": "dbscan", "k": None,
            "eps": eps, "min_samples": 15, "inertia": None,
            "silhouette_population": "non_noise_rows_only", **_internal_scores(X, labels),
        })
    candidate_table = pd.DataFrame(candidates)
    selected = {}
    for algorithm in ["kmeans", "ward"]:
        rows = candidate_table.loc[candidate_table["algorithm"] == algorithm]
        row = rows.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]
        selected[algorithm] = {
            "candidate_id": str(row["candidate_id"]),
            "k": int(row["k"]),
            "silhouette": float(row["silhouette"]),
        }
    k = selected["kmeans"]["k"]
    reference = labels_by_id[selected["kmeans"]["candidate_id"]]
    stability_rows = []
    for repeat in range(5):
        seed = SEED + repeat
        indexes = np.random.default_rng(seed).choice(len(food), size=int(0.8 * len(food)), replace=False)
        # Every perturbation refits its own scaling on its own subsample.
        own_scaler = StandardScaler().fit(values[indexes])
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        model.fit(own_scaler.transform(values[indexes]))
        labels = model.predict(own_scaler.transform(values))
        stability_rows.append({
            "repeat": repeat + 1, "seed": seed, "n_fit_rows": len(indexes),
            "n_predicted_rows": len(food), "k": k,
            "ari_vs_full_reference": float(adjusted_rand_score(reference, labels)),
        })
    stability_table = pd.DataFrame(stability_rows)
    own_model = NumpyKMeans(k, n_init=10, random_state=SEED).fit(X)
    own_scores = _internal_scores(X, own_model.labels_)
    exported_labels = {
        selected["kmeans"]["candidate_id"]: reference,
        selected["ward"]["candidate_id"]: labels_by_id[selected["ward"]["candidate_id"]],
        "numpy_kmeans": own_model.labels_,
        **{key: value for key, value in labels_by_id.items() if key.startswith("dbscan")},
    }
    assignments = pd.DataFrame({"row_number": np.arange(1, len(food) + 1)})
    if "meal_id" in food.columns:
        assignments["meal_id"] = food["meal_id"].to_numpy()
    for name, labels in exported_labels.items():
        assignments[name] = labels
    profiles = pd.concat([_profiles(food, name, labels) for name, labels in exported_labels.items()], ignore_index=True)
    posthoc = {}
    for name, labels in exported_labels.items():
        # Includes noise as label -1 for this external descriptive comparison.
        # Neither label was available to preprocessing, fitting, or k selection.
        posthoc[name] = {
            "ari_is_healthy": float(adjusted_rand_score(food["is_healthy"], labels)),
            "ari_diet_type": float(adjusted_rand_score(food["diet_type"], labels)),
            "includes_noise_as_label": bool((labels == -1).any()),
            "role": "posthoc_description_only",
        }
    formula_table, formula_summary, macro, old_selected = _formula_audit(food)
    _plot_selection(candidate_table, selected, figures / "clustering_selection.png")
    pca = _plot_pca(X, {
        f"KMeans k={k}": reference,
        f"Ward k={selected['ward']['k']}": labels_by_id[selected["ward"]["candidate_id"]],
        "DBSCAN eps=2.1, min_samples=15": labels_by_id["dbscan_eps2.1"],
    }, figures / "clustering_pca.png")
    _plot_formula(food, macro, old_selected, formula_table, figures / "nutrition_formula_audit.png")
    for name, table in [
        ("candidates", candidate_table), ("profiles", profiles), ("assignments", assignments),
        ("stability", stability_table), ("formula_audit", formula_table),
    ]:
        table.to_csv(results / f"{name}.csv", index=False)
    # Keep undefined DBSCAN scores as JSON null, not nonstandard NaN values.
    density_records = [row for row in candidates if row["algorithm"] == "dbscan"]
    summary = {
        "dataset": {
            "source_path": "data/raw/healthy_eating.csv", "n_rows": len(food),
            "n_features": len(FEATURES), "features": FEATURES,
            "n_rows_dropped": 0, "scaling": "StandardScaler fit on all rows for exploration",
        },
        "selection": {
            "criterion": "highest full-data silhouette separately within KMeans and Ward; ties choose smaller k",
            "candidate_k": list(range(2, 7)), **selected,
            "scope": "exploratory description, not held-out generalization",
        },
        "dbscan": {
            "min_samples": 15, "candidates": density_records,
            "ranking": "No cross-method winner; silhouette is conditional on non-noise coverage",
        },
        "stability": {
            "repeats": 5, "subsample_fraction": 0.8, "k": k,
            "mean_ari_vs_reference": float(stability_table["ari_vs_full_reference"].mean()),
            "min_ari_vs_reference": float(stability_table["ari_vs_full_reference"].min()),
            "max_ari_vs_reference": float(stability_table["ari_vs_full_reference"].max()),
            "interpretation": "Descriptive sensitivity to 80% subsampling and refit scaling; all-row predictions overlap the reference, so this is not out-of-sample validation",
        },
        "custom_kmeans": {
            "implementation": "NumPy CPU k-means++, Lloyd iterations, farthest-row empty-cluster handling",
            "k": k, "n_init": 10, "seed": SEED, "n_iter": own_model.n_iter_,
            "inertia": own_model.inertia_, "internal_scores": own_scores,
            "sklearn_inertia": float(kmeans_by_id[selected["kmeans"]["candidate_id"]].inertia_),
            "ari_vs_sklearn": float(adjusted_rand_score(reference, own_model.labels_)),
            "interpretation": "Agreement and objective comparisons are diagnostics, not proofs; independent edge-case and known-objective tests are in tests/test_kmeans.py",
        },
        "formula_audit": formula_summary,
        "posthoc": posthoc,
        "pca": pca,
        "artifacts": {
            "tables": [f"results/clustering/{name}.csv" for name in ["candidates", "profiles", "assignments", "stability", "formula_audit"]],
            "figures": [f"reports/figures/{name}.png" for name in ["clustering_selection", "clustering_pca", "nutrition_formula_audit"]],
            "summary": "results/clustering/summary.json",
        },
        "limitations": [
            "No independent cluster ground truth or real observation dates are available.",
            "The healthy label is reconstructed exactly by three nutrient thresholds in this snapshot.",
            "Random-looking meal names and example.com image URLs suggest synthetic data; provenance is not independently confirmed.",
            "Choosing k on the full data is exploratory and does not estimate predictive generalization.",
            "PCA omits variance and is only a projection, not evidence that clusters are separated.",
            "The calorie formula mismatch is a consistency audit, not a diagnosis of nutritional quality.",
            "No health advice, invented dates, trend claims, or target-based row filtering are used.",
        ],
    }
    (results / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary
