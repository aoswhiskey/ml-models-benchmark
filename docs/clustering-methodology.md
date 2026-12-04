# Nutrition clustering: exploratory methodology

This experiment describes the geometry of the supplied 2,000-row nutrition table. It does not validate a health classifier or establish that a real population contains these clusters. All rows remain in the analysis. There are no observation dates, so no dates or temporal trends are invented.

## Features and preprocessing

The nine numeric features are `calories`, `protein_g`, `carbs_g`, `fat_g`, `fiber_g`, `sugar_g`, `sodium_mg`, `cholesterol_mg`, and `serving_size_g`. `StandardScaler` is fitted to the full table for this explicitly exploratory analysis. This equalizes units; it also means that correlated nutrition variables can give related information additional influence. IDs, names, image URLs, `is_healthy`, `diet_type`, ratings, and preparation details do not enter the clustering matrix. Missing or nonfinite nutrition values cause an explicit error instead of silently dropping observations.

The snapshot contains no missing values and no duplicated nutrition rows. Random-looking meal names and `example.com` image URLs suggest generated data, but its generation process has not been independently confirmed. Results describe this file and should not be generalized to real diets or health outcomes.

## Candidate comparison

KMeans uses k-means++ initialization, `n_init=10`, and seed 42 for each `k=2,...,6`. Ward agglomerative clustering uses the same five values of k on the same scaled features. For each method separately, the largest full-data silhouette chooses k; a tie chooses the smaller k. Davies–Bouldin and Calinski–Harabasz scores are also reported as descriptive diagnostics. No external label selects a model. These are selection scores on the data being described, not estimates of held-out performance.

DBSCAN uses the prespecified grid `eps={1.8,2.1,2.4}` and `min_samples=15` in the same nine-dimensional scaled space. Every candidate reports the number of clusters, noise count, and coverage. Its silhouette and other internal scores are computed **only on non-noise observations** and are undefined unless there are at least two clusters and fewer clusters than covered observations. An all-noise or one-cluster result therefore has a blank CSV score / JSON `null`. A high conditional silhouette with low coverage is not a winner over a method covering every row. The three DBSCAN candidates are retained; there is no universal algorithm ranking.

PCA is fitted after scaling, solely to project assignments for inspection. Its explained variance is recorded. The displayed DBSCAN setting is the fixed middle grid value, eps=2.1, rather than a score-selected winner. Apparent separation in a two-dimensional projection is not a validation result.

## Stability and the educational implementation

For the internally selected KMeans k, five deterministic 80% samples without replacement use seeds 42–46. Each repetition fits **its own scaler on its own sample**, fits KMeans with ten initializations, then transforms and assigns all original observations. Adjusted Rand index compares these assignments with the full-data reference. This describes sensitivity to sampling, scaling, and initialization. Because predictions overlap the reference observations, it is not an independent test and does not measure out-of-sample accuracy.

`src/kmeans.py` implements CPU Lloyd iterations with NumPy, k-means++ initialization, ten restarts, an iteration limit, convergence checking, and explicit empty-cluster handling. Empty centers move to different currently worst represented observations; occupied centers update to their assigned means. If fewer distinct observations than clusters exist, some clusters can remain empty, with finite centers and a defined objective. The lowest-inertia restart is retained and final labels match nearest-center predictions.

Tests verify a known optimum and its exact sum of squared distances, monotonic objective values, deterministic restarts, duplicate and identical observations, a one-iteration stop, and invalid inputs. Agreement with scikit-learn and its inertia are reported only as implementation diagnostics. Similar results from two implementations alone do not prove either one correct.

## External labels and the calorie audit

Only after feature selection, fitting, and internal k selection are complete, ARI against `is_healthy` and `diet_type` is computed for description. Noise is treated as an extra label in these external ARIs and is stated explicitly. Raw-unit cluster profiles also report the posthoc fraction carrying the healthy label. These labels do not establish independent cluster ground truth.

In this snapshot, every `is_healthy` value equals the deterministic rule:

```python
(calories < 700) & (fat_g < 25) & (sugar_g < 20)
```

Recovering that label from its component nutrients would recover a threshold rule, not demonstrate a validated nutritional health assessment. The exact-match count is recalculated by the pipeline.

The original notebooks also retained only rows satisfying:

```python
abs(calories - (4 * protein_g + 4 * carbs_g + 9 * fat_g)) < 150
```

That keeps 521 of the 2,000 observations in the supplied snapshot. `formula_audit.csv` compares the fixed macro-calorie baseline on **all observations** with this old selected subset, including counts, MAE, RMSE, R², and signed residuals. The subset is chosen using the regression target (`calories`) and its prediction residual: smaller error follows directly from that selection. It is not honest regression validation, and no training/test split would undo prior filtering on all targets. The audit makes no claim that every macro-calorie mismatch is a bad record: rounding, nutrient conventions, and synthetic generation are not established here. No observations are removed.

## Artifacts and reproduction

From the project root, `run_clustering(Path.cwd())` in the exploratory notebook writes:

- `results/clustering/candidates.csv`: internal scores and coverage for every prespecified candidate.
- `results/clustering/profiles.csv`: mean nutrients in original units and posthoc healthy-label rates for selected KMeans/Ward, the NumPy implementation, and every DBSCAN candidate. Cluster `-1` denotes noise.
- `results/clustering/assignments.csv`: one row per original observation; `row_number` is one-based, and source `meal_id` is preserved when present. Cluster numbers have no intrinsic ordering and cannot be compared directly between methods.
- `results/clustering/stability.csv`: the five perturbation diagnostics.
- `results/clustering/formula_audit.csv`: full-data versus target-selected formula diagnostics.
- `results/clustering/summary.json`: computed results, interpretation limits, and artifact paths.
- `reports/figures/clustering_selection.png`, `clustering_pca.png`, and `nutrition_formula_audit.png`: reproducible static figures.

The function reads `data/raw/healthy_eating.csv` via the project's data loader. The full workflow uses the project's pinned environment; unit checks run with `python -m unittest discover -s tests -p test_kmeans.py`.
