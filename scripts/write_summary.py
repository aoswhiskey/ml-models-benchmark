"""Generate README/result narrative from computed JSON/CSV artifacts."""
import json
from pathlib import Path
from textwrap import dedent

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(task):
    return json.loads((ROOT / f"results/{task}/summary.json").read_text(encoding="utf-8"))


def table(frame, columns):
    names = list(columns.values())
    lines = ["| " + " | ".join(names) + " |", "| " + " | ".join(["---"] * len(names)) + " |"]
    for _, row in frame.iterrows():
        values = []
        for key in columns:
            value = row[key]
            values.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    reg, cla, clu = load("regression"), load("classification"), load("clustering")
    r, rb, c, cb = reg["champion"], reg["baseline"], cla["champion"], cla["baseline"]
    k, w = clu["selection"]["kmeans"], clu["selection"]["ward"]
    posthoc = clu["posthoc"][k["candidate_id"]]
    reg_table = table(pd.read_csv(ROOT / "results/regression/comparison.csv"),
                      {"model": "Модель", "cv_rmse_mean": "CV RMSE ↓", "cv_rmse_std": "SD фолдов", "test_rmse": "Test RMSE ↓", "test_mae": "Test MAE ↓", "test_r2": "Test R² ↑"})
    cls_table = table(pd.read_csv(ROOT / "results/classification/comparison.csv"),
                      {"model": "Модель", "cv_average_precision_mean": "CV AP ↑", "cv_average_precision_std": "SD фолдов", "test_average_precision": "Test AP ↑", "test_roc_auc": "Test ROC AUC ↑", "test_f1": "Test F1 ↑"})
    execution = json.loads((ROOT / "results/notebook_execution.json").read_text(encoding="utf-8"))
    total_seconds = sum(item["seconds"] for item in execution)
    readme = (ROOT / "docs/readme-template.md.in").read_text(encoding="utf-8")
    replacements = {
        "$regression_model": str(r["model"]),
        "$regression_rmse": f"{r['test_rmse']:.3f}",
        "$regression_r2": f"{r['test_r2']:.3f}",
        "$classification_model": str(c["model"]),
        "$classification_ap": f"{c['test_average_precision']:.3f}",
        "$classification_auc": f"{c['test_roc_auc']:.3f}",
        "$regression_table": reg_table, "$classification_table": cls_table,
        "$recall": f"{c['test_recall']:.3f}", "$precision": f"{c['test_precision']:.3f}",
        "$silhouette": f"{k['silhouette']:.3f}",
        "$stability": f"{clu['stability']['mean_ari_vs_reference']:.3f}",
    }
    for token, value in replacements.items():
        readme = readme.replace(token, value)
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    formula = clu["formula_audit"]["subset_comparison"]
    profiles = pd.read_csv(ROOT / "results/clustering/profiles.csv")
    kp = profiles[profiles.candidate_id == k["candidate_id"]].sort_values("cluster")
    errors = pd.read_csv(ROOT / "results/regression/error_segments.csv")
    conclusions = f"""# Что получилось при сравнении моделей

Числа ниже взяты из результатов текущего прогона. Параметры моделей, разбиения и предсказания сохранены в `results/`. Отчёт обновляет `scripts/write_summary.py`; при изменении данных сначала нужно повторить расчёты.

## Автомобили

По CV выбран {r['model']}: CV RMSE {r['cv_rmse_mean']:.1f}, SD {r['cv_rmse_std']:.1f}. На {reg['test_rows']} отложенных строках RMSE {r['test_rmse']:.1f}, MAE {r['test_mae']:.1f}, R² {r['test_r2']:.3f}; Dummy RMSE {rb['test_rmse']:.1f}. Ошибка RMSE меньше baseline на {1-r['test_rmse']/rb['test_rmse']:.1%} на этом разбиении. Процент относится к RMSE; перевести его в денежную выгоду по этим данным нельзя.

Базовый и настроенный CatBoost обучаются на одних данных и CV-фолдах. По этому сравнению нельзя заключить, что Optuna лучше других способов подбора: бюджеты поиска различаются, проверены только одна выборка и один seed. Лучшая конфигурация может быть выбрана и среди стартовых случайных trials; адаптивные trials не обязаны улучшать максимум.

Ошибки выбранной модели по **фактической** цене автомобиля. Эти диапазоны нужны для разбора ошибок; обучающие строки по ним не отбирались:

{table(errors, {'observed_price_band':'Диапазон Price', 'n_rows':'n', 'mae':'MAE', 'mean_signed_error':'Среднее pred − actual'})}

В верхнем диапазоне мало строк — вывод о дорогих автомобилях ограничен размером этой группы. График остатков и 15 крупнейших ошибок помогают увидеть сбои модели. Настройки после просмотра test не менялись. Нет временной проверки, независимости продавцов или оценки будущего рынка. Импутация отсутствующей истории обслуживания не устанавливает фактическое состояние автомобиля.

## Pima

По основной CV AP выбран {c['model']}: {c['cv_average_precision_mean']:.3f} (SD {c['cv_average_precision_std']:.3f}). Test AP {c['test_average_precision']:.3f}, ROC AUC {c['test_roc_auc']:.3f}, F1 {c['test_f1']:.3f}. Dummy AP равна доле положительного класса {cb['test_average_precision']:.3f}. На этом наборе модель ранжирует примеры лучше постоянного прогноза.

Матрица ошибок выбранного SVC: {cla['confusion_matrix']} (строки — actual 0/1, столбцы — predicted 0/1). При фиксированном пороге пропущено {cla['confusion_matrix'][1][0]} из {sum(cla['confusion_matrix'][1])} положительных примеров; recall {c['test_recall']:.3f}. Победитель по AP не обязан иметь лучший F1: это разные критерии. Порог не подобран по test. Без внешнего теста, калибровки и исследования цены ошибок модель нельзя представлять как готовое медицинское решение.

## Блюда

В диапазоне k=2…6 KMeans выбрал k={k['k']} (silhouette {k['silhouette']:.3f}), Ward — k={w['k']} ({w['silhouette']:.3f}). Низкие значения и ARI подвыборок {clu['stability']['mean_ari_vs_reference']:.3f} показывают слабую, неустойчивую структуру при выбранных признаках/масштабе. Нельзя утверждать, что естественных кластеров вообще не существует; текущий анализ их убедительно не подтверждает.

{table(kp, {'cluster':'Кластер KMeans', 'n_rows':'n', 'mean_sodium_mg':'Средний sodium_mg', 'mean_fat_g':'Средний fat_g', 'mean_calories':'Средние calories', 'is_healthy_rate_posthoc':'is_healthy post-hoc'})}

Профили разбиения различаются, в частности по натрию; так выглядит выбранное разбиение этой таблицы. Для рекомендаций по питанию этих различий недостаточно. Post-hoc ARI с is_healthy {posthoc['ari_is_healthy']:.3f}, с diet_type {posthoc['ari_diet_type']:.3f} не подтверждают совпадение с этими категориями. DBSCAN при eps=1.8 покрывает лишь 24.7% строк, при 2.1/2.4 даёт один кластер: silhouette там не определена. Высокое покрытие само по себе не означает полезное разбиение.

NumPy KMeans и sklearn сходятся к разным локальным решениям: ARI {clu['custom_kmeans']['ari_vs_sklearn']:.3f}, inertia {clu['custom_kmeans']['inertia']:.1f} и {clu['custom_kmeans']['sklearn_inertia']:.1f}. Различие допустимо при разных инициализациях и слабой структуре. Сама реализация проверена отдельно: на известных решениях, значениях целевой функции и вырожденных входах. Совпадение двух локальных решений для такой проверки не требуется.

## Почему прежняя оценка калорий была завышена

Фиксированная формула 4·protein + 4·carbs + 9·fat на всех {formula[0]['n_rows']} строках имеет MAE {formula[0]['calorie_baseline_mae']:.1f}, RMSE {formula[0]['calorie_baseline_rmse']:.1f}, R² {formula[0]['calorie_baseline_r2']:.3f}. После отбора |actual−formula|<150 остаётся {formula[1]['n_rows']} строк: MAE {formula[1]['calorie_baseline_mae']:.1f}, RMSE {formula[1]['calorie_baseline_rmse']:.1f}, R² {formula[1]['calorie_baseline_r2']:.3f}. Уменьшение ошибки отчасти гарантировано самим отбором по target. Это смена выборки, а не улучшение предсказания модели на независимых данных.

Правило calories<700 & fat<25 & sugar<20 точно совпадает с is_healthy во всех 2000 строках. Это наблюдение о локальной разметке, не установленная авторская формула и не независимый медицинский критерий. Временная динамика отсутствует: даты наблюдения неизвестны. Свойства этого набора не обобщаются на национальные кухни и реальные диеты.
"""
    (ROOT / "docs/conclusions.md").write_text(conclusions, encoding="utf-8")
    print("Wrote README.md and docs/conclusions.md from computed artifacts")


if __name__ == "__main__":
    main()
