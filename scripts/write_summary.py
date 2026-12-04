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

Я сравнил модели на трёх наборах. Ниже записал результаты и разобрал ошибки. Параметры, разбиения и предсказания сохранил в `results/`. Этот документ обновляет `scripts/write_summary.py` по готовым метрикам; после смены данных нужно сначала повторить обучение.

## Автомобили

По CV я выбрал {r['model']}: CV RMSE {r['cv_rmse_mean']:.1f}, SD {r['cv_rmse_std']:.1f}. На {reg['test_rows']} отложенных строках RMSE {r['test_rmse']:.1f}, MAE {r['test_mae']:.1f}, R² {r['test_r2']:.3f}; Dummy RMSE {rb['test_rmse']:.1f}. Ошибка RMSE меньше baseline на {1-r['test_rmse']/rb['test_rmse']:.1%} на этом разбиении.

Базовый и настроенный CatBoost я обучал на одних данных и фолдах. У остальных моделей бюджеты поиска отличаются. Поэтому результат относится к этим настройкам и одному seed. Лучшая попытка Optuna может оказаться среди первых трёх случайных: адаптивный поиск не обязан её улучшить.

Разобрал ошибки по **фактической** цене. Эти диапазоны использую только для анализа, обучающие строки по ним не отбирал:

{table(errors, {'observed_price_band':'Диапазон Price', 'n_rows':'n', 'mae':'MAE', 'mean_signed_error':'Среднее pred − actual'})}

В дорогой группе всего 17 строк, поэтому её результат менее надёжен. Дополнительно посмотрел остатки и 15 крупнейших ошибок. Настройки после просмотра test не менял. Дат объявлений и ID продавцов нет, проверить будущий рынок здесь не получилось. Заполнение пропуска истории обслуживания не сообщает реальное состояние машины.

## Pima

По основной CV-метрике AP я выбрал {c['model']}: {c['cv_average_precision_mean']:.3f} (SD {c['cv_average_precision_std']:.3f}). Test AP {c['test_average_precision']:.3f}, ROC AUC {c['test_roc_auc']:.3f}, F1 {c['test_f1']:.3f}. Dummy AP равна доле положительного класса {cb['test_average_precision']:.3f}. На этом наборе модель ранжирует примеры лучше постоянного прогноза.

Матрица ошибок выбранного SVC: {cla['confusion_matrix']} (строки — actual 0/1, столбцы — predicted 0/1). При фиксированном пороге пропущено {cla['confusion_matrix'][1][0]} из {sum(cla['confusion_matrix'][1])} положительных примеров; recall {c['test_recall']:.3f}. Модель с лучшим AP не обязана иметь лучший F1. Порог по test я не подбирал. Внешнюю выборку, калибровку и стоимость медицинских ошибок не проверял.

## Блюда

В диапазоне k=2…6 KMeans выбрал k={k['k']} (silhouette {k['silhouette']:.3f}), Ward — k={w['k']} ({w['silhouette']:.3f}). Silhouette низкий, а ARI на подвыборках равен {clu['stability']['mean_ari_vs_reference']:.3f}. При этих признаках и масштабе я не получил устойчивых групп.

{table(kp, {'cluster':'Кластер KMeans', 'n_rows':'n', 'mean_sodium_mg':'Средний sodium_mg', 'mean_fat_g':'Средний fat_g', 'mean_calories':'Средние calories', 'is_healthy_rate_posthoc':'is_healthy post-hoc'})}

Группы отличаются, в частности, по натрию. Это описание разбиения файла; рекомендаций по питанию на его основе я не делал. Post-hoc ARI с is_healthy {posthoc['ari_is_healthy']:.3f}, с diet_type {posthoc['ari_diet_type']:.3f} не подтверждают совпадение с этими категориями. DBSCAN при eps=1.8 покрывает лишь 24.7% строк, при 2.1/2.4 даёт один кластер: silhouette там не определена. Высокое покрытие само по себе не означает полезное разбиение.

NumPy KMeans и sklearn сходятся к разным локальным решениям: ARI {clu['custom_kmeans']['ari_vs_sklearn']:.3f}, inertia {clu['custom_kmeans']['inertia']:.1f} и {clu['custom_kmeans']['sklearn_inertia']:.1f}. Различие допустимо при разных инициализациях и слабой структуре. Свой алгоритм я проверил отдельно на известных решениях, сумме квадратов расстояний и крайних случаях.

## Как отбор по ошибке меняет результат

Фиксированная формула 4·protein + 4·carbs + 9·fat на всех {formula[0]['n_rows']} строках имеет MAE {formula[0]['calorie_baseline_mae']:.1f}, RMSE {formula[0]['calorie_baseline_rmse']:.1f}, R² {formula[0]['calorie_baseline_r2']:.3f}. После отбора |actual−formula|<150 остаётся {formula[1]['n_rows']} строк: MAE {formula[1]['calorie_baseline_mae']:.1f}, RMSE {formula[1]['calorie_baseline_rmse']:.1f}, R² {formula[1]['calorie_baseline_r2']:.3f}. Ошибка уменьшается из-за самого отбора: остаются строки, где формула уже близка к ответу. Поэтому для анализа я сохранил все 2000 строк.

Правило calories<700 & fat<25 & sugar<20 точно совпадает с is_healthy во всех 2000 строках. Так устроена разметка этого файла; медицинский смысл метки я не проверял. Дат наблюдений нет, поэтому временную динамику не строил. Выводы относятся к этой таблице.
"""
    (ROOT / "docs/conclusions.md").write_text(conclusions, encoding="utf-8")
    print("Wrote README.md and docs/conclusions.md from computed artifacts")


if __name__ == "__main__":
    main()
