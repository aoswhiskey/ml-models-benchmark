"""Build readable notebooks; execution is a separate, fresh-kernel step."""
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(dedent(text).strip())


SETUP = r'''
from pathlib import Path
import os, sys
ROOT = Path.cwd()
if not (ROOT / 'src').is_dir():
    ROOT = ROOT.parent
assert (ROOT / 'data/manifest.json').is_file(), 'Open from project root or notebooks/'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.work/matplotlib'))
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
sys.path.insert(0, str(ROOT))
import json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image
pd.set_option('display.max_columns', 25)
pd.set_option('display.precision', 4)
'''


def supervised(task):
    regression = task == "regression"
    title = "01 · Регрессия цен подержанных автомобилей" if regression else "02 · Классификация Pima"
    intro = """Я предсказывал цену автомобиля из столбца Price. Сравнил DummyMean, Ridge, RandomForest, базовый CatBoost и CatBoost с подбором за 8 попыток Optuna. Основная метрика — RMSE, дополнительные — MAE и R².
Валюта файла не указана, поэтому ошибки показываю в единицах Price. Результаты относятся к этому набору и настройкам.""" if regression else """Я сравнил DummyPrior, LogisticRegression, SVC и RandomForest для предсказания Outcome, положительный класс — 1. Выбирал по average precision (AP), дополнительно считал ROC AUC, F1, precision и recall.
AP считаю по оценкам моделей, а не по готовым классам; это не площадь под PR-кривой методом трапеций. Медицинскую применимость отдельно не проверял."""
    audit = r'''
    from src.data import load_cars, load_snapshot, CAR_FEATURES
    from src.supervised import make_plan, model_specs, run_supervised
    X, y, meta = load_cars(ROOT)
    raw = load_snapshot(ROOT, 'cars')
    display(pd.Series({'raw_rows': len(raw), 'exact_duplicates_removed': len(raw)-len(X),
                       'retained_rows': len(X), 'predictor_groups': meta.group_id.nunique(),
                       'same_X_different_Price_groups': int(meta.group_id.value_counts().gt(1).sum())}).to_frame('audit'))
    display(X.isna().sum().rename('missing_rows').to_frame())
    assert 'Price' not in X and 'Unnamed: 0' not in X
    ''' if regression else r'''
    from src.data import load_pima, ZERO_AS_MISSING
    from src.supervised import make_plan, model_specs, run_supervised, zero_to_missing
    X, y, meta = load_pima(ROOT)
    display(pd.Series({'rows': len(X), 'features': X.shape[1], 'positive_rows': int(y.sum()),
                       'positive_fraction': y.mean()}).to_frame('audit'))
    display(X[ZERO_AS_MISSING].eq(0).sum().rename('zero_sentinels').to_frame())
    assert zero_to_missing(X).Pregnancies.eq(0).sum() == X.Pregnancies.eq(0).sum()
    assert 'Outcome' not in X
    '''
    split = r'''
    plan = make_plan(TASK, y, meta)
    assert set(plan.train).isdisjoint(plan.test)
    validation_counts = np.zeros(len(plan.train), dtype=int)
    for training, validation in plan.folds:
        assert set(training).isdisjoint(validation)
        validation_counts[validation] += 1
        if TASK == 'regression':
            groups = meta.iloc[plan.train].group_id
            assert set(groups.iloc[training]).isdisjoint(groups.iloc[validation])
    assert np.all(validation_counts == 1)
    if TASK == 'regression':
        assert set(meta.iloc[plan.train].group_id).isdisjoint(meta.iloc[plan.test].group_id)
    display(pd.DataFrame([{'partition': 'development', 'rows': len(plan.train)},
                          {'partition': 'holdout', 'rows': len(plan.test)}]))
    print('Shared CV fold SHA-256:', plan.fold_digest)
    for name, pipeline, grid in model_specs(TASK):
        print(name, grid or '(fixed baseline)', '\n', pipeline, '\n')
    '''
    protocol = """Я удалил 826 полных повторов без технического индекса. Осталось 2859 строк. Две пары с одинаковыми признаками и разной ценой сохранил: группу строю без цены.
Отделил 20% групп через GroupShuffleSplit. На обучающей части создал пять общих GroupKFold-фолдов.
Медианы, масштабирование, признаки пропусков и one-hot с min_frequency=5 обучаются внутри каждого фолда. Пропуск истории обслуживания не заменяю утверждением, что обслуживания не было.

Все модели получают одну подготовку данных. CatBoost здесь использует one-hot. Для Optuna задал 160 iterations, depth 3–6, learning_rate 0.03–0.15, l2_leaf_reg 1–10.
TPESampler(seed=42, n_startup_trials=3): 3 случайные и 5 адаптивных попыток на тех же пяти фолдах. Early stopping не использую, test в eval_set не передаю. У семейств моделей разные бюджеты поиска.""" if regression else """Я отделил стратифицированные 20% строк с seed=42, а обучающую часть разделил на пять общих StratifiedKFold-фолдов.
Нули Glucose, BloodPressure, SkinThickness, Insulin и BMI заменяю пропусками, Pregnancies=0 сохраняю. Медианы, признаки пропусков и StandardScaler обучаются внутри Pipeline на каждом фолде GridSearchCV.

Для вероятностных моделей оставил обычный predict с границей 0.5 и классом 0 при равенстве. SVC(probability=False) использует decision_function для AP/ROC AUC и predict с границей 0 для классов. Калибровку и медицинский порог не подбирал."""
    cells = [md('При запуске ноутбук обучает модели и сохраняет результаты. Источники описал в `docs/data-sources.md`, проверку — в `docs/validation.md`. CSV проверяю по SHA-256.'),
             code(SETUP + f"\nTASK = '{task}'"),
             md("## Данные и очистка\n\n" + ('Полные повторы удалил до группового разбиения. По цене или ошибке модели строки не отбирал.' if regression else 'Оставил все 768 строк. Правило обработки нулей задал до подбора моделей.')),
             code(audit), md("## Разбиение и настройка моделей\n\n" + dedent(protocol).strip()), code(split),
             md("""## Подбор на обучающей части

Поиск получает обучающую часть и готовые CV-фолды. Параметры и выбранную модель сохраняю в selection.json до предсказаний на test. Лучший CV-результат после перебора может быть завышен; SD пяти фолдов показывает их разброс, а не доверительный интервал."""),
             code(r'''
             summary = run_supervised(ROOT, TASK)
             directory = ROOT / 'results' / TASK
             cv = pd.read_csv(directory / 'cv_comparison.csv')
             selection = json.loads((directory / 'selection.json').read_text(encoding='utf-8'))
             display(cv)
             display(selection)
             '''),
             md("""## Результаты на отложенной выборке

Все модели проверяю на одних отложенных строках. Таблицу оставляю в порядке CV, выбранную модель по test не меняю. Индексы разбиения сохраняю для повторного запуска."""),
             code(r'''
             comparison = pd.read_csv(directory / 'comparison.csv')
             predictions = pd.read_csv(directory / 'test_predictions.csv')
             display(comparison)
             display(Image(filename=str(ROOT / f'reports/figures/{TASK}_comparison.png')))
             '''),
             md("""## Разбор ошибок

Посмотрел ошибки на текущем test. По этим графикам параметры не менял."""),
             code(r'''
             if TASK == 'regression':
                 display(Image(filename=str(ROOT / 'reports/figures/regression_errors.png')))
                 display(pd.read_csv(directory / 'largest_errors.csv').head(10))
                 display(pd.read_csv(directory / 'error_segments.csv'))
                 c, b = summary['champion'], summary['baseline']
                 improvement = 1 - c['test_rmse'] / b['test_rmse']
                 display(Markdown(f"**По CV выбран {c['model']}**: CV RMSE {c['cv_rmse_mean']:.1f} "
                     f"(SD {c['cv_rmse_std']:.1f}); holdout RMSE **{c['test_rmse']:.1f}**, "
                     f"MAE **{c['test_mae']:.1f}**, R² **{c['test_r2']:.3f}** на {summary['test_rows']} строках. "
                     f"Dummy RMSE {b['test_rmse']:.1f}; относительное уменьшение ошибки {improvement:.1%} "
                     "на этом разбиении. Это не оценка эффекта внедрения. Крупные ошибки показывают пределы модели; "
                     "test не использован для нового подбора."))
             else:
                 display(Image(filename=str(ROOT / 'reports/figures/classification_curves.png')))
                 c, b = summary['champion'], summary['baseline']
                 display(Markdown(f"**По CV выбран {c['model']}**: CV AP {c['cv_average_precision_mean']:.3f} "
                     f"(SD {c['cv_average_precision_std']:.3f}); holdout AP **{c['test_average_precision']:.3f}**, "
                     f"ROC AUC **{c['test_roc_auc']:.3f}**, F1 **{c['test_f1']:.3f}**. "
                     f"Dummy AP {b['test_average_precision']:.3f}; test {summary['test_rows']} строк, "
                     f"доля положительных {summary['test_prevalence']:.1%}. "
                     f"Recall {c['test_recall']:.3f} и precision {c['test_precision']:.3f} относятся к фиксированному порогу. "
                     "Лучший AP не означает лучший F1 или приемлемый медицинский риск; порог не оптимизировался."))
             '''),
             md("## Ограничения\n\n" + ('VIN, продавцов и дат объявлений нет. Группы одинаковых признаков убирают прямые повторы между частями. Качество на будущих объявлениях, другом рынке и редких дорогих моделях нужно проверить отдельно. Год регистрации не является датой сбора. CatBoost с Optuna сравнил при ограниченном бюджете и общей one-hot-подготовке.' if regression else
                'В test всего 154 строки одного набора. Внешнюю выборку, калибровку и стоимость ошибок я не проверял. Для медицинского применения этих результатов недостаточно.') +
                """

Для оценки на новых данных нужна отдельная выборка. """)]
    return cells


def clustering():
    return [md("""# 03 · Кластеризация блюд

Я сравнил KMeans, Ward и DBSCAN на 2000 строках и девяти числовых признаках нутриентов. Целевые метки не использовал. Метрики описывают разбиение этой таблицы; проверки на новых объектах здесь нет. Дат наблюдений тоже нет.

При запуске ноутбук пересчитывает таблицы и графики. Методику записал в `docs/clustering-methodology.md`, данные описал в `docs/data-sources.md`."""), code(SETUP), md("""## Данные и признаки

Оставил все строки и обучил StandardScaler на полной таблице. is_healthy, diet_type, имена, ID и URL в расстояния и выбор параметров не включал."""), code(r'''
    from src.data import load_food
    from src.clustering import FEATURES, run_clustering
    food = load_food(ROOT)
    assert 'is_healthy' not in FEATURES and 'diet_type' not in FEATURES
    display(food[FEATURES].describe().T)
    print('Rows:', len(food), 'Features:', FEATURES)
    '''), md("""## Выбор параметров и устойчивость

Для KMeans и Ward перебрал k=2…6. В каждом методе выбрал максимальный silhouette на всех строках, при равенстве — меньшее k.
Для DBSCAN задал eps=1.8/2.1/2.4, min_samples=15. Показываю покрытие, шум и silhouette без шума; при менее чем двух кластерах метрика не определена. Результаты с разным покрытием не свожу к одному рейтингу. Для рисунка PCA заранее выбрал eps=2.1.

Устойчивость KMeans проверил на пяти подвыборках по 80%. В каждом повторе заново обучил scaler, затем сравнил метки всех строк с полным разбиением через ARI. Это проверка чувствительности к составу данных, без независимого test."""), code(r'''
    summary = run_clustering(ROOT)
    directory = ROOT / 'results/clustering'
    candidates = pd.read_csv(directory / 'candidates.csv')
    display(candidates)
    display(summary['selection'])
    display(pd.read_csv(directory / 'stability.csv'))
    display(Image(filename=str(ROOT / 'reports/figures/clustering_selection.png')))
    '''), md("""## Профили и рисунок PCA

PCA использовал только для рисунка. Расстояния и метрики считаю по девяти масштабированным признакам. Проекция теряет часть информации, поэтому группы по ней не проверяю. Я не называю кластеры полезными или вредными."""), code(r'''
    profiles = pd.read_csv(directory / 'profiles.csv')
    chosen_ids = [summary['selection'][method]['candidate_id'] for method in ['kmeans', 'ward']]
    display(profiles[profiles.candidate_id.isin(chosen_ids)])
    display(Image(filename=str(ROOT / 'reports/figures/clustering_pca.png')))
    display(pd.DataFrame(summary['posthoc']).T)
    '''), md("""## Как влияет отбор по ошибке калорий

Я сравнил фиксированную формулу 4·protein + 4·carbs + 9·fat на всех строках и на подмножестве с |calories − formula| < 150. У такого подмножества ошибка меньше из-за самого отбора. Для независимой проверки модели оно не подходит; в кластеризации оставил все строки.

Отдельно сравнил is_healthy с правилом calories<700 & fat<25 & sugar<20. Совпадение описывает разметку файла, но не подтверждает пользу блюда для здоровья."""), code(r'''
    display(pd.read_csv(directory / 'formula_audit.csv'))
    display(summary['formula_audit'])
    display(Image(filename=str(ROOT / 'reports/figures/nutrition_formula_audit.png')))
    '''), md("""## Свой KMeans и результат

Написал KMeans на NumPy: k-means++, 10 запусков, шаги Ллойда и обработка пустых кластеров. Сравнил метки со sklearn через ARI. Сам алгоритм проверил отдельно на известных центрах, сумме квадратов расстояний, назначении ближайшего центра и крайних случаях."""), code(r'''
    display(summary['custom_kmeans'])
    k = summary['selection']['kmeans']
    w = summary['selection']['ward']
    posthoc = summary['posthoc'][k['candidate_id']]
    display(Markdown(f"В пределах заданного диапазона KMeans выбрал **k={k['k']}**, "
        f"silhouette **{k['silhouette']:.3f}**; Ward — k={w['k']}, silhouette {w['silhouette']:.3f}. "
        f"Средний ARI пяти подвыборок {summary['stability']['mean_ari_vs_reference']:.3f}; "
        f"ARI KMeans относительно бинарной is_healthy {posthoc['ari_is_healthy']:.3f}. "
        f"Правило метки совпало в {summary['formula_audit']['healthy_rule_agreement']:.0%} строк. "
        "Внутренняя структура не подтверждает естественные классы здорового питания. "
        "Набор не даёт основания для обобщений на реальные кухни, диеты или временные тренды."))
    '''), md("""## Что ограничивает выводы

Независимой разметки кластеров и подтверждённого способа получения нутриентов нет. Названия и ссылки example.com похожи на вымышленные, но это предположение. ARI с внешними метками считаю после выбора разбиения.
Silhouette и устойчивость низкие, поэтому найденные группы я не считаю надёжными. Все строки сохранил. Временную динамику без дат не строил.""")]


def main():
    definitions = [("01_regression", supervised("regression")),
                   ("02_classification", supervised("classification")),
                   ("03_clustering", clustering())]
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for name, cells in definitions:
        notebook = nbf.v4.new_notebook(cells=cells)
        notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        notebook.metadata["language_info"] = {"name": "python", "version": "3.11"}
        notebook.metadata["authors"] = [{"name": "Илья Пашов"}]
        nbf.write(notebook, ROOT / "notebooks" / f"{name}.ipynb")
        print(f"Built {name}")


if __name__ == "__main__":
    main()
