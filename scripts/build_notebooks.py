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
    intro = """
    Предсказываем цену автомобиля из столбца Price. Сравниваем DummyMean, Ridge, RandomForest, CatBoost с фиксированными
    параметрами и CatBoost с подбором в 8 попыток Optuna. Основная метрика — RMSE; MAE и R² помогают описать ошибки.
    В источнике не указана валюта, поэтому ошибки измеряются в единицах Price.
    Это сравнение конкретных конфигураций на фиксированном снимке, а не прогноз рыночных цен на будущее.
    """ if regression else """
    Бинарная цель — Outcome, положительный класс 1. Сравниваем DummyPrior, LogisticRegression,
    SVC и RandomForest. Основная метрика выбора — **average precision (AP)**, дополнительные — ROC AUC,
    F1, precision и recall. AP вычисляется по scores, это не трапецеидальная площадь под PR-кривой.
    Небольшой исторический набор используется для учебного сравнения, клиническая пригодность не проверяется.
    """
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
    protocol = """
    Удаляем 826 полных повторов без технического индекса, сохраняем 2859 строк. Две пары с одинаковыми
    предикторами и разной ценой не сливаются: hash группы строится **без цены**. Holdout — 20% групп
    через GroupShuffleSplit; затем пять фиксированных GroupKFold-фолдов на development.
    Median imputation, scaler, missing indicators и one-hot с min_frequency=5 обучаются внутри каждого
    CV-fit. Пропущенная история обслуживания не превращается в «обслуживания не было».

    Все регрессоры получают одну и ту же предобработку. CatBoost здесь использует one-hot, а не свой
    нативный механизм категорий: это ограниченный сопоставимый протокол, не полный benchmark CatBoost.
    Оптимизация: 160 iterations, depth 3–6, learning_rate 0.03–0.15, l2_leaf_reg 1–10.
    TPESampler(seed=42, n_startup_trials=3): 3 стартовых + 5 адаптивных trial, пять общих CV-фолдов.
    Early stopping не используется; test не передаётся в eval_set. У моделей разные бюджеты поиска.
    """ if regression else """
    Holdout — стратифицированные 20%, seed=42; development разделён на пять общих StratifiedKFold-фолдов.
    Нули в Glucose, BloodPressure, SkinThickness, Insulin и BMI заменяются на missing; Pregnancies=0
    сохраняется. Median imputation с missing indicators и StandardScaler находятся внутри Pipeline,
    передаваемого GridSearchCV. Предобработка не обучается заранее на всём development.

    Порог фиксирован: sklearn predict с границей вероятности 0.5, при равенстве класс 0.
    SVC(probability=False) использует decision_function для AP/ROC AUC и стандартный predict с границей 0.
    Калибровка и подбор клинического порога здесь не проводятся.
    """
    cells = [md(f"# {title}\n\n{dedent(intro).strip()}\n\n"
                "При запуске ноутбук обучает модели и сохраняет результаты. Источники и права описаны "
                "в `docs/data-sources.md`, схема проверки — в `docs/validation.md`. Снимки проверяются по SHA-256.\n\n"
                "Исходные лабораторные Lab1/Lab2 — совместная работа Пашова и Пожарского."),
             code(SETUP + f"\nTASK = '{task}'"),
             md("## Данные и очистка\n\n" + ("Полные повторы удаляются до группового разбиения. Отбора по величине цены или ошибке нет." if regression else "Сохраняются все 768 строк. Правило нулевых измерений задано до подбора моделей.")),
             code(audit), md("## Разбиение и настройка моделей\n\n" + dedent(protocol).strip()), code(split),
             md("## Подбор на обучающей части\n\nФункция поиска получает development и готовые CV-фолды. "
                "`selection.json` с параметрами и победителем записывается до предсказаний на holdout. "
                "Внутренний лучший CV-score после перебора оптимистичен; SD по пяти фолдам не является доверительным интервалом."),
             code(r'''
             summary = run_supervised(ROOT, TASK)
             directory = ROOT / 'results' / TASK
             cv = pd.read_csv(directory / 'cv_comparison.csv')
             selection = json.loads((directory / 'selection.json').read_text(encoding='utf-8'))
             display(cv)
             display(selection)
             '''),
             md("## Результаты на отложенной выборке\n\n"
                "Все модели оцениваются на одинаковых отложенных строках. Таблица сохраняет порядок CV; "
                "победитель не меняется по test. Разбиение зафиксировано и сохраняется при повторном запуске."),
             code(r'''
             comparison = pd.read_csv(directory / 'comparison.csv')
             predictions = pd.read_csv(directory / 'test_predictions.csv')
             display(comparison)
             display(Image(filename=str(ROOT / f'reports/figures/{TASK}_comparison.png')))
             '''),
             md("## Диагностика ошибок и вывод\n\nДиагностика описывает текущий holdout; параметры по этим графикам не меняются."),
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
             md("## Ограничения\n\n" + ("Нет VIN, идентификатора продавца и даты объявления. Группы одинаковых признаков защищают от прямых повторов, "
                "но не доказывают независимость автомобилей. Год регистрации не является временем сбора данных. Качество на будущих объявлениях, "
                "другом рынке и редких дорогих моделях требует отдельной проверки. Optuna сравнивается при ограниченном бюджете и общей one-hot предобработке." if regression else
                "Один небольшой исторический набор и 154 отложенные строки не подтверждают переносимость на другую популяцию. "
                "Нет проверки калибровки, внешней выборки и обоснования стоимости ошибок. Для медицинского применения такой проверки недостаточно.") +
                "\n\nДанные уже встречались в прежних учебных экспериментах. Текущий test не использован в новом подборе, "
                "но не является новой внешней, ранее никому не известной выборкой. Seed не гарантирует побитовое совпадение между платформами. "
                "")]
    return cells


def clustering():
    return [md("""
    # 03 · Исследовательская кластеризация блюд

    KMeans, Ward и DBSCAN описывают один снимок из 2000 строк по девяти численным нутриентным признакам.
    Кластеризация выполняется **без целевой метки**. Исследуем всю таблицу, поэтому внутренние
    метрики описывают её структуру и не оценивают качество на новых объектах. Временных дат и временных трендов нет.

    При запуске ноутбук пересчитывает таблицы и графики. Подробности — `docs/clustering-methodology.md`;
    источники и совместное происхождение Lab1/Lab2 Пашова/Пожарского — `docs/data-sources.md`.
    """), code(SETUP), md("""
    ## Данные и признаки

    Все строки сохраняются. StandardScaler обучается на всей таблице в рамках описательного анализа.
    is_healthy, diet_type, имена, идентификаторы и URL не участвуют в расстояниях или выборе параметров.
    """), code(r'''
    from src.data import load_food
    from src.clustering import FEATURES, run_clustering
    food = load_food(ROOT)
    assert 'is_healthy' not in FEATURES and 'diet_type' not in FEATURES
    display(food[FEATURES].describe().T)
    print('Rows:', len(food), 'Features:', FEATURES)
    '''), md("""
    ## Внутренний выбор и устойчивость

    KMeans и Ward: k=2…6, максимум полной silhouette отдельно внутри каждого метода, при равенстве — меньшее k.
    DBSCAN: eps=1.8/2.1/2.4, min_samples=15. Для него одновременно показываем покрытие, шум и
    silhouette только среди не-шумовых объектов; при <2 кластерах метрика отсутствует.
    Общего победителя по несопоставимым покрытиям нет. DBSCAN eps=2.1 для PCA выбран заранее.

    Устойчивость KMeans: пять подвыборок по 80%, собственный scaler в каждом повторе и ARI с полным
    разбиением на общих строках. Так проверяется чувствительность к составу выборки; независимого теста на новых данных здесь нет.
    """), code(r'''
    summary = run_clustering(ROOT)
    directory = ROOT / 'results/clustering'
    candidates = pd.read_csv(directory / 'candidates.csv')
    display(candidates)
    display(summary['selection'])
    display(pd.read_csv(directory / 'stability.csv'))
    display(Image(filename=str(ROOT / 'reports/figures/clustering_selection.png')))
    '''), md("""
    ## Профили и двумерная проекция

    PCA используется только для визуализации: расстояния и метрики рассчитаны в исходном
    стандартизованном девятимерном пространстве. Проекция теряет часть дисперсии.
    Названия «полезный» и «вредный» кластерам не присваиваются.
    """), code(r'''
    profiles = pd.read_csv(directory / 'profiles.csv')
    chosen_ids = [summary['selection'][method]['candidate_id'] for method in ['kmeans', 'ward']]
    display(profiles[profiles.candidate_id.isin(chosen_ids)])
    display(Image(filename=str(ROOT / 'reports/figures/clustering_pca.png')))
    display(pd.DataFrame(summary['posthoc']).T)
    '''), md("""
    ## Что изменял прежний фильтр калорий

    Формула 4·protein + 4·carbs + 9·fat — фиксированный ориентир согласованности, без обучения.
    Ошибки вычисляются на всех строках и на старом подмножестве с |calories − formula| < 150.
    Низкая ошибка на выбранных таким образом строках следует из самого отбора по target;
    для оценки регрессии на независимой выборке такой результат не подходит.

    is_healthy сравнивается с правилом calories<700 & fat<25 & sugar<20. Совпадение описывает этот снимок,
    не устанавливает происхождение данных и не подтверждает реальную «полезность» блюда.
    """), code(r'''
    display(pd.read_csv(directory / 'formula_audit.csv'))
    display(summary['formula_audit'])
    display(Image(filename=str(ROOT / 'reports/figures/nutrition_formula_audit.png')))
    '''), md("""
    ## Собственный KMeans и вывод

    NumPy-реализация: k-means++, 10 рестартов, Lloyd updates, обработка пустых кластеров.
    ARI со sklearn описывает согласованность двух локальных решений; корректность проверяется
    отдельно на известных центрах, objective, nearest-centroid assignment и вырожденных входах.
    """), code(r'''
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
    '''), md("""
    ## Ограничения

    Нет независимой разметки кластеров и подтверждённого происхождения нутриентных измерений.
    example.com URL и характер названий совместимы с синтетическим происхождением; это предположение,
    не установленный факт. Внешние ARI подключены после выбора и не служат обучающей целью.
    Малые silhouette и ARI не дают оснований считать найденные группы устойчивыми.
    Никакие строки не исключены ради улучшения показателей; временная динамика не моделируется.
    """)]


def main():
    definitions = [("01_regression", supervised("regression")),
                   ("02_classification", supervised("classification")),
                   ("03_clustering", clustering())]
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for name, cells in definitions:
        notebook = nbf.v4.new_notebook(cells=cells)
        notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        notebook.metadata["language_info"] = {"name": "python", "version": "3.11"}
        nbf.write(notebook, ROOT / "notebooks" / f"{name}.ipynb")
        print(f"Built {name}")


if __name__ == "__main__":
    main()
