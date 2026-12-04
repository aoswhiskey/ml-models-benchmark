# Сравнение моделей машинного обучения

[![Проверки](https://github.com/aoswhiskey/ml-models-benchmark/actions/workflows/validate.yml/badge.svg)](https://github.com/aoswhiskey/ml-models-benchmark/actions/workflows/validate.yml)

В этом проекте я сравнивал модели на трёх задачах: предсказание цены автомобиля, классификация на наборе Pima и кластеризация блюд по составу. Для каждой задачи подготовил данные, выбрал метрики и разобрал результаты.

## Что делал

- Удалял дубликаты и обрабатывал пропуски.
- Разделял данные на обучение и проверку, использовал кросс-валидацию.
- Сравнивал модели с простым базовым прогнозом.
- Подбирал параметры CatBoost через Optuna.
- Написал свою реализацию KMeans на NumPy и сравнил её со scikit-learn.
- Сохранил ноутбуки, графики, метрики и предсказания.

## Результаты

| Задача | Результат | Ноутбук | Отчёты |
|---|---|---|---|
| Цена автомобиля | CatBoostOptuna: RMSE 1576.904, R² 0.833 на тестовой части | [Регрессия](notebooks/01_regression.ipynb) | [PDF](reports/01_regression.pdf) · [HTML](reports/01_regression.html) |
| Pima | SVC: average precision 0.710, ROC AUC 0.819 на тестовой части | [Классификация](notebooks/02_classification.ipynb) | [PDF](reports/02_classification.pdf) · [HTML](reports/02_classification.html) |
| Блюда | KMeans: silhouette 0.085; устойчивых групп на этих признаках не получилось | [Кластеризация](notebooks/03_clustering.ipynb) | [PDF](reports/03_clustering.pdf) · [HTML](reports/03_clustering.html) |

Модели для регрессии и классификации выбирал по кросс-валидации. Тестовую часть использовал для финальной проверки.

![Сравнение моделей регрессии](reports/figures/regression_comparison.png)

[Все метрики регрессии](results/regression/comparison.csv) · [Все метрики классификации](results/classification/comparison.csv) · [Подробные выводы](docs/conclusions.md)

## Данные

CSV в репозиторий не включены. Ноутбуки уже выполнены, поэтому результаты и графики можно посмотреть без запуска. Для повторного обучения понадобятся три файла — их имена и команды импорта есть в [data/README.md](data/README.md).

## Запуск

Нужен Python 3.11. Из папки проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python scripts/import_data.py --cars /path/used_cars_UK.csv --pima /path/diabetes.csv --food /path/healthy_eating_dataset.csv
python scripts/run_notebooks.py
```

На Linux и macOS: `source .venv/bin/activate`.
Проверки: `python -m unittest discover -s tests -v`.

Обновление PDF: [инструкция](docs/pdf-export.md).

Стек: Python, pandas, NumPy, scikit-learn, CatBoost, Optuna, matplotlib, Jupyter.
