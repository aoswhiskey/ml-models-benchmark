# Данные для обучения

В проекте использовал три CSV. В репозитории их нет: условия распространения не подтверждены. Выполненные ноутбуки, отчёты и метрики доступны без этих файлов.

| Файл в проекте | Размер |
|---|---:|
| `raw/used_cars.csv` | 3685 строк, 14 столбцов |
| `raw/pima_diabetes.csv` | 768 строк, 9 столбцов |
| `raw/healthy_eating.csv` | 2000 строк, 20 столбцов |

[Ссылки на источники](../docs/data-sources.md) · [Контрольные суммы](manifest.json)

## Импорт

Из корня проекта укажите пути к трём файлам:

```text
python scripts/import_data.py --cars /path/used_cars_UK.csv --pima /path/diabetes.csv --food /path/healthy_eating_dataset.csv
```

Если исходные учебные материалы лежат в `C:\ITMO`, можно использовать:

```text
python scripts/import_data.py --source-root C:\ITMO
```

Перед копированием скрипт сверяет контрольные суммы с `manifest.json`. Если файл из источника обновился, он может не подойти для повторения сохранённых результатов.

Проверить свою реализацию KMeans можно без CSV:

```text
python -m unittest discover -s tests -p test_kmeans.py -v
```
