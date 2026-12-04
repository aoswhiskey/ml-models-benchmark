# Обновление PDF-отчётов

PDF лежат в `reports/` рядом с HTML. Скрипт печатает текущие HTML и сохраняет графики, таблицы и ссылки. Перед обновлением PDF сначала обновите сам HTML-отчёт.

Нужны Node.js, Playwright и установленный Chrome, Edge или Chromium:

```text
npm install --no-save playwright
node scripts/export_pdf.mjs
```

Команды выполняются из папки проекта. Скрипт найдёт браузер в стандартных местах. При необходимости путь к нему можно передать через переменную окружения `PDF_BROWSER_PATH`. Если браузер не установлен, его можно установить командой `npx playwright install chromium`.

Можно обновить только один отчёт:

```text
node scripts/export_pdf.mjs reports/analysis.html
```

Для ML вместо `analysis.html` укажите `01_regression.html`, `02_classification.html` или `03_clustering.html`; для маркетплейса — `case_report.html`.

Широкие таблицы в PDF разбиваются на части с повторением ключевого столбца. В Excel-отчёте таблицы и графики показаны отдельно, чтобы их подписи читались при печати.
