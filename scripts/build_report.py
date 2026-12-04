"""Build three short PDF reports from saved model results."""
import csv
import json
from pathlib import Path
from report_pdf import Report, bars, plot, number, ACCENT, GREY, PALE

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'CatBoostOptuna':'CatBoost + Optuna', 'CatBoostFixed':'CatBoost',
         'RandomForest':'Random Forest', 'Ridge':'Ridge', 'DummyMean':'Среднее',
         'LogisticRegression':'Логистическая регрессия', 'SVC':'SVC', 'DummyPrior':'Базовый прогноз'}

def load(task):
    return json.loads((ROOT / f'results/{task}/summary.json').read_text(encoding='utf-8'))

def rows(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def regression():
    data = load('regression')
    comparison = rows('results/regression/comparison.csv')
    report = Report(ROOT / 'reports/01_regression.pdf', 'Сколько стоит\nподержанный автомобиль')
    report.p('В этом проекте я сравнивал модели, которые предсказывают цену автомобиля по его характеристикам. '
             'Начал с простого прогноза по среднему, затем попробовал Ridge, Random Forest и CatBoost. '
             'Для CatBoost дополнительно подобрал параметры через Optuna.')
    report.h('Как подготовил данные')
    report.p('В исходной таблице было 3 685 строк. Я удалил 826 полных повторов и оставил 2 859 записей. '
             'Объявления с одинаковыми признаками поместил в одну группу, чтобы они не оказались одновременно в обучении и проверке.')
    report.p('На обучение и подбор оставил 2 287 строк, на финальную проверку - 572. '
             'Пропуски и масштабирование обрабатывал внутри обучающих частей. Модели выбирал по пяти разбиениям кросс-валидации.')
    report.h('Сравнение моделей')
    report.table(['Модель', 'RMSE при подборе', 'RMSE на тесте', 'MAE на тесте'],
        [[NAMES[r['model']], number(r['cv_rmse_mean'],1), number(r['test_rmse'],1), number(r['test_mae'],1)] for r in comparison], [.37,.21,.21,.21])
    report.note('RMSE сильнее реагирует на крупные ошибки. MAE показывает среднюю абсолютную ошибку. Для обеих метрик меньше - лучше.')
    report.figure(bars([NAMES[r['model']] for r in comparison], [float(r['test_rmse']) for r in comparison],
        xlabel='RMSE на тестовой части', digits=1))

    report.page('Где модель ошибалась')
    predictions = [r for r in rows('results/regression/test_predictions.csv') if r['model'] == data['champion']['model']]
    actual = [float(r['y_true']) for r in predictions]
    errors = [float(r['prediction']) - float(r['y_true']) for r in predictions]
    fig, ax = plot(2.6)
    ax.scatter(actual, errors, color=ACCENT, s=12, alpha=.62, linewidths=0)
    ax.axhline(0, color=GREY, linewidth=.8)
    ax.set(xlabel='Фактическая цена', ylabel='Прогноз минус фактическая цена')
    ax.grid(axis='y', color=PALE, linewidth=.5)
    report.figure(fig, 'Ниже нуля - модель занизила цену, выше - завысила.')
    segments = rows('results/regression/error_segments.csv')
    report.table(['Фактическая цена', 'Объявлений', 'Средняя ошибка, MAE'],
        [[r['observed_price_band'], r['n_rows'], number(r['mae'],1)] for r in segments], [.42,.23,.35])
    report.p('На дорогих автомобилях ошибка заметно выше. В диапазоне от 15 000 всего 17 объявлений, '
             'поэтому я бы отдельно расширил эту часть данных и посмотрел на самые крупные ошибки.')
    report.h('Что получилось')
    champion = data['champion']
    report.p(f"По кросс-валидации я выбрал CatBoost с Optuna. На тестовой части получил RMSE {number(champion['test_rmse'],1)}, "
             f"MAE {number(champion['test_mae'],1)} и R² {number(champion['test_r2'],3)}. Параметры после просмотра теста не менял.")
    report.p('Модели оказались лучше простого прогноза по среднему. При этом результат относится к этому набору: '
             'для будущих объявлений или другого рынка я бы сделал отдельную проверку.')
    report.note('Ошибки указаны в единицах поля Price. Ноутбук: notebooks/01_regression.ipynb; все метрики: results/regression/.')
    regression_details(report, data)
    report.finish()

def classification():
    data = load('classification')
    comparison = rows('results/classification/comparison.csv')
    report = Report(ROOT / 'reports/02_classification.pdf', 'Сравнение моделей\nдля классификации')
    report.p('На наборе Pima я сравнивал модели, которые определяют класс 0 или 1 по восьми числовым признакам. '
             'Попробовал логистическую регрессию, SVC и Random Forest, а для сравнения добавил простой базовый прогноз.')
    report.h('Как подготовил данные')
    report.p('В таблице 768 строк. Из них 614 оставил для обучения и подбора, 154 - для финальной проверки. '
             'При разделении сохранил долю каждого класса.')
    report.p('Нули в пяти измерениях заменил пропусками, а нулевое число беременностей сохранил. '
             'Пропуски заполнял медианой и масштабировал признаки отдельно внутри обучающих частей.')
    report.h('Как выбирал модель')
    report.p('Основной метрикой выбрал average precision, или AP. Она помогает сравнить, '
             'насколько хорошо модель ставит положительные примеры выше отрицательных. Дополнительно посчитал ROC AUC и F1.')
    report.table(['Модель', 'AP на тесте', 'ROC AUC', 'F1'],
        [[NAMES[r['model']], number(r['test_average_precision'],3), number(r['test_roc_auc'],3), number(r['test_f1'],3)] for r in comparison], [.46,.18,.18,.18])
    report.figure(bars([NAMES[r['model']] for r in comparison], [float(r['test_average_precision']) for r in comparison],
        xlabel='Average precision на тестовой части', digits=3))

    report.page('Какие ошибки остались')
    matrix = data['confusion_matrix']
    fig, ax = plot(2.55)
    ax.imshow(matrix, cmap='Greys', vmin=0, vmax=100, aspect='auto')
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha='center', va='center', fontsize=17, color='white' if value > 55 else '#24231f')
    ax.set(xticks=[0,1], xticklabels=['Прогноз: класс 0','Прогноз: класс 1'],
           yticks=[0,1], yticklabels=['Факт: класс 0','Факт: класс 1'])
    ax.spines['bottom'].set_visible(False)
    report.figure(fig, 'Матрица ошибок SVC на 154 тестовых строках.')
    report.p('Из 54 положительных примеров SVC правильно определил 28 и пропустил 26. '
             'Ещё 20 отрицательных примеров модель отнесла к положительному классу.')
    report.p('Получились precision 0,583 и recall 0,519. То есть среди положительных прогнозов '
             'около 58% верные, а среди всех положительных примеров модель нашла около 52%.')
    report.h('Что получилось')
    report.p('По кросс-валидации я выбрал SVC. На тестовой части получил AP 0,710 и ROC AUC 0,819. '
             'Базовый прогноз дал AP 0,351. Порог классификации я заранее оставил стандартным.')
    report.p('При этом у Random Forest F1 выше. Я отдельно показал это в таблице: выбор зависит от того, '
             'какие ошибки важнее для задачи. Для применения к другим данным нужны отдельная проверка и выбор подходящего порога.')
    report.note('Ноутбук: notebooks/02_classification.ipynb. Метрики и предсказания: results/classification/.')
    classification_details(report, data)
    report.finish()

def clustering():
    data = load('clustering')
    candidates = rows('results/clustering/candidates.csv')
    report = Report(ROOT / 'reports/03_clustering.pdf', 'Можно ли разделить блюда\nна группы по составу')
    report.p('В этом проекте я попробовал найти группы блюд с похожим составом. Взял 2 000 строк '
             'и девять числовых признаков: калории, белки, жиры, углеводы и другие показатели.')
    report.p('Привёл признаки к одному масштабу и сравнил KMeans, Ward и DBSCAN. '
             'Метки is_healthy и diet_type в построении групп не использовал.')
    report.h('Как выбирал число групп')
    report.p('Для KMeans и Ward проверил от двух до шести групп. Смотрел на silhouette: '
             'насколько объекты похожи внутри своей группы и отличаются от соседних. Чем выше оценка, тем лучше разделение.')
    report.table(['Метод', 'Групп', 'Silhouette', 'Доля строк'], [
        ['KMeans', '2', number(data['selection']['kmeans']['silhouette'],3), '100%'],
        ['Ward', '2', number(data['selection']['ward']['silhouette'],3), '100%'],
        ['DBSCAN, eps = 1,8', '7', '-0,025', '24,7%']], [.4,.15,.23,.22])
    report.note('У DBSCAN оценка посчитана только по строкам, которые не попали в шум. Поэтому рядом я показал их долю.')
    fig, ax = plot(2.4)
    for algorithm, label, colour in [('kmeans','KMeans',ACCENT), ('ward','Ward','#818786')]:
        subset = sorted([r for r in candidates if r['algorithm']==algorithm], key=lambda r:float(r['k']))
        ax.plot([int(float(r['k'])) for r in subset], [float(r['silhouette']) for r in subset], marker='o', color=colour, label=label, linewidth=1.6)
    ax.set(xlabel='Число групп', ylabel='Silhouette', xticks=[2,3,4,5,6])
    ax.grid(axis='y', color=PALE, linewidth=.5)
    ax.legend(frameon=False, fontsize=9)
    report.figure(fig)
    report.p('У обоих методов лучший вариант оказался с двумя группами. Но сами оценки низкие: '
             'при выбранных признаках группы слабо отделяются друг от друга.')

    report.page('Насколько устойчивы группы')
    report.p('Я взял пять подвыборок по 80% строк и повторил KMeans. Затем сравнил разбиения с результатом '
             'на полной таблице через ARI. Средняя оценка получилась 0,001 - состав групп почти не повторяется.')
    profiles = [r for r in rows('results/clustering/profiles.csv') if r['candidate_id']=='kmeans_k2']
    report.table(['Группа', 'Строк', 'Калории', 'Белки, г', 'Натрий, мг'],
        [[str(int(r['cluster'])+1), r['n_rows'], number(r['mean_calories'],1), number(r['mean_protein_g'],1), number(r['mean_sodium_mg'],1)] for r in profiles], [.15,.15,.24,.22,.24])
    report.p('Средние значения между группами различаются, особенно по натрию. '
             'Но из-за слабой устойчивости я бы не использовал такое разбиение для рекомендаций.')
    report.h('Что проверил дополнительно')
    report.p('Я написал свою реализацию KMeans на NumPy: добавил выбор начальных центров, '
             'пересчёт кластеров и обработку пустых групп. Проверил её на наборах с известным ответом и на крайних случаях.')
    report.p('Также проверил метку is_healthy. В этой таблице она полностью совпала с простым правилом '
             'по калориям, жирам и сахару. Поэтому отдельно отмечаю: эта метка не даёт независимой проверки качества групп.')
    report.h('Мой вывод')
    report.p('На этих девяти признаках устойчивого разделения на группы не получилось. '
             'Я сравнил методы, проверил число групп и устойчивость, а затем посмотрел, чем группы отличаются по составу.')
    report.p('Следующим шагом я бы попробовал другой набор признаков и проверил качество самих данных. '
             'По текущему результату делать выводы о полезности блюд рано.')
    report.note('Ноутбук: notebooks/03_clustering.ipynb. Таблицы и проверки: results/clustering/.')
    clustering_details(report, data)
    report.finish()


def regression_details(report, data):
    selection=json.loads((ROOT/'results/regression/selection.json').read_text(encoding='utf-8'))
    params=selection['best_params']['CatBoostOptuna']
    report.page('Настройки моделей и проверка')
    report.p('В кросс-валидации использовал пять общих GroupKFold-разбиений. Все объявления с одинаковыми '
             'признаками оставались в одной группе. Цену в определение группы не включал.')
    report.p('Пропуски заполнял медианой, добавлял индикаторы пропусков. Числовые признаки масштабировал, '
             'категориальные переводил в one-hot. Редкие категории объединял с порогом min_frequency = 5. '
             'Вся подготовка обучалась заново внутри каждого разбиения.')
    report.table(['Параметр CatBoost + Optuna','Значение'],[
        ['Число проверенных вариантов','8: три случайных и пять шагов TPE'],
        ['Число итераций CatBoost','160'],['Глубина деревьев',str(params['model__depth'])],
        ['Скорость обучения',number(params['model__learning_rate'],6)],
        ['Регуляризация l2_leaf_reg',number(params['model__l2_leaf_reg'],6)],['Seed','42']], [.56,.44])
    comparison=rows('results/regression/comparison.csv')
    report.h('Результат при подборе и разброс')
    report.table(['Модель','Средний CV RMSE','Разброс по частям','R² на тесте'],
        [[NAMES[r['model']],number(r['cv_rmse_mean'],1),number(r['cv_rmse_std'],1),number(r['test_r2'],3)] for r in comparison], [.37,.22,.23,.18])
    report.p('Разброс в таблице - стандартное отклонение по пяти частям. У моделей были разные бюджеты '
             'подбора: это сравнение получившихся конфигураций на одних разбиениях. Отложенную часть '
             'не использовал ни для выбора параметров, ни для остановки обучения.')
    report.note('Для CatBoost здесь использована общая one-hot подготовка; работу с категориями напрямую я отдельно не сравнивал.')

    report.page('Подробный разбор ошибок')
    errors=rows('results/regression/largest_errors.csv')[:10]
    report.table(['Объявление','Факт','Прогноз','Абсолютная ошибка'],
        [[r['row_id'],number(r['y_true'],0),number(r['prediction'],0),number(r['absolute_error'],0)] for r in errors], [.28,.24,.24,.24])
    predictions=[r for r in rows('results/regression/test_predictions.csv') if r['model']==data['champion']['model']]
    actual=[float(r['y_true']) for r in predictions]
    predicted=[float(r['prediction']) for r in predictions]
    fig,ax=plot(2.35)
    ax.scatter(actual,predicted,s=12,alpha=.6,color=ACCENT,linewidths=0)
    limit=max(actual+predicted)
    ax.plot([0,limit],[0,limit],color=GREY,linestyle='--',linewidth=.8)
    ax.set(xlabel='Фактическая цена',ylabel='Предсказанная цена')
    ax.grid(axis='y',color=PALE,linewidth=.5)
    report.figure(fig,'Пунктир - точный прогноз. Чем дальше точка от линии, тем больше ошибка.')
    report.p('Крупнейшая ошибка в этом прогоне - около 11 250 единиц цены. Я бы начал дальнейший разбор '
             'с этих объявлений: проверил заполнение признаков и то, хватает ли похожих автомобилей в обучении.')
    report.p('В данных нет VIN, продавцов и дат публикации. Проверка групп защищает от прямых повторов, '
             'но для оценки на будущем рынке нужен отдельный временной набор.')

def classification_details(report, data):
    selection=json.loads((ROOT/'results/classification/selection.json').read_text(encoding='utf-8'))
    report.page('Подготовка признаков и настройки')
    report.p('Во внутренних разбиениях сохранял долю классов и использовал пять StratifiedKFold-частей. '
             'Подготовка признаков входила в Pipeline, который передавал в GridSearchCV. '
             'Медианы и параметры масштабирования не считались по всей таблице заранее.')
    report.table(['Признак','Нулей, заменённых пропусками'],[
        ['Glucose','5'],['BloodPressure','35'],['SkinThickness','227'],['Insulin','374'],['BMI','11']], [.55,.45])
    report.p('Pregnancies = 0 оставил обычным значением. Для остальных перечисленных измерений '
             'ноль трактовал как отсутствующее наблюдение. Добавил признаки того, что значение было пропущено.')
    report.h('Выбранные параметры')
    report.table(['Модель','Параметры'],[
        ['Логистическая регрессия','C = 1'],['SVC','C = 10; gamma = 0,01'],
        ['Random Forest','max_depth = 8; min_samples_leaf = 1']], [.42,.58])
    report.p('Для моделей с вероятностями оставил стандартную границу 0,5. Для SVC использовал '
             'границу decision_function = 0. AP и ROC AUC считал по непрерывным оценкам, а F1, precision '
             'и recall - по готовым меткам класса.')
    comparison=rows('results/classification/comparison.csv')
    report.h('Кросс-валидация')
    report.table(['Модель','Средний AP','Разброс AP','AP на тесте'],
        [[NAMES[r['model']],number(r['cv_average_precision_mean'],3),number(r['cv_average_precision_std'],3),number(r['test_average_precision'],3)] for r in comparison], [.46,.18,.18,.18])
    report.note('Выбор модели сделан по среднему AP на кросс-валидации. Порог по тестовой части я не подбирал.')

    report.page('Кривые качества на тестовой части')
    from sklearn.metrics import precision_recall_curve,roc_curve
    predictions=rows('results/classification/test_predictions.csv')
    model_names=[('SVC','SVC',ACCENT),('LogisticRegression','LogReg','#757e82'),('RandomForest','Random Forest','#b1a494')]
    fig,ax=plot(2.3)
    for model,label,colour in model_names:
        part=[r for r in predictions if r['model']==model]
        precision,recall,_=precision_recall_curve([int(r['y_true']) for r in part],[float(r['score']) for r in part])
        ax.plot(recall,precision,label=label,color=colour,linewidth=1.4)
    ax.set(xlabel='Recall: доля найденных положительных примеров',ylabel='Precision',xlim=(0,1),ylim=(0,1.03))
    ax.grid(color=PALE,linewidth=.5)
    ax.legend(frameon=False,fontsize=8.5,ncol=3,loc='lower left')
    report.figure(fig,'PR-кривые показывают, как меняются precision и recall при изменении порога.')
    fig,ax=plot(2.3)
    for model,label,colour in model_names:
        part=[r for r in predictions if r['model']==model]
        fpr,tpr,_=roc_curve([int(r['y_true']) for r in part],[float(r['score']) for r in part])
        ax.plot(fpr,tpr,label=label,color=colour,linewidth=1.4)
    ax.plot([0,1],[0,1],color=GREY,linestyle='--',linewidth=.8)
    ax.set(xlabel='Доля ложных срабатываний',ylabel='Доля найденных положительных',xlim=(0,1),ylim=(0,1.03))
    ax.grid(color=PALE,linewidth=.5)
    ax.legend(frameon=False,fontsize=8.5,ncol=3,loc='lower right')
    report.figure(fig,'ROC-кривые рассчитаны на тех же 154 строках.')
    report.p('Лучший AP не означает лучший F1 при одном фиксированном пороге. '
             'Я оставил обе оценки, чтобы было видно качество ранжирования и конкретные ошибки классификации. '
             'Для практического использования сначала нужно определить цену ошибок, затем выбрать порог на отдельных данных.')

def clustering_details(report, data):
    report.page('DBSCAN и устойчивость KMeans')
    report.p('Для DBSCAN проверил три значения eps при min_samples = 15. Метод может оставить часть '
             'объектов шумом, поэтому кроме числа групп и silhouette я смотрел, сколько строк осталось в разбиении.')
    report.table(['eps','Групп','Строк в шуме','Доля без шума','Silhouette'],
        [[number(r['eps'],1),r['n_clusters'],r['n_noise'],number(r['coverage']*100,2)+'%',number(r['silhouette'],3) if r['silhouette'] is not None else '-']
         for r in data['dbscan']['candidates']], [.14,.15,.23,.25,.23])
    report.p('При eps = 1,8 без шума осталось 24,7% строк, а silhouette отрицательная. '
             'При eps = 2,1 и 2,4 получилась одна группа, поэтому silhouette для этих вариантов не определена.')
    stability=rows('results/clustering/stability.csv')
    report.h('Пять повторных разбиений')
    report.table(['Повтор','Строк для обучения','Строк для сравнения','ARI'],
        [[r['repeat'],r['n_fit_rows'],r['n_predicted_rows'],number(r['ari_vs_full_reference'],6)] for r in stability], [.17,.29,.31,.23])
    report.p('Каждый раз я заново считал масштабирование и обучал KMeans на 1 600 строках. '
             'Затем назначал группы всем 2 000 строкам и сравнивал их с исходным разбиением. '
             'Это проверка чувствительности к составу данных, без отдельного теста на новых блюдах.')
    report.p('Все пять ARI близки к нулю. Поэтому я считаю результат неустойчивым и не использую '
             'найденные группы как готовые категории блюд.')

    report.page('Своя реализация и дополнительные проверки')
    custom=data['custom_kmeans']
    report.p('В своей реализации использовал k-means++, 10 начальных запусков и seed = 42. '
             'Пустую группу заполнял наиболее удалённой точкой. В выбранном прогоне получилось 43 итерации.')
    report.table(['Показатель','Значение'],[
        ['Число групп','2'],['Целевая функция своего KMeans',number(custom['inertia'],3)],
        ['Целевая функция sklearn',number(custom['sklearn_inertia'],3)],
        ['ARI между двумя реализациями',number(custom['ari_vs_sklearn'],6)]], [.68,.32])
    report.p('Две реализации могут прийти к разным локальным решениям. Поэтому корректность своей '
             'проверял отдельными тестами на известных центрах, значении целевой функции и крайних случаях.')
    report.h('Как отбор строк меняет ошибку')
    audit=data['formula_audit']
    report.p('Я сравнил калории с формулой 4 × белки + 4 × углеводы + 9 × жиры. '
             'Затем посмотрел, что получится, если оставить только строки с ошибкой этой формулы меньше 150.')
    subset=audit['subset_comparison']
    report.table(['Выборка','Строк','MAE формулы','RMSE формулы'],
        [[('Все строки' if r['subset']=='all_rows' else 'Ошибка меньше 150'),r['n_rows'],number(r['calorie_baseline_mae'],1),number(r['calorie_baseline_rmse'],1)] for r in subset], [.4,.15,.22,.23])
    report.p('Низкая ошибка на отобранных строках частично задана самим фильтром: он заранее выбирает '
             'примеры с небольшим отклонением от ответа. Для кластеризации я такой отбор не использовал.')
    report.p('Также проверил правило calories < 700, fat < 25 и sugar < 20. Оно совпало с is_healthy '
             'во всех 2 000 строках. Поэтому эту метку я использовал только для описания уже готовых групп.')


if __name__ == '__main__':
    regression()
    classification()
    clustering()
