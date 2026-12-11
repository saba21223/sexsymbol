# Система анализа и прогнозирования академической успеваемости студентов

Курсовой проект по дисциплине «Большие данные»: обработка учебных данных
и выявление факторов риска снижения успеваемости.

Исполнители: Чалбасов Айдар (AIN-1-24), Джумабаев Сабыржан (AIN-2-24),
Кыргызско-Немецкий институт прикладной информатики.

## Что делает система

1. **Загрузка данных** — UCI Student Performance (математика и португальский)
   и/или синтетический набор (до 1 млн+ строк) средствами **PySpark**.
2. **ETL-конвейер** — очистка, нормализация, типизация, ограничение выбросов,
   дедупликация, псевдонимизация `student_id` (sha2), формирование признаков
   (тренд оценок, доля пропусков, активность по неделям) и метки риска.
3. **Хранение** — Parquet-слои (clean, mart) и загрузка в **PostgreSQL**
   (включается переменной `DB_ENABLED=1`).
4. **ML** — регрессия итоговой оценки G3 и классификация класса риска
   (low/medium/high): baseline, линейная/логистическая регрессия, случайный
   лес, градиентный бустинг; кросс-валидация, подбор гиперпараметров.
5. **Факторы риска** — feature importance, permutation importance,
   SHAP-интерпретация и персональные причины для студентов группы риска.
6. **Визуализация** — Streamlit-дашборд и экспорт отчёта в PDF.

## Структура репозитория

```
etl/          ETL-конвейер (extract, transform, features, load_db, run_etl)
analysis/     EDA и анализ факторов риска
models/       Обучение моделей и прогноз (train.py, predict.py, artifacts/)
dashboard/    Streamlit-дашборд (app.py)
scripts/      download_uci.py, generate_synthetic.py, make_report.py
notebooks/    01_eda.ipynb, 02_models.ipynb
sql/          schema.sql — схема PostgreSQL
tests/        pytest-тесты
data/         raw/ (uci, synthetic) и processed/ (parquet) — создаётся пайплайном
outputs/      метрики, графики, отчёт PDF — создаётся пайплайном
```

## Требования

* Python 3.10+ (проверено на 3.13+), JDK 17/21 (переменная `JAVA_HOME`).
* PostgreSQL — опционально (без него результаты сохраняются в Parquet).

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

## Быстрый запуск (воспроизведение с нуля)

```bash
# 1. Данные: UCI + 1 млн синтетических строк
python scripts/download_uci.py
python scripts/generate_synthetic.py --rows 1000000

# 2. ETL: очистка, признаки, витрина (Parquet + PostgreSQL)
python -m etl.run_etl --no-db          # или без --no-db при настроенной БД

# 3. Обучение и сравнение моделей
python -m models.train --task both     # --max-rows 100000 для быстрой проверки

# 4. EDA, факторы риска, отчёт PDF
python -m analysis.eda
python -m analysis.risk_factors
python scripts/make_report.py

# 5. Дашборд
python -m streamlit run dashboard/app.py
```

## Конфигурация

Все пути и пороги — `etl/config.py`. Параметры PostgreSQL — только через
переменные окружения: `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`,
`PGPASSWORD`, `DB_ENABLED=1` (включает запись в БД). Персональных данных
нет: идентификаторы студентов заменяются псевдонимами (sha2, ТЗ п. 4.4).

## Метрики качества

* Регрессия G3: MAE, RMSE, R² (`outputs/metrics.json`).
* Классификация риска: Accuracy, Precision, Recall, F1, ROC-AUC;
  приоритет — Recall класса «high» (не пропустить студента группы риска).
* Все модели сравниваются с baseline (среднее/мажоритарный класс).
* Воспроизводимость: фиксированный `RANDOM_STATE=42`.

## Тесты

```bash
python -m pytest tests -q
```

## Ограничения

Прогноз носит рекомендательный характер и не заменяет решение
преподавателя; не должен использоваться для дискриминации студентов
(ТЗ п. 12).
