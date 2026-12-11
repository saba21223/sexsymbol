"""Централизованная конфигурация проекта.

Все пути, пороги и параметры подключения к БД собраны здесь.
Параметры PostgreSQL читаются из переменных окружения (безопасность:
никаких учётных данных в коде). Случайность фиксирована для
воспроизводимости результатов.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_UCI_DIR = RAW_DIR / "uci"
RAW_SYNTH_DIR = RAW_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"

CLEAN_PARQUET = PROCESSED_DIR / "students_clean.parquet"
MART_PARQUET = PROCESSED_DIR / "students_mart.parquet"

OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = BASE_DIR / "models" / "artifacts"

METRICS_JSON = OUTPUTS_DIR / "metrics.json"
RISK_FACTORS_JSON = OUTPUTS_DIR / "risk_factors.json"
RISK_STUDENTS_CSV = OUTPUTS_DIR / "risk_students.csv"
EDA_SUMMARY_CSV = OUTPUTS_DIR / "eda_summary.csv"
REPORT_PDF = OUTPUTS_DIR / "report.pdf"

BEST_CLF_MODEL = MODELS_DIR / "best_classifier.joblib"
BEST_REG_MODEL = MODELS_DIR / "best_regressor.joblib"

# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

# ---------------------------------------------------------------------------
# Целевая переменная: класс риска по итоговой оценке G3 (0..20)
#   G3 >= 14        -> low     (низкий риск)
#   10 <= G3 < 14   -> medium  (средний риск)
#   G3 <  10        -> high    (высокий риск: неуспеваемость)
# ---------------------------------------------------------------------------
RISK_CLASSES = ["high", "medium", "low"]
RISK_THRESHOLD_LOW_GRADE = 10   # ниже — высокий риск
RISK_THRESHOLD_HIGH_GRADE = 14  # от этого значения — низкий риск

# ---------------------------------------------------------------------------
# Схема витрины (mart)
# ---------------------------------------------------------------------------
ID_COLUMNS = ["student_id"]

CATEGORICAL_FEATURES = [
    "school", "sex", "address", "famsize", "pstatus",
    "mjob", "fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
    "subject", "source",
]

# Числовые признаки. g3 и avg_grade — только цели/справочные поля:
# в ML-выборку они не включаются (защита от утечки данных).
ACADEMIC_NUMERIC = [
    "age", "medu", "fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "dalc", "walc", "health",
    "absences", "absences_rate", "retake_count",
    "g1", "g2", "grade_trend",
]
ACTIVITY_NUMERIC = [
    "avg_weekly_clicks", "activity_regularity",
    "avg_session_minutes", "on_time_rate",
]
TARGET_COLUMNS = ["g3", "avg_grade", "risk_class"]

NUMERIC_FEATURES = ACADEMIC_NUMERIC + ACTIVITY_NUMERIC

ALL_MART_COLUMNS = (
    ID_COLUMNS + CATEGORICAL_FEATURES + NUMERIC_FEATURES + TARGET_COLUMNS
)

# ---------------------------------------------------------------------------
# PostgreSQL: параметры только из окружения, значения по умолчанию —
# типовые для локальной разработки.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PostgresConfig:
    host: str = os.getenv("PGHOST", "localhost")
    port: int = int(os.getenv("PGPORT", "5432"))
    dbname: str = os.getenv("PGDATABASE", "academic")
    user: str = os.getenv("PGUSER", "postgres")
    password: str = os.getenv("PGPASSWORD", "postgres")

    @property
    def is_configured(self) -> bool:
        """True, если явно включена загрузка в БД (DB_ENABLED=1)."""
        return os.getenv("DB_ENABLED", "0") == "1"


def safe_console() -> None:
    """Гарантирует печать кириллицы в консоль Windows без падений."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — любая ошибка не критична
            pass


def ensure_dirs() -> None:
    """Создаёт все служебные каталоги проекта."""
    for path in (
        RAW_DIR, RAW_UCI_DIR, RAW_SYNTH_DIR, PROCESSED_DIR,
        OUTPUTS_DIR, FIGURES_DIR, MODELS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
