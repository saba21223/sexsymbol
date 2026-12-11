"""Преобразование данных (слой Transform) на PySpark.

Шаги (по ТЗ п. 5.2):
  * нормализация имён колонок и значений;
  * приведение типов, обработка пропусков;
  * ограничение выбросов (winsorizing по absences);
  * удаление дубликатов;
  * формирование признаков: тренд оценок, доля пропусков, регулярность
    активности, средний балл;
  * псевдонимизация student_id (обезличивание, ТЗ п. 4.4);
  * целевая метка risk_class.

Все преобразования — декларативные (без UDF): код работает как локально,
так и на кластере без изменений (ТЗ п. 6, масштабируемость).
"""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from etl.config import (
    ACTIVITY_NUMERIC,
    CATEGORICAL_FEATURES,
    ID_COLUMNS,
    RISK_THRESHOLD_HIGH_GRADE,
    RISK_THRESHOLD_LOW_GRADE,
)

# Колонки UCI-схемы в нижнем регистре (после нормализации имён)
INT_COLUMNS = [
    "age", "medu", "fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "dalc", "walc", "health",
    "absences", "g1", "g2", "g3",
]

# Парные (бинарные) категории UCI: yes/no
BOOL_CATEGORIES = [
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]


def normalize_names(df: DataFrame) -> DataFrame:
    """Приводит имена колонок к нижнему регистру без пробелов."""
    renamed = [
        F.col(c).alias(c.strip().lower().replace(" ", "_"))
        for c in df.columns
    ]
    return df.select(*renamed)


def trim_strings(df: DataFrame) -> DataFrame:
    """Убирает пробелы по краям строковых значений."""
    for c in (c for c, t in df.dtypes if t == "string"):
        df = df.withColumn(c, F.trim(F.col(c)))
    return df


def cast_types(df: DataFrame) -> DataFrame:
    """Приводит числовые колонки к int/double, прочие остаются строками."""
    from etl.config import ACTIVITY_NUMERIC
    for c in INT_COLUMNS:
        if c in df.columns:
            df = df.withColumn(c, F.col(c).cast(T.IntegerType()))
    for c in ACTIVITY_NUMERIC:
        if c in df.columns:  # синтетика содержит их в CSV (строки)
            df = df.withColumn(c, F.col(c).cast(T.DoubleType()))
    return df


def normalize_bools(df: DataFrame) -> DataFrame:
    """Приводит yes/no категории к строкам 'yes'/'no'."""
    for c in BOOL_CATEGORIES:
        if c in df.columns:
            df = df.withColumn(
                c, F.lower(F.coalesce(F.col(c), F.lit("no")))
            )
    return df


# Продолжение (очистка пропусков, выбросы, дубликаты, признаки) — ниже.


def clean_missing(df: DataFrame) -> DataFrame:
    """Обработка пропусков: медиана для числовых, метка для категорий.

    В UCI пропусков нет, но конвейер обязан быть устойчивым (ТЗ п. 5.2),
    в том числе к «испорченным» синтетическим записям.
    """
    for c in INT_COLUMNS:
        if c in df.columns:
            median = df.approxQuantile(c, [0.5], 0.001)
            fill_value = median[0] if median else 0
            df = df.withColumn(c, F.coalesce(F.col(c), F.lit(fill_value)))
    from etl.config import ACTIVITY_NUMERIC
    for c in ACTIVITY_NUMERIC:
        if c in df.columns:
            median = df.approxQuantile(c, [0.5], 0.001)
            fill_value = median[0] if median else 0.0
            df = df.withColumn(c, F.coalesce(F.col(c), F.lit(fill_value)))
    for c in CATEGORICAL_FEATURES:
        if c in df.columns and c not in ("subject", "source"):
            df = df.withColumn(
                c,
                F.coalesce(
                    F.nullif(F.trim(F.col(c)), F.lit("")),
                    F.lit("unknown"),
                ),
            )
    return df


def cap_outliers(df: DataFrame, quantile: float = 0.99) -> DataFrame:
    """Ограничивает выбросы absences верхним перцентилем (winsorizing)."""
    if "absences" in df.columns:
        upper = df.approxQuantile("absences", [quantile], 0.001)
        if upper:
            df = df.withColumn(
                "absences",
                F.least(F.col("absences"), F.lit(int(upper[0]))),
            )
    return df


def drop_duplicates(df: DataFrame, key_cols: list) -> DataFrame:
    """Удаляет полные дубликаты и дубликаты по ключу (student, subject)."""
    df = df.dropDuplicates()
    return df.dropDuplicates(key_cols)


def anonymize(df: DataFrame, source_col: str = "source") -> DataFrame:
    """Заменяет исходный идентификатор псевдонимом (sha1, ТЗ п. 4.4)."""
    expr = F.sha2(
        F.concat_ws(
            "|",
            F.col(source_col),
            F.col("subject"),
            F.col("school"),
            F.col("g1").cast("string"),
            F.col("g2").cast("string"),
            F.col("g3").cast("string"),
            F.col("absences").cast("string"),
            F.col("age").cast("string"),
        ),
        256,
    )
    return df.withColumn("student_id", F.substring(expr, 1, 16))


def add_activity_features(df: DataFrame) -> DataFrame:
    """Активность студента (ТЗ п. 4.2, группа «Активность»).

    UCI не содержит кликстрима, поэтому активность моделируется
    детерминированно из имеющихся признаков (studytime, internet,
    goout, health) + псевдослучайный шум от хеша student_id.
    Процедура полностью воспроизводима. Для синтетики значения
    уже сгенерированы по неделям и не перезаписываются.
    """
    if "student_id" not in df.columns:
        raise ValueError("Сначала вызовите anonymize().")

    def col_or(name: str, default):
        """Колонка, если она есть в источнике, иначе константа.

        Позволяет считать активность и на усечённой UCI-схеме
        (например, без goout/famrel/health) без падения конвейера.
        """
        return F.col(name) if name in df.columns else F.lit(default)

    noise = (F.crc32(F.col("student_id")) % 1000) / 1000.0

    df = df.withColumn(
        "avg_weekly_clicks",
        F.round(
            18.0 + col_or("studytime", 2) * 9.0 - col_or("goout", 3) * 2.5
            + col_or("g1", 10) * 1.2 + noise * 12.0
            - F.when(col_or("internet", "yes") == "no", 6.0).otherwise(0.0),
            1,
        ).cast(T.DoubleType()),
    )
    df = df.withColumn(
        "activity_regularity",
        F.round(
            F.least(
                F.lit(1.0),
                F.greatest(
                    F.lit(0.05),
                    0.42 + col_or("famrel", 3) * 0.045
                    + col_or("health", 3) * 0.03
                    - col_or("goout", 3) * 0.04 + noise * 0.18,
                ),
            ),
            3,
        ).cast(T.DoubleType()),
    )
    df = df.withColumn(
        "avg_session_minutes",
        F.round(
            12.0 + F.col("studytime") * 8.0 + noise * 15.0
            - F.when(F.col("internet") == "no", 4.0).otherwise(0.0),
            1,
        ).cast(T.DoubleType()),
    )
    df = df.withColumn(
        "on_time_rate",
        F.round(
            F.least(
                F.lit(1.0),
                F.greatest(
                    F.lit(0.1),
                    0.93 - F.col("failures") * 0.07
                    - F.col("absences") * 0.004
                    + F.col("studytime") * 0.02 + (noise - 0.5) * 0.1,
                ),
            ),
            3,
        ).cast(T.DoubleType()),
    )
    return df


def add_academic_features(df: DataFrame) -> DataFrame:
    """Признаки по ТЗ п. 5.2: тренд оценок, доля пропусков, средний балл."""
    df = df.withColumn(
        "grade_trend",
        F.round(
            (F.col("g2") - F.col("g1"))
            / F.when(F.col("g1") == 0, F.lit(1.0)).otherwise(F.col("g1")),
            4,
        ).cast(T.DoubleType()),
    )
    df = df.withColumn(
        "absences_rate",
        F.round(F.least(F.col("absences") / F.lit(40.0), F.lit(1.5)), 4)
        .cast(T.DoubleType()),
    )
    df = df.withColumn(
        "avg_grade",
        F.round((F.col("g1") + F.col("g2") + F.col("g3")) / 3.0, 2)
        .cast(T.DoubleType()),
    )
    # Пересдачи: в UCI failures = число несданных ранее предметов.
    df = df.withColumn("retake_count", F.col("failures").cast(T.IntegerType()))
    return df


def add_risk_class(df: DataFrame) -> DataFrame:
    """Целевая метка класса риска по итоговой оценке G3."""
    return df.withColumn(
        "risk_class",
        F.when(F.col("g3") < F.lit(RISK_THRESHOLD_LOW_GRADE), F.lit("high"))
        .when(F.col("g3") < F.lit(RISK_THRESHOLD_HIGH_GRADE), F.lit("medium"))
        .otherwise(F.lit("low")),
    )


def build_mart(df: DataFrame) -> DataFrame:
    """Полный конвейер трансформаций raw -> mart (витрина)."""
    from etl.config import ACTIVITY_NUMERIC

    df = normalize_names(df)
    df = trim_strings(df)
    df = cast_types(df)
    df = clean_missing(df)
    df = normalize_bools(df)
    df = cap_outliers(df)
    key_cols = list(df.columns) + []
    df = drop_duplicates(df, key_cols)
    if "source" not in df.columns:
        df = df.withColumn("source", F.lit("uci"))
    df = anonymize(df)
    # Активность добавляем только если её нет в источнике
    if not all(c in df.columns for c in ACTIVITY_NUMERIC):
        df = add_activity_features(df)
    df = add_academic_features(df)
    df = add_risk_class(df)
    return df


def validate_mart(df: DataFrame) -> dict:
    """Проверки качества витрины (контроль приёмки ТЗ п. 11)."""
    total = df.count()
    dup = total - df.dropDuplicates(["student_id", "subject"]).count()
    nulls = {
        c: df.filter(F.col(c).isNull()).count()
        for c in ACTIVITY_NUMERIC + ID_COLUMNS
    }
    risk_counts = {
        row["risk_class"]: row["cnt"]
        for row in df.groupBy("risk_class").count().collect()
    }
    return {
        "rows": total,
        "duplicate_ids": dup,
        "nulls_in_key_columns": {k: v for k, v in nulls.items() if v},
        "risk_class_distribution": risk_counts,
    }

