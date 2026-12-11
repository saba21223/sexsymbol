"""Загрузка в PostgreSQL (слой Load).

Хранилище — три слоя (ТЗ п. 5.1):
  raw.students_raw      — данные источников «как есть»;
  clean.students_clean  — очищенные и типизированные данные;
  mart.students_mart    — витрина признаков для аналитики и ML.

Параметры подключения берутся только из переменных окружения
(PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD). Быстрая массовая
загрузка — через COPY FROM STDIN.
"""
from __future__ import annotations

import io
import time
from typing import Iterable, List

import pandas as pd

from etl.config import PostgresConfig

RAW_TABLE = ("raw", "students_raw")
CLEAN_TABLE = ("clean", "students_clean")
MART_TABLE = ("mart", "students_mart")

# Порядок колонок для COPY в mart (совпадает с DDL)
MART_COPY_COLUMNS: List[str] = [
    "student_id", "subject", "source",
    "age", "medu", "fedu", "traveltime", "studytime", "failures",
    "retake_count", "famrel", "freetime", "goout", "dalc", "walc",
    "health", "absences", "absences_rate", "g1", "g2", "g3",
    "avg_grade", "grade_trend", "avg_weekly_clicks",
    "activity_regularity", "avg_session_minutes", "on_time_rate",
    "school", "sex", "address", "famsize", "pstatus",
    "mjob", "fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
    "risk_class",
]

CLEAN_COPY_COLUMNS: List[str] = [
    "student_id", "subject", "source", "age", "medu", "fedu",
    "traveltime", "studytime", "failures", "famrel", "freetime",
    "goout", "dalc", "walc", "health", "absences", "g1", "g2", "g3",
    "school", "sex", "address", "famsize", "pstatus", "mjob", "fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]


def connect(cfg: PostgresConfig):
    """Подключение к PostgreSQL; None — если недоступно."""
    try:
        import psycopg2
    except ImportError:
        print("[db] psycopg2 не установлен — загрузка в БД пропущена.")
        return None
    try:
        conn = psycopg2.connect(
            host=cfg.host, port=cfg.port, dbname=cfg.dbname,
            user=cfg.user, password=cfg.password,
            connect_timeout=5,
        )
        conn.autocommit = True
        return conn
    except Exception as exc:  # noqa: BLE001
        print(f"[db] PostgreSQL недоступен ({exc}) — загрузка пропущена. "
              "Данные сохранены в Parquet; как поднять БД — см. README.")
        return None


def copy_dataframe(
    conn,
    df: pd.DataFrame,
    schema: str,
    table: str,
    columns: Iterable[str],
    batch_size: int = 100_000,
) -> int:
    """Массовая загрузка DataFrame через COPY FROM STDIN (CSV-поток)."""
    columns = list(columns)
    df = df[columns]
    total = 0
    with conn.cursor() as cur:
        cur.execute(f"TRUNCATE TABLE {schema}.{table}")
        for start in range(0, len(df), batch_size):
            chunk = df.iloc[start:start + batch_size]
            buffer = io.StringIO()
            chunk.to_csv(
                buffer, index=False, header=False, na_rep="",
                float_format="%.6g",
            )
            buffer.seek(0)
            cur.copy_expert(
                f"COPY {schema}.{table} ({', '.join(columns)}) "
                f"FROM STDIN WITH (FORMAT csv, NULL '')",
                buffer,
            )
            total += len(chunk)
    return total

# Продолжение (DDL, load_mart, load_clean) — ниже.

DDL_STATEMENTS = [
    "CREATE SCHEMA IF NOT EXISTS raw",
    "CREATE SCHEMA IF NOT EXISTS clean",
    "CREATE SCHEMA IF NOT EXISTS mart",
    """
    CREATE TABLE IF NOT EXISTS raw.students_raw (
        student_key BIGSERIAL PRIMARY KEY,
        payload JSONB NOT NULL,
        source TEXT NOT NULL DEFAULT 'uci',
        loaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS clean.students_clean (
        student_id TEXT NOT NULL,
        subject TEXT NOT NULL,
        source TEXT NOT NULL,
        age INT, medu INT, fedu INT, traveltime INT, studytime INT,
        failures INT, famrel INT, freetime INT, goout INT,
        dalc INT, walc INT, health INT, absences INT,
        g1 INT, g2 INT, g3 INT,
        school TEXT, sex TEXT, address TEXT, famsize TEXT, pstatus TEXT,
        mjob TEXT, fjob TEXT, reason TEXT, guardian TEXT,
        schoolsup TEXT, famsup TEXT, paid TEXT, activities TEXT,
        nursery TEXT, higher TEXT, internet TEXT, romantic TEXT,
        loaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (student_id, subject)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS mart.students_mart (
        student_id TEXT NOT NULL,
        subject TEXT NOT NULL,
        source TEXT NOT NULL,
        age INT, medu INT, fedu INT, traveltime INT, studytime INT,
        failures INT, retake_count INT,
        famrel INT, freetime INT, goout INT, dalc INT, walc INT,
        health INT, absences INT, absences_rate DOUBLE PRECISION,
        g1 INT, g2 INT, g3 INT, avg_grade DOUBLE PRECISION,
        grade_trend DOUBLE PRECISION,
        avg_weekly_clicks DOUBLE PRECISION,
        activity_regularity DOUBLE PRECISION,
        avg_session_minutes DOUBLE PRECISION,
        on_time_rate DOUBLE PRECISION,
        school TEXT, sex TEXT, address TEXT, famsize TEXT, pstatus TEXT,
        mjob TEXT, fjob TEXT, reason TEXT, guardian TEXT,
        schoolsup TEXT, famsup TEXT, paid TEXT, activities TEXT,
        nursery TEXT, higher TEXT, internet TEXT, romantic TEXT,
        risk_class TEXT NOT NULL,
        loaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (student_id, subject)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_mart_risk ON mart.students_mart (risk_class)",
    "CREATE INDEX IF NOT EXISTS idx_mart_subject ON mart.students_mart (subject)",
]


def apply_ddl(conn) -> None:
    """Создаёт схемы и таблицы (идемпотентно)."""
    with conn.cursor() as cur:
        for stmt in DDL_STATEMENTS:
            cur.execute(stmt)


def load_mart(mart_df: pd.DataFrame, cfg: PostgresConfig) -> bool:
    """Загружает витрину в mart.students_mart. True — успех."""
    conn = connect(cfg)
    if conn is None:
        return False
    started = time.time()
    try:
        apply_ddl(conn)
        cols = [c for c in MART_COPY_COLUMNS if c in mart_df.columns]
        inserted = copy_dataframe(conn, mart_df, *MART_TABLE, columns=cols)
        print(f"[db] Загружено {inserted} строк в mart.students_mart "
              f"за {time.time() - started:.1f} с")
        return True
    finally:
        conn.close()


def load_clean(clean_df: pd.DataFrame, cfg: PostgresConfig,
               limit: int = 200_000) -> bool:
    """Загружает очищенный слой (первые limit строк для экономии)."""
    conn = connect(cfg)
    if conn is None:
        return False
    try:
        apply_ddl(conn)
        sample = clean_df.head(limit)
        cols = [c for c in CLEAN_COPY_COLUMNS if c in sample.columns]
        inserted = copy_dataframe(conn, sample, *CLEAN_TABLE, columns=cols)
        print(f"[db] Загружено {inserted} строк в clean.students_clean")
        return True
    finally:
        conn.close()

