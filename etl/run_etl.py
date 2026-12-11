"""Точка входа ETL-конвейера: одна команда выполняет весь путь данных.

    python -m etl.run_etl [--synthetic] [--no-db]

Этапы:
  1. Extract — чтение UCI и/или синтетики через PySpark;
  2. Transform — очистка, типизация, признаки, метка риска;
  3. Load — запись clean/mart в Parquet + загрузка в PostgreSQL
     (если БД доступна; иначе — предупреждение, результат в Parquet).

На выходе: data/processed/students_clean.parquet,
           data/processed/students_mart.parquet.
"""
from __future__ import annotations

import argparse
import time

from etl.config import (
    CLEAN_PARQUET,
    MART_PARQUET,
    PostgresConfig,
    ensure_dirs,
    safe_console,
)
from etl.extract import get_spark, read_synthetic, read_uci
from etl.load_db import load_clean, load_mart
from etl.transform import build_mart, validate_mart


def write_parquet_safe(df, path) -> None:
    """Пишет Parquet средствами Spark; при проблеме Hadoop на Windows —
    резервный путь через pandas (логика конвейера не меняется)."""
    try:
        df.coalesce(8).write.mode("overwrite").parquet(str(path))
    except Exception as exc:  # noqa: BLE001
        print(f"[etl] Spark-запись не удалась ({type(exc).__name__}: {exc}); "
              "использую резервную запись через pandas.")
        df.toPandas().to_parquet(path, index=False)


def run(include_synthetic: bool = True, use_db: bool = True) -> dict:
    """Выполняет ETL и возвращает сводку (строки, время, статусы)."""
    ensure_dirs()
    safe_console()
    started = time.time()
    spark = get_spark("academic-performance-etl")
    summary: dict = {"extract": {}, "transform": {}, "load": {}}
    try:
        # 1. Extract -----------------------------------------------------
        uci = read_uci(spark)
        summary["extract"]["uci_rows"] = uci.count()
        print(f"[etl] UCI: {summary['extract']['uci_rows']} строк")
        df = uci
        if include_synthetic:
            synth = read_synthetic(spark)
            summary["extract"]["synthetic_rows"] = synth.count()
            print(f"[etl] Синтетика: "
                  f"{summary['extract']['synthetic_rows']} строк")
            # Приводим к общей схеме: берём пересечение колонок
            common = [c for c in uci.columns if c in synth.columns]
            df = uci.select(*common).unionByName(synth.select(*common))

        # 2. Transform ---------------------------------------------------
        mart = build_mart(df)
        report = validate_mart(mart)
        summary["transform"] = report
        print(f"[etl] Витрина: {report['rows']} строк, "
              f"дубликаты id: {report['duplicate_ids']}, "
              f"распределение риска: {report['risk_class_distribution']}")

        # 3. Load --------------------------------------------------------
        write_parquet_safe(mart, MART_PARQUET)
        summary["load"]["mart_parquet"] = str(MART_PARQUET)
        clean = mart.drop(
            "avg_weekly_clicks", "activity_regularity",
            "avg_session_minutes", "on_time_rate", "absences_rate",
            "avg_grade", "grade_trend", "retake_count", "risk_class",
        )
        write_parquet_safe(clean, CLEAN_PARQUET)
        summary["load"]["clean_parquet"] = str(CLEAN_PARQUET)

        if use_db:
            mart_pd = mart.toPandas()
            cfg = PostgresConfig()
            summary["load"]["postgres_mart"] = load_mart(mart_pd, cfg)
            clean_pd = clean.toPandas()
            summary["load"]["postgres_clean"] = load_clean(clean_pd, cfg)

        summary["elapsed_sec"] = round(time.time() - started, 1)
        print(f"[etl] Готово за {summary['elapsed_sec']} с")
        return summary
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="ETL-конвейер")
    parser.add_argument("--no-synthetic", action="store_true",
                        help="обработать только UCI")
    parser.add_argument("--no-db", action="store_true",
                        help="не пытаться писать в PostgreSQL")
    args = parser.parse_args()
    run(include_synthetic=not args.no_synthetic, use_db=not args.no_db)


if __name__ == "__main__":
    main()
