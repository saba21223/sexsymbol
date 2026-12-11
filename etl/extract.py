"""Извлечение данных (слой Extract).

Источники:
  * UCI Student Performance (student-mat.csv, student-por.csv, sep=';');
  * синтетический набор data/raw/synthetic/*.csv (1 млн+ строк).

Чтение выполняется средствами PySpark. Файлы читаются со схемой
"всё строкой" — приведение типов и нормализация имен выполняются на
следующем шаге конвейера (transform).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StringType

from etl.config import RAW_SYNTH_DIR, RAW_UCI_DIR, safe_console

UCI_FILES = {
    "math": RAW_UCI_DIR / "student-mat.csv",
    "portuguese": RAW_UCI_DIR / "student-por.csv",
}


def ensure_java() -> None:
    """Гарантирует наличие JAVA_HOME для PySpark на Windows."""
    if os.getenv("JAVA_HOME") and Path(os.environ["JAVA_HOME"]).exists():
        return
    java = shutil.which("java")
    if java is None:
        raise RuntimeError(
            "Java не найдена. Установите JDK 17/21 (Temurin) и задайте JAVA_HOME."
        )
    resolved = Path(java).resolve()
    # .../bin/java.exe -> .../
    os.environ["JAVA_HOME"] = str(resolved.parent.parent)
    os.environ["PATH"] = f"{os.environ['JAVA_HOME']}\\bin;{os.environ['PATH']}"


def get_spark(app_name: str = "academic-performance-etl") -> SparkSession:
    """Создаёт локальную Spark-сессию (работает и локально, и на кластере)."""
    ensure_java()
    safe_console()
    # Воркер Spark должен использовать тот же интерпретатор Python, что и
    # драйвер: без этого на Windows воркер может выбрать другой Python
    # и завершиться с «Python worker exited unexpectedly (crashed)».
    import sys

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (
        SparkSession.builder
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )


def read_csv_all_strings(
    spark: SparkSession,
    path: Path,
    sep: str = ",",
) -> DataFrame:
    """Читает CSV, приводя все колонки к STRING (типы зададим в transform)."""
    header_df = (
        spark.read.option("header", True).option("sep", sep)
        .option("encoding", "UTF-8")
        .csv(str(path))
        .limit(0)
    )
    cols = header_df.columns
    schema = ", ".join(f"`{c}` STRING" for c in cols)
    return (
        spark.read
        .option("header", True)
        .option("sep", sep)
        .option("encoding", "UTF-8")
        .option("mode", "PERMISSIVE")
        .schema(schema)
        .csv(str(path))
    )


def read_uci(spark: SparkSession) -> DataFrame:
    """Загружает оба файла UCI и добавляет колонку subject."""
    frames = []
    for subject, path in UCI_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Не найден {path}. Запустите scripts/download_uci.py"
            )
        df = read_csv_all_strings(spark, path, sep=";")
        frames.append(df.withColumn("subject", F.lit(subject)))
    result = frames[0]
    for df in frames[1:]:
        result = result.unionByName(df)
    return result


def read_synthetic(spark: SparkSession) -> DataFrame:
    """Загружает все части синтетического набора (при наличии)."""
    files = sorted(RAW_SYNTH_DIR.glob("synthetic_part_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"В {RAW_SYNTH_DIR} нет файлов synthetic_part_*.csv. "
            "Запустите scripts/generate_synthetic.py"
        )
    df = read_csv_all_strings(spark, files[0], sep=",")
    for path in files[1:]:
        df = df.unionByName(read_csv_all_strings(spark, path, sep=","))
    return df


def smoke_test() -> int:
    """Быстрая проверка Spark: сессия + счёт строк первого файла UCI."""
    spark = get_spark("spark-smoke-test")
    try:
        path = UCI_FILES["math"]
        if not path.exists():
            print(f"[smoke] UCI-файл отсутствует ({path}); Spark запустился, "
                  "но данных нет — это нормально до шага download_uci.")
            return 0
        df = read_csv_all_strings(spark, path, sep=";")
        count = df.count()
        print(f"[smoke] OK: Spark прочитал {count} строк из {path.name}")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(smoke_test())
