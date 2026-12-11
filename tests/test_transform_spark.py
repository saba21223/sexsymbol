"""Тесты Spark-преобразований на малом DataFrame (локальный Spark)."""
import pytest

pyspark = pytest.importorskip("pyspark")

from etl.extract import get_spark  # noqa: E402
from etl.transform import (  # noqa: E402
    add_academic_features,
    add_risk_class,
    build_mart,
    cast_types,
    normalize_names,
)


@pytest.fixture(scope="module")
def spark():
    session = get_spark("transform-tests")
    yield session
    session.stop()


@pytest.fixture
def raw_df(spark):
    data = [
        ("GP", "F", "16", "2", "3", "2", "4", "0", "6", "10", "yes", "20",
         "12", "14", "math", "uci"),
        ("GP", "M", "17", "1", "1", "3", "2", "2", "3", "8", "no", "40",
         "8", "7", "math", "uci"),
    ]
    cols = ["school", "sex", "age", "Medu", "Fedu", "traveltime",
            "studytime", "failures", "freetime", "absences", "higher",
            "G1", "G2", "G3", "subject", "source"]
    return spark.createDataFrame(data, cols)


def test_normalize_and_cast(raw_df):
    df = normalize_names(raw_df)
    assert "medu" in df.columns and "g1" in df.columns
    df = cast_types(df)
    types = dict(df.dtypes)
    assert types["age"] == "int"
    assert types["g3"] == "int"


def test_risk_class(spark, raw_df):
    df = add_risk_class(
        add_academic_features(cast_types(normalize_names(raw_df)))
    )
    rows = {r["subject"] + r["sex"]: r["risk_class"]
            for r in df.collect()}
    # G3=14 -> low; G3=7 -> high
    assert rows["mathF"] == "low"
    assert rows["mathM"] == "high"


def test_build_mart_full(raw_df):
    mart = build_mart(raw_df)
    for col in ("student_id", "risk_class", "grade_trend",
                "absences_rate", "avg_grade", "retake_count",
                "avg_weekly_clicks", "activity_regularity"):
        assert col in mart.columns, f"нет колонки {col}"
    row = mart.filter("sex = 'M'").first()
    assert row.risk_class == "high"
    assert row.avg_grade == round((8 + 7 + 7) / 3, 2)
