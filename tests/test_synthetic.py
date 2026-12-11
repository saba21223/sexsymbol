"""Тесты генератора синтетических данных."""
import numpy as np
import pandas as pd

from etl.config import ALL_MART_COLUMNS, CATEGORICAL_FEATURES
from scripts.generate_synthetic import generate_dataframe


def test_generate_shape_and_columns():
    df = generate_dataframe(500, seed=123)
    assert len(df) == 500
    for col in ("g1", "g2", "g3", "subject", "source",
                "avg_weekly_clicks", "activity_regularity",
                "avg_session_minutes", "on_time_rate"):
        assert col in df.columns, f"нет колонки {col}"
    assert (df["source"] == "synthetic").all()


def test_generate_value_ranges():
    df = generate_dataframe(2000, seed=7)
    assert df["g3"].between(0, 20).all()
    assert df["g1"].between(0, 20).all()
    assert df["g2"].between(0, 20).all()
    assert df["activity_regularity"].between(0, 1).all()
    assert df["on_time_rate"].between(0, 1).all()
    assert (df["avg_weekly_clicks"] >= 0).all()
    assert df["age"].between(15, 22).all()


def test_generate_reproducible():
    a = generate_dataframe(100, seed=42, part_index=0)
    b = generate_dataframe(100, seed=42, part_index=0)
    pd.testing.assert_frame_equal(a, b)


def test_generate_column_alignment_with_mart():
    """Колонки генератора должны стыковаться со схемой витрины."""
    df = generate_dataframe(50, seed=1)
    mart_cols = set(ALL_MART_COLUMNS)
    missing = [c for c in df.columns if c not in mart_cols]
    # subject и source присутствуют в схеме; ничего лишнего быть не должно
    assert not missing, f"лишние колонки: {missing}"
    assert set(CATEGORICAL_FEATURES) - {"subject", "source"} <= set(
        df.columns)
