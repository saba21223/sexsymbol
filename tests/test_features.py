"""Тесты общей логики признаков (etl.features)."""
import numpy as np
import pandas as pd
import pytest

from etl.features import (
    absence_rate,
    activity_regularity_from_weekly,
    cap_outliers,
    grade_trend,
    impute_categorical,
    impute_numeric,
    risk_class_from_grade,
    risk_class_series,
)


def test_risk_class_boundaries():
    assert risk_class_from_grade(0) == "high"
    assert risk_class_from_grade(9.99) == "high"
    assert risk_class_from_grade(10) == "medium"
    assert risk_class_from_grade(13.99) == "medium"
    assert risk_class_from_grade(14) == "low"
    assert risk_class_from_grade(20) == "low"


def test_risk_class_series():
    s = pd.Series([5, 11, 16, np.nan])
    result = risk_class_series(s)
    assert list(result) == ["high", "medium", "low", "unknown"]


def test_cap_outliers():
    s = pd.Series([0, 5, 10, 1000])
    capped = cap_outliers(s, quantile=0.75)
    assert capped.max() == s.quantile(0.75)
    assert capped.min() == 0


def test_impute_numeric_median():
    s = pd.Series([1.0, 2.0, np.nan, 4.0])
    assert impute_numeric(s).isna().sum() == 0
    assert impute_numeric(s).iloc[2] == 2.0


def test_impute_categorical():
    """Пропуски (None) и пустые строки -> мода; валидные значения
    и служебные метки сохраняются (см. docstring impute_categorical)."""
    s = pd.Series(["a", "a", "b", None, ""])
    result = impute_categorical(s)
    assert list(result) == ["a", "a", "b", "a", "a"]
    assert result.map(type).eq(str).all()


def test_impute_categorical_all_missing():
    """Если моды нет (все значения пропущены) — служебная метка unknown."""
    s = pd.Series([None, "", None])
    result = impute_categorical(s)
    assert list(result) == ["unknown", "unknown", "unknown"]


def test_grade_trend():
    g1 = pd.Series([10.0, 10.0, 0.0])
    g2 = pd.Series([12.0, 8.0, 5.0])
    trend = grade_trend(g1, g2)
    assert trend.iloc[0] == pytest.approx(0.2)
    assert trend.iloc[1] == pytest.approx(-0.2)
    assert trend.iloc[2] == 0.0  # деление на ноль обработано


def test_absence_rate_bounds():
    s = pd.Series([0, 20, 40, 100])
    rate = absence_rate(s)
    assert rate.min() == 0.0
    assert rate.max() == 1.5
    assert rate.iloc[1] == pytest.approx(0.5)


def test_activity_regularity():
    steady = np.tile([10.0, 10.0, 10.0], (3, 1))
    erratic = np.tile([0.0, 30.0, 0.0], (3, 1))
    r_steady = activity_regularity_from_weekly(steady)
    r_erratic = activity_regularity_from_weekly(erratic)
    assert (r_steady > r_erratic).all()
    assert r_steady.max() <= 1.0
    assert r_erratic.min() >= 0.0
