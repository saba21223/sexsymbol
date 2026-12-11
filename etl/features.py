"""Общая логика признаков и меток, не зависящая от движка (Spark/pandas).

Функции чистые: принимают и возвращают pandas-объекты или скаляры.
Используются генератором синтетики, тестами и Spark-конвейером
(константы-пороги — одни и те же для обоих движков).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from etl.config import (
    RISK_THRESHOLD_HIGH_GRADE,
    RISK_THRESHOLD_LOW_GRADE,
)

# Имена классов риска в порядке возрастания «опасности»
RISK_LABELS = ("low", "medium", "high")


def risk_class_from_grade(grade: float) -> str:
    """Класс риска по итоговой оценке (см. etl.config)."""
    if grade is None or (isinstance(grade, float) and np.isnan(grade)):
        return "unknown"
    if grade < RISK_THRESHOLD_LOW_GRADE:
        return "high"
    if grade < RISK_THRESHOLD_HIGH_GRADE:
        return "medium"
    return "low"


def risk_class_series(grades: pd.Series) -> pd.Series:
    """Векторная версия для pandas. Пропуски -> 'unknown'."""
    result = pd.cut(
        grades,
        bins=[-np.inf, RISK_THRESHOLD_LOW_GRADE - 1e-9,
              RISK_THRESHOLD_HIGH_GRADE - 1e-9, np.inf],
        labels=["high", "medium", "low"],
        ordered=False,
    )
    return result.astype(object).where(grades.notna(), "unknown")


def cap_outliers(series: pd.Series, quantile: float = 0.99) -> pd.Series:
    """Ограничивает выбросы сверху верхним перцентилем (winsorizing)."""
    upper = series.quantile(quantile)
    return series.clip(upper=upper)


def impute_numeric(series: pd.Series) -> pd.Series:
    """Заполнение пропусков медианой."""
    return series.fillna(series.median())


def impute_categorical(series: pd.Series) -> pd.Series:
    """Заполнение пропусков и пустых строк категорий модой, затем
    служебной меткой 'unknown' (если моды нет). Валидные значения
    не изменяются."""
    valid = series.dropna()
    valid = valid[valid.astype(str) != ""]
    mode = valid.mode()
    fill = mode.iloc[0] if len(mode) else "unknown"
    filled = series.mask(series.isna() | (series.astype(str) == ""), fill)
    return filled.astype(str)


def grade_trend(g1: pd.Series, g2: pd.Series) -> pd.Series:
    """Нормированный тренд оценок: положительный — рост успеваемости."""
    return ((g2 - g1) / g1.replace(0, np.nan)).fillna(0.0)


def absence_rate(absences: pd.Series, cap: float = 40.0) -> pd.Series:
    """Доля пропусков: нормируем число пропусков на «максимум» cap."""
    return (absences / cap).clip(0.0, 1.5)


def activity_regularity_from_weekly(weekly: np.ndarray) -> np.ndarray:
    """Регулярность активности по неделям: 1 - нормированное СКО.

    weekly — массив (n_students, n_weeks). Ровная работа каждую неделю
    даёт значение около 1, «рывками» — близкое к 0.
    """
    weekly = np.asarray(weekly, dtype=float)
    std = weekly.std(axis=1, ddof=0)
    mean = weekly.mean(axis=1)
    cv = np.divide(std, mean, out=np.zeros_like(std), where=mean > 0)
    return np.clip(1.0 - cv, 0.0, 1.0)
