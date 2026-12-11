"""Прогноз для новых данных — ТЗ п. 5.4 (сохранённая модель).

Загружает лучшую модель (pipeline с препроцессингом) и делает прогноз:
  * класс риска + вероятности — для классификатора;
  * итоговую оценку — для регрессора.

Запуск:
    python -m models.predict path/to/new_students.csv [--task clf]
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from etl.config import (
    BEST_CLF_MODEL,
    BEST_REG_MODEL,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    safe_console,
)


def load_model(task: str = "clf"):
    path = BEST_CLF_MODEL if task == "clf" else BEST_REG_MODEL
    if not path.exists():
        raise FileNotFoundError(
            f"Модель {path} не найдена — выполните python -m models.train"
        )
    return joblib.load(path)


def predict_dataframe(df: pd.DataFrame, task: str = "clf") -> pd.DataFrame:
    """Добавляет к DataFrame столбцы прогноза."""
    model = load_model(task)
    feature_cols = [
        c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if c in df.columns
    ]
    X = df[feature_cols].copy()
    out = df.copy()
    if task == "clf":
        out["predicted_risk"] = model.predict(X)
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        for i, cls in enumerate(classes):
            out[f"prob_{cls}"] = proba[:, i].round(4)
    else:
        out["predicted_g3"] = model.predict(X).round(2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Прогноз новых данных")
    parser.add_argument("input", help="CSV-файл с новыми данными")
    parser.add_argument("--task", choices=["clf", "reg"], default="clf")
    parser.add_argument("--output", default=None,
                        help="куда сохранить результат")
    args = parser.parse_args()
    safe_console()
    df = pd.read_csv(args.input)
    result = predict_dataframe(df, task=args.task)
    out_path = args.output or (
        args.input.rsplit(".", 1)[0] + f"_predictions_{args.task}.csv"
    )
    result.to_csv(out_path, index=False)
    print(f"[predict] Сохранено: {out_path} ({len(result)} строк)")


if __name__ == "__main__":
    main()
