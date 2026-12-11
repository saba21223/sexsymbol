"""Интеграционный тест обучения моделей на малой выборке."""
import json

import pandas as pd

from models.train import (
    build_preprocessor,
    classification_metrics,
    regression_metrics,
    train,
)


def test_metrics_shapes():
    reg = regression_metrics([1, 2, 3], [1.1, 1.9, 3.2])
    assert set(reg) == {"MAE", "RMSE", "R2"}
    clf = classification_metrics(
        ["low", "high", "medium"],
        ["low", "high", "low"],
        y_proba=[[0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.3, 0.3, 0.4]],
    )
    assert "Accuracy" in clf and "Recall_high" in clf


def test_preprocessor_output():
    df = pd.DataFrame({
        "age": [16, 17], "medu": [2, 3], "studytime": [2, 3],
        "sex": ["F", "M"], "school": ["GP", "MS"],
    })
    prep = build_preprocessor(df[["age", "medu", "studytime", "sex",
                                  "school"]])
    out = prep.fit_transform(df)
    assert out.shape[0] == 2
    assert out.shape[1] >= 5  # 3 числовых + one-hot категории


def test_train_end_to_end(tmp_path, monkeypatch):
    """Полный цикл обучения на ~600 строках с записью артефактов."""
    import etl.config as config
    import models.train as train_mod

    if config.MART_PARQUET.exists():
        df = pd.read_parquet(config.MART_PARQUET).sample(
            n=600, random_state=42)
    else:
        # Витрина ещё не построена ETL — берём данные из штатного
        # генератора синтетики, чтобы тест был самодостаточным.
        from scripts.generate_synthetic import generate_dataframe
        df = generate_dataframe(600)
    monkeypatch.setattr(train_mod, "MART_PARQUET",
                        config.MART_PARQUET)
    monkeypatch.setattr(
        train_mod, "load_mart", lambda: df
    )
    monkeypatch.setattr(train_mod, "METRICS_JSON",
                        tmp_path / "metrics.json")
    monkeypatch.setattr(train_mod, "BEST_REG_MODEL",
                        tmp_path / "reg.joblib")
    monkeypatch.setattr(train_mod, "BEST_CLF_MODEL",
                        tmp_path / "clf.joblib")

    results = train(task="both")
    assert "classification" in results and "regression" in results
    saved = json.loads((tmp_path / "metrics.json").read_text("utf-8"))
    assert "best_model" in saved["classification"]
    assert (tmp_path / "clf.joblib").exists()
    # Лучшая модель должна превосходить baseline по R2
    assert (saved["regression"]["best_test_R2"]
            > saved["regression"]["models"]["baseline_mean"]["R2"])
