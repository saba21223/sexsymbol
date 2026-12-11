"""Выявление факторов риска — ТЗ п. 5.5.

Анализ по лучшей классификационной модели:
  * permutation importance на тестовой выборке;
  * встроенная важность признаков дерева (feature_importances_);
  * SHAP-значения (TreeExplainer) — при доступности библиотеки;
  * персональные причины для студентов группы риска
    (топ-3 признака, сдвинувших прогноз в сторону риска).

Результаты: outputs/risk_factors.json, outputs/risk_students.csv.
Запуск:  python -m analysis.risk_factors
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from etl.config import (
    BEST_CLF_MODEL,
    CATEGORICAL_FEATURES,
    MART_PARQUET,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RISK_FACTORS_JSON,
    RISK_STUDENTS_CSV,
    ensure_dirs,
    safe_console,
)
from models.train import LEAKAGE_COLUMNS, make_features

PERMUTATION_SAMPLE = 20000
SHAP_SAMPLE = 2000


def load_data():
    df = pd.read_parquet(MART_PARQUET)
    X, y_reg, y_clf, _ = make_features(df)
    _, X_te, _, y_te = train_test_split(
        X, y_clf, test_size=0.2, random_state=RANDOM_STATE,
        stratify=y_clf,
    )
    return df, X, y_clf, X_te, y_te


def feature_names(pipeline, X: pd.DataFrame) -> list:
    """Имена признаков после препроцессинга (one-hot развёрнуты)."""
    prep = pipeline.named_steps["prep"]
    return list(prep.get_feature_names_out())


def model_importance(pipeline) -> dict:
    """Встроенная важность для древовидных моделей."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return {}
    names = feature_names(pipeline, None)
    imp = model.feature_importances_
    pairs = dict(sorted(zip(names, imp), key=lambda kv: -kv[1]))
    return {k: round(float(v), 4) for k, v in pairs.items()}

# Продолжение — ниже.


def shap_importance(pipeline, X_te: pd.DataFrame) -> dict:
    """Средние |SHAP| по признакам; {} если shap недоступен."""
    try:
        import shap
    except ImportError:
        print("[risk] SHAP не установлен — использую permutation "
              "importance и feature_importances_.")
        return {}
    try:
        model = pipeline.named_steps["model"]
        if not hasattr(model, "estimators_") and not hasattr(
            model, "feature_importances_"
        ):
            return {}
        prep = pipeline.named_steps["prep"]
        sample = X_te.sample(
            n=min(SHAP_SAMPLE, len(X_te)), random_state=RANDOM_STATE
        )
        X_trans = prep.transform(sample)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_trans)
        if isinstance(sv, list):  # мультикласс: список массивов
            values = np.mean([np.abs(v) for v in sv], axis=0)
        else:
            values = np.abs(sv)
        if values.ndim == 3:  # новый формат (n, classes, features)
            values = values.mean(axis=1)
        mean_abs = values.mean(axis=0)
        names = feature_names(pipeline, sample)
        pairs = dict(sorted(zip(names, mean_abs), key=lambda kv: -kv[1]))
        return {k: round(float(v), 4) for k, v in pairs.items()}
    except Exception as exc:  # noqa: BLE001
        print(f"[risk] SHAP не удалось применить: {exc}")
        return {}


def permutation(pipeline, X_te, y_te) -> dict:
    """Permutation importance на подвыборке теста."""
    sample_idx = X_te.sample(
        n=min(PERMUTATION_SAMPLE, len(X_te)), random_state=RANDOM_STATE
    ).index
    X_s = X_te.loc[sample_idx]
    y_s = y_te.loc[sample_idx]
    result = permutation_importance(
        pipeline, X_s, y_s, n_repeats=5, random_state=RANDOM_STATE,
        n_jobs=-1, scoring="f1_macro",
    )
    pairs = dict(sorted(zip(X_s.columns, result.importances_mean),
                        key=lambda kv: -kv[1]))
    return {k: round(float(v), 5) for k, v in pairs.items()}


def personal_reasons(pipeline, df: pd.DataFrame, X: pd.DataFrame,
                     top_n: int = 200) -> pd.DataFrame:
    """Список студентов группы риска с главными причинами (ТЗ п. 5.5).

    Причина: вклад признака в прогноз конкретного студента. Если доступен
    SHAP — берутся его значения; иначе эвристика: стандартизированное
    отклонение признака студента от среднего, умноженное на глобальную
    важность признака.
    """
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    proba = pipeline.predict_proba(X)
    classes = list(pipeline.classes_)
    high_idx = classes.index("high") if "high" in classes else 0
    risk_score = proba[:, high_idx]
    order = np.argsort(-risk_score)[:top_n]
    X_s = X.iloc[order]
    scores = risk_score[order]
    ids = df.iloc[order]

    reasons_rows = []
    global_imp = model_importance(pipeline)
    try:
        X_trans = prep.transform(X_s)
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_trans)
        if isinstance(sv, list):
            sv = np.stack(sv, axis=0)  # (classes, n, features)
            cls_i = classes.index("high") if "high" in classes else 0
            sv = sv[cls_i]
        elif sv.ndim == 3:
            cls_i = classes.index("high") if "high" in classes else 0
            sv = sv[:, cls_i, :]
        names = feature_names(pipeline, X_s)
        for row in range(len(X_s)):
            pairs = sorted(zip(names, sv[row]), key=lambda kv: -abs(kv[1]))
            reasons_rows.append([
                f"{k} ({'повышает риск' if v > 0 else 'снижает риск'}: "
                f"{abs(v):.2f})"
                for k, v in pairs[:3]
            ])
    except Exception:  # noqa: BLE001 — эвристический fallback
        num_cols = [c for c in NUMERIC_FEATURES if c in X.columns]
        mu = X[num_cols].mean()
        sigma = X[num_cols].std().replace(0, 1)
        base_imp = {k.split("_", 1)[-1]: v for k, v in global_imp.items()}
        for row in range(len(X_s)):
            contrib = ((X_s.iloc[row][num_cols] - mu) / sigma
                       ).mul(pd.Series(base_imp).reindex(num_cols).fillna(0))
            pairs = contrib.abs().sort_values(ascending=False).head(3)
            reasons_rows.append([
                f"{c} (отклонение: {X_s.iloc[row][c]:.2f})"
                for c in pairs.index
            ])

    result = pd.DataFrame({
        "student_id": ids["student_id"].values,
        "subject": ids["subject"].values,
        "g3": ids["g3"].values,
        "risk_score": np.round(scores, 4),
        "top_reasons": ["; ".join(r) for r in reasons_rows],
    })
    return result


def run() -> dict:
    ensure_dirs()
    safe_console()
    if not BEST_CLF_MODEL.exists():
        raise FileNotFoundError(
            "Модель не найдена — выполните python -m models.train"
        )
    pipeline = joblib.load(BEST_CLF_MODEL)
    df, X, y_clf, X_te, y_te = load_data()

    imp_model = model_importance(pipeline)
    imp_perm = permutation(pipeline, X_te, y_te)
    imp_shap = shap_importance(pipeline, X_te)

    # Согласованный рейтинг: нормируем каждый вид важности и усредняем
    def normalize(d: dict) -> dict:
        if not d:
            return {}
        s = sum(abs(v) for v in d.values()) or 1.0
        return {k: abs(v) / s for k, v in d.items()}

    ranks = {}
    for source, mapping in (
        ("model", imp_model), ("permutation", imp_perm), ("shap", imp_shap)
    ):
        for k, v in normalize(mapping).items():
            ranks.setdefault(k, []).append(v)
    combined = {
        k: round(float(np.mean(v)), 4) for k, v in ranks.items()
    }
    combined = dict(sorted(combined.items(), key=lambda kv: -kv[1]))

    risk_students = personal_reasons(pipeline, df, X)
    risk_students.to_csv(RISK_STUDENTS_CSV, index=False)

    output = {
        "combined_top_factors": dict(list(combined.items())[:15]),
        "model_importance_top": dict(list(imp_model.items())[:15]),
        "permutation_top": dict(list(imp_perm.items())[:15]),
        "shap_top": dict(list(imp_shap.items())[:15]),
        "risk_students_file": str(RISK_STUDENTS_CSV),
        "risk_students_rows": int(len(risk_students)),
    }
    RISK_FACTORS_JSON.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[risk] Топ-10 факторов риска:")
    for k, v in list(combined.items())[:10]:
        print(f"  {k}: {v}")
    print(f"[risk] Сохранено: {RISK_FACTORS_JSON}")
    print(f"[risk] Список группы риска: {RISK_STUDENTS_CSV}")
    return output


if __name__ == "__main__":
    run()


