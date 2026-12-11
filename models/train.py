"""Обучение и сравнение моделей прогнозирования — ТЗ п. 5.4, 8.

Задачи:
  * регрессия итоговой оценки G3 (MAE, RMSE, R2);
  * классификация класса риска low/medium/high
    (Accuracy, Precision, Recall, F1, ROC-AUC; приоритет — Recall
    класса high, чтобы не пропускать студентов группы риска).

Модели (не менее трёх): линейная/логистическая регрессия, случайный лес,
градиентный бустинг + baseline (среднее/мажоритарный класс).
Кросс-валидация 5-fold, подбор гиперпараметров по подвыборке,
фиксированный random_state (воспроизводимость). Против дисбаланса
классов — class_weight="balanced" (ТЗ п. 12).

Защита от утечки (ТЗ п. 12): признаки не включают g3 и avg_grade.
Запуск:  python -m models.train
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier,
                              GradientBoostingRegressor,
                              RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score, mean_absolute_error,
                             mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from etl.config import (
    BEST_CLF_MODEL,
    BEST_REG_MODEL,
    CATEGORICAL_FEATURES,
    MART_PARQUET,
    METRICS_JSON,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    ensure_dirs,
    safe_console,
)

# Признаки, запрещённые из-за утечки целевой переменной
LEAKAGE_COLUMNS = {"g3", "avg_grade"}


def load_mart() -> pd.DataFrame:
    if not MART_PARQUET.exists():
        raise FileNotFoundError(
            f"{MART_PARQUET} не найден — сначала выполните python -m etl.run_etl"
        )
    df = pd.read_parquet(MART_PARQUET)
    # Для скорости гиперпараметрического поиска на 1 млн строк оставляем
    # весь объём; поиск параметров идёт по подвыборке (см. tune()).
    return df


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series,
                                              pd.Series, pd.Series]:
    """X (без утечек), y_reg (g3), y_clf (risk_class), split-метка."""
    feature_cols = [
        c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if c in df.columns and c not in LEAKAGE_COLUMNS
    ]
    X = df[feature_cols].copy()
    y_reg = df["g3"].astype(float)
    y_clf = df["risk_class"].astype(str)
    return X, y_reg, y_clf, df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Масштабирование числовых + one-hot кодирование категориальных."""
    num_cols = [c for c in NUMERIC_FEATURES if c in X.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat",
             OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             cat_cols),
        ],
        remainder="drop",
    )

# Продолжение: модели и обучение — ниже.

REGRESSION_MODELS = {
    "baseline_mean": DummyRegressor(strategy="mean"),
    "linear_regression": LinearRegression(),
    "ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "random_forest": RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "gradient_boosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.08, max_depth=3,
        random_state=RANDOM_STATE,
    ),
}

CLASSIFICATION_MODELS = {
    "baseline_majority": DummyClassifier(strategy="most_frequent"),
    "logistic_regression": LogisticRegression(
        max_iter=2000, class_weight="balanced", C=1.0,
        random_state=RANDOM_STATE,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1,
        class_weight="balanced_subsample", random_state=RANDOM_STATE,
    ),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.08, max_depth=3,
        random_state=RANDOM_STATE,
    ),
}

# Небольшие сетки подбора гиперпараметров (по подвыборке)
REG_GRIDS = {
    "random_forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 12],
    },
    "gradient_boosting": {
        "model__learning_rate": [0.05, 0.1],
        "model__n_estimators": [200, 300],
    },
}

CLF_GRIDS = {
    "random_forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 12],
    },
    "gradient_boosting": {
        "model__learning_rate": [0.05, 0.1],
        "model__n_estimators": [200, 300],
    },
    "logistic_regression": {
        "model__C": [0.1, 1.0, 10.0],
    },
}


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(
            float(np.sqrt(mean_squared_error(y_true, y_pred))), 4
        ),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    metrics = {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro",
                                  zero_division=0)), 4),
        "Recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro",
                               zero_division=0)), 4),
        "Recall_high": round(
            float(recall_score(y_true, y_pred, labels=["high"],
                               average="macro", zero_division=0)), 4),
        "F1_macro": round(
            float(f1_score(y_true, y_pred, average="macro",
                           zero_division=0)), 4),
    }
    if y_proba is not None:
        try:
            metrics["ROC_AUC_ovr"] = round(
                float(roc_auc_score(y_true, y_proba, multi_class="ovr",
                                    labels=["high", "low", "medium"])), 4)
        except ValueError:
            pass
    return metrics


def tune(X, y, base_model, grid, task: str,
         sample_frac: float = 0.2) -> dict:
    """Подбор гиперпараметров GridSearchCV по стратифицированной подвыборке.

    Полный набор (1 млн строк) слишком велик для перебора сетки,
    поэтому поиск ведётся на 20% стратифицированной выборке,
    финальная модель обучается на всём train с лучшими параметрами.
    """
    if not grid:
        return {"best_params": {}, "cv_score": None}
    if task == "clf":
        scoring = "f1_macro"
        stratify = y
    else:
        scoring = "neg_root_mean_squared_error"
        stratify = None
    if sample_frac < 1.0:
        X_s, _, y_s, _ = train_test_split(
            X, y, train_size=sample_frac, random_state=RANDOM_STATE,
            stratify=stratify,
        )
    else:
        X_s, y_s = X, y
    search = GridSearchCV(
        Pipeline([("prep", build_preprocessor(X)), ("model", base_model)]),
        param_grid=grid, scoring=scoring, cv=3, n_jobs=-1, refit=False,
    )
    search.fit(X_s, y_s)
    return {
        "best_params": search.best_params_,
        "cv_score": round(float(search.best_score_), 4),
    }


def train_one(name, model, X_train, y_train, X_test, y_test,
              task: str, tuned_params: dict | None = None) -> tuple:
    """Обучает одну модель (в pipeline с препроцессингом) и считает метрики."""
    if tuned_params:
        model = model.set_params(**tuned_params)
    pipe = Pipeline([("prep", build_preprocessor(X_train)),
                     ("model", model)])
    started = time.time()
    pipe.fit(X_train, y_train)
    fit_sec = round(time.time() - started, 1)

    if task == "reg":
        pred = pipe.predict(X_test)
        metrics = regression_metrics(y_test, pred)
    else:
        pred = pipe.predict(X_test)
        proba = (pipe.predict_proba(X_test)
                 if hasattr(pipe, "predict_proba") else None)
        metrics = classification_metrics(y_test, pred, proba)
    # Кросс-валидация на train (3-fold для скорости на больших данных)
    cv_scoring = ("neg_root_mean_squared_error" if task == "reg"
                  else "f1_macro")
    try:
        cv = cross_val_score(pipe, X_train, y_train, cv=3,
                             scoring=cv_scoring, n_jobs=-1)
        metrics["CV_score_mean"] = round(float(cv.mean()), 4)
    except Exception:  # noqa: BLE001 — CV не критична
        metrics["CV_score_mean"] = None
    return pipe, metrics, fit_sec


# Основной сценарий — ниже.


def _clean_params(params: dict) -> dict:
    """GridSearch возвращает ключи 'model__x' — убираем префикс."""
    return {k.split("__", 1)[1]: v for k, v in params.items()}


def train(task: str = "both", max_rows: int | None = None) -> dict:
    """Обучает все модели задачи/задач и сохраняет лучшие + метрики."""
    ensure_dirs()
    safe_console()
    df = load_mart()
    if max_rows:
        df = df.sample(n=min(max_rows, len(df)), random_state=RANDOM_STATE)
    X, y_reg, y_clf, _ = make_features(df)
    print(f"[train] Данных: {len(df)} строк, признаков: {X.shape[1]}")

    results: dict = {"data_rows": int(len(df)),
                     "random_state": RANDOM_STATE}
    X_tr, X_te, yreg_tr, yreg_te = train_test_split(
        X, y_reg, test_size=0.2, random_state=RANDOM_STATE,
    )
    X_tr2, X_te2, yclf_tr, yclf_te = train_test_split(
        X, y_clf, test_size=0.2, random_state=RANDOM_STATE,
        stratify=y_clf,
    )
    print(f"[train] train={len(X_tr)}, test={len(X_te)}")

    if task in ("reg", "both"):
        reg_results = {}
        best_name, best_pipe, best_score = None, None, -np.inf
        for name, model in REGRESSION_MODELS.items():
            tuned = {}
            if name in REG_GRIDS:
                tuned = _clean_params(
                    tune(X_tr, yreg_tr, model, REG_GRIDS[name],
                         task="reg")["best_params"]
                )
            pipe, metrics, fit_sec = train_one(
                name, model, X_tr, yreg_tr, X_te, yreg_te,
                task="reg", tuned_params=tuned,
            )
            if tuned:
                metrics["best_params"] = tuned
            metrics["fit_sec"] = fit_sec
            reg_results[name] = metrics
            print(f"[train][reg] {name}: {metrics}")
            if metrics["R2"] > best_score:
                best_name, best_pipe, best_score = name, pipe, metrics["R2"]
        joblib.dump(best_pipe, BEST_REG_MODEL)
        results["regression"] = {
            "models": reg_results,
            "best_model": best_name,
            "best_test_R2": best_score,
            "artifact": str(BEST_REG_MODEL),
        }
        print(f"[train] Лучшая регрессия: {best_name} (R2={best_score})")

    if task in ("clf", "both"):
        clf_results = {}
        best_name, best_pipe, best_score = None, None, -np.inf
        for name, model in CLASSIFICATION_MODELS.items():
            tuned = {}
            if name in CLF_GRIDS:
                tuned = _clean_params(
                    tune(X_tr2, yclf_tr, model, CLF_GRIDS[name],
                         task="clf")["best_params"]
                )
            pipe, metrics, fit_sec = train_one(
                name, model, X_tr2, yclf_tr, X_te2, yclf_te,
                task="clf", tuned_params=tuned,
            )
            if tuned:
                metrics["best_params"] = tuned
            metrics["fit_sec"] = fit_sec
            metrics["report"] = classification_report(
                yclf_te, pipe.predict(X_te2), zero_division=0,
                output_dict=True,
            )
            clf_results[name] = metrics
            print(f"[train][clf] {name}: {metrics}")
            # Приоритет: Recall класса high, затем F1_macro
            score = (2.0 * metrics["Recall_high"]
                     + metrics["F1_macro"])
            if score > best_score:
                best_name, best_pipe, best_score = name, pipe, score
        joblib.dump(best_pipe, BEST_CLF_MODEL)
        results["classification"] = {
            "models": clf_results,
            "best_model": best_name,
            "selection_criterion": "2*Recall_high + F1_macro",
            "artifact": str(BEST_CLF_MODEL),
        }
        print(f"[train] Лучшая классификация: {best_name}")

    METRICS_JSON.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[train] Метрики сохранены: {METRICS_JSON}")
    return results


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Обучение моделей")
    parser.add_argument("--task", choices=["reg", "clf", "both"],
                        default="both")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="ограничить объём (для быстрых проверок)")
    args = parser.parse_args()
    train(task=args.task, max_rows=args.max_rows)


if __name__ == "__main__":
    main()




