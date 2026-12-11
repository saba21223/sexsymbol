"""Разведочный анализ данных (EDA) — ТЗ п. 5.3.

Выполняется по витрине data/processed/students_mart.parquet:
  * описательная статистика, распределения;
  * корреляции числовых признаков;
  * сравнение групп (предмет, пол, тип проживания, образование родителей);
  * аномалии (z-score > 3);
  * графики в outputs/figures, сводка в outputs/eda_summary.csv.

Запуск:  python -m analysis.eda
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from etl.config import (
    EDA_SUMMARY_CSV,
    FIGURES_DIR,
    MART_PARQUET,
    NUMERIC_FEATURES,
    ensure_dirs,
    safe_console,
)


def load_mart() -> pd.DataFrame:
    if not MART_PARQUET.exists():
        raise FileNotFoundError(
            f"{MART_PARQUET} не найден — сначала выполните python -m etl.run_etl"
        )
    return pd.read_parquet(MART_PARQUET)


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in NUMERIC_FEATURES + ["g3"] if c in df.columns]
    stats = df[cols].describe().T
    stats["skew"] = df[cols].skew()
    return stats


def plot_grade_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df, x="g3", hue="subject", multiple="dodge",
                 bins=21, ax=ax)
    ax.set_title("Распределение итоговой оценки (G3) по предметам")
    ax.set_xlabel("Итоговая оценка G3")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "grade_distribution.png", dpi=130)
    plt.close(fig)


def plot_correlations(df: pd.DataFrame) -> None:
    cols = [c for c in NUMERIC_FEATURES + ["g3"] if c in df.columns]
    corr = df[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Корреляции числовых признаков")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlations.png", dpi=130)
    plt.close(fig)
    return corr["g3"].drop("g3").sort_values(key=abs, ascending=False)

# Продолжение EDA — ниже.


def plot_activity_vs_grade(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.regplot(df, x="avg_weekly_clicks", y="g3", ax=axes[0],
                scatter_kws={"s": 4, "alpha": 0.15}, line_kws={"color": "red"})
    axes[0].set_title("Активность (клики/нед) vs G3")
    sns.regplot(df, x="activity_regularity", y="g3", ax=axes[1],
                scatter_kws={"s": 4, "alpha": 0.15}, line_kws={"color": "red"})
    axes[1].set_title("Регулярность активности vs G3")
    sns.regplot(df, x="absences", y="g3", ax=axes[2],
                scatter_kws={"s": 4, "alpha": 0.15}, line_kws={"color": "red"})
    axes[2].set_title("Пропуски vs G3")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "activity_vs_grade.png", dpi=130)
    plt.close(fig)


def plot_risk_distribution(df: pd.DataFrame) -> None:
    order = ["low", "medium", "high"]
    counts = df["risk_class"].value_counts().reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(["низкий", "средний", "высокий"], counts.values,
           color=["#2e7d32", "#f9a825", "#c62828"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{int(v)}", ha="center", va="bottom")
    ax.set_title("Распределение классов риска")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "risk_distribution.png", dpi=130)
    plt.close(fig)


def compare_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Средний балл по группам: предмет, пол, проживание, образование."""
    rows = []
    groups = {
        "subject": df.groupby("subject")["g3"].mean(),
        "sex": df.groupby("sex")["g3"].mean(),
        "address": df.groupby("address")["g3"].mean(),
        "medu": df.groupby("medu")["g3"].mean(),
        "schoolsup": df.groupby("schoolsup")["g3"].mean(),
    }
    for name, series in groups.items():
        for value, mean in series.items():
            rows.append({"group": name, "value": str(value),
                         "mean_g3": round(float(mean), 2)})
    return pd.DataFrame(rows)


def find_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Записи с |z| > 3 хотя бы по одному числовому признаку."""
    cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    z = (df[cols] - df[cols].mean()) / df[cols].std().replace(0, np.nan)
    mask = (z.abs() > 3).any(axis=1)
    return df.loc[mask, ["student_id", "subject", "g3", "absences",
                         "avg_weekly_clicks"]].head(200)


def run() -> dict:
    ensure_dirs()
    safe_console()
    df = load_mart()
    summary: dict = {"rows": int(len(df))}
    stats = descriptive_stats(df)
    stats.round(2).to_csv(EDA_SUMMARY_CSV)
    print(stats.round(2).to_string())

    plot_grade_distribution(df)
    top_corr = plot_correlations(df)
    plot_activity_vs_grade(df)
    plot_risk_distribution(df)
    groups = compare_groups(df)
    anomalies = find_anomalies(df)
    groups.to_csv(FIGURES_DIR.parent / "group_means.csv", index=False)
    anomalies.to_csv(FIGURES_DIR.parent / "anomalies.csv", index=False)

    summary["top_correlations_with_g3"] = {
        k: round(float(v), 3) for k, v in top_corr.head(10).items()
    }
    summary["group_means"] = groups.to_dict("records")
    (FIGURES_DIR.parent / "eda_findings.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[eda] Топ-10 корреляций с G3:")
    print(top_corr.head(10).round(3).to_string())
    print(f"[eda] Графики: {FIGURES_DIR}")
    return summary


if __name__ == "__main__":
    run()

