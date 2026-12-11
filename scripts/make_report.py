"""Экспорт итогового отчёта в PDF — ТЗ п. 5.6.

Собирает отчёт из артефактов конвейера:
  титульная страница, метрики моделей, ключевые графики EDA,
  топ факторов риска, выдержка из списка группы риска.

Запуск:  python scripts/make_report.py
"""
from __future__ import annotations

import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from etl.config import (
    FIGURES_DIR,
    METRICS_JSON,
    RISK_FACTORS_JSON,
    RISK_STUDENTS_CSV,
    REPORT_PDF,
    ensure_dirs,
    safe_console,
)


def page_cover(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.5, 0.78,
             "Система анализа и прогнозирования\nакадемической успеваемости",
             ha="center", fontsize=18, weight="bold")
    fig.text(0.5, 0.66,
             "Курсовой проект по дисциплине «Большие данные»\n"
             "Обработка учебных данных и выявление факторов риска",
             ha="center", fontsize=12)
    fig.text(0.5, 0.5,
             f"Дата формирования: {datetime.now():%d.%m.%Y %H:%M}\n"
             "Исполнители: Чалбасов Айдар (AIN-1-24),\n"
             "Джумабаев Сабыржан (AIN-2-24)",
             ha="center", fontsize=11)
    fig.text(0.5, 0.2,
             "Отчёт носит рекомендательный характер и не заменяет\n"
             "решение преподавателя (этические ограничения ТЗ п. 12).",
             ha="center", fontsize=9, style="italic")
    pdf.savefig(fig)
    plt.close(fig)


def page_metrics(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.94, "1. Метрики моделей", fontsize=15, weight="bold")
    if not METRICS_JSON.exists():
        fig.text(0.08, 0.5, "Метрики не найдены (python -m models.train)",
                 fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
        return
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    y = 0.86
    for task, title in (("classification", "Классификация риска"),
                        ("regression", "Регрессия G3")):
        if task not in metrics:
            continue
        fig.text(0.08, y, title, fontsize=12, weight="bold")
        y -= 0.04
        for name, m in metrics[task]["models"].items():
            keys = [k for k in ("Accuracy", "F1_macro", "Recall_high",
                                "ROC_AUC_ovr", "MAE", "RMSE", "R2")
                    if k in m]
            line = ", ".join(f"{k}={m[k]}" for k in keys)
            fig.text(0.12, y, f"{name}: {line}", fontsize=9,
                     family="DejaVu Sans")
            y -= 0.03
        fig.text(0.12, y,
                 f"Лучшая модель: {metrics[task]['best_model']}",
                 fontsize=10, weight="bold")
        y -= 0.05
    pdf.savefig(fig)
    plt.close(fig)


def page_figures(pdf: PdfPages) -> None:
    names = ["grade_distribution.png", "risk_distribution.png",
             "activity_vs_grade.png", "correlations.png"]
    for name in names:
        path = FIGURES_DIR / name
        if not path.exists():
            continue
        img = plt.imread(path)
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.95, name.replace("_", " ").replace(".png", ""),
                 fontsize=14, weight="bold")
        ax = fig.add_axes([0.08, 0.08, 0.84, 0.82])
        ax.imshow(img)
        ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)


def page_risk(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.94, "2. Топ факторов риска", fontsize=15, weight="bold")
    if RISK_FACTORS_JSON.exists():
        factors = json.loads(RISK_FACTORS_JSON.read_text(encoding="utf-8"))
        items = list(factors["combined_top_factors"].items())[:10]
        for i, (name, value) in enumerate(items):
            fig.text(0.1, 0.88 - i * 0.035, f"{i + 1}. {name}: {value}",
                     fontsize=10, family="DejaVu Sans")
    fig.text(0.08, 0.48, "3. Студенты группы риска (фрагмент)",
             fontsize=15, weight="bold")
    if RISK_STUDENTS_CSV.exists():
        risk = pd.read_csv(RISK_STUDENTS_CSV).head(15)
        y = 0.42
        for _, row in risk.iterrows():
            fig.text(
                0.1, y,
                f"{row['student_id']} | {row['subject']} | G3={row['g3']} "
                f"| score={row['risk_score']}",
                fontsize=8, family="DejaVu Sans",
            )
            fig.text(0.12, y - 0.022, f"причины: {row['top_reasons']}",
                     fontsize=7.5, family="DejaVu Sans", wrap=True)
            y -= 0.055
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    safe_console()
    with PdfPages(REPORT_PDF) as pdf:
        page_cover(pdf)
        page_metrics(pdf)
        page_figures(pdf)
        page_risk(pdf)
    print(f"[report] Отчёт сохранён: {REPORT_PDF}")


if __name__ == "__main__":
    main()
