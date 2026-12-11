"""Дашборд системы анализа и прогнозирования успеваемости — ТЗ п. 5.6.

Streamlit-приложение:
  * общая статистика (KPI);
  * распределение классов риска;
  * динамика успеваемости (G1 -> G2 -> G3, по предметам);
  * важность факторов риска;
  * таблица студентов группы риска с причинами;
  * экспорт таблицы риска в CSV и отчёта в PDF.

Запуск:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from etl.config import (  # noqa: E402
    MART_PARQUET,
    METRICS_JSON,
    RISK_FACTORS_JSON,
    RISK_STUDENTS_CSV,
    REPORT_PDF,
    safe_console,
)

safe_console()
st.set_page_config(page_title="Анализ успеваемости", layout="wide",
                   page_icon="🎓")

RISK_COLORS = {"low": "#2e7d32", "medium": "#f9a825", "high": "#c62828"}
RISK_NAMES = {"low": "Низкий", "medium": "Средний", "high": "Высокий"}


@st.cache_data
def load_mart() -> pd.DataFrame | None:
    if not MART_PARQUET.exists():
        return None
    return pd.read_parquet(MART_PARQUET)


@st.cache_data
def load_metrics() -> dict | None:
    if not METRICS_JSON.exists():
        return None
    return json.loads(METRICS_JSON.read_text(encoding="utf-8"))


@st.cache_data
def load_risk() -> tuple[pd.DataFrame | None, dict | None]:
    risk_df = (pd.read_csv(RISK_STUDENTS_CSV)
               if RISK_STUDENTS_CSV.exists() else None)
    factors = (json.loads(RISK_FACTORS_JSON.read_text(encoding="utf-8"))
               if RISK_FACTORS_JSON.exists() else None)
    return risk_df, factors


def hint_missing() -> None:
    st.error(
        "Данные не найдены. Выполните по порядку:\n\n"
        "1. `python scripts/download_uci.py`\n"
        "2. `python scripts/generate_synthetic.py --rows 1000000`\n"
        "3. `python -m etl.run_etl`\n"
        "4. `python -m models.train`\n"
        "5. `python -m analysis.risk_factors`"
    )


def page_overview(df: pd.DataFrame) -> None:
    st.header("📊 Общая статистика")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Записей", f"{len(df):,}")
    c2.metric("Средний балл G3", f"{df['g3'].mean():.2f}")
    c3.metric("Доля высокого риска",
              f"{(df['risk_class'] == 'high').mean():.1%}")
    c4.metric("Средняя регулярность",
              f"{df['activity_regularity'].mean():.2f}")

    left, right = st.columns(2)
    with left:
        counts = df["risk_class"].value_counts().reindex(
            ["low", "medium", "high"]).fillna(0)
        fig = px.pie(
            values=counts.values,
            names=[RISK_NAMES[i] for i in counts.index],
            title="Распределение классов риска",
            color_discrete_sequence=[RISK_COLORS[i] for i in counts.index],
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(df, x="g3", color="subject", barmode="group",
                           nbins=21, title="Распределение итоговой оценки G3")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Сравнение групп")
    group_col = st.selectbox(
        "Группировка",
        ["subject", "sex", "address", "schoolsup", "mjob", "fjob",
         "internet"],
    )
    grouped = (df.groupby(group_col)
                 .agg(mean_g3=("g3", "mean"), n=("g3", "size"))
                 .reset_index().round(2))
    fig = px.bar(grouped, x=group_col, y="mean_g3",
                 title=f"Средний балл G3 по: {group_col}",
                 color="mean_g3", color_continuous_scale="RdYlGn")
    st.plotly_chart(fig, use_container_width=True)


def page_dynamics(df: pd.DataFrame) -> None:
    st.header("📈 Динамика успеваемости")
    subject = st.multiselect(
        "Предметы", df["subject"].unique().tolist(),
        default=df["subject"].unique().tolist(),
    )
    sub = df[df["subject"].isin(subject)]
    rows = []
    for col, label in (("g1", "G1 (1-й период)"),
                       ("g2", "G2 (2-й период)"),
                       ("g3", "G3 (итог)")):
        means = sub.groupby("subject")[col].mean().round(2)
        for s, v in means.items():
            rows.append({"subject": s, "period": label, "mean_grade": v})
    fig = px.line(pd.DataFrame(rows), x="period", y="mean_grade",
                  color="subject", markers=True,
                  title="Средняя оценка по периодам обучения")
    fig.update_yaxes(range=[0, 20])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Активность и успеваемость")
    fig = px.scatter(
        df.sample(n=min(20000, len(df)), random_state=42),
        x="avg_weekly_clicks", y="g3", color="risk_class",
        color_discrete_map=RISK_COLORS, opacity=0.35,
        title="Активность (клики/нед) vs итоговая оценка",
    )
    st.plotly_chart(fig, use_container_width=True)


def page_factors() -> None:
    st.header("🔍 Факторы риска")
    _, factors = load_risk()
    if not factors:
        st.warning("Выполните python -m analysis.risk_factors")
        return
    items = list(factors["combined_top_factors"].items())[:12]
    fig = go.Figure(go.Bar(
        x=[v for _, v in items][::-1],
        y=[k for k, _ in items][::-1],
        orientation="h", marker_color="#c62828",
    ))
    fig.update_layout(
        title="Топ-12 факторов риска (согласованный рейтинг важности)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame(
        {"фактор": [k for k, _ in items],
         "важность": [v for _, v in items]}
    ), use_container_width=True)


def page_risk_table() -> None:
    st.header("🚨 Группа риска")
    risk_df, _ = load_risk()
    if risk_df is None:
        st.warning("Выполните python -m analysis.risk_factors")
        return
    st.dataframe(risk_df, use_container_width=True, height=420)
    csv = risk_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Экспорт в CSV", csv, "risk_students.csv",
                       "text/csv")

    st.subheader("Отчёт в PDF")
    if REPORT_PDF.exists():
        st.success(f"Готовый отчёт: {REPORT_PDF}")
        st.download_button("⬇️ Скачать PDF",
                           REPORT_PDF.read_bytes(), "report.pdf",
                           "application/pdf")
    else:
        st.info("Отчёт не создан. Выполните: python scripts/make_report.py")


def page_models() -> None:
    st.header("🤖 Качество моделей")
    metrics = load_metrics()
    if not metrics:
        st.warning("Выполните python -m models.train")
        return
    for task_key, title in (("classification", "Классификация риска"),
                            ("regression", "Регрессия оценки G3")):
        if task_key not in metrics:
            continue
        st.subheader(title)
        rows = []
        for name, m in metrics[task_key]["models"].items():
            row = {"модель": name}
            row.update({k: v for k, v in m.items()
                        if isinstance(v, (int, float)) and k != "fit_sec"})
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        st.caption(f"Лучшая модель: **{metrics[task_key]['best_model']}**")
    st.caption(f"Данных: {metrics.get('data_rows', 0):,} строк, "
               f"random_state={metrics.get('random_state')}")


def main() -> None:
    st.sidebar.title("Навигация")
    page = st.sidebar.radio(
        "Раздел", ["Обзор", "Динамика", "Факторы риска",
                   "Группа риска", "Модели"],
    )
    df = load_mart()
    if df is None:
        hint_missing()
        return
    if page == "Обзор":
        page_overview(df)
    elif page == "Динамика":
        page_dynamics(df)
    elif page == "Факторы риска":
        page_factors()
    elif page == "Группа риска":
        page_risk_table()
    else:
        page_models()
    st.sidebar.caption("Система анализа и прогнозирования академической "
                       "успеваемости • курсовой проект")


main()

