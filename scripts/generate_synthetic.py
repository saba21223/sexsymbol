"""Генератор синтетических учебных данных для масштабирования до 1 млн+ строк.

Схема повторяет UCI Student Performance (нижний регистр) и дополнена
признаками активности (ТЗ п. 4.2), смоделированными по неделям:
  * avg_weekly_clicks  — среднее число обращений к материалам в неделю;
  * activity_regularity — регулярность работы (1 - нормир. СКО по неделям);
  * avg_session_minutes — средняя длительность работы;
  * on_time_rate        — доля заданий, сданных в срок.

Зависимости целевой переменной заложены осмысленно: успеваемость растёт
с образованием родителей, временем на учёбу, регулярностью активности
и падает с числом пересдач и пропусками. Запись — частями (chunks),
чтобы не держать весь массив в памяти.

Запуск:  python scripts/generate_synthetic.py --rows 1000000
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from etl.config import RAW_SYNTH_DIR, RANDOM_STATE, ensure_dirs, safe_console
from etl.features import activity_regularity_from_weekly

N_WEEKS = 10
PART_SIZE = 250_000

CATEGORICAL_SPEC = {
    "school": (["GP", "MS"], [0.7, 0.3]),
    "sex": (["F", "M"], [0.52, 0.48]),
    "address": (["U", "R"], [0.7, 0.3]),
    "famsize": (["LE3", "GT3"], [0.3, 0.7]),
    "pstatus": (["T", "A"], [0.85, 0.15]),
    "mjob": (["teacher", "health", "services", "at_home", "other"],
             [0.1, 0.09, 0.25, 0.12, 0.44]),
    "fjob": (["teacher", "health", "services", "at_home", "other"],
             [0.06, 0.05, 0.35, 0.1, 0.44]),
    "reason": (["home", "reputation", "course", "other"],
               [0.3, 0.3, 0.25, 0.15]),
    "guardian": (["mother", "father", "other"], [0.7, 0.24, 0.06]),
    "schoolsup": (["yes", "no"], [0.12, 0.88]),
    "famsup": (["yes", "no"], [0.4, 0.6]),
    "paid": (["yes", "no"], [0.25, 0.75]),
    "activities": (["yes", "no"], [0.45, 0.55]),
    "nursery": (["yes", "no"], [0.65, 0.35]),
    "higher": (["yes", "no"], [0.92, 0.08]),
    "internet": (["yes", "no"], [0.83, 0.17]),
    "romantic": (["yes", "no"], [0.33, 0.67]),
}


def _choice(spec, n, rng):
    values, probs = spec
    return rng.choice(values, size=n, p=probs)


def generate_dataframe(n: int, seed: int = RANDOM_STATE,
                       part_index: int = 0) -> pd.DataFrame:
    """Возвращает DataFrame из n синтетических студентов."""
    rng = np.random.default_rng(seed + part_index)

    data: dict = {name: _choice(spec, n, rng)
                  for name, spec in CATEGORICAL_SPEC.items()}
    data["age"] = rng.integers(15, 23, n)
    data["medu"] = rng.integers(0, 5, n)
    data["fedu"] = rng.integers(0, 5, n)
    data["traveltime"] = rng.choice([1, 2, 3, 4], n, p=[0.6, 0.2, 0.12, 0.08])
    data["studytime"] = rng.choice([1, 2, 3, 4], n, p=[0.25, 0.5, 0.2, 0.05])
    data["failures"] = rng.choice([0, 1, 2, 3], n, p=[0.78, 0.12, 0.06, 0.04])
    for col in ("famrel", "freetime", "goout", "dalc", "walc", "health"):
        data[col] = rng.integers(1, 6, n)
    data["absences"] = np.clip(
        np.round(rng.gamma(2.0, 4.0, n)), 0, 75
    ).astype(int)
    data["subject"] = rng.choice(
        ["math", "portuguese"], n, p=[0.4, 0.6]
    )
    data["source"] = np.full(n, "synthetic", dtype=object)

    # ---- Активность по неделям (кликстрим в агрегированном виде) ----
    internet = (data["internet"] == "yes").astype(float)
    lam = (
        8.0
        + data["studytime"] * 9.0
        + internet * 10.0
        + data["health"] * 1.5
        - data["goout"] * 2.0
        + rng.normal(0, 6.0, n)
    )
    lam = np.clip(lam, 0.5, None)
    weekly = rng.poisson(lam[:, None], size=(n, N_WEEKS))
    # «Западание» активности у части студентов ближе к концу семестра
    slump_mask = rng.random(n) < 0.25
    weekly[slump_mask, 7:] = (
        weekly[slump_mask, 7:] * rng.uniform(0.2, 0.6, (slump_mask.sum(), 3))
    ).astype(int)

    data["avg_weekly_clicks"] = np.round(weekly.mean(axis=1), 1)
    data["activity_regularity"] = np.round(
        activity_regularity_from_weekly(weekly), 3
    )
    data["avg_session_minutes"] = np.round(
        np.clip(6.0 + data["studytime"] * 7.0
                + rng.normal(0, 4.0, n), 2, 120),
        1,
    )
    data["on_time_rate"] = np.round(
        np.clip(0.9 - data["failures"] * 0.07
                - data["absences"] * 0.004
                + data["studytime"] * 0.02
                + rng.normal(0, 0.05, n), 0.05, 1.0),
        3,
    )

    # ---- Оценки с осмысленными зависимостями ----
    ability = rng.normal(0, 1.0, n)
    parent_edu = (data["medu"] + data["fedu"]) / 8.0
    g1 = (
        7.0
        + 3.0 * parent_edu
        + 2.5 * (data["studytime"] - 1) / 3.0
        - 2.4 * data["failures"]
        + 2.5 * data["activity_regularity"]
        + 1.5 * (data["on_time_rate"] - 0.7)
        - 0.04 * data["absences"]
        + 1.2 * ability
        + np.where(data["higher"] == "yes", 1.0, -1.5)
        + rng.normal(0, 2.0, n)
    )
    g1 = np.clip(np.round(g1), 0, 20).astype(int)
    g2 = np.clip(
        np.round(0.45 * g1 + 4.5 + 2.0 * data["activity_regularity"]
                 - 1.6 * data["failures"] + rng.normal(0, 2.0, n)),
        0, 20,
    ).astype(int)
    g3 = np.clip(
        np.round(0.5 * g2 + 0.25 * g1 + 2.5 + rng.normal(0, 1.6, n)),
        0, 20,
    ).astype(int)
    data["g1"], data["g2"], data["g3"] = g1, g2, g3
    return pd.DataFrame(data)

# Запись по частям — ниже.


def write_synthetic(total_rows: int, seed: int = RANDOM_STATE) -> list:
    """Пишет данные частями в data/raw/synthetic/synthetic_part_XXXX.csv."""
    ensure_dirs()
    RAW_SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    part = 0
    written = 0
    while written < total_rows:
        n = min(PART_SIZE, total_rows - written)
        df = generate_dataframe(n, seed=seed, part_index=part)
        path = RAW_SYNTH_DIR / f"synthetic_part_{part:04d}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
        written += n
        part += 1
        print(f"[synth] {path.name}: {n} строк (итого {written})")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Генератор синтетики")
    parser.add_argument("--rows", type=int, default=1_000_000,
                        help="общее число строк (по умолчанию 1 млн)")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    safe_console()
    paths = write_synthetic(args.rows, seed=args.seed)
    print(f"[synth] Готово: {len(paths)} файл(ов) в {RAW_SYNTH_DIR}")


if __name__ == "__main__":
    main()

