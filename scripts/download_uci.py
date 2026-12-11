"""Скачивание датасета UCI Student Performance.

Источник (по ТЗ п. 4.1): student-mat.csv и student-por.csv — оценки
по математике и португальскому + социальные/демографические признаки.

Запуск:  python scripts/download_uci.py
"""
from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import requests

from etl.config import RAW_UCI_DIR, ensure_dirs, safe_console

URLS = [
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip",
]

NEEDED = ["student-mat.csv", "student-por.csv"]


def download(url: str, dest: Path) -> bool:
    """Скачивает zip во временный файл; True — успех."""
    print(f"[download] Пробую {url} ...")
    try:
        with requests.get(url, timeout=60, stream=True) as r:
            r.raise_for_status()
            with tempfile.NamedTemporaryFile(
                suffix=".zip", delete=False
            ) as tmp:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    tmp.write(chunk)
                tmp_path = Path(tmp.name)
    except Exception as exc:  # noqa: BLE001
        print(f"[download] Не удалось: {exc}")
        return False
    try:
        with zipfile.ZipFile(tmp_path) as zf:
            names = zf.namelist()
            for target in NEEDED:
                match = next(
                    (n for n in names if n.endswith(target)), None
                )
                if match is None:
                    continue
                data = zf.read(match)
                (dest / target).write_bytes(data)
                print(f"[download] Сохранён {target} "
                      f"({len(data)} байт)")
        return all((dest / n).exists() for n in NEEDED)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    ensure_dirs()
    safe_console()
    if all((RAW_UCI_DIR / n).exists() for n in NEEDED):
        print("[download] Данные уже скачаны — пропуск.")
        return 0
    for url in URLS:
        if download(url, RAW_UCI_DIR):
            print("[download] Готово.")
            return 0
    print(
        "[download] ОШИБКА: не удалось скачать датасет ни по одному "
        "адресу. Скачайте zip вручную с "
        "https://archive.ics.uci.edu/dataset/320/student+performance "
        "и распакуйте student-mat.csv, student-por.csv в "
        f"{RAW_UCI_DIR}"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
