"""Общие пути и утилиты для скриптов извлечения признаков.

Все пути задаются относительно корня репозитория:
  <repo>/04_Данные_и_схемы_валидации  — данные ДЗ 4 (манифест, разборы, видео);
  <repo>/cache                       — тяжёлые промежуточные файлы (кадры, эмбеддинги);
  <repo>/05_Baseline_решение/data    — лёгкие таблицы признаков для ноутбука.
Корень данных ДЗ 4 можно переопределить переменной окружения HW4_DIR.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent          # 05_Baseline_решение/scripts
HW_DIR = HERE.parent                            # 05_Baseline_решение
REPO = HW_DIR.parent
HW4_DIR = Path(os.environ.get("HW4_DIR", REPO / "04_Данные_и_схемы_валидации"))
DATASET = HW4_DIR / "dataset"
CACHE = Path(os.environ.get("CACHE_DIR", REPO / "cache"))
DATA_OUT = HW_DIR / "data"
SEED = 42


def resolve_video(rel_path: str) -> Path | None:
    """Путь к видео из манифеста: относительно dataset/ или корня ДЗ 4."""
    for root in (DATASET, HW4_DIR):
        p = (root / rel_path)
        if p.exists():
            return p
    return None


def feature_clip_ids(manifest):
    """Ролики, для которых считаются признаки: все 2 710 с разбором Gemini,
    а также gold-наборы (Spotlight, синтетика, «Обернись»)."""
    mask = (manifest["has_gemini_label"] == 1) | manifest["source"].isin(
        ["Spotlight", "synthetic", "own_turn_around"])
    return manifest.loc[mask]
