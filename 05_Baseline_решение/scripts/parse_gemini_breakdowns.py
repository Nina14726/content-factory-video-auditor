"""Разбор полных ответов Gemini (метод Master Breakdown) в компактную таблицу.

Источник: labeling/raw_responses_goku и labeling/raw_responses из ДЗ 4.
Пустые и нечитаемые ответы отбрасываются. Результат: data/gemini_breakdowns.parquet
(одна строка на ролик). Ноутбук использует эту таблицу, если сырых ответов нет рядом.

Запуск:  python scripts/parse_gemini_breakdowns.py
"""
import json

import pandas as pd

from common import DATA_OUT, HW4_DIR

SCORES = ["idea_concept", "story_dramaturgy", "visual_execution",
          "editing_pacing", "prompt_adherence", "story_logic"]
FILTERS = ["single_focus", "empathy_through_effort", "metaphor_logic", "graphics_honesty"]


def parse_text(text):
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").removeprefix("json")
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def flatten(clip_id, j, cost):
    row = {"clip_id": clip_id, "status": j.get("status"), "cost_usd": cost}
    sc = j.get("scores") or {}
    for s in SCORES:
        row[f"score_{s}"] = sc.get(s)
    af = j.get("analytical_filter") or {}
    for f in FILTERS:
        row[f"af_{f}"] = (af.get(f) or {}).get("verdict")
    dop = af.get("drop_off_point") or {}
    row["drop_off_type"] = dop.get("type") if isinstance(dop, dict) else None
    issues = j.get("issues") or []
    row["n_issues"] = len(issues)
    for sev in ["minor", "visual", "story_breaking"]:
        row[f"n_sev_{sev}"] = sum(i.get("severity") == sev for i in issues)
    for cat in ["visual_defect", "script_mismatch", "directorial_issue"]:
        row[f"n_cat_{cat}"] = sum(i.get("category") == cat for i in issues)
    row["n_story_logic_findings"] = len(j.get("story_logic_check") or [])
    row["n_timecode_rows"] = len(j.get("timecode_table") or [])
    row["n_recommendations"] = sum(len(w.get("recommendations") or [])
                                   for w in (j.get("category_weaknesses") or []))
    row["has_regen_prompts"] = int(all(bool(i.get("regeneration_prompt")) for i in issues)) if issues else 0
    return row


def load_breakdowns(hw4_dir=HW4_DIR):
    files = sorted((hw4_dir / "labeling" / "raw_responses_goku").glob("*.json")) + \
        sorted((hw4_dir / "labeling" / "raw_responses").glob("*.json"))
    rows, bad = [], []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        j = parse_text(d.get("text"))
        if j is None:
            bad.append(d.get("clip_id", f.stem))
            continue
        rows.append(flatten(d.get("clip_id", f.stem), j, d.get("cost_usd")))
    return pd.DataFrame(rows), bad, len(files)


if __name__ == "__main__":
    df, bad, n = load_breakdowns()
    DATA_OUT.mkdir(exist_ok=True)
    df.to_parquet(DATA_OUT / "gemini_breakdowns.parquet", index=False)
    print(f"файлов: {n}, разобрано: {len(df)}, отброшено: {len(bad)} {bad}")
