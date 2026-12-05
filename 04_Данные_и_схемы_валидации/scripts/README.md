# Скрипты (запускать из папки `hw4/`, окружение `venv`)
| № | Файл | Что делает |
|---|---|---|
| 01 | `01_vf2_sample.py` | Читает метаданные VideoFeedback2, берёт 100 случайных промптов (seed 42) и вытаскивает ВСЕ их видео из zip по HTTP Range (без скачивания 48 ГБ) |
| 01b | `01b_vf2_sourcepool.py` | Пул из 320 «хороших» видео VF2 (все оценки ≥4, по одному на промпт) — исходники для синтетики |
| 02 | `02_probe_vf2.py` | ffprobe всех скачанных видео VF2 (длительность, fps, разрешение) |
| 03 | `03_synthetic.py` | Программные дефекты с точными интервалами (7 типов) + чистые копии → `dataset/videos/synthetic`, `synthetic_labels.csv` |
| 04 | `04_gemini_label.py` | Разметка Gemini (учитель): промпт `labeling/gemini_prompt.md`, JSON-схема внутри скрипта, сырые ответы в `labeling/raw_responses/`, стоимость каждого вызова в `labeling/cost_log.csv`. Ключ берётся только из переменной окружения `GEMINI_API_KEY` |
| 05 | `05_build_manifest.py` | Сборка `dataset/manifest.parquet|csv`, сплит по историям (StratifiedGroupKFold) и проверка отсутствия утечек |
| 06 | `06_make_teacher_jobs.py` | Какие ролики отправляем на разметку Gemini |
| 07 | `07_gold_errors.py` | Трассируемый эталон «Обернись»: `gold_errors.csv` (31 ошибка HW3) и `gold_errors_atomic.csv` (36 атомарных наблюдений) + кадры-доказательства |
| 08 | `08_inventory_own_clips.py` | Инвентаризация видеофайлов в рабочих каталогах (кандидаты в «чистые/одобренные») |
| 09 | `09_avgen_subset.py` | AVGen-Bench: 22 промпта × 11 моделей, скачивание 242 видео |
| 10 | `10_external_sources.py` | Spotlight (600 клипов, 1 604 ошибки людей) и AVGen → манифесты |
| nb | `make_nb_*.py` | Генерируют ноутбуки `notebooks/*.ipynb` (их выполняет `jupyter nbconvert --execute`) |
Скачивания: HF `huggingface_hub`, `remotezip`. Сырые данные и видео в пакет не входят (лицензии источников разные). При запуске `04`/`19` пишут журналы вызовов `labeling/cost_log*.csv`; в пакете они сведены в `labeling/cost_summary.csv`. Списки заданий `labeling/jobs_*.csv` создаются скриптами `06`, `12`, `15`; в пакете оставлен только `jobs_gold.csv` (его читает `05`). Метаданные VF2 для ноутбуков — `dataset/external/`. Скрипты 12–21 (AVGen-остаток, Goku, второй проход, манифест v1) описаны в `description_v1.md`.
- `11_merge_labels.py` — сливает метки Gemini в `dataset/manifest_labeled.*` и `dataset/gemini_issues.csv`.
