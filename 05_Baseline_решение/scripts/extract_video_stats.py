"""Шаг 1. Покадровые статистики OpenCV и 4 опорных кадра для CLIP.

Для каждого ролика видео декодируется последовательно (до MAX_SECONDS секунд):
  * яркость, контраст, насыщенность, резкость (дисперсия лапласиана) на 16 равномерных кадрах;
  * межкадровая разница соседних кадров (уменьшенная серая копия): среднее, разброс,
    максимум, доля «замерших» кадров, самая длинная заморозка, число резких скачков;
  * доля почти чёрных кадров, скачки среднего цвета (цветовой «дребезг»);
  * 4 равномерно выбранных кадра сохраняются в JPEG для извлечения CLIP-эмбеддингов.
Результат: cache/video_stats.parquet и cache/frames/<clip_id>_<k>.jpg.

Запуск:  python scripts/extract_video_stats.py [--workers 7] [--limit N]
"""
import argparse
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from common import CACHE, DATASET, feature_clip_ids, resolve_video

MAX_SECONDS = 20.0
N_STAT = 16
N_CLIP = 4
DIFF_W = 96


def _small_gray(frame):
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (DIFF_W, max(8, int(DIFF_W * h / w))), interpolation=cv2.INTER_AREA).astype(np.float32)


def process(args):
    clip_id, rel = args
    cv2.setNumThreads(1)
    out = {"clip_id": clip_id, "ok": 0}
    path = resolve_video(rel)
    if path is None:
        return out
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return out
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or fps > 240:
        fps = 24.0
    n_read = min(n_total, int(MAX_SECONDS * fps)) if n_total > 0 else int(MAX_SECONDS * fps)
    stat_idx = set(np.linspace(0, max(n_read - 1, 0), N_STAT).astype(int).tolist())
    clip_idx = np.linspace(0, max(n_read - 1, 0), N_CLIP + 2)[1:-1].astype(int).tolist()
    clip_map = {int(i): k for k, i in enumerate(clip_idx)}

    prev = None
    prev_mean_c = None
    diffs, cjit, bright_all = [], [], []
    br, ct, sat, sharp, colorf = [], [], [], [], []
    saved = 0
    i = 0
    width = height = 0
    while i < n_read:
        ok, frame = cap.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        g = _small_gray(frame)
        bright_all.append(float(g.mean()))
        mean_c = frame[::8, ::8].reshape(-1, 3).mean(0)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
            cjit.append(float(np.abs(mean_c - prev_mean_c).mean()))
        prev, prev_mean_c = g, mean_c
        if i in stat_idx:
            scale = 256.0 / max(1, min(width, height))
            f = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            br.append(gray.mean()); ct.append(gray.std()); sat.append(hsv[..., 1].mean())
            sharp.append(cv2.Laplacian(gray, cv2.CV_64F).var())
            b, gg, r = [c.astype(np.float32) for c in cv2.split(f)]
            rg, yb = np.abs(r - gg), np.abs(0.5 * (r + gg) - b)
            colorf.append(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
        if i in clip_map:
            scale = 256.0 / max(1, min(width, height))
            f = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(CACHE / "frames" / f"{clip_id}_{clip_map[i]}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1
        i += 1
    cap.release()
    if i < 2:
        return out
    d = np.array(diffs); cj = np.array(cjit); ba = np.array(bright_all)
    frozen = d < 0.35
    run = best = 0
    for z in frozen:
        run = run + 1 if z else 0
        best = max(best, run)
    thr = d.mean() + 4 * d.std()
    sh = np.log1p(np.array(sharp))
    out.update({
        "ok": 1, "cv_fps": fps, "cv_width": width, "cv_height": height,
        "cv_frames_total": n_total, "cv_frames_read": i,
        "cv_duration_s": n_total / fps if n_total else i / fps,
        "brightness_mean": float(np.mean(br)), "brightness_std": float(np.std(br)),
        "contrast_mean": float(np.mean(ct)), "saturation_mean": float(np.mean(sat)),
        "colorfulness_mean": float(np.mean(colorf)),
        "sharpness_log_mean": float(sh.mean()), "sharpness_log_min": float(sh.min()),
        "sharpness_log_std": float(sh.std()),
        "diff_mean": float(d.mean()), "diff_std": float(d.std()), "diff_max": float(d.max()),
        "diff_p95": float(np.percentile(d, 95)),
        "diff_max_to_median": float(d.max() / (np.median(d) + 1e-3)),
        "freeze_ratio": float(frozen.mean()), "freeze_longest_s": best / fps,
        "n_diff_spikes": int(((d > thr) & (d > 12)).sum()),
        "black_ratio": float((ba < 16).mean()),
        "color_jitter_mean": float(cj.mean()), "color_jitter_max": float(cj.max()),
        "n_clip_frames": saved,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    (CACHE / "frames").mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(DATASET / "manifest_labeled_v1.csv", low_memory=False)
    sel = feature_clip_ids(m)[["clip_id", "video_path"]].drop_duplicates("clip_id")
    jobs = list(sel.itertuples(index=False, name=None))
    if a.limit:
        jobs = jobs[: a.limit]
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(process, jobs, chunksize=4), 1):
            rows.append(r)
            if k % 500 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} роликов, {time.time() - t0:.0f} с", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(CACHE / "video_stats.parquet", index=False)
    print(f"готово: {int(df.ok.sum())} из {len(df)} роликов прочитаны, {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
