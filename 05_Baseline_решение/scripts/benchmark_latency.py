"""Замер задержки извлечения признаков на один ролик (1 процесс CPU).

Берутся N случайных роликов (seed 42); замеряются шаг OpenCV (декодирование и статистики)
и шаг CLIP (4 кадра + текст промпта, 1 поток и 8 потоков). Результат: data/latency_benchmark.json.

Запуск:  python scripts/benchmark_latency.py [--n 40]
"""
import argparse
import json
import time

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

from common import CACHE, DATA_OUT, DATASET, feature_clip_ids
from extract_video_stats import process


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    m = pd.read_csv(DATASET / "manifest_labeled_v1.csv", low_memory=False)
    sel = feature_clip_ids(m)
    stats = pd.read_parquet(CACHE / "video_stats.parquet")
    ok_ids = set(stats.loc[stats.n_clip_frames == 4, "clip_id"])
    sel = sel[(sel.has_gemini_label == 1) & sel.clip_id.isin(ok_ids)].sample(a.n, random_state=42)
    t_cv = []
    for cid, rel in sel[["clip_id", "video_path"]].itertuples(index=False, name=None):
        t0 = time.perf_counter(); process((cid, rel)); t_cv.append(time.perf_counter() - t0)
    model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tok = open_clip.get_tokenizer("ViT-B-32"); model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    res = {}
    for threads in (1, 8):
        torch.set_num_threads(threads)
        ts = []
        with torch.no_grad():
            for cid, pr in sel[["clip_id", "prompt"]].itertuples(index=False, name=None):
                t0 = time.perf_counter()
                x = torch.stack([prep(Image.open(CACHE / "frames" / f"{cid}_{k}.jpg").convert("RGB")) for k in range(4)])
                model.encode_image(x); model.encode_text(tok([str(pr)]))
                ts.append(time.perf_counter() - t0)
        res[f"clip_ms_{threads}thr"] = float(np.median(ts) * 1000)
    out = {"n_clips": a.n, "opencv_ms_median": float(np.median(t_cv) * 1000),
           "opencv_ms_mean": float(np.mean(t_cv) * 1000), **res,
           "clip_params_m": n_params / 1e6, "clip_size_mb_fp32": n_params * 4 / 2**20}
    (DATA_OUT / "latency_benchmark.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
