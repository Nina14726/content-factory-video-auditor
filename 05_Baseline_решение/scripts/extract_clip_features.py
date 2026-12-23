"""Шаг 2. Замороженные CLIP-эмбеддинги (ViT-B-32, LAION-2B) на CPU.

Для каждого ролика берутся 4 опорных кадра из шага 1 и текст исходного промпта.
Сохраняются нормированные эмбеддинги кадров (N, 4, 512) и промпта (N, 512)
в cache/clip_embeddings.npz.

Запуск:  python scripts/extract_clip_features.py [--batch 64] [--limit N]
"""
import argparse
import time

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

from common import CACHE, DATASET, feature_clip_ids

MODEL, PRETRAINED, N_FRAMES = "ViT-B-32", "laion2b_s34b_b79k", 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)

    m = pd.read_csv(DATASET / "manifest_labeled_v1.csv", low_memory=False)
    sel = feature_clip_ids(m)[["clip_id", "prompt"]].drop_duplicates("clip_id")
    stats = pd.read_parquet(CACHE / "video_stats.parquet")
    ok_ids = set(stats.loc[stats.n_clip_frames == N_FRAMES, "clip_id"])
    sel = sel[sel.clip_id.isin(ok_ids)].reset_index(drop=True)
    if a.limit:
        sel = sel.head(a.limit)

    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    tokenizer = open_clip.get_tokenizer(MODEL)
    model.eval()

    t0 = time.time()
    img_emb = np.zeros((len(sel), N_FRAMES, 512), dtype=np.float16)
    txt_emb = np.zeros((len(sel), 512), dtype=np.float16)
    per_batch = max(1, a.batch // N_FRAMES)
    with torch.no_grad():
        for s in range(0, len(sel), per_batch):
            chunk = sel.iloc[s:s + per_batch]
            imgs = [preprocess(Image.open(CACHE / "frames" / f"{cid}_{k}.jpg").convert("RGB"))
                    for cid in chunk.clip_id for k in range(N_FRAMES)]
            fe = model.encode_image(torch.stack(imgs))
            fe = fe / fe.norm(dim=-1, keepdim=True)
            img_emb[s:s + len(chunk)] = fe.reshape(len(chunk), N_FRAMES, -1).numpy()
            te = model.encode_text(tokenizer(chunk.prompt.fillna("").astype(str).tolist()))
            te = te / te.norm(dim=-1, keepdim=True)
            txt_emb[s:s + len(chunk)] = te.numpy()
            done = s + len(chunk)
            if (s // per_batch) % 40 == 0 or done == len(sel):
                print(f"{done}/{len(sel)} роликов, {time.time() - t0:.0f} с", flush=True)
    np.savez_compressed(CACHE / "clip_embeddings.npz", clip_id=np.array(sel.clip_id.tolist()),
                        img=img_emb, txt=txt_emb)
    print(f"готово: {len(sel)} роликов, {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
