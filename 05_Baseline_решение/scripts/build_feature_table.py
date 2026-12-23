"""Шаг 3. Лёгкие таблицы признаков для ноутбука (data/).

Из cache/video_stats.parquet и cache/clip_embeddings.npz строятся:
  * data/video_features.parquet — статистики OpenCV + скалярные CLIP-признаки:
      - стабильность во времени: косинус между соседними опорными кадрами (среднее, минимум, разброс)
        и разброс эмбеддингов кадров вокруг среднего;
      - соответствие промпту (CLIP text-image): косинус промпта с каждым кадром (среднее, мин, макс, разброс);
  * data/clip_embeddings.npz — средний эмбеддинг кадров (float16, 512) для PCA внутри ноутбука.
PCA/SVD здесь не обучается: это делается в ноутбуке только на train.

Запуск:  python scripts/build_feature_table.py
"""
import numpy as np
import pandas as pd

from common import CACHE, DATA_OUT


def main():
    stats = pd.read_parquet(CACHE / "video_stats.parquet")
    z = np.load(CACHE / "clip_embeddings.npz", allow_pickle=True)
    ids, img, txt = np.array([str(x) for x in z["clip_id"]]), z["img"].astype(np.float32), z["txt"].astype(np.float32)
    n_frames = img.shape[1]
    adj = np.stack([(img[:, k] * img[:, k + 1]).sum(-1) for k in range(n_frames - 1)], 1)
    mean = img.mean(1)
    spread = np.linalg.norm(img - mean[:, None, :], axis=-1).mean(1)
    align = np.einsum("nfd,nd->nf", img, txt)
    clip_df = pd.DataFrame({
        "clip_id": ids,
        "clip_frame_sim_mean": adj.mean(1), "clip_frame_sim_min": adj.min(1),
        "clip_frame_sim_std": adj.std(1), "clip_frame_spread": spread,
        "clip_first_last_sim": (img[:, 0] * img[:, -1]).sum(-1),
        "clip_align_mean": align.mean(1), "clip_align_min": align.min(1),
        "clip_align_max": align.max(1), "clip_align_std": align.std(1),
    })
    feats = stats.merge(clip_df, on="clip_id", how="left")
    DATA_OUT.mkdir(exist_ok=True)
    feats.to_parquet(DATA_OUT / "video_features.parquet", index=False)
    mn = mean / np.linalg.norm(mean, axis=1, keepdims=True)
    np.savez_compressed(DATA_OUT / "clip_embeddings.npz", clip_id=ids, img_mean=mn.astype(np.float16))
    print(f"признаки: {feats.shape}, CLIP: {len(ids)} роликов")


if __name__ == "__main__":
    main()
