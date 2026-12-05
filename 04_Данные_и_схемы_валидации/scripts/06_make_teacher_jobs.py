"""Выбор роликов для Gemini (teacher batch v2): синтетика (5 на тип + 10 чистых), Spotlight (100 случайных pid = 300 клипов, для проверки Gemini по человеческим меткам),
AVGen-Bench (все 242 выбранных видео = основной современный пул, со звуком). VF2 — вспомогательно: уже размеченные ранее ~30 клипов, остальные не размечаются."""
import pandas as pd
d=pd.read_parquet("dataset/manifest.parquet")
s=d[d.role=="synthetic"]
sa=pd.concat([g.head(5) for _,g in s[s.syn_has_defect==1].groupby("syn_defect_type")]); sb=s[s.syn_has_defect==0].head(10)
sp=d[d.role=="external_gold_spotlight"]; pids=sorted(sp.prompt_group_id.unique()); pick=pd.Series(pids).sample(100,random_state=3)
sp=sp[sp.prompt_group_id.isin(set(pick))]
av=d[d.role=="avgen_pool"]
sel=pd.concat([sa,sb,sp,av])
import os
from pathlib import Path
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
def P(r):
    r = str(r)
    rel = r[3:] if r.startswith("../") else "dataset/" + r
    return str(DATA_ROOT / rel)
j=pd.DataFrame(dict(clip_id=sel.clip_id,video_path=sel.video_path.map(P),prompt=sel.prompt,duration=sel.duration_s,has_audio=sel.has_audio))
j.to_csv("labeling/jobs_batch2.csv",index=False); print(len(sa),len(sb),len(sp),len(av),len(j))
