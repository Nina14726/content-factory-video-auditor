"""Пул исходников для синтетики: 320 хороших видео VF2 (все 3 оценки >=4), по одному на промпт, из промптов вне основной выборки."""
import json,pandas as pd,os
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
d=pd.read_parquet("raw/vf2/train_meta_all.parquet"); s=pd.read_parquet("raw/vf2/sample_meta.parquet")
idx=json.load(open("raw/vf2/zip_index.json"))
g=d[(~d.pid.isin(s.pid))&d.in_zip&(d.visual_quality>=4)&(d.text_alignment>=4)&(d.physical_consistency>=4)&(d.video_name.map(lambda v: idx[v+'.mp4'][1]>150_000))]
g=g.drop_duplicates("video_name",keep=False).sample(frac=1,random_state=11).drop_duplicates("pid").head(320)
print(len(g),g.video_name.map(lambda v: idx[v+'.mp4'][1]).sum()/1e9,"GB")
os.makedirs("dataset/videos/srcpool",exist_ok=True); g.to_parquet("raw/vf2/srcpool_meta.parquet")
base="https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2/resolve/main/"; by={}
for v in g.video_name: by.setdefault(idx[v+'.mp4'][0],[]).append(v+'.mp4')
def w(it):
    z=RemoteZip(base+f"videos_27k_{it[0]}.zip")
    for n in it[1]:
        if not os.path.exists("dataset/videos/srcpool/"+n):
            open("dataset/videos/srcpool/"+n,"wb").write(z.read(n))
list(ThreadPoolExecutor(6).map(w,by.items())); print(len(os.listdir("dataset/videos/srcpool")))
