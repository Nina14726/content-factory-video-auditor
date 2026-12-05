"""Выборка VideoFeedback2: 100 случайных промптов (seed=42), берутся ВСЕ их видео (групповая выборка)."""
import json,re,random,pandas as pd,os
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
R="raw/vf2/"; OUT="dataset/videos/vf2/"
x=json.load(open(R+"data_27k_train_RL.json")); idx=json.load(open(R+"zip_index.json"))
rows=[]
for r in x:
    m=re.search(r"text prompt: \s*\n(.*?)\n\nBased on",r['problem'],re.S)
    s=re.findall(r"(\d)",r['solution'])
    rows.append(dict(video_name=r['problem_id'],prompt=m.group(1).strip(),visual_quality=int(s[0]),text_alignment=int(s[1]),physical_consistency=int(s[2])))
d=pd.DataFrame(rows); d['pid']=d.video_name.str.split('_').str[0]; d['code']=d.video_name.str.split('_').str[1]
d['in_zip']=d.video_name.map(lambda v: (v+'.mp4') in idx)
d.to_parquet("raw/vf2/train_meta_all.parquet")
pids=sorted(d.pid.unique()); random.Random(42).shuffle(pids); pick=pids[:100]
s=d[d.pid.isin(pick)&d.in_zip]; print(len(s), s.video_name.map(lambda v: idx[v+'.mp4'][1]).sum()/1e9,'GB')
base="https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2/resolve/main/"
byzip={}
for v in s.video_name: byzip.setdefault(idx[v+'.mp4'][0],[]).append(v+'.mp4')
def work(item):
    i,names=item; z=RemoteZip(base+f"videos_27k_{i}.zip")
    for n in names:
        if not os.path.exists(OUT+n):
            with z.open(n) as f, open(OUT+n,'wb') as o: o.write(f.read())
    return len(names)
with ThreadPoolExecutor(6) as ex: print(sum(ex.map(work,byzip.items())))
s.to_parquet("raw/vf2/sample_meta.parquet")
