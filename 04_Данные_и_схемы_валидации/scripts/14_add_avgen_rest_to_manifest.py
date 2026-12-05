"""Добавляет оставшиеся AVGen в манифест, замораживая старые сплиты; новые группы — StratifiedGroupKFold (n=5, seed=42) по prompt_group_id, стратификация по категории. Held-out kling/sora по-прежнему только у VF2."""
import os
from pathlib import Path
import pandas as pd, numpy as np, os, json, subprocess
from sklearn.model_selection import StratifiedGroupKFold
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
old=pd.read_parquet(HW+"dataset/manifest.parquet")
pr=pd.read_parquet(HW+"raw/avgen/remaining_probe.parquet")
# keep only in-range ok (all should be)
pr=pr[(pr.ok==1)&(pr.duration_s>=5)&(pr.duration_s<=12.5)].copy()
already=set(old.clip_id)
pr=pr[~pr.clip_id.isin(already)].copy()
pr["prompt_group_id"]="avgen_"+pr.category.astype(str)+"_"+pr.prompt_id.astype(str)
rows=[]
for _,r in pr.iterrows():
    rows.append(dict(
        clip_id=r.clip_id, source="AVGen-Bench", role="avgen_pool",
        video_path="videos/avgen/"+os.path.basename(r.dest),
        generator_code="", generator_model=r.model, prompt=r.prompt,
        prompt_group_id=r.prompt_group_id, avgen_category=r.category,
        duration_s=float(r.duration_s), fps=float(r.fps), width=int(r.width), height=int(r.height),
        has_audio=int(r.has_audio),
    ))
new=pd.DataFrame(rows)
# freeze existing story->split (from any row of that story, prefer avgen)
story_split=(old[old.role=="avgen_pool"][["prompt_group_id","split"]]
             .drop_duplicates("prompt_group_id").set_index("prompt_group_id")["split"])
new["story_id"]=new.prompt_group_id
new["split"]=new.prompt_group_id.map(story_split)
todo=new[new.split.isna()].copy()
if len(todo):
    # one row per group for the fold assignment
    g=todo.drop_duplicates("prompt_group_id")
    y=g.avgen_category.astype("category").cat.codes.values
    fa=np.zeros(len(g),int)
    sg=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    for k,(_,te) in enumerate(sg.split(g,y,g.prompt_group_id.values)):
        fa[te]=k
    assign=pd.Series(np.where(fa==0,"val",np.where(fa==1,"test","train")), index=g.prompt_group_id.values)
    new.loc[new.split.isna(),"split"]=new.loc[new.split.isna(),"prompt_group_id"].map(assign)
# fill remaining columns like the old manifest
for c in old.columns:
    if c not in new.columns:
        new[c]=np.nan if old[c].dtype!=object else ""
# types
new["orientation"]=np.where(new.height>new.width,"9:16-like",np.where(new.width>new.height,"16:9-like","1:1"))
new["is_modern_generator"]=True
new["gen_base"]=new.generator_model
new["has_defect_label"]=np.nan
# concat
keep=old.copy()
out=pd.concat([keep,new[keep.columns]],ignore_index=True)
out["row_id"]=range(len(out))
# leakage checks (same as before, plus new avgen stories)
tr=out[out.split=="train"]
for a in ["val","test","test_heldout_generator","dev_gold_turn_around","test_external_spotlight"]:
    ov=set(tr.prompt_group_id)&set(out[out.split==a].prompt_group_id)
    assert not ov,(a,ov)
assert not set(out[out.split=="val"].prompt_group_id)&set(out[out.split=="test"].prompt_group_id)
# held-out rule still only VF2 kling/sora: train must not contain those gen_base
assert not set(out[out.split=="train"].gen_base.unique())&{"kling","sora"}
# existing avgen stories kept their split
for sid,sp in story_split.items():
    got=set(out[out.prompt_group_id==sid].split.unique())
    assert got=={sp}, (sid,got,sp)
out.to_parquet(HW+"dataset/manifest.parquet",index=False)
# csv without raw newlines in prompt
out.drop(columns=["prompt"]).assign(prompt=out.prompt.str.replace("\n"," ")).to_csv(HW+"dataset/manifest.csv",index=False)
print("manifest",len(out),"new avgen",len(new))
print(out[out.role=="avgen_pool"].groupby("split").agg(clips=("clip_id","size"),stories=("prompt_group_id","nunique")))
print("all roles:\n", out.groupby(["role","split"]).size())
