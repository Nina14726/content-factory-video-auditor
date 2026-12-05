"""Манифест v1 = v0 (2 349, сплиты заморожены) + оставшиеся AVGen-Bench (2 084 скачано, 279 размечено в остановленном прогоне)
+ Goku Seedance-2 портретные (1 806; SD2_01602 исключён: prohibited content).
Пишет dataset/manifest_v1.{parquet,csv}, dataset/manifest_labeled_v1.{parquet,csv}, dataset/gemini_issues_v1.{parquet,csv}. v0-файлы не трогает."""
import os
from pathlib import Path
import pandas as pd, numpy as np, os, json, re, hashlib
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
EXCL={"SD2_01602"}
old=pd.read_parquet(HW+"dataset/manifest.parquet")
# ---------- AVGen rest (логика scripts/14) ----------
pr=pd.read_parquet(HW+"raw/avgen/remaining_probe.parquet")
pr=pr[(pr.ok==1)&(pr.duration_s>=5)&(pr.duration_s<=12.5)&(~pr.clip_id.isin(set(old.clip_id)))].copy()
pr["prompt_group_id"]="avgen_"+pr.category.astype(str)+"_"+pr.prompt_id.astype(str)
av=pd.DataFrame(dict(clip_id=pr.clip_id,source="AVGen-Bench",role="avgen_pool",video_path="videos/avgen/"+pr.dest.map(os.path.basename),
    generator_code="",generator_model=pr.model,prompt=pr.prompt,prompt_group_id=pr.prompt_group_id,avgen_category=pr.category,
    duration_s=pr.duration_s.astype(float),fps=pr.fps.astype(float),width=pr.width.astype(int),height=pr.height.astype(int),has_audio=pr.has_audio.astype(int)))
story_split=old[old.role=="avgen_pool"].drop_duplicates("prompt_group_id").set_index("prompt_group_id")["split"]
av["split"]=av.prompt_group_id.map(story_split)
todo=av[av.split.isna()].drop_duplicates("prompt_group_id")
fa=np.zeros(len(todo),int)
for k,(_,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(todo,todo.avgen_category.astype("category").cat.codes,todo.prompt_group_id)): fa[te]=k
av.loc[av.split.isna(),"split"]=av.loc[av.split.isna(),"prompt_group_id"].map(pd.Series(np.where(fa==0,"val",np.where(fa==1,"test","train")),index=todo.prompt_group_id.values))
# ---------- Goku ----------
gk=pd.read_parquet(HW+"raw/goku/manifest.parquet"); gk=gk[~gk.clip_id.isin(EXCL)].copy()
prompt=gk.prompt_en.fillna("").where(gk.prompt_en.fillna("").str.len()>0,gk.prompt_zh)
norm=prompt.str.lower().str.replace(r"\W+"," ",regex=True).str.strip()
# группы: совпадение полного нормализованного промпта ИЛИ первых 120 символов (union-find)
par=list(range(len(gk)))
def f(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
for key in (norm.values, norm.str[:120].values):
    first={}
    for i,k in enumerate(key):
        if k in first: par[f(i)]=f(first[k])
        else: first[k]=i
root=[f(i) for i in range(len(gk))]
gid=["goku_"+hashlib.md5(norm.values[r].encode()).hexdigest()[:10] for r in root]
gk["prompt_group_id"]=gid
ref=pd.read_csv(HW+"labeling/goku_reference_clean.csv"); refset=set(ref.clip_id)
gk["is_reference_clean"]=gk.clip_id.isin(refset)
ref_groups=set(gk[gk.is_reference_clean].prompt_group_id)
G=gk.drop_duplicates("prompt_group_id"); fold=pd.Series(0,index=G.prompt_group_id.values)
for k,(_,te) in enumerate(GroupKFold(5).split(G,groups=G.prompt_group_id)): fold.iloc[te]=k
gsplit=pd.Series(np.where(fold.values==0,"val","train"),index=fold.index)
gsplit[gsplit.index.isin(ref_groups)]="val"   # условно чистые (два прохода Gemini) целиком в val
go=pd.DataFrame(dict(clip_id=gk.clip_id,source="Goku-Seedance2",role="goku_vertical",video_path="raw/goku/"+gk.file,generator_code="",
    generator_model=gk.model,prompt=prompt,prompt_group_id=gk.prompt_group_id,duration_s=gk.duration_s.astype(float),fps=gk.fps.astype(float),
    width=gk.width.astype(int),height=gk.height.astype(int),has_audio=gk.has_audio.astype(int),split=gk.prompt_group_id.map(gsplit),
    goku_platform=gk.platform,goku_near_9x16=gk.near_9x16,goku_source_url=gk.source_url,is_reference_clean=gk.is_reference_clean))
# ---------- concat ----------
new=pd.concat([av,go],ignore_index=True)
for c in old.columns:
    if c not in new.columns: new[c]=np.nan
new["orientation"]=np.where(new.height>new.width,"9:16-like",np.where(new.width>new.height,"16:9-like","1:1"))
new["is_modern_generator"]=True; new["gen_base"]=new.generator_model; new["story_id"]=new.prompt_group_id
out=pd.concat([old.assign(is_reference_clean=False),new[list(old.columns)+["goku_platform","goku_near_9x16","goku_source_url","is_reference_clean"]]],ignore_index=True)
out["is_reference_clean"]=out.is_reference_clean.fillna(False).astype(bool); out["row_id"]=range(len(out))
# ---------- проверки утечек ----------
tr=out[out.split=="train"]
for a in ["val","test","test_heldout_generator","dev_gold_turn_around","test_external_spotlight"]:
    assert not set(tr.prompt_group_id)&set(out[out.split==a].prompt_group_id),a
assert not set(out[out.split=="val"].prompt_group_id)&set(out[out.split=="test"].prompt_group_id)
assert not set(tr.gen_base.unique())&{"kling","sora"}  # Kling/Sora исключены из train только внутри VF2
assert out.clip_id.is_unique and not out.clip_id.isin(EXCL).any()
assert set(out[out.role=="goku_vertical"].split)<= {"train","val"}
assert (out[out.is_reference_clean].split=="val").all()
for sid,sp in story_split.items(): assert set(out[out.prompt_group_id==sid].split)=={sp}
out.to_parquet(HW+"dataset/manifest_v1.parquet",index=False)
out.assign(prompt=out.prompt.astype(str).str.replace("\n"," ")).to_csv(HW+"dataset/manifest_v1.csv",index=False)
# ---------- метки ----------
rows=[];iss=[]
for fn in os.listdir(HW+"labeling/raw_responses"):
    r=json.load(open(HW+"labeling/raw_responses/"+fn)); d=json.loads(r["text"]); cid=r["clip_id"]; s=d.get("scores") or {}
    ii=d.get("issues",[]) or []
    rows.append(dict(clip_id=cid,gemini_status=d.get("status"),gemini_n_issues=len(ii),gemini_cost_usd=r.get("cost_usd"),
        gemini_has_defect=int(any(x.get("category") in ("visual_defect","script_mismatch") for x in ii)),
        **{"gemini_score_"+k:v for k,v in s.items() if not isinstance(v,(dict,list))}))
    for i in ii: iss.append(dict(clip_id=cid,**{k:(v if not isinstance(v,(dict,list)) else json.dumps(v,ensure_ascii=False)) for k,v in i.items()}))
L=pd.DataFrame(rows); I=pd.DataFrame(iss)
gc=pd.read_parquet(HW+"dataset/gemini_clips_goku.parquet")
gc=gc[~gc.clip_id.isin(EXCL)].rename(columns={"n_issues":"gemini_n_issues","has_defect":"gemini_has_defect","sound_bug":"gemini_sound_bug"})
keep=["clip_id","gemini_status","gemini_n_issues","gemini_has_defect","gemini_sound_bug","gemini_cost_usd"]+[c for c in gc.columns if c.startswith("gemini_score_")]
L=pd.concat([L,gc[keep]],ignore_index=True)
p2=pd.read_csv(HW+"labeling/goku_pass2_rejected.csv")[["clip_id","pass2_n_issues","pass2_max_severity"]]
p2c=pd.read_csv(HW+"labeling/goku_clean_confirmed.csv")[["clip_id","pass2_clean_confidence"]]
ref2=ref[["clip_id","tier"]].rename(columns={"tier":"reference_tier"})
ml=out.merge(L,on="clip_id",how="left").merge(p2,on="clip_id",how="left").merge(p2c,on="clip_id",how="left").merge(ref2,on="clip_id",how="left")
ml["pass2_checked"]=ml.clip_id.isin(set(p2.clip_id)|set(p2c.clip_id)).astype(int)
ml["has_gemini_label"]=ml.gemini_status.notna().astype(int)
ml.to_parquet(HW+"dataset/manifest_labeled_v1.parquet",index=False)
ml.assign(prompt=ml.prompt.astype(str).str.replace("\n"," ")).to_csv(HW+"dataset/manifest_labeled_v1.csv",index=False)
gi=pd.read_parquet(HW+"dataset/gemini_issues_goku.parquet"); gi=gi[(gi.sound_bug==0)&(~gi.clip_id.isin(EXCL))]
src=out.set_index("clip_id").source
I["source"]=I.clip_id.map(src)
AI=pd.concat([I,gi[[c for c in gi.columns if c not in ("sound_bug",)]]],ignore_index=True)
AI["source"]=AI.clip_id.map(src)
AI.to_parquet(HW+"dataset/gemini_issues_v1.parquet",index=False); AI.to_csv(HW+"dataset/gemini_issues_v1.csv",index=False)
print("manifest_v1",len(out)); print(out.groupby(["role","split"]).size().unstack(fill_value=0))
print("stories by split",out.groupby("split").prompt_group_id.nunique().to_dict())
print("labeled",ml.has_gemini_label.sum(), ml[ml.has_gemini_label==1].source.value_counts().to_dict())
print("unlabeled responses not in manifest",len(set(L.clip_id)-set(out.clip_id)))
print("issues",len(AI),AI.source.value_counts(dropna=False).to_dict())
print("goku groups",gk.prompt_group_id.nunique(),"goku split",go.split.value_counts().to_dict(),"ref in val",go[go.is_reference_clean].split.value_counts().to_dict())
