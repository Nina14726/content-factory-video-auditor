"""Сборка манифеста dataset/manifest.parquet|csv (одна строка на ролик) + сплит без утечек + проверка утечек."""
import pandas as pd,numpy as np,json,os,subprocess,re
from sklearn.model_selection import StratifiedGroupKFold
MODELS={'A':'ruyi','a':'anidiff','b':'latte','c':'mochi1_preview','d':'modelscope','e':'cogvideox_2b','f':'cogvideox_5b','g':'cogvideox15_5b','h':'lavie_base','i':'ltx_video_091','j':'zeroscope','k':'text2video_zero','m':'hotshot_xl','n':'videocrafter2','p':'vchitect2','q':'magictime','r':'kling','s':'sora','t':'pika_v2_2','u':'opensora_plan_v1_3','v':'wanx21_1_3b','w':'wanx21_14b','x':'opensora_v1_2','y':'stepvideo_t2v','z':'ltx_video_095'}
MODERN={'kling','sora','pika_v2_2','ruyi','wanx21_1_3b','wanx21_14b','cogvideox15_5b','ltx_video_095','stepvideo_t2v','opensora_plan_v1_3','vchitect2'}
HELD_OUT={'kling','sora'}   # генераторы, целиком уходящие в тест «новый генератор»
pr=pd.read_parquet("raw/vf2/probe.parquet").set_index("video_name")
def audio(p): return int(bool(subprocess.check_output(["ffprobe","-v","error","-select_streams","a","-show_entries","stream=codec_type","-of","csv=p=0",p]).strip()))
def tech(v,path):
    r=pr.loc[v] if v in pr.index else None
    return r
rows=[]
# 1) VF2 основная выборка (дубликаты имён — помечаем и оставляем одну запись по умолчанию, спорные метки считаются в EDA)
m=pd.read_parquet("raw/vf2/sample_meta.parquet")
dupmask=m.video_name.duplicated(keep=False)
for _,r in m.drop_duplicates("video_name",keep="first").iterrows():
    t=pr.loc[r.video_name]
    rows.append(dict(clip_id=f"vf2_{r.video_name}",source="VideoFeedback2",role="main_vf2",video_path=f"videos/vf2/{r.video_name}.mp4",generator_code=r.code,generator_model=MODELS[r.code],
      prompt=r.prompt,prompt_group_id=f"vf2_{r.pid}",duration_s=t.duration,fps=t.fps,width=int(t.width),height=int(t.height),has_audio=0,
      vf2_visual_quality=r.visual_quality,vf2_text_alignment=r.text_alignment,vf2_physical_consistency=r.physical_consistency,vf2_duplicate_name=bool(dupmask[m.video_name==r.video_name].any())))
# 2) исходники для синтетики
sp=pd.read_parquet("raw/vf2/srcpool_meta.parquet")
for _,r in sp.iterrows():
    t=pr.loc[r.video_name]
    rows.append(dict(clip_id=f"vf2_{r.video_name}",source="VideoFeedback2",role="synthetic_source",video_path=f"videos/srcpool/{r.video_name}.mp4",generator_code=r.code,generator_model=MODELS[r.code],
      prompt=r.prompt,prompt_group_id=f"vf2_{r.pid}",duration_s=t.duration,fps=t.fps,width=int(t.width),height=int(t.height),has_audio=0,
      vf2_visual_quality=r.visual_quality,vf2_text_alignment=r.text_alignment,vf2_physical_consistency=r.physical_consistency,vf2_duplicate_name=False))
# 3) синтетика
sy=pd.read_csv("dataset/synthetic_labels.csv"); spi=sp.set_index("video_name")
for _,r in sy.iterrows():
    p=f"dataset/videos/synthetic/{r.clip_id}.mp4"; q=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate:format=duration","-of","json",p]))
    s=q['streams'][0]; n,d=s['r_frame_rate'].split('/'); src=spi.loc[r.source_video]
    rows.append(dict(clip_id=r.clip_id,source="synthetic",role="synthetic",video_path=f"videos/synthetic/{r.clip_id}.mp4",generator_code=src.code,generator_model="synthetic_from_"+MODELS[src.code],
      prompt=src.prompt,prompt_group_id=f"vf2_{src.pid}",duration_s=float(q['format']['duration']),fps=float(n)/float(d),width=s['width'],height=s['height'],has_audio=0,
      syn_source_video=r.source_video,syn_defect_type=r.defect_type,syn_has_defect=int(r.has_defect),syn_category=r.category,syn_subcategory=r.subcategory,syn_start_s=r.start_s,syn_end_s=r.end_s))
# 4) gold
G=pd.read_csv("labeling/jobs_gold.csv")
for _,r in G.iterrows():
    q=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate","-of","json",r.video_path]))['streams'][0]; n,d=q['r_frame_rate'].split('/')
    rows.append(dict(clip_id=r.clip_id,source="own_turn_around",role="gold",video_path="videos/gold/"+os.path.basename(r.video_path),generator_code="",generator_model=("seedance_2_5" if "seedance" in r.clip_id else "wan_3_0"),
      prompt=open(r.prompt).read().strip(),prompt_group_id="gold_turn_around",duration_s=r.duration,fps=float(n)/float(d),width=q['width'],height=q['height'],has_audio=audio(r.video_path),
      gold_ground_truth={"gold_v3_seedance":"ground_truth_v3 S1-S7","gold_v3_wan":"ground_truth_v3 W1-W7","gold_v4_seedance":"ground_truth_v4 S4-1..S4-5","gold_v4_wan":"ground_truth_v4 W4-1..W4-7"}.get(r.clip_id,"reel_compare/check_take1 (5 ошибок)")))
d=pd.DataFrame(rows)
EXT=[pd.read_parquet("dataset/ext_spotlight.parquet"),pd.read_parquet("dataset/ext_avgen.parquet")]
EXT[0]["has_defect_label"]=(EXT[0].n_errors>0).astype(int)
d=pd.concat([d]+EXT,ignore_index=True)
d['orientation']=np.where(d.height>d.width,"9:16-like",np.where(d.width>d.height,"16:9-like","1:1"))
d['is_modern_generator']=d.generator_model.str.replace("synthetic_from_","").isin(MODERN)
# слабое отображение осей VF2 в категории Master Breakdown (порог <=2 из 5 = «плохо»)
d['weak_visual_defect']=((d.vf2_visual_quality<=2)|(d.vf2_physical_consistency<=2)).astype('Int8').where(d.vf2_visual_quality.notna())
d['weak_script_mismatch']=(d.vf2_text_alignment<=2).astype('Int8').where(d.vf2_visual_quality.notna())
d['weak_any_defect']=((d.weak_visual_defect==1)|(d.weak_script_mismatch==1)).astype('Int8').where(d.vf2_visual_quality.notna())
d['mb_category']=np.where(d.role=="synthetic",d.syn_category.fillna(""),"")
d['has_defect_label']=np.where(d.role=="synthetic",d.syn_has_defect,d.weak_any_defect)
d.loc[d.role=="external_gold_spotlight",'has_defect_label']=(d.n_errors>0).astype(int)
# ---- сплит ----
d['gen_base']=d.generator_model.str.replace('synthetic_from_','')
d['story_id']=d.prompt_group_id
d['split']=""
d.loc[d.role=="gold","split"]="dev_gold_turn_around"
d.loc[d.role=="external_gold_spotlight","split"]="test_external_spotlight"
pool=d[d.role.isin(["main_vf2","synthetic","synthetic_source"])].copy()
ho_groups=set(pool[pool.gen_base.isin(HELD_OUT)].prompt_group_id)
ho=pool.prompt_group_id.isin(ho_groups)
d.loc[ho.reindex(d.index,fill_value=False)&d.role.isin(["main_vf2","synthetic","synthetic_source"])&d.gen_base.isin(HELD_OUT),"split"]="test_heldout_generator"
d.loc[ho.reindex(d.index,fill_value=False)&d.role.isin(["main_vf2","synthetic","synthetic_source"])&(d.split==""),"split"]="excluded_prompt_overlap_heldout"
rest=d[(d.split=="")&d.role.isin(["main_vf2","synthetic","synthetic_source"])]
y=rest.has_defect_label.fillna(0).astype(int).values; g=rest.prompt_group_id.values
sg=StratifiedGroupKFold(n_splits=7,shuffle=True,random_state=42); fold=np.zeros(len(rest),int)
for k,(_,te) in enumerate(sg.split(rest,y,g)): fold[te]=k
d.loc[rest.index,"split"]=np.where(fold==0,"val",np.where(fold==1,"test","train"))
av=d[d.role=="avgen_pool"]; ya=av.avgen_category.astype("category").cat.codes.values
fa=np.zeros(len(av),int)
for k,(_,te) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(av,ya,av.prompt_group_id.values)): fa[te]=k
d.loc[av.index,"split"]=np.where(fa==0,"val",np.where(fa==1,"test","train"))
# ---- проверка утечек ----
tr=d[d.split.isin(["train"])]; 
for a in ["val","test","test_heldout_generator","dev_gold_turn_around","test_external_spotlight"]:
    ov=set(tr.prompt_group_id)&set(d[d.split==a].prompt_group_id); assert not ov,(a,len(ov))
assert not set(d[d.split=="val"].prompt_group_id)&set(d[d.split=="test"].prompt_group_id)
assert not set(d[d.split=="train"].gen_base.unique())&HELD_OUT
syn=d[d.role=="synthetic"]; src=d.set_index("clip_id")
assert all(src.loc["vf2_"+syn.syn_source_video,"split"].values==syn.split.values),"синтетика и её исходник в разных сплитах"
d.insert(0,"row_id",range(len(d)))
d.to_parquet("dataset/manifest.parquet"); d.drop(columns=["prompt"]).assign(prompt=d.prompt.str.replace("\n"," ")).to_csv("dataset/manifest.csv",index=False)
print(d.groupby(["role","split"]).size()); print("УТЕЧЕК НЕТ: проверки пройдены")
# ---- BrokenVideos (только список, видео не качали) ----
bv=[]
for sp_ in ["train","valid","test"]:
    for l in open(f"raw/bv/{sp_ if sp_!='valid' else 'valid'}.txt").read().split():
        bv.append(dict(clip_id="bv_"+l,source="BrokenVideos",role="external_eval_only",official_split=sp_,generator_code=re.sub(r"_\d+$","",l),has_pixel_masks=True,video_downloaded=False))
pd.DataFrame(bv).to_parquet("dataset/manifest_external_brokenvideos.parquet"); print("BrokenVideos:",len(bv))
