"""Spotlight (CC BY-NC 4.0, 600 клипов, человеческие ошибки с интервалами) и AVGen-Bench (MIT, подвыборка 242 видео = 22 промпта × 11 моделей, звук есть)
-> dataset/ext_spotlight.parquet, dataset/spotlight_errors.csv, dataset/ext_avgen.parquet"""
import pandas as pd,json,subprocess,os
MAP={"adherence":"script_mismatch","physical_viol":"visual_defect","app_disapp":"visual_defect","motion":"visual_defect","anatomy_body_pose":"visual_defect","logical":"directorial_issue"}
def probe(p):
    o=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration:stream=codec_type,width,height,r_frame_rate","-of","json",p]))
    v=[s for s in o["streams"] if s["codec_type"]=="video"][0]; n,d=v["r_frame_rate"].split("/")
    return dict(duration_s=float(o["format"]["duration"]),fps=float(n)/float(d),width=v["width"],height=v["height"],has_audio=int(any(s["codec_type"]=="audio" for s in o["streams"])))
rows=[];er=[]
for l in open("raw/spotlight/test/metadata.jsonl"):
    j=json.loads(l); vp="raw/spotlight/test/"+j["file_name"]
    if not os.path.exists(vp): continue
    t=probe(vp); ann=json.loads(j["annotation"]); cid="spot_"+j["id"]
    rows.append(dict(clip_id=cid,source="Spotlight",role="external_gold_spotlight",video_path="../"+vp,generator_code=j["video_from"],generator_model=j["video_from"],prompt=j["prompt"],prompt_group_id="spot_"+j["pid"],n_errors=len(ann),**t))
    for a in ann: er.append(dict(clip_id=cid,pid=j["pid"],generator=j["video_from"],start_s=a["segment"][0],end_s=a["segment"][1],spotlight_type=a["type"],category=MAP[a["type"]],difficulty=a["difficulty"],reason=a["reason"]))
S=pd.DataFrame(rows); S.to_parquet("dataset/ext_spotlight.parquet"); E=pd.DataFrame(er); E.to_csv("dataset/spotlight_errors.csv",index=False)
print("Spotlight клипов:",len(S),"ошибок:",len(E)); print(E.spotlight_type.value_counts().to_dict()); print(E.category.value_counts().to_dict())
sel=pd.read_parquet("raw/avgen/selected.parquet"); ar=[]
for _,r in sel.iterrows():
    f="dataset/videos/avgen/"+r.video_path.replace("/","__")
    if not os.path.exists(f): continue
    t=probe(f); ar.append(dict(clip_id="avgen_"+r.video_path.replace("/","__")[:-4],source="AVGen-Bench",role="avgen_pool",video_path="videos/avgen/"+r.video_path.replace("/","__"),generator_code="",generator_model=r.model,prompt=r.prompt,prompt_group_id=f"avgen_{r.category}_{r.prompt_id}",avgen_category=r.category,**t))
A=pd.DataFrame(ar); A.to_parquet("dataset/ext_avgen.parquet"); print("AVGen:",len(A),"| звук:",A.has_audio.sum(),"| длит. медиана",A.duration_s.median())
