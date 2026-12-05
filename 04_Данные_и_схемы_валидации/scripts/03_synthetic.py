"""Синтетические дефекты с точными таймкодами (известный ответ).
Источники: пул srcpool — хорошие видео VF2 (все три оценки >=4), по одному на промпт, промпты вне основной выборки; берутся самые длинные;
каждый исходник используется один раз. 300 клипов: 250 с дефектом (7 типов) + 50 чистых копий (перекодированных так же).
Выход: dataset/videos/synthetic/*.mp4 и dataset/synthetic_labels.csv"""
import cv2,numpy as np,pandas as pd,subprocess,random,os,json
R=random.Random(7); np.random.seed(7)
pr=pd.read_parquet("raw/vf2/probe.parquet").set_index("video_name")
meta=pd.read_parquet("raw/vf2/srcpool_meta.parquet"); meta=meta[meta.video_name.isin(pr.index)]
main=pd.read_parquet("raw/vf2/sample_meta.parquet")
cand=meta[meta.video_name.map(lambda v: pr.loc[v,'duration']>=2.0)].copy()
cand['dur']=cand.video_name.map(lambda v: pr.loc[v,'duration']); cand=cand.sort_values('dur',ascending=False)  # сначала самые длинные
print("кандидатов-источников:",len(cand),"групп:",cand.pid.nunique())
os.makedirs("dataset/videos/synthetic",exist_ok=True)
TYPES={"freeze":("visual_defect","flicker_artifact"),"jump_cut":("visual_defect","camera_editing"),"stutter":("visual_defect","flicker_artifact"),
 "black_flash":("visual_defect","flicker_artifact"),"mirror":("visual_defect","object_continuity"),"crop_jump":("visual_defect","camera_editing"),"color_shift":("visual_defect","blur_distortion")}
def read(p):
    c=cv2.VideoCapture(p); fps=c.get(5); fr=[]
    while True:
        ok,f=c.read()
        if not ok: break
        fr.append(f)
    return fr,fps
def write(fr,fps,out):
    h,w=fr[0].shape[:2]; w-=w%2; h-=h%2
    pr_=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{w}x{h}","-r",str(fps),"-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","20",out],stdin=subprocess.PIPE)
    for f in fr: pr_.stdin.write(np.ascontiguousarray(f[:h,:w]).tobytes())
    pr_.stdin.close(); pr_.wait()
def inject(fr,fps,t):
    n=len(fr); L=max(2,int(round(fps*R.uniform(0.4,0.7)))); L=min(L,n//3); s=R.randint(1,n-L-1); fr=[f.copy() for f in fr]; e=s+L
    if t=="freeze":
        for i in range(s,e): fr[i]=fr[s].copy()
    elif t=="jump_cut":          # вырезаем кусок: скачок сюжета/позы, длина ролика уменьшается
        cut=max(3,int(fps*R.uniform(0.5,0.9))); cut=min(cut,n//3); s=R.randint(1,n-cut-1); fr=fr[:s]+fr[s+cut:]; e=s+1; L=1
    elif t=="stutter":           # повтор 2 кадров туда-сюда
        a,b=fr[s].copy(),fr[min(s+1,n-1)].copy()
        for k,i in enumerate(range(s,e)): fr[i]=a if k%2==0 else b
    elif t=="black_flash":
        L=max(1,int(fps*0.12)); e=s+L
        for i in range(s,e): fr[i][:]=0
    elif t=="mirror":
        for i in range(s,e): fr[i]=fr[i][:,::-1].copy()
    elif t=="crop_jump":
        for i in range(s,e):
            h,w=fr[i].shape[:2]; c=fr[i][int(h*.12):int(h*.88),int(w*.12):int(w*.88)]; fr[i]=cv2.resize(c,(w,h))
    elif t=="color_shift":
        for i in range(s,e):
            f=fr[i].astype(np.int16); f[:,:,2]+=70; f[:,:,0]-=50; fr[i]=np.clip(f,0,255).astype(np.uint8)
    return fr,s/fps,min(e,len(fr))/fps if t!="jump_cut" else (s+1)/fps
rows=[]; k=0
for _,r in cand.iterrows():
    if k>=300: break
    fr,fps=read(f"dataset/videos/srcpool/{r.video_name}.mp4")
    if len(fr)<12 or fps<=0: continue
    clip=f"syn_{k:03d}"; out=f"dataset/videos/synthetic/{clip}.mp4"
    if k<250:
        t=list(TYPES)[k%7]; nf,s,e=inject(fr,fps,t); write(nf,fps,out)
        rows.append(dict(clip_id=clip,source_video=r.video_name,source_prompt_group=r.pid,defect_type=t,category=TYPES[t][0],subcategory=TYPES[t][1],start_s=round(s,3),end_s=round(e,3),has_defect=1))
    else:
        write(fr,fps,out); rows.append(dict(clip_id=clip,source_video=r.video_name,source_prompt_group=r.pid,defect_type="none",category="",subcategory="",start_s=np.nan,end_s=np.nan,has_defect=0))
    k+=1
pd.DataFrame(rows).to_csv("dataset/synthetic_labels.csv",index=False); print(len(rows)); print(pd.DataFrame(rows).defect_type.value_counts().to_dict())
