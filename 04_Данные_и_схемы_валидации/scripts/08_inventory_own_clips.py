"""Инвентаризация собственных роликов проекта вне каталога hw4: кандидаты в «чистые/одобренные» примеры.
Происхождение НЕ проверяется автоматически: attachments могут быть референсами чужих роликов."""
import subprocess,os,json,glob,pandas as pd,re
from pathlib import Path
DATA_ROOT = os.environ.get("DATA_ROOT", str(Path(__file__).resolve().parents[1]))
roots = [p for p in [DATA_ROOT, os.environ.get("DOWNLOADS_ROOT", ""), os.environ.get("EXTRA_ROOT", "")] if p]
fs=[]
for r in roots:
    out=subprocess.run(["find",r,"-type","f","(","-iname","*.mp4","-o","-iname","*.mov","-o","-iname","*.webm",")","-size","+150k","-not","-path","*/hw4/*"],capture_output=True,text=True).stdout.splitlines()
    fs+= [f for f in out if "/hw4/" not in f and "/venv/" not in f and "node_modules" not in f]
rows=[]
for f in sorted(set(fs)):
    try:
        o=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration:stream=codec_type,width,height","-of","json",f]))
        v=[s for s in o["streams"] if s["codec_type"]=="video"]; a=any(s["codec_type"]=="audio" for s in o["streams"])
        rows.append(dict(path=f,top=("attachments" if "attachments" in f else "/".join(f.split("/")[:3])),size_mb=round(os.path.getsize(f)/1e6,1),duration_s=float(o["format"]["duration"]),w=v[0]["width"] if v else 0,h=v[0]["height"] if v else 0,has_audio=a,mtime=pd.Timestamp(os.path.getmtime(f),unit="s").strftime("%F"),
          sibling_prompt_files=len([g for g in glob.glob(os.path.dirname(f)+"/*") if re.search(r"prompt|script|scenario|brief",os.path.basename(g),re.I)])))
    except Exception: pass
d=pd.DataFrame(rows); d.to_csv("dataset/inventory_own_clips.csv",index=False)
print(len(d),"файлов"); print(d.groupby("top").agg(n=("path","size"),dur_med=("duration_s","median"),ge5s=("duration_s",lambda x:(x>=5).sum()),with_prompt_nearby=("sibling_prompt_files",lambda x:(x>0).sum())).sort_values("n",ascending=False).head(25))
