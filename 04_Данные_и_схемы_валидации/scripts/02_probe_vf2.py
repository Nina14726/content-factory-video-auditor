"""ffprobe всех скачанных видео VF2 -> raw/vf2/probe.parquet"""
import subprocess,json,glob,os,pandas as pd
from concurrent.futures import ThreadPoolExecutor
def pr(p):
    try:
        o=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate,nb_frames,codec_name:format=duration,size","-of","json",p]))
        s=o['streams'][0]; n,d=s['r_frame_rate'].split('/')
        return dict(video_name=os.path.basename(p)[:-4],width=s['width'],height=s['height'],fps=float(n)/float(d),duration=float(o['format']['duration']),frames=int(s.get('nb_frames') or 0),size_bytes=int(o['format']['size']))
    except Exception as e: return dict(video_name=os.path.basename(p)[:-4],error=str(e)[:80])
fs=sorted(glob.glob("dataset/videos/vf2/*.mp4")+glob.glob("dataset/videos/srcpool/*.mp4"))
with ThreadPoolExecutor(8) as ex: r=list(ex.map(pr,fs))
pd.DataFrame(r).to_parquet("raw/vf2/probe.parquet"); print(len(r),sum('error' in x for x in r))
