"""Скачать оставшиеся клипы AVGen-Bench (свежие модели, без уже размеченных и без MOVA), ffprobe, jobs csv."""
from pathlib import Path
import os, json, subprocess, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import hf_hub_download

DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
FRESH = {"Kling_2.6","LTX-2","LTX-2.3","Ovi_11","Seedance_1.5_pro","Seedance_2","Sora_2","Veo_3.1_fast","Veo_3.1_quality","Wan_2.6"}
REPO = "microsoft/AVGen-Bench"
OUTV = HW + "dataset/videos/avgen/"
RAWF = HW + "raw/avgen/files/"
os.makedirs(OUTV, exist_ok=True)
os.makedirs(RAWF, exist_ok=True)

def cid(vp):
    return "avgen_" + vp.replace("/", "__").replace(".mp4", "")

def dest(vp):
    return OUTV + vp.replace("/", "__")

def probe(path):
    q = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-show_entries","format=duration:stream=codec_type,width,height,r_frame_rate,duration",
        "-of","json", path], stderr=subprocess.STDOUT))
    dur = float(q.get("format",{}).get("duration") or 0)
    w=h=fps=0; has_a=0
    for s in q.get("streams") or []:
        if s.get("codec_type")=="video":
            w=int(s.get("width") or 0); h=int(s.get("height") or 0)
            fr=s.get("r_frame_rate") or "0/1"
            n,d=fr.split("/") if "/" in fr else (fr,"1")
            fps=float(n)/float(d) if float(d) else 0
            if not dur and s.get("duration"): dur=float(s["duration"])
        if s.get("codec_type")=="audio": has_a=1
    return dict(duration_s=dur, width=w, height=h, fps=fps, has_audio=has_a)

def one(vp, tries=4):
    out=dest(vp)
    err=None
    for att in range(tries):
        try:
            if os.path.exists(out) and os.path.getsize(out)>100_000:
                # already there
                pass
            else:
                p=hf_hub_download(REPO, vp, repo_type="dataset", local_dir=RAWF)
                if os.path.exists(out):
                    if os.path.getsize(out)<100_000:
                        os.remove(out)
                    else:
                        p=out
                if not os.path.exists(out):
                    try:
                        os.link(p, out)
                    except OSError:
                        import shutil; shutil.copy2(p, out)
            pr=probe(out)
            return dict(video_path=vp, dest=out, ok=1, error="", **pr)
        except Exception as e:
            err=str(e)[:300]
            time.sleep(2+att*3)
    return dict(video_path=vp, dest=out, ok=0, error=err or "fail", duration_s=0, width=0, height=0, fps=0, has_audio=0)

def main():
    m=pd.read_parquet(HW+"raw/avgen/metadata.parquet")
    done={f[:-5] for f in os.listdir(HW+"labeling/raw_responses") if f.startswith("avgen_") and f.endswith(".json")}
    m=m.copy(); m["clip_id"]=m.video_path.map(cid)
    rem=m[m.model.isin(FRESH) & ~m.clip_id.isin(done)].copy()
    rem.to_parquet(HW+"raw/avgen/remaining_todo.parquet", index=False)
    print("remaining", len(rem), "already labeled skipped", m.clip_id.isin(done).sum(), flush=True)
    rows=[]
    with ThreadPoolExecutor(8) as ex:
        futs={ex.submit(one, vp): vp for vp in rem.video_path}
        n=0
        for fu in as_completed(futs):
            r=fu.result(); rows.append(r); n+=1
            if n%50==0 or not r["ok"]:
                print(f"{n}/{len(rem)} ok={sum(x['ok'] for x in rows)} fail={sum(1-x['ok'] for x in rows)} last={r['video_path'][:80]}", flush=True)
    pr=pd.DataFrame(rows)
    pr=pr.merge(rem, left_on="video_path", right_on="video_path", how="left")
    pr.to_parquet(HW+"raw/avgen/remaining_probe.parquet", index=False)
    # duration 5–12 s with container slack (Sora ~12.1 s is a 12 s setting)
    ok=pr[(pr.ok==1) & (pr.duration_s>=5.0) & (pr.duration_s<=12.5)].copy()
    outr=pr[(pr.ok==1) & ~((pr.duration_s>=5.0)&(pr.duration_s<=12.5))]
    fail=pr[pr.ok==0]
    print("probed ok", (pr.ok==1).sum(), "in range", len(ok), "out of range", len(outr), "fail", len(fail), flush=True)
    if len(outr):
        print("out of range by model\n", outr.groupby("model").duration_s.agg(["count","min","max"]), flush=True)
    if len(fail):
        print("FAIL", fail.video_path.tolist()[:20], flush=True)
    jobs=pd.DataFrame({
        "clip_id": ok.clip_id,
        "video_path": ok.dest,
        "prompt": ok.prompt,
        "duration": ok.duration_s,
        "has_audio": ok.has_audio,
    })
    jobs.to_csv(HW+"labeling/jobs_avgen_rest.csv", index=False)
    print("jobs", len(jobs), "has_audio", int(ok.has_audio.sum()), "written labeling/jobs_avgen_rest.csv", flush=True)
    print(ok.groupby("model").agg(n=("clip_id","size"), dur_med=("duration_s","median"), audio=("has_audio","sum")).to_string(), flush=True)

if __name__=="__main__":
    main()
