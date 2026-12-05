"""Второй проход Gemini «find any defect» по чистым кандидатам Goku.
python 19_gemini_pass2.py jobs.csv ; env NSHARD/SHARD, CAP (по умолчанию 8). Ключ только из env GEMINI_API_KEY.
Ответы: labeling/raw_responses_goku_pass2/<clip_id>.json, расход: labeling/cost_log_goku_pass2.csv.
Пустой ответ = сбой, одна повторная попытка. 402/billing -> labeling/STOP_BILLING и выход у всех шардов.
Потолок: перед каждым запросом сумма лога + резерв на 8 inflight >= CAP -> labeling/STOP_CAP_PASS2 и выход."""
from pathlib import Path
import os,sys,json,time,pandas as pd
from google import genai
from google.genai import types
MODEL="gemini-3.8-flash"; PIN,POUT=0.75,3.75
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
TPL=open(HW+"labeling/gemini_prompt_pass2.md").read()
OUTD=HW+"labeling/raw_responses_goku_pass2/"; LOG=HW+"labeling/cost_log_goku_pass2.csv"
STOP=HW+"labeling/STOP_BILLING"; STOPCAP=HW+"labeling/STOP_CAP_PASS2"; CAP=float(os.environ.get("CAP",8))
S={"type":"STRING"}; N={"type":"NUMBER"}
def O(**k): return {"type":"OBJECT","properties":k,"required":list(k)}
SCHEMA=O(verdict={"type":"STRING","enum":["clean","defects"]},clean_confidence=N,checked_notes=S,
 issues={"type":"ARRAY","items":O(start_s=N,end_s=N,category={"type":"STRING","enum":["visual_defect","script_mismatch","audio_issue","directorial_issue"]},
   subcategory=S,severity={"type":"STRING","enum":["story_breaking","visual","minor"]},observed_fact=S,explanation=S,confidence=N)})
c=genai.Client(api_key=os.environ["GEMINI_API_KEY"],http_options=types.HttpOptions(timeout=240000))
jobs=pd.read_csv(sys.argv[1]); NS=int(os.environ.get('NSHARD',1)); SH=int(os.environ.get('SHARD',0)); jobs=jobs.iloc[SH::NS]
os.makedirs(OUTD,exist_ok=True)
if not os.path.exists(LOG): open(LOG,"w").write("ts,clip_id,model,in_tokens,out_tokens,thinking_tokens,cost_usd,seconds,ok,note\n")
def is_billing(e):
    e=(e or "").lower()
    if "429" in e or "rate limit" in e or "try again later" in e: return False
    return any(k in e for k in ["402","payment required","billing","prepay","prepaid","insufficient credit","insufficient funds","exceeded your current quota","quota_exceeded","quota exceeded"])
def spent():
    try: d=pd.read_csv(LOG); return float(d.cost_usd.sum()), max(len(d[d.ok==1]),1)
    except Exception: return 0.0,1
def logrow(cid,i,o,th,cost,sec,ok,note): open(LOG,"a").write(f"{time.strftime('%F %T')},{cid},{MODEL},{i},{o},{th},{cost:.5f},{sec:.1f},{ok},{note}\n")
for _,j in jobs.iterrows():
    out=OUTD+f"{j.clip_id}.json"
    if os.path.exists(out): continue
    for f in (STOP,STOPCAP):
        if os.path.exists(f): print("STOP present",f,flush=True); raise SystemExit(2)
    s,n=spent(); avg=s/n if s else 0.012
    if s+8*avg>=CAP: open(STOPCAP,"a").write(f"{time.strftime('%F %T')} spent={s:.4f}\n"); print("CAP_STOP",s,flush=True); raise SystemExit(4)
    ha=int(j.has_audio)
    note=("The video HAS an audio track (confirmed by ffprobe): listen for abrupt cuts, missing or mismatched sounds, garbled speech, lip-sync errors, distortion or silence where sound is expected." if ha else "The video has NO audio track (confirmed by ffprobe); do not report audio issues.")
    txt=TPL.replace("{AUDIO_NOTE}",note).replace("{PROMPT}",str(j.prompt).strip()).replace("{DURATION:.1f}",f"{float(j.duration):.1f}")
    data=open(j.video_path,"rb").read(); mime="video/webm" if str(j.video_path).lower().endswith(".webm") else "video/mp4"
    done=False
    for empty_try in range(2):          # пустой ответ -> одна повторная попытка
        t=time.time(); resp=None; err=""
        for att in range(3):            # ошибки API (кроме billing) -> до 3 попыток
            try:
                resp=c.models.generate_content(model=MODEL,contents=types.Content(parts=[types.Part(inline_data=types.Blob(data=data,mime_type=mime)),types.Part(text=txt)]),
                  config=types.GenerateContentConfig(response_mime_type="application/json",response_schema=SCHEMA,temperature=0.2)); break
            except Exception as e:
                err=str(e)[:500]; print("ERR",j.clip_id,att,err[:200],flush=True)
                if is_billing(err):
                    open(STOP,"a").write(time.strftime("%F %T")+" "+j.clip_id+" "+err.replace("\n"," ")+"\n"); print("BILLING_STOP",flush=True); raise SystemExit(3)
                time.sleep(5)
        if resp is None: logrow(j.clip_id,0,0,0,0,time.time()-t,0,"api_error"); break
        u=resp.usage_metadata; i=u.prompt_token_count or 0; o=u.candidates_token_count or 0; th=u.thoughts_token_count or 0
        cost=(i*PIN+(o+th)*POUT)/1e6; txtr=resp.text
        try: parsed=json.loads(txtr) if txtr else None
        except Exception: parsed=None
        if not parsed or "verdict" not in parsed:
            logrow(j.clip_id,i,o,th,cost,time.time()-t,0,f"empty_or_invalid_try{empty_try}"); print("EMPTY",j.clip_id,empty_try,flush=True); continue
        json.dump({"clip_id":j.clip_id,"model":MODEL,"pass":2,"text":txtr,"usage":{"in":i,"out":o,"thinking":th},"cost_usd":cost},open(out,"w"),ensure_ascii=False,indent=1)
        logrow(j.clip_id,i,o,th,cost,time.time()-t,1,"ok"); print(j.clip_id,parsed["verdict"],len(parsed.get("issues",[])),f"${cost:.4f}",flush=True); done=True; break
