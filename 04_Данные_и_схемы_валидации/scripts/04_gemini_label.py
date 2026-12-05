"""Разметка Gemini (teacher). Использование: python 04_gemini_label.py jobs.csv [limit]
jobs.csv: clip_id,video_path,prompt_file_or_text,duration. Ключ — только из env GEMINI_API_KEY (в файлы не пишется).
Пишет сырой ответ в labeling/raw_responses/<clip_id>.json и строку в labeling/cost_log.csv."""
from pathlib import Path
import os,sys,json,time,csv,pandas as pd
from google import genai
from google.genai import types
MODEL="gemini-3.8-flash"; PIN,POUT=0.75,3.75   # $ за 1M токенов, действует до 31.12.2026
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
TPL=open(HW+"labeling/gemini_prompt.md").read()
S=lambda:{"type":"STRING"}
N=lambda:{"type":"NUMBER"}
def O(**k): return {"type":"OBJECT","properties":k,"required":list(k)}
def A(x): return {"type":"ARRAY","items":x}
def F(): return O(verdict={"type":"STRING","enum":["pass","weak","fail"]},evidence=S())
SCHEMA=O(
 status={"type":"STRING","enum":["approved","revise","manual_review"]},
 step0_concept=O(logline=S(),metaphor=S(),target_action=S(),strategic_goal=S()),
 step1_story=O(genre=S(),hero_and_arc=S(),act1_exposition=S(),act2_climax=S(),act3_resolution=S(),context_overlay=S()),
 step2_sound=O(music_score=S(),sfx=S(),drop=S(),sound_bridge=S(),speech=S()),
 step3_blocking=A(O(start_s=N(),end_s=N(),description=S())),
 step4_technical=O(camera=S(),movement=S(),angle=S(),optics_focus=S(),fps=S()),
 step5_art_color=O(palette=S(),visual_rhymes=S(),light=S(),props=S()),
 step6_editing=O(rhythm=S(),anchors=S(),diegesis=S(),match_cuts=S(),emotional_curve=A(O(time_s=N(),viewer_state_pct=N(),note=S()))),
 timecode_table=A(O(start_s=N(),end_s=N(),scene_action=S(),on_screen_text=S(),sound=S(),meaning=S())),
 analytical_filter=O(single_focus=F(),empathy_through_effort=F(),metaphor_logic=F(),graphics_honesty=F(),drop_off_point=O(time_s=N(),type={"type":"STRING","enum":["bait_switch","world_logic_break","no_story_or_effort","none"]},evidence=S())),
 story_logic_check=A(O(start_s=N(),end_s=N(),finding=S())),
 category_weaknesses=A(O(category=S(),weakness=S(),recommendations=A(S()))),
 issues=A(O(start_s=N(),end_s=N(),category={"type":"STRING","enum":["visual_defect","script_mismatch","directorial_issue"]},
   subcategory=S(),severity={"type":"STRING","enum":["story_breaking","visual","minor"]},observed_fact=S(),explanation=S(),fix=S(),regeneration_prompt=S(),confidence=N())),
 scores=O(idea_concept=N(),story_dramaturgy=N(),visual_execution=N(),editing_pacing=N(),prompt_adherence=N(),story_logic=N(),reasons=S()),
 resume=S())
c=genai.Client(api_key=os.environ["GEMINI_API_KEY"],http_options=types.HttpOptions(timeout=240000))
jobs=pd.read_csv(sys.argv[1]); lim=int(sys.argv[2]) if len(sys.argv)>2 else len(jobs)
NS=int(os.environ.get('NSHARD',1)); SH=int(os.environ.get('SHARD',0)); jobs=jobs.iloc[SH::NS]
OUTDIR=os.environ.get("OUTDIR","raw_responses"); log=HW+"labeling/"+os.environ.get("COSTLOG","cost_log.csv"); os.makedirs(HW+"labeling/"+OUTDIR,exist_ok=True)
if not os.path.exists(log): open(log,"w").write("ts,clip_id,model,in_tokens,out_tokens,thinking_tokens,cost_usd,seconds,ok\n")
for _,j in jobs.head(lim).iterrows():
    out=HW+f"labeling/{OUTDIR}/{j.clip_id}.json"
    if os.path.exists(out): continue
    p=j.prompt; p=open(p).read() if os.path.exists(str(p)) else str(p)
    ha=int(j.get("has_audio",0)) if "has_audio" in j else 0
    note=("This video HAS an audio track (confirmed by ffprobe). Listen to it. Fill step2_sound and the timecode sound column from what you hear. Do NOT write no_audio_track." if ha else "This video has NO audio track (confirmed by ffprobe). Put the exact string no_audio_track in every step2_sound field and in the timecode sound column.")
    txt=TPL.replace("{AUDIO_NOTE}",note).replace("{PROMPT}",p.strip()).replace("{DURATION:.1f}",f"{float(j.duration):.1f}")
    data=open(j.video_path,"rb").read(); mime="video/webm" if str(j.video_path).lower().endswith(".webm") else "video/mp4"; t=time.time(); ok=1; resp=None
    STOP=HW+"labeling/STOP_BILLING"
    def is_billing(err):
        e=(err or "").lower()
        if "429" in e or "rate limit" in e or "try again later" in e: return False
        if "402" in e or "payment required" in e: return True
        if "billing" in e or "prepay" in e or "prepaid" in e: return True
        if "insufficient credit" in e or "insufficient funds" in e: return True
        if "exceeded your current quota" in e or "quota_exceeded" in e or "quota exceeded" in e: return True
        return False
    if os.path.exists(STOP):
        print("STOP_BILLING present, exiting", flush=True); raise SystemExit(2)
    for att in range(3):
        if os.path.exists(STOP):
            print("STOP_BILLING present, exiting", flush=True); raise SystemExit(2)
        try:
            resp=c.models.generate_content(model=MODEL,contents=types.Content(parts=[types.Part(inline_data=types.Blob(data=data,mime_type=mime)),types.Part(text=txt)]),
              config=types.GenerateContentConfig(response_mime_type="application/json",response_schema=SCHEMA,temperature=0.2))
            break
        except Exception as e:
            err=str(e)[:500]; print("ERR",j.clip_id,att,err[:200],flush=True)
            if is_billing(err):
                open(STOP,"a").write(time.strftime("%F %T")+" "+j.clip_id+" "+err.replace("\n"," ")+"\n")
                print("BILLING_STOP",j.clip_id,flush=True); raise SystemExit(3)
            time.sleep(5)
    if resp is None: print("FAIL",j.clip_id,err,flush=True); open(log,"a").write(f"{time.strftime('%F %T')},{j.clip_id},{MODEL},0,0,0,0,{time.time()-t:.1f},0\n"); continue
    u=resp.usage_metadata; i=u.prompt_token_count or 0; o=(u.candidates_token_count or 0); th=(u.thoughts_token_count or 0)
    cost=(i*PIN+(o+th)*POUT)/1e6
    json.dump({"clip_id":j.clip_id,"model":MODEL,"text":resp.text,"usage":{"in":i,"out":o,"thinking":th},"cost_usd":cost},open(out,"w"),ensure_ascii=False,indent=1)
    open(log,"a").write(f"{time.strftime('%F %T')},{j.clip_id},{MODEL},{i},{o},{th},{cost:.5f},{time.time()-t:.1f},1\n")
    print(j.clip_id,i,o,th,f"${cost:.4f}",flush=True)
