"""Трассируемый эталон ошибок gold: gold_errors.csv (ошибка -> видеофайл, таймкоды, кадры-доказательства, фрагмент промпта).
Источники: hw3/benchmark/ground_truth_v3.md, ground_truth_v4.md, reel_compare/check_take1/check.md (ручная проверка по кадрам)."""
import re,os,subprocess,pandas as pd
import os
from pathlib import Path
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
H = str(DATA_ROOT.parent) + "/"; G=H+"hw3/benchmark/"; P=H+"hw3/gen/"
PR={"v3":P+"prompt_v2_before_cuts.md","v4":P+"prompt_v2.md","take1":H+"reel_compare/prompt_v3_30s.txt"}
CLIP={"S":{"v3":"gold_v3_seedance","v4":"gold_v4_seedance"},"W":{"v3":"gold_v3_wan","v4":"gold_v4_wan"}}
FILE={"gold_v3_seedance":"turn_around_v3_seedance25.mp4","gold_v3_wan":"turn_around_v3_wan30.mp4","gold_v4_seedance":"turn_around_v4_seedance25.mp4","gold_v4_wan":"turn_around_v4_wan30.mp4","gold_take1_seedance":"take1_seedance_v5prompt.mp4"}
# категория HW1 и фрагмент промпта, который нарушен (цитата должна дословно встречаться в файле промпта — проверяется кодом)
META={
"S1":("directorial_issue","The mug slips from her fingers by accident; she flinches, eyes wide, annoyed at herself."),
"S2":("script_mismatch","under the doormat by the door lies a cream envelope, dusty, clearly slipped in long ago and never noticed"),
"S3":("visual_defect","Keep every person, the photograph, its back, the corner piece and the clock consistent with their references."),
"S4":("directorial_issue","Fast whip to over her shoulder, close."),
"S5":("visual_defect","Quick push in on the clock in the photo"),
"S6":("script_mismatch","In one passing window, the passenger @image3 sits with his back to her"),
"S7":("script_mismatch","holding the corner piece from @image4 and fits it into the torn bottom-right corner"),
"W1":("visual_defect","lacing her boot with one hand, a burgundy travel mug in the other."),
"W2":("directorial_issue","rolls under the bench toward the door"),
"W3":("script_mismatch","under the doormat by the door lies a cream envelope"),
"W4":("script_mismatch","She flips it over: on the back of the photograph, in blue ballpoint"),
"W5":("script_mismatch","In one passing window, the passenger @image3 sits with his back to her"),
"W6":("script_mismatch","fits it into the torn bottom-right corner"),
"W7":("directorial_issue","Her face recognizes him. He smiles first."),
"S4-1":("directorial_issue","The mug slips from her fingers by accident; her eyes go wide in fright, then she winces, annoyed at herself."),
"S4-2":("script_mismatch","in the dusty foreground lies an old cream envelope, grey with dust"),
"S4-3":("directorial_issue","Smooth, slow, steady push in on the clock in the photo"),
"S4-4":("script_mismatch","clearly showing the printed green snowy bench (a photo fragment, not blank or white paper)"),
"S4-5":("directorial_issue","Her eyes flick from the photo to that window and she pushes harder to keep pace."),
"W4-1":("visual_defect","lacing her boot, a burgundy travel mug in her other hand."),
"W4-2":("script_mismatch","the bottom-right corner is clearly torn away"),
"W4-3":("script_mismatch","is already visible in the train window from the first frame of this shot, never popping in"),
"W4-4":("script_mismatch","today's square \"29\" circled"),
"W4-5":("directorial_issue","The last carriage whips out of frame, leaving empty snowy tracks. Hold one quiet beat"),
"W4-6":("visual_defect","fits it into the torn bottom-right corner: the snowy green bench lines up and the photo is complete"),
"W4-7":("directorial_issue","Her eyes flick from the photo to that window and she pushes harder to keep pace."),
"T1":("visual_defect","the mug slides out of her loosening fingers and drops straight down past her knee"),
"T2":("script_mismatch","camera on the floor UNDER the bench, looking out from the dark wall side"),
"T3":("script_mismatch","the round station clock in it fills the frame; slow, steady push-in, no jerks"),
"T4":("directorial_issue","she glances down at the photo in her hand, then up at that window; her eyes widen as she recognizes the red cap"),
"T5":("script_mismatch","He alone fits it into the torn bottom-right corner"),
}
rows=[]
def add(eid,clip,ver,s,e,sev,seen,why,fix,src,method):
    rows.append(dict(error_id=eid,clip_id=clip,story_id="gold_turn_around",version=ver,video_file="videos/gold/"+os.path.basename(FILE[clip]),start_s=s,end_s=e,severity=sev,
      category=META[eid][0],observed_fact=seen,why_it_breaks=why,fix=fix,prompt_file=PR[ver] if ver in PR else "",prompt_fragment=META[eid][1],source_doc=src,verification=method))
def parse(path,ver,tag):
    for l in open(path):
        m=re.match(r"\|\s*([SW]\d(?:-\d)?|[SW]\d)\s*\|",l)
        if not m or not l.count("|")>=6: continue
        c=[x.strip() for x in l.strip().strip("|").split("|")]
        eid=c[0]
        if eid not in META: continue
        t=c[1]; nums=[float(x) for x in re.findall(r"\d+(?:\.\d+)?",t.replace("–"," ").replace("-"," ")) ]
        s,e=(15.0,26.0) if eid=="W7" else (nums[0],nums[1])
        add(eid,CLIP[eid[0]][ver],ver,s,e,c[2],c[3],c[4],c[5],os.path.basename(path),f"кадры ffmpeg каждые 0.5 с (benchmark/frames/*_{ver}), сверка с изображением, дата сверки в ground_truth")
parse(G+"ground_truth_v3.md","v3",""); parse(G+"ground_truth_v4.md","v4","")
# S4-5 и W4-7 — в ground_truth_v4.md описаны списком
add("S4-5","gold_v4_seedance","v4",13.0,16.0,"story-breaking","Нет реакции на пассажира в красной шапке: бежит глядя вперёд, не переводит взгляд с фото на окно, не ускоряется.","Ключевой бит истории «шапка = отец» теряется.","Взгляд фото→окно и ускорение (промпт «Her eyes flick from the photo to that window»).","ground_truth_v4.md (строка S4-5)","кадры chk/redcap_seedance25.png")
add("W4-7","gold_v4_wan","v4",15.0,19.0,"story-breaking","Нет реакции на красную шапку: идёт/стоит у поезда, взгляда фото→окно и рывка нет.","То же: мотивация погони не показана.","Взгляд фото→окно, рывок.","ground_truth_v4.md (строка W4-7)","кадры chk/redcap_wan30*.png")
T=[("T1",1.1,2.5,"visual","Кружка выскальзывает, но рука вскидывается вверх и кружка улетает вбок, затем падает вертикально. Как заедает молния — не видно.","Падение выглядит как бросок.","Рука раскрывается, кружка падает вертикально."),
("T2",2.5,4.5,"visual","На 2.5 кружка лежит, на 2.75 уже стоит у колена (скачок); камера на полу, но не под скамейкой.","Нарушена физика и план «из-под скамейки».","Кружка катится под скамейку; камера из-под скамейки."),
("T3",10.25,11.5,"pacing / visual","Вставка лицевой стороны есть, но кадр на лицах отца и дочери, а не на часах; растворение лицо → перронные часы.","Теряется match-cut «часы → часы».","Наезд именно на часы на фото."),
("T4",13.8,16.3,"story-breaking","На трекинге смотрит вперёд, на крупном плане видны испуг/тревога, но взгляда на фото и в окно нет.","Узнавание шапки не показано.","Взгляд фото→окно, рывок."),
("T5",22.2,24.6,"story-breaking","На 22.2 фото уже целое (угол не оторван); кусочек кладут в центр на лицо отца; кусочек полупрозрачный.","Развязка «угол встаёт на место» не считывается.","Угол оторван; кусочек вставляется в правый нижний угол.")]
for eid,s,e,sev,seen,why,fix in T: add(eid,"gold_take1_seedance","take1",s,e,sev,seen,why,fix,"reel_compare/check_take1/check.md","кадры 4 fps (reel_compare/frames_take1), доказательства в check_take1/")
d=pd.DataFrame(rows)
# проверка: цитата есть в файле промпта; прим.: для v3 промпт восстановлен (prompt_v2_before_cuts.md), для v3 Seedance S-цитаты ищем там же
norm=lambda s:" ".join(s.split())
txt={k:norm(open(v).read()) for k,v in PR.items()}
d["prompt_fragment_found_in_prompt"]=[norm(f) in txt[v] for f,v in zip(d.prompt_fragment,d.version)]
# кадры-доказательства
os.makedirs("dataset/gold_evidence",exist_ok=True); ev=[]
for _,r in d.iterrows():
    out=f"dataset/gold_evidence/{r.error_id}_{r.clip_id}.jpg"; vp="dataset/"+r.video_file
    ts=[r.start_s,(r.start_s+r.end_s)/2,r.end_s-0.05]; tmp=[]
    for k,t in enumerate(ts):
        f=f"/tmp/ev_{r.error_id}_{k}.jpg"; subprocess.run(["ffmpeg","-y","-loglevel","error","-ss",f"{max(0,t):.2f}","-i",vp,"-frames:v","1","-vf","scale=-2:360",f],check=True); tmp.append(f)
    subprocess.run(["ffmpeg","-y","-loglevel","error"]+sum([["-i",f] for f in tmp],[])+["-filter_complex","hstack=inputs=3",out],check=True); ev.append(out)
d["evidence_frames"]=ev; d["has_video_file"]=d.video_file.map(lambda p: os.path.exists("dataset/"+p)); d["has_timecodes"]=d.start_s.notna()&d.end_s.notna(); d["has_prompt"]=d.prompt_file!=""
d["has_fix"]=d.fix.str.len()>3; d["has_evidence_frames"]=d.evidence_frames.map(os.path.exists)
d.to_csv("dataset/gold_errors.csv",index=False); d.to_parquet("dataset/gold_errors.parquet")
print(len(d)); print(d.groupby(["story_id","version"]).size()); print(d[["has_video_file","has_timecodes","has_prompt","has_fix","has_evidence_frames","prompt_fragment_found_in_prompt"]].sum())
print(d[~d.prompt_fragment_found_in_prompt][["error_id","prompt_fragment"]])

# ---------- атомарные наблюдения (parent_id -> HW3 ID) ----------
SPLIT={
"W4-6":[("a","visual_defect","video_only","visual","Рисунок на уголке (зелёные рейки скамейки) не продолжается через разрыв: в самом снимке в этом месте пальто/ноги/деревья.",22.0,23.0,"Изображение продолжается через стык."),
        ("b","script_mismatch","video_plus_intent","visual","Уголок вталкивает сама героиня, а не отец (по промпту: рука отца заходит сзади).",22.0,23.0,"Рука отца заходит из-за правого плеча с уголком; рук героини на вставлении нет."),
        ("c","visual_defect","video_only","visual","В кадре третья рука (лишняя конечность).",22.0,23.0,"В кадре ровно три руки: две героини держат фото, одна отца вставляет уголок.")],
"W4-5":[("a","script_mismatch","video_plus_intent","visual","В финале (25–30 с) поезд снова/по-прежнему стоит у платформы, хотя по промпту ушёл и пути пусты.",25.0,30.0,"Последний вагон уходит из кадра, пустые пути, поезда в финале нет."),
        ("b","directorial_issue","video_only","audio","Звук: после остановки нет спада громкости (RMS 3000–6000 вместо тишины), «тихий такт» перед шорохом бумаги не собран.",16.0,22.0,"Шаги и гул затихают, 16–22 с тихо, затем шорох бумаги.")],
"S4-4":[("a","script_mismatch","video_plus_intent","visual","Вместо напечатанного фрагмента с зелёной скамейкой рука держит тонкий белый обрывок.",23.0,23.5,"Уголок с напечатанной заснеженной скамейкой, не белая бумага."),
        ("b","directorial_issue","video_plus_intent","visual","Кусочек не вставляется: рука исчезает, угол остаётся пустым, развязка «пазл собран» не происходит.",23.5,25.0,"Уголок совмещается с рваным краем до поворота героини.")],
"W4-2":[("a","script_mismatch","video_plus_intent","visual","Лицевая сторона целая: нет вокзальных часов и оторванного правого нижнего угла, как в референсе @image4.",7.0,11.0,"Те же часы и оторванный угол, как в референсе."),
        ("b","visual_defect","video_only","visual","Карточка на 12.0 с внезапно превращается в большой треугольник (морфинг объекта).",11.5,12.5,"Форма фото стабильна до 22 с.")],
}
at=[]
for _,r in d.iterrows():
    base=dict(parent_id=r.error_id,clip_id=r.clip_id,story_id=r.story_id,version=r.version,video_file=r.video_file,prompt_file=r.prompt_file,prompt_fragment=r.prompt_fragment,evidence_frames=r.evidence_frames,source_doc=r.source_doc)
    if r.error_id in SPLIT:
        for k,cat,need,mod,fact,s,e,fix in SPLIT[r.error_id]:
            at.append(dict(base,atom_id=f"{r.error_id}{k}",start_s=s,end_s=e,severity=r.severity,category=cat,modality=mod,verification_needs=need,observed_fact=fact,impact_on_scene=r.why_it_breaks,target_fix=fix,
                           verify_fixed=f"Новая версия, кадры {s:.1f}–{e:.1f} с: {fix} Ошибка считается устранённой, если наблюдаемый факт исчез и новых ошибок в интервале нет."))
    else:
        need="video_only" if r.category=="visual_defect" else "video_plus_intent"
        at.append(dict(base,atom_id=r.error_id,start_s=r.start_s,end_s=r.end_s,severity=r.severity,category=r.category,modality="visual",verification_needs=need,observed_fact=r.observed_fact,impact_on_scene=r.why_it_breaks,target_fix=r.fix,
                       verify_fixed=f"Новая версия, кадры {r.start_s:.1f}–{r.end_s:.1f} с: {r.fix} Ошибка считается устранённой, если наблюдаемый факт исчез и новых ошибок в интервале нет."))
A=pd.DataFrame(at); A["temporal_match"]=""; A["fix_prompt_useful"]=""   # temporal_match — пересечение по времени, не верность диагноза (см. ноутбук 02)
A.to_csv("dataset/gold_errors_atomic.csv",index=False); A.to_parquet("dataset/gold_errors_atomic.parquet")
print("атомарных наблюдений:",len(A),"из",len(d),"родительских строк; verification_needs:",A.verification_needs.value_counts().to_dict(),"| звук:",(A.modality=="audio").sum())
print(A[A.version=="v4"].shape[0],"атомов в v4 (родителей 12)")
