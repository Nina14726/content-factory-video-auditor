import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s))
md("# HW4 · Notebook 2 — качество разметки\nСчитается только то, что можно без людей: валидность JSON, согласие Gemini с известным ответом (синтетика), с эталоном проекта (gold), со слабой меткой VF2, самосогласованность двух прогонов Gemini, шум в метках VF2.")
code('''import pandas as pd,numpy as np,json,glob,os,matplotlib
import matplotlib.pyplot as plt, scipy.stats as st
from sklearn.metrics import cohen_kappa_score
from pathlib import Path as _P
_r=_P.cwd(); _r=_r if (_r/"dataset").exists() else _r.parent
os.chdir(_r); M=pd.read_parquet("dataset/manifest.parquet").set_index("clip_id")
REQ=["status","step0_concept","step1_story","step2_sound","step3_blocking","step4_technical","step5_art_color","step6_editing","timecode_table","analytical_filter","story_logic_check","category_weaknesses","issues","scores","resume"]
def load(d):
    R={}; bad=[]
    for f in glob.glob(f"labeling/{d}/*.json"):
        r=json.load(open(f))
        try:
            j=json.loads(r["text"]); assert all(k in j for k in REQ); R[r["clip_id"]]=(j,r)
        except Exception as e: bad.append(r["clip_id"])
    return R,bad
R,bad=load("raw_responses"); print("ответов Gemini:",len(R)+len(bad),"| валидный JSON с обязательными полями:",len(R),"| невалидных:",len(bad))
cs=pd.read_csv("labeling/cost_summary.csv"); cs["clips"]=cs.clips.astype("Int64"); r0=cs.iloc[0]; print("v0 основной прогон: вызовов",int(r0.requests),"| роликов",int(r0.clips),"| стоимость, $:",r0.usd,"| средняя на вызов, $:",round(r0.usd/r0.requests,4)); print(cs.to_string(index=False))
print("JSON Validity Rate (метрика HW1, цель >=98%):",round(len(R)/max(1,len(R)+len(bad))*100,1),"%")
_n=len(R); R={k:v for k,v in R.items() if k in M.index}
print("из них вне манифеста v0 (позже размеченный остаток AVGen, анализируется в eda_hw4):",_n-len(R),"| дальше в ноутбуке — роликов v0:",len(R))''')
md("## 1. Известный ответ: синтетические дефекты")
code('''def iss(j): return [(i["start_s"],i["end_s"],i["category"],i["subcategory"],i["confidence"]) for i in j["issues"]]
def hit(s,e,iv,tol=0.75): return any(a<=e+tol and b>=s-tol for a,b,*_ in iv)
def iou(a,b,c,d): i=max(0,min(b,d)-max(a,c)); u=max(b,d)-min(a,c); return i/u if u>0 else 0
rows=[]
for cid,(j,r) in R.items():
    m=M.loc[cid]
    if m.role!="synthetic": continue
    iv=iss(j)
    if m.syn_has_defect==1: rows.append(dict(clip=cid,type=m.syn_defect_type,has=1,detected=hit(m.syn_start_s,m.syn_end_s,iv),any_issue=len(iv)>0,best_iou=max([iou(m.syn_start_s,m.syn_end_s,a,b) for a,b,*_ in iv],default=0),n_issues=len(iv)))
    else: rows.append(dict(clip=cid,type="none",has=0,detected=False,any_issue=len(iv)>0,best_iou=0,n_issues=len(iv)))
S=pd.DataFrame(rows)
if len(S):
    d=S[S.has==1]; c=S[S.has==0]
    print("Дефектных клипов:",len(d),"| найден дефект (пересечение с интервалом ±0.75 с):",int(d.detected.sum()),f"= recall {d.detected.mean():.2f}","| средний лучший temporal IoU:",round(d.best_iou.mean(),2))
    print("Чистых клипов:",len(c),"| Gemini назвал хоть одну проблему:",int(c.any_issue.sum()),f"= FPR на уровне клипа {c.any_issue.mean():.2f}")
    print(d.groupby("type").agg(n=("detected","size"),recall=("detected","mean"),iou=("best_iou","mean")).round(2))
    print("Замечание: настоящие VF2-видео могут иметь собственные настоящие дефекты, поэтому «FPR на чистых» — оценка сверху.")''')
md("## 2. Наш эталон: «Обернись» (gold)")
code('''GT={"gold_v3_seedance":[(1.5,2.0),(2.0,4.5),(3.0,4.0),(5.0,8.0),(8.0,8.8),(11.0,11.5),(22.0,23.0)],
"gold_v3_wan":[(2,3),(2,8),(4,6),(8.5,11),(17,18),(22,30),(15,26)],
"gold_v4_seedance":[(0,1),(1.5,4.5),(10.5,11),(22.5,25),(13,16)],
"gold_v4_wan":[(1,2),(7,23),(17,18),(7,9),(16,30),(22,23),(15,19)],
"gold_take1_seedance":[(1,2),(2,3),(10,11),(14,16),(22,24)]}
rows=[]
for cid,gt in GT.items():
    if cid not in R: continue
    iv=iss(R[cid][0]); f=[hit(a,b,iv,0.5) for a,b in gt]; um=[x for x in iv if not any(x[0]<=b+0.5 and x[1]>=a-0.5 for a,b in gt)]
    rows.append(dict(clip=cid,gt=len(gt),found=sum(f),recall=sum(f)/len(gt),gemini_issues=len(iv),unmatched=len(um),status=R[cid][0]["status"]))
G=pd.DataFrame(rows); print(G.to_string(index=False)); 
if len(G): print("Суммарно: найдено",G.found.sum(),"из",G["gt"].sum(),f"(recall {G.found.sum()/G["gt"].sum():.2f}); замечаний Gemini вне интервалов эталона:",G.unmatched.sum(),"из",G.gemini_issues.sum(),"(это кандидаты в ложные, проверяются вручную)")
print("\\nПримечание: совпадение по времени (±0.5 с), без проверки смысла; эталон — вручную проверенный по кадрам ground_truth v3/v4.")''')
md("## 2b. Публичный gold с человеческими таймкодами: Spotlight (Gemini vs люди)\nЛюди (авторы Spotlight) разметили интервалы, тип и причину. Типы отображены в 3 категории проекта: adherence→script_mismatch; physical_viol, app_disapp, motion, anatomy_body_pose→visual_defect; logical→directorial_issue.")
code('''SE=pd.read_csv("dataset/spotlight_errors.csv"); rows=[]; prec=[]
def tiou(a,b,c,d): i=max(0,min(b,d)-max(a,c)); u=max(b,d)-min(a,c); return i/u if u>0 else 0
done=[c for c in R if c.startswith("spot_")]
for cid in done:
    iv=[(i["start_s"],i["end_s"],i["category"]) for i in R[cid][0]["issues"]]; hum=SE[SE.clip_id==cid]
    for _,h in hum.iterrows():
        best=max([tiou(h.start_s,h.end_s,a,b) for a,b,c in iv],default=0); bestc=max([tiou(h.start_s,h.end_s,a,b) for a,b,c in iv if c==h.category],default=0)
        rows.append(dict(clip=cid,type=h.spotlight_type,category=h.category,generator=cid.split("_")[-1],best_tiou=best,best_tiou_same_cat=bestc,hit_any=any(a<=h.end_s and b>=h.start_s for a,b,c in iv)))
    for a,b,c in iv: prec.append(dict(clip=cid,matched=any(tiou(a,b,h.start_s,h.end_s)>=0.3 for _,h in hum.iterrows()),overlap=any(a<=h.end_s and b>=h.start_s for _,h in hum.iterrows())))
H=pd.DataFrame(rows); PP=pd.DataFrame(prec)
if len(H):
    print("Клипов Spotlight с ответом Gemini:",len(done),"| человеческих ошибок в них:",len(H),"| замечаний Gemini:",len(PP))
    print("Recall (есть пересечение по времени):",round(H.hit_any.mean(),3),"| recall при tIoU>=0.3:",round((H.best_tiou>=0.3).mean(),3),"| tIoU>=0.3 и та же категория:",round((H.best_tiou_same_cat>=0.3).mean(),3),"| средний лучший tIoU:",round(H.best_tiou.mean(),3))
    print("Precision замечаний Gemini (пересекается с человеческой ошибкой):",round(PP.overlap.mean(),3),"| при tIoU>=0.3:",round(PP.matched.mean(),3),"(неподтверждённое людьми не обязательно ложное: люди могли пропустить)")
    print(H.groupby("type").agg(n=("hit_any","size"),recall_overlap=("hit_any","mean"),recall_tiou03=("best_tiou",lambda x:(x>=0.3).mean())).round(2))
    print(H.groupby("generator").agg(n=("hit_any","size"),recall_overlap=("hit_any","mean")).round(2))
    clip_has=pd.Series({c:len(R[c][0]["issues"])>0 for c in done}); print("Клипов, где Gemini нашёл хоть что-то:",int(clip_has.sum()),"из",len(done))''')
md("## 2c. AVGen-Bench: ответы Gemini со звуком (нет человеческих меток — только структура и сравнение моделей)")
code('''av=[c for c in R if c.startswith("avgen_")]; print("Ответов:",len(av))
if av:
    rows=[]
    for c in av:
        j=R[c][0]; rows.append(dict(model=M.loc[c].generator_model,issues=len(j["issues"]),sound_filled=int(j["step2_sound"]["music_score"] not in("no_audio_track","")),vis=j["scores"]["visual_execution"],prompt=j["scores"]["prompt_adherence"],logic=j["scores"]["story_logic"],status=j["status"],n_sound_issues=sum(i["subcategory"]=="sound" for i in j["issues"])))
    AV=pd.DataFrame(rows); print("Шаг 2 (звук) заполнен:",int(AV.sound_filled.sum()),"из",len(AV),"| замечаний о звуке:",int(AV.n_sound_issues.sum()))
    print(AV.groupby("model").agg(n=("issues","size"),замечаний=("issues","mean"),оценка_визуал=("vis","mean"),соответствие_промпту=("prompt","mean")).round(2).sort_values("замечаний",ascending=False))
    print(AV.status.value_counts().to_dict())''')
md("## 2d. Gold «Обернись» на атомарном уровне: диагноз и промпт правки оцениваются ОТДЕЛЬНО\n`temporal_match` = Gemini указал ошибку в нужном интервале (автоматически, ±0.5 с, без проверки смысла; раньше поле называлось diagnosis_correct_gemini / diagnosis_found). Полезность промпта правки = отдельная колонка, заполняется вручную проверяющим (в HW3 InVideo нашёл 6/7 ошибок на Wan, но пригодной была 1 из 4 частей промпта). Здесь колонка выводится пустой — значения не придумываются.")
code('''A=pd.read_csv("dataset/gold_errors_atomic.csv"); print("Атомарных наблюдений:",len(A),"| родителей (ID HW3):",A.parent_id.nunique(),"| только по видео:",int((A.verification_needs=="video_only").sum()),"| видео+замысел/промпт:",int((A.verification_needs=="video_plus_intent").sum()),"| звуковых:",int((A.modality=="audio").sum()))
rows=[]
for _,a in A.iterrows():
    if a.clip_id not in R: continue
    iv=[(i["start_s"],i["end_s"],i["fix_prompt"] if "fix_prompt" in i else i.get("regeneration_prompt","")) for i in R[a.clip_id][0]["issues"]]
    m=[x for x in iv if x[0]<=a.end_s+0.5 and x[1]>=a.start_s-0.5]
    rows.append(dict(atom=a.atom_id,clip=a.clip_id,needs=a.verification_needs,temporal_match=len(m)>0,gemini_regeneration_prompt=(m[0][2][:140] if m else ""),fix_prompt_useful="(не оценено)"))
D=pd.DataFrame(rows)
if len(D): print("temporal_match (пересечение по времени):",int(D.temporal_match.sum()),"из",len(D),"атомов"); print(D.groupby("needs").temporal_match.agg(["sum","size"])); D.to_csv("dataset/gold_diagnosis_vs_fix_review.csv",index=False); print(D.head(8).to_string(index=False))''')
md("## 3. Gemini vs слабая метка VF2")
code('''rows=[]
for cid,(j,r) in R.items():
    m=M.loc[cid]
    if m.role!="main_vf2": continue
    cats=[i["category"] for i in j["issues"]]
    rows.append(dict(clip=cid,vf_weak=m.weak_any_defect,g_any=int(len(cats)>0),g_vis=int("visual_defect" in cats),g_script=int("script_mismatch" in cats),
      vq=m.vf2_visual_quality,ta=m.vf2_text_alignment,pc=m.vf2_physical_consistency,s_vis=j["scores"]["visual_execution"],s_prompt=j["scores"]["prompt_adherence"],s_logic=j["scores"]["story_logic"],generator=m.generator_model))
W=pd.DataFrame(rows)
if len(W):
    print("Клипов VF2 с ответом Gemini:",len(W))
    print("Согласие «есть дефект» (VF2 слабая метка vs Gemini): kappa =",round(cohen_kappa_score(W.vf_weak.astype(int),W.g_any),3),"| доля совпадений",round((W.vf_weak.astype(int)==W.g_any).mean(),3))
    print("Доля клипов, где Gemini нашёл проблему:",W.g_any.mean().round(3),"| где VF2 слабая метка:",W.vf_weak.mean().round(3))
    for a,b in [("vq","s_vis"),("ta","s_prompt"),("pc","s_logic"),("pc","s_vis")]: print(f"Spearman {a} (человек VF2) vs {b} (Gemini): {st.spearmanr(W[a],W[b])[0]:.3f}")''')
md("## 4. Самосогласованность Gemini (два прогона одного промпта)")
code('''R2,bad2=load("raw_responses_repeat"); common=[c for c in R2 if c in R]; print("клипов в повторе:",len(common))
if common:
    a=[int(len(R[c][0]["issues"])>0) for c in common]; b=[int(len(R2[c][0]["issues"])>0) for c in common]
    print("kappa «есть проблема» между прогонами:",round(cohen_kappa_score(a,b),3) if len(set(a+b))>1 else "н/д (один класс)","| совпало",np.mean(np.array(a)==np.array(b)).round(3))
    print("Число замечаний, Spearman между прогонами:",round(st.spearmanr([len(R[c][0]["issues"]) for c in common],[len(R2[c][0]["issues"]) for c in common])[0],3))
    for k in ["visual_execution","prompt_adherence","story_logic"]: print(" оценка",k,"Spearman:",round(st.spearmanr([R[c][0]["scores"][k] for c in common],[R2[c][0]["scores"][k] for c in common])[0],3))
    fl=[]
    for c in common:
        A=R[c][0]["issues"]; B=R2[c][0]["issues"]
        fl.append(np.mean([any(abs(x["start_s"]-y["start_s"])<=1 and x["category"]==y["category"] for y in B) for x in A]) if A else np.nan)
    print("Доля замечаний прогона 1, подтверждённых прогоном 2 (время ±1 с, та же категория):",np.round(np.nanmean(fl),3))''')
md("## 5. Шум в человеческих метках VF2 (без трат)")
code('''ALL=pd.read_parquet("dataset/external/vf2_train_meta_all.parquet"); ax=["visual_quality","text_alignment","physical_consistency"]
dd=ALL[ALL.video_name.duplicated(keep=False)]; x=dd.groupby("video_name")[ax].agg(lambda s:s.max()-s.min())
print("Противоречивые дубликаты (одно имя видео, разные оценки):",(x.max(axis=1)>0).sum(),"из",len(x),"имён")
P=pd.read_csv("dataset/eda_neardup_pairs.csv") if os.path.exists("dataset/eda_neardup_pairs.csv") else pd.DataFrame()
print("Почти-дубли видео (pHash<=4) с расхождением оценки >=2:",int(((P.dvq>=2)|(P.dpc>=2)).sum()) if len(P) else 0,"из",len(P))
print("Согласованность осей (proxy шума): доля видео, где visual_quality и physical_consistency различаются на >=3:",round(((ALL.visual_quality-ALL.physical_consistency).abs()>=3).mean(),4))''')
md("## 6. Предложения по улучшению разметки и стоимость\nСм. `description_v1.md`, раздел 3.5 и 7; расходы по прогонам — `labeling/cost_summary.csv`.")
nb["cells"]=C; nbf.write(nb,"notebooks/02_label_quality.ipynb")
