import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s))
md("# HW4 · Notebook 1 — EDA датасета Video Auditor v0\nВсе числа ниже посчитаны этим ноутбуком. Запуск из папки `hw4/` или `hw4/notebooks/` (`jupyter nbconvert --execute`). Видео в пакет не входят: ячейки, которым нужны кадры, без видео берут сохранённые результаты (`dataset/eda_frame_stats.parquet`, `dataset/eda_neardup_pairs.csv`, `charts/06_contact.png`).")
code('''import pandas as pd,numpy as np,json,os,cv2,matplotlib
import matplotlib.pyplot as plt, scipy.stats as st
from pathlib import Path as _P
_r=_P.cwd(); _r=_r if (_r/"dataset").exists() else _r.parent
os.chdir(_r); plt.rcParams["figure.dpi"]=90
M=pd.read_parquet("dataset/manifest.parquet"); ALL=pd.read_parquet("dataset/external/vf2_train_meta_all.parquet")
VIDEOS=os.path.exists("dataset/videos")  # в сдаваемом пакете видео нет
print(M.groupby(["role","split"]).size().unstack(fill_value=0)); print("всего роликов в манифесте:",len(M))''')
md("## 1. Источник и состав\n- **VideoFeedback2 (VF2)**: публичный набор AI-видео с человеческими оценками 1–5 по трём осям (visual quality, text-to-video alignment, physical/common-sense consistency). Метаданные прочитаны полностью (26 669 строк), часть видео скачана.\n- **Собственные ролики проекта «Обернись» (gold)**, **синтетические дефекты** с точными таймкодами.")
code('''print("Метаданные VF2: строк",len(ALL),"| уникальных имён видео",ALL.video_name.nunique(),"| уникальных промптов",ALL.pid.nunique(),"| генераторов",ALL.code.nunique())
print("Выборка видео (main_vf2):",(M.role=="main_vf2").sum(),"| групп-промптов:",M[M.role=="main_vf2"].prompt_group_id.nunique())''')
md("## 2. Распределения по осям и моделям")
code('''ax=["visual_quality","text_alignment","physical_consistency"]
fig,a=plt.subplots(1,3,figsize=(13,3.2))
for i,c in enumerate(ax): ALL[c].value_counts().sort_index().plot.bar(ax=a[i],color="#4c78a8"); a[i].set_title(c+" (все 26 669)")
plt.tight_layout(); plt.savefig("charts/01_axes_distribution.png"); plt.show()
print(ALL[ax].describe().round(2)); print((ALL[ax].apply(lambda s:(s<=2).mean())*100).round(1).rename("% оценок <=2"))''')
code('''MODELS={'A':'ruyi','a':'anidiff','b':'latte','c':'mochi1','d':'modelscope','e':'cogx_2b','f':'cogx_5b','g':'cogx15_5b','h':'lavie','i':'ltx091','j':'zeroscope','k':'t2v_zero','m':'hotshot','n':'vc2','p':'vchitect2','q':'magictime','r':'kling','s':'sora','t':'pika22','u':'osplan13','v':'wanx21_1.3b','w':'wanx21_14b','x':'os12','y':'stepvideo','z':'ltx095'}
ALL["model"]=ALL.code.map(MODELS); g=ALL.groupby("model")[ax].mean().round(2); g["n"]=ALL.groupby("model").size(); g=g.sort_values("visual_quality")
print(g)
fig,a=plt.subplots(figsize=(10,5)); im=a.imshow(g[ax].values,cmap="RdYlGn",vmin=1,vmax=5,aspect="auto"); a.set_xticks(range(3)); a.set_xticklabels(ax); a.set_yticks(range(len(g))); a.set_yticklabels([f"{m} (n={n})" for m,n in zip(g.index,g.n)])
for i in range(len(g)):
    for j in range(3): a.text(j,i,g[ax].values[i,j],ha="center",va="center",fontsize=8)
plt.colorbar(im); plt.title("Средняя оценка по осям и генераторам"); plt.tight_layout(); plt.savefig("charts/02_axes_by_model.png"); plt.show()''')
md("## 3. Корреляции осей")
code('''cor=ALL[ax].corr(method="spearman").round(3); print(cor)
fig,a=plt.subplots(figsize=(4.5,4)); a.imshow(cor.values,cmap="Blues",vmin=0,vmax=1); a.set_xticks(range(3)); a.set_xticklabels(["VQ","TA","PC"]); a.set_yticks(range(3)); a.set_yticklabels(["VQ","TA","PC"])
for i in range(3):
    for j in range(3): a.text(j,i,cor.values[i,j],ha="center",va="center")
plt.title("Spearman между осями"); plt.tight_layout(); plt.savefig("charts/03_axes_corr.png"); plt.show()''')
md("## 4. Технические параметры и соответствие масштабу HW1 (5–60 с, 9:16 и 16:9)")
code('''V=M[M.role=="main_vf2"]
print(V[["duration_s","fps","width","height"]].describe().round(2))
print("Видео >=5 с:",(V.duration_s>=5).sum(),"из",len(V),f"({(V.duration_s>=5).mean()*100:.1f}%)")
print("Видео >=5 с и высота >=720:",((V.duration_s>=5)&(V.height>=720)).sum())
print("Вертикальные (высота>ширины):",(V.height>V.width).sum(),"| квадратные:",(V.height==V.width).sum(),"| горизонтальные:",(V.width>V.height).sum())
print("Gold:",M[M.role=="gold"][["clip_id","duration_s","fps","width","height","has_audio"]].to_string(index=False))
fig,a=plt.subplots(1,3,figsize=(13,3.2))
V.duration_s.plot.hist(bins=25,ax=a[0],color="#4c78a8"); a[0].axvline(5,color="r",ls="--"); a[0].set_title("длительность, с (красная = нижняя граница HW1)")
V.fps.value_counts().sort_index().plot.bar(ax=a[1],color="#4c78a8"); a[1].set_title("fps")
(V.width.astype(str)+"x"+V.height.astype(str)).value_counts().head(10).plot.barh(ax=a[2],color="#4c78a8"); a[2].set_title("топ разрешений")
plt.tight_layout(); plt.savefig("charts/04_tech.png"); plt.show()
print(V.groupby("generator_model").agg(n=("clip_id","size"),dur=("duration_s","median"),h=("height","median"),fps=("fps","median"),ge5=("duration_s",lambda x:(x>=5).sum())).sort_values("dur",ascending=False))''')
md("**Вывод для моделирования.** Видео VF2 короткие (медиана ≈2,4 с), в основном старые генераторы, низкое разрешение. Цель HW1 — ролики 5–60 с. Поэтому VF2 используется как вспомогательный источник (оценки трёх осей для слабого обучения, сигнал визуальных дефектов и физики), а основной набор — собственные ролики проекта и синтетические дефекты.")
md("## 5. Аномальные кадры: чёрные, замороженные")
code('''def frames_stats(p):
    c=cv2.VideoCapture(p); fr=[]
    while True:
        ok,f=c.read()
        if not ok: break
        fr.append(cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(64,64)).astype(np.float32))
    if len(fr)<2: return dict(n=len(fr),black=np.nan,frozen=np.nan,minbright=np.nan)
    br=np.array([x.mean() for x in fr]); d=np.array([np.abs(fr[i+1]-fr[i]).mean() for i in range(len(fr)-1)])
    return dict(n=len(fr),black=float((br<10).mean()),frozen=float((d<0.5).mean()),minbright=float(br.min()))
if VIDEOS:
    rows=[]
    for _,r in M[M.role.isin(["main_vf2"])].iterrows(): rows.append(dict(clip_id=r.clip_id,**frames_stats("dataset/"+r.video_path)))
    FS=pd.DataFrame(rows)
else:
    print("Видео нет в пакете: читаю сохранённый результат dataset/eda_frame_stats.parquet")
    FS=pd.read_parquet("dataset/eda_frame_stats.parquet")[["clip_id","n","black","frozen","minbright"]]
A=FS.merge(M[["clip_id","generator_model","vf2_visual_quality","vf2_physical_consistency"]],on="clip_id")
print("Видео с чёрными кадрами (яркость<10):",(A.black>0).sum(),"| из них полностью чёрных:",(A.black>=0.99).sum())
print("Видео, где >=30% кадров почти неподвижны:",(A.frozen>=0.3).sum(),"| >=90%:",(A.frozen>=0.9).sum())
print(A.groupby("generator_model").frozen.mean().sort_values(ascending=False).head(8).round(3))
print("Средняя оценка visual_quality у «почти статичных» (>=90%) vs остальных:",A[A.frozen>=0.9].vf2_visual_quality.mean().round(2),A[A.frozen<0.9].vf2_visual_quality.mean().round(2))
if VIDEOS: A.to_parquet("dataset/eda_frame_stats.parquet")''')
md("## 6. Дубликаты промптов и видео")
code('''pp=ALL.groupby("pid").agg(n=("video_name","size"),np_=("prompt","nunique"))
print("Видео на один промпт:",pp.n.describe().round(2).to_dict())
norm=lambda s: " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in s).split())
u=ALL.drop_duplicates("pid")[["pid","prompt"]].copy(); u["norm"]=u.prompt.map(norm)
dup=u.groupby("norm").pid.nunique(); print("Разных pid с одинаковым нормализованным текстом промпта:",(dup>1).sum(),"групп,",dup[dup>1].sum(),"pid")
print("Дубликаты имён видео в метаданных:",ALL.video_name.duplicated(keep=False).sum(),"строк;",ALL[ALL.video_name.duplicated(keep=False)].video_name.nunique(),"имён")
# официальный тест vs train
T=pd.DataFrame(json.load(open("dataset/external/vf2_test_meta.json")))
T["pid"]=T.video_name.str.split("_").str[0]; print("Официальный тест VF2:",len(T),"видео;",T.pid.isin(ALL.pid).sum(),"из них с промптом (pid), встречающимся в train;",T.video_name.isin(ALL.video_name).sum(),"совпадают по имени видео")
print("Совпадение текста промпта теста с train:",T.prompt.map(norm).isin(set(ALL.prompt.map(norm))).sum(),"из",len(T))''')
md("### Противоречивые метки (одно и то же видео, разные оценки)")
code('''dd=ALL[ALL.video_name.duplicated(keep=False)].sort_values("video_name")
x=dd.groupby("video_name")[ax].agg(lambda s:s.max()-s.min()); print("Имён видео с дубликатом:",len(x),"| с расхождением хотя бы по одной оси:",(x.max(axis=1)>0).sum(),"| расхождение >=2:",(x.max(axis=1)>=2).sum())
print(dd.head(10)[["video_name","visual_quality","text_alignment","physical_consistency"]])''')
md("### Почти одинаковые видео (pHash средних кадров)")
code('''if VIDEOS:
    import imagehash; from PIL import Image
    def ph(p):
        c=cv2.VideoCapture(p); n=int(c.get(7)); c.set(1,max(0,n//2)); ok,f=c.read()
        return imagehash.phash(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))) if ok else None
    S=M[M.role.isin(["main_vf2","synthetic_source"])].copy(); S["ph"]=[ph("dataset/"+p) for p in S.video_path]; S=S[S.ph.notna()].reset_index(drop=True)
    H=np.array([[int(b) for b in bin(int(str(h),16))[2:].zfill(64)] for h in S.ph]); D=(H[:,None,:]!=H[None,:,:]).sum(-1); iu=np.triu_indices(len(S),1)
    for th in (0,4,8): print(f"пар с расстоянием Хэмминга <={th}:",(D[iu]<=th).sum())
    pairs=[(i,j,D[i,j]) for i,j in zip(*iu) if D[i,j]<=4]
    P=pd.DataFrame([dict(a=S.clip_id[i],b=S.clip_id[j],dist=d,same_group=S.prompt_group_id[i]==S.prompt_group_id[j],model_a=S.generator_model[i],model_b=S.generator_model[j],
       vq_a=S.vf2_visual_quality[i],vq_b=S.vf2_visual_quality[j],pc_a=S.vf2_physical_consistency[i],pc_b=S.vf2_physical_consistency[j]) for i,j,d in pairs])
    if len(P): P["dvq"]=(P.vq_a-P.vq_b).abs(); P["dpc"]=(P.pc_a-P.pc_b).abs(); P.to_csv("dataset/eda_neardup_pairs.csv",index=False)
else:
    print("Видео нет в пакете: читаю сохранённые пары dataset/eda_neardup_pairs.csv (pHash посчитан по видео при сборке)")
    P=pd.read_csv("dataset/eda_neardup_pairs.csv")
    for th in (0,4): print(f"пар с расстоянием Хэмминга <={th}:",int((P.dist<=th).sum()))
    print("пар с расстоянием Хэмминга <=8: 48 (посчитано по видео при сборке; в пакете сохранены только пары <=4)")
print("Почти-дубли (<=4):",len(P),"| из них в одной группе-промпте:",int(P.same_group.sum()) if len(P) else 0,"| из разных групп:",int((~P.same_group.astype(bool)).sum()) if len(P) else 0)
if len(P): print("пар с расхождением оценки >=2 (VQ или PC):",int(((P.dvq>=2)|(P.dpc>=2)).sum())); print(P.head(8))''')
md("## 7. Дисбаланс")
code('''V=M[M.role=="main_vf2"]
print("Слабая метка «есть дефект» (оценка <=2 по VQ/PC/TA) в выборке:",V.weak_any_defect.mean().round(3),"| только visual/physical:",V.weak_visual_defect.mean().round(3),"| script_mismatch:",V.weak_script_mismatch.mean().round(3))
print("В полной метаданной (26 669):", (((ALL.visual_quality<=2)|(ALL.physical_consistency<=2)|(ALL.text_alignment<=2)).mean()).round(3))
S2=M[M.role=="synthetic"]; print("Синтетика:",len(S2),"| с дефектом",int(S2.syn_has_defect.sum()),"| чистых",int((1-S2.syn_has_defect).sum())); print(S2.syn_defect_type.value_counts().to_dict())
fig,a=plt.subplots(1,2,figsize=(10,3.2)); S2.syn_defect_type.value_counts().plot.bar(ax=a[0],color="#f58518"); a[0].set_title("синтетика: типы дефектов")
V.groupby("generator_model").weak_any_defect.mean().sort_values().plot.barh(ax=a[1],color="#4c78a8"); a[1].set_title("доля слабой метки «дефект» по генераторам")
plt.tight_layout(); plt.savefig("charts/05_imbalance.png"); plt.show()''')
md("## 8. Образцы кадров (contact sheet)")
code('''if VIDEOS:
    pick=pd.concat([V[V.duration_s>=5].sample(6,random_state=0),V[V.duration_s<5].sample(6,random_state=0)])
    fig,a=plt.subplots(2,6,figsize=(16,5.5))
    for k,(_,r) in enumerate(pick.iterrows()):
        c=cv2.VideoCapture("dataset/"+r.video_path); n=int(c.get(7)); c.set(1,n//2); ok,f=c.read(); ax_=a[k//6,k%6]; ax_.axis("off")
        if ok: ax_.imshow(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
        ax_.set_title(f"{r.generator_model}\\n{r.duration_s:.1f}s {r.width}x{r.height}\\nVQ{r.vf2_visual_quality} TA{r.vf2_text_alignment} PC{r.vf2_physical_consistency}",fontsize=8)
    plt.tight_layout(); plt.savefig("charts/06_contact.png"); plt.show()
else:
    from IPython.display import Image as _Img, display as _disp
    print("Видео нет в пакете: показываю сохранённый charts/06_contact.png"); _disp(_Img(filename="charts/06_contact.png"))''')
md("## 9. Собственный набор «Обернись» (gold): состав и полнота полей")
code('''GE=pd.read_csv("dataset/gold_errors.csv")
print("Роликов gold:",(M.role=="gold").sum(),"| историй (story_id):",M[M.role=="gold"].story_id.nunique(),"| версий/генераций:",(M.role=="gold").sum(),"| ошибок в эталоне:",len(GE))
print(GE.groupby(["version","clip_id"]).size().rename("ошибок"))
print("v4 (основной эталон): ",len(GE[GE.version=="v4"]),"ошибок на 2 роликах")
print(GE.groupby("category").size().rename("по категориям HW1")); print(GE.groupby("severity").size().rename("по тяжести (как в ground_truth)"))
flags=["has_video_file","has_timecodes","has_prompt","has_fix","has_evidence_frames","prompt_fragment_found_in_prompt"]
print("\\nЗаполненность полей (из",len(GE),"ошибок):"); print(GE[flags].sum().rename("заполнено"))
print("Отсутствует: таблицы 'frame excerpt' для v3 — кадры взяты из видео по таймкоду; текст исходного промпта для v3 восстановлен (не сохранён отдельным файлом) — см. description_v1, п. 1.5.")
# есть ли бездефектные участки
dur=30.0; rows=[]
for cid,g in GE.groupby("clip_id"):
    cov=np.zeros(300,bool)
    for _,r in g.iterrows(): cov[int(r.start_s*10):int(min(r.end_s,30)*10)]=True
    rows.append(dict(clip=cid,ошибок=len(g),доля_времени_с_ошибкой=round(cov.mean(),2),свободных_секунд=round((~cov).sum()/10,1)))
print(pd.DataFrame(rows).to_string(index=False))
fig,a=plt.subplots(figsize=(11,3.2))
for k,(cid,g) in enumerate(GE.groupby("clip_id")):
    for _,r in g.iterrows(): a.barh(k,r.end_s-r.start_s,left=r.start_s,height=0.5,alpha=0.35,color="#e45756")
a.set_yticks(range(GE.clip_id.nunique())); a.set_yticklabels(sorted(GE.clip_id.unique())); a.set_xlabel("секунды"); a.set_title("Интервалы ошибок в gold (наложение = тёмнее)"); plt.tight_layout(); plt.savefig("charts/07_gold_error_timeline.png"); plt.show()''')
md("**Вывод.** «Обернись» — это **1 история** (одна и та же сцена, один промпт-семейство), 3 версии генерации (v3, v4, дубль) и 12 ошибок в версии v4 (31 во всех версиях). Хорошо для проверки формата аудитора (таймкод → факт → правка → промпт регенерации), **не подходит для обобщения на новые истории**. Бездефектные участки в gold есть, но короткие и составляют долю секунд (см. таблицу).")
md("## 10. Spotlight (публичный gold с человеческими таймкодами, CC BY-NC 4.0)")
code('''SP=M[M.role=="external_gold_spotlight"]; SE=pd.read_csv("dataset/spotlight_errors.csv")
print("Клипов:",len(SP),"| историй/промптов (pid):",SP.story_id.nunique(),"| ошибок:",len(SE),"| ошибок на клип: среднее",round(len(SE)/len(SP),2),"| клипов без ошибок:",int((SP.n_errors==0).sum()))
print(SP.groupby("generator_model").agg(клипов=("clip_id","size"),длит=("duration_s","median"),звук=("has_audio","mean"),высота=("height","median")).round(2))
print("Тип ошибки Spotlight -> категория HW1:"); print(SE.groupby(["spotlight_type","category"]).size())
SE["len"]=SE.end_s-SE.start_s; print("Длина интервала ошибки, с:",SE["len"].describe().round(2).to_dict()); print(SE.groupby("difficulty").size().to_dict())
fig,a=plt.subplots(1,3,figsize=(14,3.3)); SE.spotlight_type.value_counts().plot.barh(ax=a[0],color="#4c78a8"); a[0].set_title("типы ошибок")
SE["len"].plot.hist(bins=25,ax=a[1],color="#4c78a8"); a[1].set_title("длина интервала, с"); SP.groupby("generator_model").n_errors.mean().plot.bar(ax=a[2],color="#f58518"); a[2].set_title("ошибок на клип по генераторам")
plt.tight_layout(); plt.savefig("charts/09_spotlight.png"); plt.show()''')
md("## 11. AVGen-Bench (современный пул со звуком, MIT)")
code('''AV=M[M.role=="avgen_pool"]
print("Видео:",len(AV),"| промптов (групп):",AV.story_id.nunique(),"| моделей:",AV.generator_model.nunique(),"| категорий:",AV.avgen_category.nunique(),"| со звуком:",int(AV.has_audio.sum()))
print(AV.groupby("generator_model").agg(n=("clip_id","size"),длит=("duration_s","median"),высота=("height","median"),fps=("fps","median")).round(2))
print("Горизонтальных:",int((AV.width>AV.height).sum()),"| вертикальных:",int((AV.height>AV.width).sum()))''')
md("## 12. Собственные ролики автора проекта (инвентаризация кандидатов в «чистые/одобренные»)")
code('''INV=pd.read_csv("dataset/inventory_own_clips.csv"); print("Файлов найдено:",len(INV),"| из них вложения-attachments:",(INV.top=="attachments").sum())
g=INV[INV.top!="attachments"].groupby("top").agg(n=("path","size"),med_dur=("duration_s","median"),ge5=("duration_s",lambda x:(x>=5).sum()),рядом_файл_с_промптом=("sibling_prompt_files",lambda x:(x>0).sum())).sort_values("n",ascending=False).head(12); print(g)
print("Важно: происхождение (ролики проекта или нет, одобрено ли, есть ли пара failed/chosen) автоматически НЕ установлено. Подтверждённых пар «неудачный/выбранный» с промптом: 0.")''')
md("## 13. Что тест, что dev: сводка по назначению")
code('''tab=M.groupby("split").agg(клипов=("clip_id","size"),историй=("story_id","nunique")); print(tab)
print("\\nФинальные тесты (без подбора решений):",{k:(int(tab.loc[k,"клипов"]),int(tab.loc[k,"историй"])) for k in ["test","test_heldout_generator","test_external_spotlight"]})
print("Dev/контрольный пример (на нём настраивали формат): «Обернись» — клипов",int(tab.loc["dev_gold_turn_around","клипов"]),", историй",int(tab.loc["dev_gold_turn_around","историй"]))''')
md("## 14. Выводы для моделирования\nЗаполняются в описании (`description_v1.md`, раздел 2) по числам выше.")
nb["cells"]=C; nbf.write(nb,"notebooks/01_eda.ipynb")
