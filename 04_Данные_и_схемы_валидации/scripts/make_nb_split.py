import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s))
md("# HW4 · Notebook 3 — выборка и стратегия валидации\nСплит уже записан в `dataset/manifest.parquet` скриптом `scripts/05_build_manifest.py`. Здесь — проверка отсутствия утечек и баланса.")
code('''import pandas as pd,numpy as np,os,matplotlib
import matplotlib.pyplot as plt
from pathlib import Path as _P
_r=_P.cwd(); _r=_r if (_r/"dataset").exists() else _r.parent
os.chdir(_r); M=pd.read_parquet("dataset/manifest.parquet")
print(M.groupby(["split","role"]).size().unstack(fill_value=0))
print("Всего:",len(M))''')
md("## 1. Проверка утечек (по историям/промптам)\nПравило: все видео одной истории (одного промпта, всех его версий и перегенераций, всех синтетических клипов, сделанных из этих видео) — в одном сплите. Для gold: все версии «Обернись» — один `story_id`, целиком тестовый набор.")
code('''sp=M[M.split.isin(["train","val","test","test_heldout_generator","dev_gold_turn_around","test_external_spotlight"])]
G=sp.groupby("story_id").split.nunique(); print("story_id в используемых сплитах более чем в одном сплите (должно быть 0):",int((G>1).sum()))
print("Клипы со split=excluded_prompt_overlap_heldout (",int((M.split=="excluded_prompt_overlap_heldout").sum()),") не используются ни в обучении, ни в оценке: это другие модели на тех же промптах, что и hold-out генераторы (убраны, чтобы промпт не утёк в train).")
for a in ["val","test","test_heldout_generator","dev_gold_turn_around","test_external_spotlight"]:
    print(f"пересечение story_id train ∩ {a}:",len(set(sp[sp.split=="train"].story_id)&set(sp[sp.split==a].story_id)))
print("пересечение val ∩ test:",len(set(sp[sp.split=="val"].story_id)&set(sp[sp.split=="test"].story_id)))
src=M.set_index("clip_id"); S=M[M.role=="synthetic"]; print("синтетических клипов, чей исходник в другом сплите:",int((src.loc["vf2_"+S.syn_source_video,"split"].values!=S.split.values).sum()))
print("train содержит генераторы hold-out (kling, sora):",int(M[(M.split=="train")&M.gen_base.isin(["kling","sora"])].shape[0]))
print("v3 и v4 «Обернись» в одном сплите:",M[M.role=="gold"].split.unique())''')
md("## 2. Баланс по сплитам и страты")
code('''T=M[M.split.isin(["train","val","test","test_heldout_generator","test_external_spotlight"])]
print(T.groupby("split").agg(клипов=("clip_id","size"),историй=("story_id","nunique"),доля_дефект=("has_defect_label","mean"),длит_медиана=("duration_s","median")).round(3))
fig,a=plt.subplots(1,2,figsize=(11,3.3))
T.groupby("split").has_defect_label.mean().plot.bar(ax=a[0],color="#4c78a8"); a[0].set_title("доля клипов с меткой «дефект» по сплитам")
pd.crosstab(T.split,T.role).plot.bar(stacked=True,ax=a[1]); a[1].set_title("состав сплитов")
plt.tight_layout(); plt.savefig("charts/08_split_balance.png"); plt.show()''')
md("## 2b. Что является dev, а что финальным тестом\n- **dev / контрольный пример**: «Обернись» (на нём настраивали формат отчёта) — не финальный тест.\n- **финальные тесты** (на них не подбираем решения): `test` (held-out истории), `test_heldout_generator` (новые генераторы, их промпты исключены из train), `test_external_spotlight` (чужой набор с человеческими таймкодами, другая выборка промптов и моделей).")
code('''tab=M.groupby("split").agg(клипов=("clip_id","size"),историй=("story_id","nunique")); print(tab)
fin=tab.loc[["test","test_heldout_generator","test_external_spotlight"]]; print("\\nФинальные тесты: клипов",int(fin.клипов.sum()),"| историй",int(fin.историй.sum()))
print("Dev «Обернись»: клипов",int(tab.loc["dev_gold_turn_around","клипов"]),"| историй",int(tab.loc["dev_gold_turn_around","историй"]))''')
md("## 3. Дисбаланс: веса классов для обучения")
code('''tr=M[(M.split=="train")]
y=tr.has_defect_label.fillna(0).astype(int); n=len(y); p=y.mean()
print("train: клипов",n,"| доля «дефект»:",round(p,3))
w={0:n/(2*(n-y.sum())),1:n/(2*y.sum())}; print("веса классов (inverse frequency):",{k:round(v,2) for k,v in w.items()})
print("Редкие подтипы синтетики в train:",tr[tr.role=="synthetic"].syn_defect_type.value_counts().to_dict())
print("Focal loss: gamma=2, alpha=доля редкого класса — применять, если после взвешивания recall по редким типам < целевого 0.80.")''')
md("## 4. Кривая обучения (план)\nОбучение идёт на 10%, 20%, …, 100% train (группами по `story_id`), считаются recall/FPR на val; точка, где кривая выходит на плато, показывает достаточный объём. Не запускалось: обучение модели — следующий этап (урок 5–6).")
nb["cells"]=C; nbf.write(nb,"notebooks/03_split_validation.ipynb")
