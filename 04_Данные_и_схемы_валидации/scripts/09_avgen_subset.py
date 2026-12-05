"""AVGen-Bench (MIT): стратифицированная подвыборка по категориям, ГРУППА = prompt_id (все модели одного промпта вместе); без MOVA 360p."""
import pandas as pd,os,random
from huggingface_hub import hf_hub_download
from concurrent.futures import ThreadPoolExecutor
m=pd.read_parquet("raw/avgen/metadata.parquet"); m=m[m.matched_prompt&~m.model.str.startswith("MOVA")]
full=m.groupby(["category","prompt_id"]).model.nunique().reset_index(); full=full[full.model>=10]   # промпты, где представлены почти все модели
R=random.Random(5); picks=[]
cats=sorted(full.category.unique()); print(len(cats),"категорий")
per={c:2 for c in cats}
for c in cats:
    ids=sorted(full[full.category==c].prompt_id); R.shuffle(ids); picks+= [(c,i) for i in ids[:per[c]]]
sel=m[m.set_index(["category","prompt_id"]).index.isin(picks)].copy()
print(len(picks),"промптов,",len(sel),"видео; по моделям:",sel.model.value_counts().to_dict())
os.makedirs("dataset/videos/avgen",exist_ok=True); sel.to_parquet("raw/avgen/selected.parquet")
def dl(vp):
    out="dataset/videos/avgen/"+vp.replace("/","__")
    if not os.path.exists(out):
        p=hf_hub_download("microsoft/AVGen-Bench",vp,repo_type="dataset",local_dir="raw/avgen/files"); os.link(p,out) if not os.path.exists(out) else None
    return out
with ThreadPoolExecutor(6) as ex: r=list(ex.map(dl,sel.video_path))
print("скачано",len(r))
