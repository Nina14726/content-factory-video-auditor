"""Сливает Gemini-метки в манифест: dataset/manifest_labeled.parquet|csv + dataset/gemini_issues.csv (плоская таблица замечаний)."""
import os
from pathlib import Path
import pandas as pd,json,os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
m=pd.read_parquet(HW+'dataset/manifest.parquet')
rows=[];iss=[]
for f in os.listdir(HW+'labeling/raw_responses'):
    r=json.load(open(HW+'labeling/raw_responses/'+f)); d=json.loads(r['text']); cid=r['clip_id']
    s=d.get('scores') or {}
    rows.append(dict(clip_id=cid,gemini_status=d.get('status'),gemini_n_issues=len(d.get('issues',[])),gemini_cost_usd=r.get('cost_usd'),
        **{'gemini_score_'+k:v for k,v in s.items() if not isinstance(v,(dict,list))}))
    for i in d.get('issues',[]): iss.append(dict(clip_id=cid,**{k:(v if not isinstance(v,(dict,list)) else json.dumps(v,ensure_ascii=False)) for k,v in i.items()}))
g=pd.DataFrame(rows)
# gold clips: clip_id в ответах может совпадать с clip_id манифеста
m2=m.merge(g,on='clip_id',how='left'); m2['has_gemini_label']=m2.gemini_status.notna().astype(int)
m2.to_parquet(HW+'dataset/manifest_labeled.parquet',index=False); m2.to_csv(HW+'dataset/manifest_labeled.csv',index=False)
pd.DataFrame(iss).to_csv(HW+'dataset/gemini_issues.csv',index=False)
print(len(m2),m2.has_gemini_label.sum(),len(iss)); print(m2.groupby('role').has_gemini_label.agg(['sum','size']))
unm=set(g.clip_id)-set(m.clip_id); print('не найдены в манифесте:',len(unm),list(unm)[:5])
