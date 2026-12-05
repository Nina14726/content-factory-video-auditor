"""Сводит второй проход: labeling/goku_clean_confirmed.csv, labeling/goku_pass2_rejected.csv (клип) и labeling/goku_pass2_issues.csv (замечание)."""
import os
from pathlib import Path
import pandas as pd, json, os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
RD=HW+'labeling/raw_responses_goku_pass2/'
cand=pd.read_csv(HW+'labeling/goku_clean_candidates.csv')
rows=[];iss=[]
for cid in cand.clip_id:
    f=RD+cid+'.json'
    if not os.path.exists(f): rows.append(dict(clip_id=cid,pass2_status='missing')); continue
    d=json.loads(json.load(open(f))['text']); ii=d.get('issues') or []
    rows.append(dict(clip_id=cid,pass2_status='ok',pass2_verdict=d.get('verdict'),pass2_clean_confidence=d.get('clean_confidence'),
        pass2_n_issues=len(ii),pass2_max_severity=next((s for s in ['story_breaking','visual','minor'] if any(x.get('severity')==s for x in ii)),None),
        pass2_notes=d.get('checked_notes')))
    for x in ii: iss.append(dict(clip_id=cid,**x))
p=pd.DataFrame(rows); I=pd.DataFrame(iss)
p['clean_both']=((p.pass2_verdict=='clean')&(p.pass2_n_issues==0)).astype(int)
m=cand.merge(p,on='clip_id')
base=['clip_id','model','platform','aspect_group','duration_s','resolution','fps','has_audio','in_5_60s_720p']
conf=m[m.clean_both==1][base+['pass2_clean_confidence','pass2_notes','source_url']].sort_values(['aspect_group','pass2_clean_confidence'],ascending=[True,False])
conf.to_csv(HW+'labeling/goku_clean_confirmed.csv',index=False)
rej=m[(m.pass2_status=='ok')&(m.clean_both==0)].copy()
if len(I):
    I=I.merge(cand[['clip_id','model','aspect_group']],on='clip_id'); I.to_csv(HW+'labeling/goku_pass2_issues.csv',index=False)
    summ=I.groupby('clip_id').apply(lambda g:' | '.join(f"[{r.start_s:.1f}-{r.end_s:.1f}s] {r.category}/{r.subcategory} ({r.severity}): {r.observed_fact}" for r in g.itertuples()),include_groups=False).rename('pass2_defects')
    rej=rej.merge(summ,on='clip_id',how='left')
rej[base+['pass2_verdict','pass2_n_issues','pass2_max_severity','pass2_clean_confidence','pass2_defects']].to_csv(HW+'labeling/goku_pass2_rejected.csv',index=False)
print('candidates',len(cand),'answered',(p.pass2_status=='ok').sum(),'missing',(p.pass2_status=='missing').sum())
print('confirmed',len(conf),conf.aspect_group.value_counts().to_dict(),conf.model.value_counts().to_dict(),'5-60s720p',int(conf.in_5_60s_720p.sum()))
print('conf quantiles',conf.pass2_clean_confidence.describe().round(2).to_dict())
print('rejected',len(rej),'verdict clean but issues',((m.pass2_verdict=='clean')&(m.pass2_n_issues>0)).sum())
if len(I):
    print(I.subcategory.value_counts().head(12).to_dict()); print(I.category.value_counts().to_dict()); print(I.severity.value_counts().to_dict())
    print('clips per subcat',I.groupby('subcategory').clip_id.nunique().sort_values(ascending=False).head(8).to_dict())
    print('rej max sev',rej.pass2_max_severity.value_counts().to_dict())
    nonwm=rej[~rej.clip_id.isin(I[~I.subcategory.isin(['watermark','text_artifact'])].clip_id)]; print('rejected only for watermark/text',len(nonwm))
print('rej by model',rej.model.value_counts().to_dict(),'by aspect',rej.aspect_group.value_counts().to_dict())
