"""EDA по разметке Goku: графики в eda/goku/, сводка eda/goku/summary_stats.json, кандидаты в условно чистые labeling/goku_clean_candidates.csv"""
import os
from pathlib import Path
import pandas as pd, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
O=HW+'eda/goku/'
g=pd.read_parquet(HW+'dataset/gemini_clips_goku.parquet'); I=pd.read_parquet(HW+'dataset/gemini_issues_goku.parquet')
I=I[I.sound_bug==0].merge(g[['clip_id','model','aspect_group']],on='clip_id')
S={}
S['n_clips']=len(g); S['n_issues']=len(I); S['pct_zero_issues']=round(100*(g.n_issues==0).mean(),1)
S['pct_no_defect']=round(100*(g.has_defect==0).mean(),1)
S['status']=g.gemini_status.value_counts().to_dict()
S['n_issues_dist']=g.n_issues.clip(upper=6).value_counts().sort_index().to_dict()
S['n_issues_mean']=round(g.n_issues.mean(),2); S['n_issues_median']=float(g.n_issues.median())
S['category']=I.category.value_counts().to_dict(); S['subcategory']=I.subcategory.value_counts().to_dict()
S['severity']=I.severity.value_counts().to_dict()
S['cat_sub_top']={f'{a}/{b}':int(n) for (a,b),n in I.groupby(['category','subcategory']).size().sort_values(ascending=False).head(10).items()}
def br(col):
    t=g.groupby(col).agg(clips=('clip_id','size'),pct_zero_issues=('n_issues',lambda x:round(100*(x==0).mean(),1)),
        pct_has_defect=('has_defect',lambda x:round(100*x.mean(),1)),pct_has_issue=('has_issue',lambda x:round(100*x.mean(),1)),
        mean_issues=('n_issues',lambda x:round(x.mean(),2)),pct_story_breaking=('n_story_breaking',lambda x:round(100*(x>0).mean(),1)))
    return t
bm=br('model'); ba=br('aspect_group'); S['by_model']=bm.to_dict('index'); S['by_aspect']=ba.to_dict('index')
S['by_model_x_aspect']={f'{a}|{b}':v for (a,b),v in g.groupby(['model','aspect_group']).has_defect.agg(lambda x:f'{round(100*x.mean(),1)}% of {len(x)}').items()}
sc=[c for c in g.columns if c.startswith('gemini_score_') and c!='gemini_score_reasons']; S['scores_mean']=g[sc].mean().round(2).to_dict()
S['sev_by_cat']=pd.crosstab(I.category,I.severity).to_dict('index')
json.dump(S,open(O+'summary_stats.json','w'),ensure_ascii=False,indent=1,default=str)
# charts
def bar(s,t,fn,xl='',h=False,col='#4C72B0'):
    fig,ax=plt.subplots(figsize=(8,4.5)); (s.plot.barh if h else s.plot.bar)(ax=ax,color=col); ax.set_title(t); ax.set_xlabel(xl)
    if h: ax.invert_yaxis()
    plt.tight_layout(); fig.savefig(O+fn,dpi=120); plt.close(fig)
d=g.n_issues.clip(upper=6).value_counts().sort_index(); d.index=[str(i) if i<6 else '6+' for i in d.index]
bar(d,'Goku: число замечаний на клип (n=%d)'%len(g),'01_issue_count_dist.png','замечаний')
bar(I.subcategory.value_counts(),'Goku: замечания по подкатегориям (n=%d)'%len(I),'02_subcategory.png',h=True)
bar(I.category.value_counts(),'Goku: замечания по категориям','03_category.png')
fig,ax=plt.subplots(figsize=(8,4.5)); pd.crosstab(I.category,I.severity).plot.bar(stacked=True,ax=ax); ax.set_title('Goku: severity по категориям'); plt.tight_layout(); fig.savefig(O+'04_severity_by_category.png',dpi=120); plt.close(fig)
lab=lambda t:[f'{i} (n={n})' for i,n in t.clips.items()]
x=bm[['pct_zero_issues','pct_has_defect','pct_story_breaking']].copy(); x.index=lab(bm)
fig,ax=plt.subplots(figsize=(9,4.5)); x.plot.bar(ax=ax); ax.set_ylabel('% клипов'); ax.set_title('Goku: по моделям-генераторам'); plt.xticks(rotation=0); plt.tight_layout(); fig.savefig(O+'05_by_model.png',dpi=120); plt.close(fig)
x=ba[['pct_zero_issues','pct_has_defect','pct_story_breaking']].copy(); x.index=lab(ba)
fig,ax=plt.subplots(figsize=(7,4.5)); x.plot.bar(ax=ax); ax.set_ylabel('% клипов'); ax.set_title('Goku: около 9:16 vs другие портретные'); plt.xticks(rotation=0); plt.tight_layout(); fig.savefig(O+'06_by_aspect.png',dpi=120); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5)); g[sc].rename(columns=lambda c:c.replace('gemini_score_','')).boxplot(ax=ax,rot=20); ax.set_title('Goku: оценки Gemini 0–10'); plt.tight_layout(); fig.savefig(O+'07_scores.png',dpi=120); plt.close(fig)
# clean candidates: 0 валидных замечаний, status approved, без бага звука
c=g[(g.n_issues_raw==0)&(g.gemini_status=='approved')&(g.sound_bug==0)].copy()
c['resolution']=c.width.astype(str)+'x'+c.height.astype(str)
c=c[['clip_id','model','platform','aspect_group','duration_s','resolution','fps','has_audio','in_5_60s_720p','gemini_score_visual_execution','gemini_score_prompt_adherence','source_url']].sort_values(['aspect_group','model','clip_id'])
c.to_csv(HW+'labeling/goku_clean_candidates.csv',index=False)
S['clean_candidates']=len(c); S['clean_by_model']=c.model.value_counts().to_dict(); S['clean_by_aspect']=c.aspect_group.value_counts().to_dict(); S['clean_5_60_720']=int(c.in_5_60s_720p.sum())
S['status_vs_issues']=pd.crosstab(g.gemini_status,g.n_issues==0).to_dict('index')
json.dump(S,open(O+'summary_stats.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(S,ensure_ascii=False,indent=1,default=str))
