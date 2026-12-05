"""Goku: raw_responses_goku -> dataset/gemini_issues_goku.{csv,parquet} (одна строка на замечание, схема как в gemini_issues.csv + source)
и dataset/gemini_clips_goku.{csv,parquet} (одна строка на клип). Логика парсинга как в 11_merge_labels.py.
Правило звука: если у клипа нет аудиодорожки (manifest.has_audio=False), замечания subcategory=sound помечаются sound_bug=1
и не учитываются в n_issues/has_defect (остаются в таблице для прозрачности). Флаги полей step2_sound считаются по всем клипам."""
import os
from pathlib import Path
import pandas as pd, json, os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1]))
HW = str(DATA_ROOT) + "/"
RD=HW+'labeling/raw_responses_goku/'
m=pd.read_parquet(HW+'raw/goku/manifest.parquet')
ha=dict(zip(m.clip_id,m.has_audio.astype(bool)))
COLS=['clip_id','start_s','end_s','category','subcategory','severity','observed_fact','explanation','fix','regeneration_prompt','confidence']
SF=['music_score','sfx','drop','sound_bridge','speech']
rows=[];iss=[];fails=[]
for f in sorted(os.listdir(RD)):
    if not f.endswith('.json'): continue
    try:
        r=json.load(open(RD+f)); d=json.loads(r['text']); cid=r['clip_id']
    except Exception as e:
        fails.append(dict(file=f,error=repr(e)[:200])); continue
    s=d.get('scores') or {}; snd=d.get('step2_sound'); a=ha.get(cid)
    malformed=int(not isinstance(snd,dict) or any(k not in snd for k in SF))
    vals=[str((snd or {}).get(k,'')).strip().lower() for k in SF] if isinstance(snd,dict) else []
    n_nat=sum(v=='no_audio_track' for v in vals); n_skip=sum(v=='skipped' for v in vals)
    tc=d.get('timecode_table') or []
    tc_nat=sum(str(t.get('sound','')).strip().lower()=='no_audio_track' for t in tc if isinstance(t,dict))
    ci=[]
    for i in d.get('issues',[]) or []:
        row={k:(v if not isinstance(v,(dict,list)) else json.dumps(v,ensure_ascii=False)) for k,v in i.items()}
        row['clip_id']=cid; row['source']='goku'
        row['subcategory_raw']=row.get('subcategory')
        if str(row.get('subcategory','')).startswith('morphing'): row['subcategory']='object_continuity'  # вне списка схемы -> ближайшая
        row['sound_bug']=int(row.get('subcategory')=='sound' and a is False)
        ci.append(row)
    iss+=ci; valid=[x for x in ci if not x['sound_bug']]
    rows.append(dict(clip_id=cid,source='goku',gemini_status=d.get('status'),
        n_issues_raw=len(ci),n_issues=len(valid),
        n_visual_defect=sum(x.get('category')=='visual_defect' for x in valid),
        n_script_mismatch=sum(x.get('category')=='script_mismatch' for x in valid),
        n_directorial=sum(x.get('category')=='directorial_issue' for x in valid),
        n_story_breaking=sum(x.get('severity')=='story_breaking' for x in valid),
        has_issue=int(len(valid)>0),
        has_defect=int(any(x.get('category') in ('visual_defect','script_mismatch') for x in valid)),
        has_audio=a, sound_malformed=malformed, sound_no_audio_track_fields=n_nat, sound_skipped_fields=n_skip,
        timecode_no_audio_track_rows=tc_nat, n_sound_issues_no_audio=sum(x['sound_bug'] for x in ci),
        gemini_cost_usd=r.get('cost_usd'),
        **{'gemini_score_'+k:v for k,v in s.items() if not isinstance(v,(dict,list))}))
g=pd.DataFrame(rows)
# sound-field bug: дорожка есть, а модель пишет no_audio_track/skipped; или дорожки нет, а поля заполнены/есть звуковые замечания
g['sound_bug']=(((g.has_audio==True)&((g.sound_no_audio_track_fields>0)|(g.sound_skipped_fields>0)|(g.timecode_no_audio_track_rows>0)))
  |((g.has_audio==False)&((g.sound_no_audio_track_fields<5)|(g.n_sound_issues_no_audio>0)))|(g.sound_malformed==1)).astype(int)
mm=m[['clip_id','model','platform','width','height','duration_s','near_9x16','in_5_60s_720p','fps','source_url']]
g=g.merge(mm,on='clip_id',how='left'); g['aspect_group']=g.near_9x16.map({True:'near_9x16',False:'other_portrait'})
I=pd.DataFrame(iss); I=I[COLS+[c for c in I.columns if c not in COLS]]
for df,n in ((I,'gemini_issues_goku'),(g,'gemini_clips_goku')):
    df.to_parquet(HW+f'dataset/{n}.parquet',index=False); df.to_csv(HW+f'dataset/{n}.csv',index=False)
pd.DataFrame(fails,columns=['file','error']).to_csv(HW+'labeling/goku_parse_failures.csv',index=False)
print('files',len(rows)+len(fails),'parsed',len(rows),'fails',len(fails),'issues',len(I),'unmatched',g.model.isna().sum())
