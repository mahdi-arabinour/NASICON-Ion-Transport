#!/usr/bin/env python3
"""Reconstruct source-confirmed strict total-conductivity cohorts and run nested ML.

Uses existing public NASICON release scripts, immutable literature records and
source-attribution crosswalk. Writes to a selected OUTPUT root; never edits base.
Not an assertion that any prior run used identical software versions or seeds.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

P=argparse.ArgumentParser()
P.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
P.add_argument('--out',type=Path,default=Path('/tmp/nasicon_total_conductivity_recompute'))
P.add_argument('--mode',choices=['cohorts','nested','rank','all'],default='all')
P.add_argument('--cohorts',nargs='*',default=['exact_25C_ledger','total_58','total_25C_49'])
P.add_argument('--schemes',nargs='*',default=['chemistry_grouped','publication_grouped'])
P.add_argument('--repeats',type=int,default=5)
P.add_argument('--resume',action='store_true')
args=P.parse_args()
ROOT=args.repo.resolve(); OUT=args.out.resolve()
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'ml/scripts'))
from generate_features import add_features
from modeling import FEATURES, SEED, XGB_PARAMS, XGB_CANDIDATE_PARAMS, groups_for_scheme

strict={'total','total conductivity','total ionic conductivity','total na-ion conductivity','ionic/total conductivity'}
additional={f'NASICON_RAW_{n:04d}' for n in (289,290,291,293,269,270,272,268)}
refs=pd.read_csv(ROOT/'data/literature/source_references.csv')
source=pd.read_csv(ROOT/'data/literature/source_attribution_crosswalk.csv')
primary=pd.read_csv(ROOT/'data/curated/analysis_dataset.csv')
assert len(refs)==122 and len(source)==122 and len(primary)==107
assert refs.record_id.is_unique and source.record_id.is_unique
s=refs.merge(source[['record_id','model_source_doi','archived_ledger_doi','attribution_basis']],on='record_id',validate='one_to_one')
assert s.model_source_doi.notna().all()
assert (s.doi.astype(str).str.lower()==s.archived_ledger_doi.astype(str).str.lower()).all()
mask_total=s.conductivity_component.astype(str).str.strip().str.lower().isin(strict)
mask_add=s.record_id.isin(additional)
assert mask_total.sum()==58 and mask_add.sum()==8 and not (mask_total & mask_add).any()
s['total_classification']=np.where(mask_total,'EXPLICIT_TOTAL_COMPONENT_LABEL',np.where(mask_add,'AUTHOR_RECONCILED_SOURCE_TABLE','EXCLUDED'))
s['included_in_total']=mask_total | mask_add
s['included_in_25C']=np.isclose(s.temperature_C.astype(float),25.0)
s['record_model_doi_U2017']=s.model_source_doi.astype(str).str.lower()
s['record_model_doi_LEDGER']=s.doi.astype(str).str.lower()
s['record_model_doi_U2019']=s['record_model_doi_U2017']
UNDOPED='NASICON_RAW_0268'
assert s.loc[s.record_id==UNDOPED,'record_model_doi_U2017'].iloc[0]=='10.1002/aenm.201601196'
s.loc[s.record_id==UNDOPED,'record_model_doi_U2019']='10.1002/aenm.201902373'
s.to_csv(OUT/'record_level_component_classification_all_122.csv',index=False)

meta=primary.set_index('composition_key')
def aggregate(frame,scenario='U2017'):
 rows=[]
 for key,g in frame.groupby('composition_key',sort=True):
  ll=np.log10(g.conductivity_S_cm.to_numpy(float)); vv=g.conductivity_S_cm.to_numpy(float)
  rows.append({'composition_key':key,'composition':meta.loc[key,'composition'],
   'sigma':float(10**np.median(ll)),'log10_sigma':float(np.median(ll)),
   'n_measurements':len(g),'sigma_min':float(vv.min()),'sigma_max':float(vv.max()),
   'duplicate_log10_range':float(ll.max()-ll.min()),
   'temperature_C_min':float(g.temperature_C.min()),'temperature_C_max':float(g.temperature_C.max()),
   'primary_source_dois':';'.join(sorted(set(g['record_model_doi_'+scenario].astype(str)))),
   'conductivity_components':';'.join(sorted(set(g.conductivity_component.astype(str)))),
   'chemistry_group':meta.loc[key,'chemistry_group'],
   'record_ids':';'.join(sorted(g.record_id)),
   'total_source_labels':';'.join(sorted(set(g.total_classification))),})
 return pd.DataFrame(rows)

frames={
 'full_107':(s,'U2017'),
 'exact_25C':(s[s.included_in_25C],'U2017'),
 'exact_25C_ledger':(s[s.included_in_25C],'LEDGER'),
 'total_58':(s[s.included_in_total],'U2017'),
 'total_58_U2019':(s[s.included_in_total],'U2019'),
 'total_25C_49':(s[s.included_in_total & s.included_in_25C],'U2017'),
 'total_25C_49_U2019':(s[s.included_in_total & s.included_in_25C],'U2019'),
}
# Validate against existing frozen primary dataset to ensure grouping/aggregation logic unchanged.
check=aggregate(s)
joined=check.merge(primary[['composition_key','log10_sigma','primary_source_dois']],on='composition_key',validate='one_to_one',suffixes=('_rebuilt','_frozen'))
assert len(joined)==107
assert np.max(np.abs(joined.log10_sigma_rebuilt-joined.log10_sigma_frozen))<1e-12
assert (joined.primary_source_dois_rebuilt==joined.primary_source_dois_frozen).all()
expected={'full_107':(122,107),'exact_25C':(104,92),'exact_25C_ledger':(104,92),'total_58':(66,58),'total_58_U2019':(66,58),'total_25C_49':(54,49),'total_25C_49_U2019':(54,49)}
cohorts={}
for name,(df,scenario) in frames.items():
 ag=aggregate(df,scenario)
 assert (len(df),len(ag))==expected[name],(name,len(df),len(ag),expected[name])
 ag.to_csv(OUT/(name+'_composition_targets.csv'),index=False)
 cohorts[name]=add_features(ag)
# For the original full-data benchmark, use the byte-frozen published targets
# rather than reaggregating and introducing sub-ULP floating-point differences.
cohorts['full_107']=add_features(primary.copy())
print('COHORTS_OK',[(name,expected[name]) for name in cohorts],flush=True)
if args.mode=='cohorts':sys.exit(0)

def metric(y,p):
 return {'r2':float(r2_score(y,p)),'mae':float(mean_absolute_error(y,p)),
         'rmse':float(mean_squared_error(y,p)**.5),
         'spearman':float(spearmanr(y,p).statistic)}

def xgb(seed,params=None):
 return XGBRegressor(random_state=seed,**(XGB_PARAMS if params is None else params))

def select_xgb(X,y,g,seed):
 cv=GroupKFold(n_splits=min(3,len(np.unique(g))),shuffle=True,random_state=seed)
 bs=-np.inf; bp=None; best_id=None
 for id,pars in enumerate(XGB_CANDIDATE_PARAMS):
  vals=[]
  for tr,te in cv.split(X,y,g):
   m=xgb(seed,pars);m.fit(X.iloc[tr],y[tr]);vals.append(r2_score(y[te],m.predict(X.iloc[te])))
  score=float(np.mean(vals))
  if score>bs:bs=score;bp=pars;best_id=id
 return bp,best_id,bs

if args.mode in {'nested','all'}:
 for name in args.cohorts:
  df=cohorts[name];X=df[FEATURES];y=df.log10_sigma.to_numpy(float)
  for scheme in args.schemes:
   groups=groups_for_scheme(df,scheme)
   for rep in range(args.repeats):
    prefix=f'{name}__{scheme}__rep{rep:02d}'
    pfile=OUT/(prefix+'_oof.csv'); ffile=OUT/(prefix+'_folds.csv'); mfile=OUT/(prefix+'_metrics.csv')
    if args.resume and all(p.exists() for p in (pfile,ffile,mfile)):
     print('SKIP',prefix,flush=True);continue
    t0=time.time()
    outer=GroupKFold(n_splits=min(5,len(np.unique(groups))),shuffle=True,random_state=SEED+rep)
    p_et=np.full(len(df),np.nan);p_xg=np.full(len(df),np.nan);fold_ids=np.full(len(df),-1,dtype=int); fold_rows=[]
    for fold,(tr,te) in enumerate(outer.split(X,y,groups)):
     params,bid,bscore=select_xgb(X.iloc[tr],y[tr],groups[tr],SEED+10000+rep*100+fold)
     et=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=3,max_features=.8,max_depth=8,n_jobs=1,random_state=SEED+rep*100+fold)
     xg=xgb(SEED+20000+rep*100+fold,params)
     et.fit(X.iloc[tr],y[tr]);xg.fit(X.iloc[tr],y[tr]);p_et[te]=et.predict(X.iloc[te]);p_xg[te]=xg.predict(X.iloc[te]);fold_ids[te]=fold
     fold_rows.append({'cohort':name,'scheme':scheme,'repeat':rep,'fold':fold,'n_train':len(tr),'n_test':len(te),
         'n_train_groups':len(set(groups[tr])),'n_test_groups':len(set(groups[te])), 'best_xgb_candidate_id':bid,'inner_mean_r2':bscore,
         'test_composition_keys':';'.join(df.iloc[te].composition_key.astype(str))})
    assert np.isfinite(p_et).all() and np.isfinite(p_xg).all() and (fold_ids>=0).all()
    p_bl=.5*(p_et+p_xg)
    oof=[]; scores=[]
    for mdl,pred in [('extra_trees',p_et),('xgboost_nested',p_xg),('et_xgb_blend_50_50',p_bl)]:
     scores.append({'cohort':name,'scheme':scheme,'repeat':rep,'model':mdl,**metric(y,pred)})
     for i in range(len(df)):
      oof.append({'cohort':name,'scheme':scheme,'repeat':rep,'model':mdl,'fold':int(fold_ids[i]),
      'composition_key':df.iloc[i].composition_key,'y_true':float(y[i]),'y_pred':float(pred[i])})
    pd.DataFrame(oof).to_csv(pfile,index=False);pd.DataFrame(fold_rows).to_csv(ffile,index=False);pd.DataFrame(scores).to_csv(mfile,index=False)
    print('NESTED',prefix,'r2',round(scores[-1]['r2'],5),'time',round(time.time()-t0,1),'sec',flush=True)
if args.mode in {'rank','all'}:
 from sklearn.neighbors import NearestNeighbors
 from sklearn.preprocessing import StandardScaler
 assert (ROOT/'screening/composition_space/candidate_universe.csv').is_file()
 cand=add_features(pd.read_csv(ROOT/'screening/composition_space/candidate_universe.csv'))
 assert len(cand)==38325
 selected=pd.read_csv(ROOT/'screening/selected_10/selected_candidates.csv')
 for name in args.cohorts:
  if name not in ('full_107','total_58','total_25C_49'):continue
  df=cohorts[name];X=df[FEATURES];y=df.log10_sigma.to_numpy(float);Xc=cand[FEATURES]
  et_out=[];xg_out=[]
  for k in range(10):
   seed=SEED+k*37;t=time.time()
   et=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=3,max_features=.8,max_depth=8,n_jobs=1,random_state=seed)
   xg=xgb(seed+10000)
   et.fit(X,y);xg.fit(X,y)
   et_out.append(et.predict(Xc));xg_out.append(xg.predict(Xc))
   print('RANK',name,k,'time',round(time.time()-t,1),'sec',flush=True)
  pet=np.vstack(et_out); px=np.vstack(xg_out);pb=.5*(pet+px)
  ranks=np.argsort(np.argsort(-pb,axis=1),axis=1)+1
  median=np.median(ranks,axis=0)
  out=cand[['candidate_id','composition','composition_key','in_122_training_data']].copy()
  out['total_pred_mean_log10']=pb.mean(axis=0);out['total_pred_sd_log10']=pb.std(axis=0,ddof=1)
  out['total_full_grid_rank_median']=median;out['total_full_grid_rank_min']=ranks.min(axis=0);out['total_full_grid_rank_max']=ranks.max(axis=0)
  out=out.sort_values(['total_full_grid_rank_median','total_pred_mean_log10'],ascending=[True,False]);out.to_csv(OUT/(name+'_full_grid_predictions.csv'),index=False)
  ranks_by_key=out.set_index('composition_key')
  short=selected[['candidate_id','composition']].merge(cand[['candidate_id','composition_key']],on='candidate_id',how='left',validate='one_to_one')
  short['total_full_grid_rank_median']=short.composition_key.map(ranks_by_key.total_full_grid_rank_median)
  short['total_top50']=short.total_full_grid_rank_median<=50
  short['total_top100']=short.total_full_grid_rank_median<=100
  short.to_csv(OUT/(name+'_selected_10_rank_sensitivity.csv'),index=False)
  print('RANK_SUMMARY',name,'top50',int(short.total_top50.sum()),'top100',int(short.total_top100.sum()),flush=True)

if args.mode in {'nested','all'}:
 metric_files=sorted(OUT.glob('*_metrics.csv'))
 fold_files=sorted(OUT.glob('*_folds.csv'))
 oof_files=sorted(OUT.glob('*_oof.csv'))
 metrics=pd.concat([pd.read_csv(i) for i in metric_files],ignore_index=True)
 folds=pd.concat([pd.read_csv(i) for i in fold_files],ignore_index=True)
 oof=pd.concat([pd.read_csv(i) for i in oof_files],ignore_index=True)
 summary=(metrics.groupby(['cohort','scheme','model']).agg(n_repeats=('repeat','nunique'),mean_r2=('r2','mean'),sd_r2=('r2','std'),mean_mae=('mae','mean'),sd_mae=('mae','std'),mean_rmse=('rmse','mean')).reset_index())
 summary.to_csv(OUT/'nested_summary.csv',index=False)
 metrics.to_csv(OUT/'nested_model_by_repeat.csv',index=False)
 folds.to_csv(OUT/'nested_outer_fold_records.csv',index=False)
 oof.to_csv(OUT/'nested_oof_predictions.csv',index=False)
 print('RESULT_COUNTS',len(folds),len(oof),len(metrics),'SUMMARY\n',summary[summary.model=='et_xgb_blend_50_50'].to_string(index=False),flush=True)
