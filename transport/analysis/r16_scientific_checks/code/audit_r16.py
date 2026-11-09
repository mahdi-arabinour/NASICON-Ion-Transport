#!/usr/bin/env python3
"""R16: independently reconcile fixed-OOF scoring-only and 52-train/55-test refit.

No ML fitting or hyperparameter optimization. Reads frozen 107 targets, OOF predictions,
original independent 55-target post hoc refit predictions, nested aggregate metrics,
R02/R02X evidence. Writes only to transport/analysis/r16_scientific_checks/evidence/.

Run from repository root: python transport/analysis/r16_scientific_checks/code/audit_r16.py
"""
from pathlib import Path
import hashlib, json, math
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'transport/analysis/r16_scientific_checks/evidence'; OUT.mkdir(parents=True,exist_ok=True)
SCHEME='chemistry_publication_connected'
SEED=314159
P={
 'targets':ROOT/'data/curated/analysis_dataset.csv',
 'members':ROOT/'transport/analysis/chemistry_group_checks/evidence/R02_COMPONENT_MEMBERS_107.csv',
 'fixed_oof':ROOT/'ml/results/grouped_validation/oof_predictions.csv',
 'previous_oof':ROOT/'transport/analysis/chemistry_group_checks/evidence/R02_FIXED_OOF_PANELS_BY_REPEAT.csv',
 'refit_predictions':ROOT/'transport/analysis/group_and_transport_sensitivities/ML_LARGEST_GROUP_HELDOUT_PREDICTIONS.csv',
 'refit_summary':ROOT/'transport/analysis/group_and_transport_sensitivities/ML_LARGEST_GROUP_HELDOUT_REFIT.csv',
 'nested_repeats':ROOT/'ml/results/nested_cv/model_benchmark_nested_repeats.csv',
 'loco_predictions':ROOT/'transport/analysis/connected_component_checks/evidence/R02X_FIXED_ENSEMBLE_LOCO_OOF_107.csv',
 'loco_summary':ROOT/'transport/analysis/connected_component_checks/evidence/R02X_STATUS.json'
}
for k,v in P.items(): assert v.is_file(),(k,str(v))

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(2**20),b''): h.update(x)
 return h.hexdigest()

def metrics(y,p):
 a=np.asarray(y,dtype=float); b=np.asarray(p,dtype=float)
 assert len(a)==len(b) and len(a)>1 and np.isfinite(a).all() and np.isfinite(b).all()
 mae=float(np.mean(np.abs(a-b)));rmse=float(np.sqrt(np.mean((a-b)**2)))
 sst=float(np.sum((a-np.mean(a))**2));assert sst>0
 return {'r2':float(1.-np.sum((a-b)**2)/sst),'mae':mae,'rmse':rmse}

def close(x,y,d=''):assert np.isclose(float(x),float(y),atol=2e-12,rtol=2e-12),(d,x,y)

T=pd.read_csv(P['targets']);M=pd.read_csv(P['members']);
assert len(T)==len(M)==107 and T.composition_key.is_unique and M.composition_key.is_unique
assert set(T.composition_key)==set(M.composition_key)
G=M.set_index('composition_key')['component_id'].astype(int).to_dict();C=T.composition_key.map(G).to_numpy()
counts=pd.Series(C).value_counts();assert len(counts)==19 and counts.max()==55 and int((counts==1).sum())==11
large=int(counts.idxmax());assert large==0
keys_55=set(T.composition_key[C==large]);keys_52=set(T.composition_key[C!=large]);assert len(keys_55)==55 and len(keys_52)==52 and not(keys_55&keys_52)
truth=T.set_index('composition_key')['log10_sigma'].to_dict()
assert all(abs(float(row.log10_sigma)-float(truth[row.composition_key]))<2e-12 for row in M.itertuples())

O=pd.read_csv(P['fixed_oof'])
O=O[(O.scheme==SCHEME)&(O.model=='et_xgb_blend')].copy()
assert len(O)==1070 and set(O.repeat)==set(range(10))
R02=pd.read_csv(P['previous_oof'])
rows=[];case_rows=[];exposure_records=[];x_all=[]
for rep in range(10):
 repframe=O[O.repeat==rep].copy()
 assert len(repframe)==107 and repframe.composition_key.is_unique
 assert set(repframe.composition_key)==set(truth)
 assert all(abs(float(rr.y_true)-float(truth[rr.composition_key]))<1e-12 for rr in repframe.itertuples())
 fold_of={};training_has_giant={}; foldtrain={}
 for f,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=SEED+rep).split(T,T.log10_sigma,C)):
  assert set(C[tr]).isdisjoint(set(C[te]))
  assert len(set(T.composition_key.iloc[tr])&set(T.composition_key.iloc[te]))==0
  for i in te:
   k=str(T.composition_key.iloc[i]); assert k not in fold_of
   fold_of[k]=f;training_has_giant[k]=bool(large in C[tr]);foldtrain[k]=len(tr)
 assert len(fold_of)==107
 repframe['component']=repframe.composition_key.map(G)
 repframe['heldout_fold']=repframe.composition_key.map(fold_of)
 repframe['training_included_55']=repframe.composition_key.map(training_has_giant)
 repframe['training_n']=repframe.composition_key.map(foldtrain)
 for label,mask,keys in [('all_107',repframe.component>=0,set(truth)),('largest_55',repframe.component==large,keys_55),('other_52',repframe.component!=large,keys_52)]:
  q=repframe[mask]
  assert len(q)==len(keys) and set(q.composition_key)==keys
  result=metrics(q.y_true,q.y_pred)
  expected=R02[(R02.repeat==rep)&(R02.panel==label)]
  assert len(expected)==1
  for metric in ['r2','mae','rmse']:close(result[metric],expected.iloc[0][metric],f'{rep}/{label}/{metric}')
  rows.append({'repeat':rep,'panel':label,'n_targets':len(q),**result,'source':'saved_fixed_10_repeat_OOF_rescored_only','models_refitted':False})
 other=repframe[repframe.component!=large]
 withG=int(other.training_included_55.sum());withoutG=len(other)-withG
 exposure_records.append({'repeat':rep,'other52_out_of_fold_n':len(other),'other52_predictions_trained_with_giant_55':withG,'other52_predictions_trained_without_giant_55':withoutG,'folds_for_other52':len(set(other.heldout_fold))})
 x_all.append(other[['repeat','composition_key','y_true','y_pred','heldout_fold','training_included_55','training_n']])

repeats=pd.DataFrame(rows)
repeats.to_csv(OUT/'R16_FIXED_OOF_PANEL_RECOMPUTATION.csv',index=False)
exposure=pd.DataFrame(exposure_records)
exposure.to_csv(OUT/'R16_52_SCORE_ONLY_TRAINING_EXPOSURE.csv',index=False)
all_pred=pd.concat(x_all,ignore_index=True)
all_pred.to_csv(OUT/'R16_52_SCORE_ONLY_TARGET_PROVENANCE.csv',index=False)

# Full-refit predictions saved from earlier stress experiment: 55 targets, all tested, zero training contamination.
refit=pd.read_csv(P['refit_predictions'])
refit=refit[refit.scheme==SCHEME].copy()
assert len(refit)==55 and refit.composition_key.is_unique and set(refit.composition_key)==keys_55
assert (refit.group.astype(str)==str(large)).all()
assert all(abs(float(q.y_true)-float(truth[q.composition_key]))<1e-12 for q in refit.itertuples())
actual=metrics(refit.y_true,refit.y_pred)
summary=pd.read_csv(P['refit_summary'])
a=summary[(summary.scheme==SCHEME)&(summary.model=='fixed_ET_XGB')].iloc[0]
b=summary[(summary.scheme==SCHEME)&(summary.model=='train_mean')].iloc[0]
assert (int(a.n_train),int(a.n_test))==(52,55)
for metric in ['r2','mae','rmse']:close(actual[metric],a[metric],f'heldout refit {metric}')
trainmean=float(T[T.composition_key.isin(keys_52)].log10_sigma.mean())
nullpred=np.full(len(refit),trainmean)
nullstats=metrics(refit.y_true,nullpred)
for metric in ['r2','mae','rmse']:close(nullstats[metric],b[metric],f'refit baseline {metric}')
refit[['composition_key','y_true','y_pred','group']].to_csv(OUT/'R16_REFIT_HELDOUT_55_VERIFIED.csv',index=False)

N=pd.read_csv(P['nested_repeats']);N=N[(N.scheme==SCHEME)&(N.model=='et_xgb_blend_50_50')]
assert len(N)==5
nested_mean=float(N.r2.mean());close(nested_mean,0.5941517642576098,'nested fixed primary')
# Independent LOCO comparison uses separately stored predictions; distinct from legacy refit.
loc=pd.read_csv(P['loco_predictions'])
assert len(loc)==107,('Unexpected LOCO size',len(loc),list(loc.columns))
locstatus=json.loads(P['loco_summary'].read_text())
close(locstatus['loco_fixed_ensemble_post_selection']['overall_target_weighted_r2'],0.6229084188386544,'LOCO overall')

protocols=[
 {'evaluation':'PRIMARY_NESTED_5_REPEAT','n_train':None,'n_test':107,'n_repeats':5,'fit_scope':'5-fold grouped nested training per repeat','scoring_scope':'all 107 OOF per repeat','r2':nested_mean,'mae':float(N.mae.mean()),'independent_external_test':False,'reused_original_predictions':False,'claim_boundary':'Primary nested, not prospective validation'},
 {'evaluation':'FIXED_OOF_ALL_107','n_train':None,'n_test':107,'n_repeats':10,'fit_scope':'original fixed-parameter grouped CV folds','scoring_scope':'107 of 107','r2':float(repeats[repeats.panel=='all_107'].r2.mean()),'mae':float(repeats[repeats.panel=='all_107'].mae.mean()),'independent_external_test':False,'reused_original_predictions':True,'claim_boundary':'Post-selection fixed-model prediction audit'},
 {'evaluation':'FIXED_OOF_SCORE_ONLY_OTHER_52','n_train':None,'n_test':52,'n_repeats':10,'fit_scope':'unchanged grouped folds across 107','scoring_scope':'52 of original 107, excludes 55 from metric only','r2':float(repeats[repeats.panel=='other_52'].r2.mean()),'mae':float(repeats[repeats.panel=='other_52'].mae.mean()),'independent_external_test':False,'reused_original_predictions':True,'claim_boundary':'Giant 55 may still be in training; not 52-only refit'},
 {'evaluation':'SEPARATE_POSTHOC_REFIT_52_TRAIN_55_TEST','n_train':52,'n_test':55,'n_repeats':1,'fit_scope':'train only other 52 with previously selected ET/XGB settings','scoring_scope':'55 held-out giant component','r2':actual['r2'],'mae':actual['mae'],'independent_external_test':False,'reused_original_predictions':False,'claim_boundary':'Frozen saved refit predictions; model family selected using this dataset'},
 {'evaluation':'SEPARATE_FIXED_LOCO_19_COMPONENTS','n_train':None,'n_test':107,'n_repeats':1,'fit_scope':'19 distinct fits, 18 components for each test component','scoring_scope':'all 107, each held out once','r2':float(locstatus['loco_fixed_ensemble_post_selection']['overall_target_weighted_r2']),'mae':float(locstatus['loco_fixed_ensemble_post_selection']['overall_target_weighted_mae']),'independent_external_test':False,'reused_original_predictions':False,'claim_boundary':'Post-selection LOCO; not equivalent to nested CV or 52/55 refit'},
]
pd.DataFrame(protocols).to_csv(OUT/'R16_FIVE_PROTOCOL_COMPARISON.csv',index=False)
status={
 'status':'PASS','date':'2026-10-25',
 'n_original_measurements':122,'n_targets':107,'n_connected_components':19,'largest_component_targets':55,'other_targets':52,
 'primary_nested_r2_mean':nested_mean,
 'fixed_oof_all_107_r2_mean':protocols[1]['r2'],'fixed_oof_all_107_mae_mean':protocols[1]['mae'],
 'fixed_oof_score_only_other_52_r2_mean':protocols[2]['r2'],'fixed_oof_score_only_other_52_mae_mean':protocols[2]['mae'],
 'score_only_other_52_count_trained_with_giant_across_10_repeats':int(exposure.other52_predictions_trained_with_giant_55.sum()),
 'score_only_other_52_count_trained_without_giant_across_10_repeats':int(exposure.other52_predictions_trained_without_giant_55.sum()),
 'refit_52_train_55_test_r2':actual['r2'],'refit_52_train_55_test_mae':actual['mae'],
 'refit_train_mean_baseline_mae':nullstats['mae'],
 'refit_55_predicted_target_keys_exactly_giant':True,'refit_train_and_test_keys_disjoint':True,
 'postselected_LOCO_r2':protocols[4]['r2'],
 'scientific_limit':'All are analyses of the same preselected 107-target cohort. Only the nested result performs internal model-selection in outer folds; no external blind test is established.',
 'source_frozen_sha256':{k:sha(v) for k,v in P.items()},
 'no_fitting_done_in_r16':True,'no_preexisting_results_overwritten':True
}
(OUT/'R16_AUDIT_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps({k:v for k,v in status.items() if not k.startswith('source_')},indent=2))
