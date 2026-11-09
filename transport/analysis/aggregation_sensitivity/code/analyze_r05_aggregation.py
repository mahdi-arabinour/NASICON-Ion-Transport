#!/usr/bin/env python3
"""R05: frozen-source, same-key aggregation sensitivity and matched grouped model refits.

This is a separate *post-selection* diagnostic, not nested hyperparameter tuning,
not prospective out-of-family validation, and not a replacement for any frozen
training target, predictions, rankings or atomistic data. Run with standard CPU.
"""
from __future__ import annotations
import hashlib,json,sys,os,re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
import scipy,sklearn,xgboost
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[4]
OUT=R/'transport/analysis/aggregation_sensitivity/results'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(R/'ml/scripts'))
from modeling import FEATURES,SEED,model,groups_for_scheme,doi_set
from generate_features import add_features

FROZEN=[R/'data/literature/source_references.csv', R/'data/curated/analysis_dataset.csv',
        R/'ml/results/nested_cv/model_benchmark_nested_oof_predictions.csv',
        R/'ml/results/nested_cv/model_benchmark_nested_summary.csv',
        R/'ml/scripts/modeling.py',R/'ml/scripts/generate_features.py',
        R/'screening/predictions/candidate_predictions.csv',R/'screening/selected_10/selected_candidates.csv']
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for blob in iter(lambda:f.read(1024**2),b''):h.update(blob)
 return h.hexdigest()
BEFORE={str(p.relative_to(R)):sha(p) for p in FROZEN}

def cmp(a,b): return np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=1e-10,atol=1e-10)

source=pd.read_csv(FROZEN[0])
target=pd.read_csv(FROZEN[1])
assert len(source)==122 and len(target)==107
assert all(source.evidence_class=='A1_FULL_PRIMARY_VERIFIED')
assert source.record_id.is_unique and target.composition_key.is_unique
assert np.isfinite(source.conductivity_S_cm).all() and (source.conductivity_S_cm>0).all()
assert (source.temperature_C>=20).all() and (source.temperature_C<=30).all()
assert set(source.composition_key)==set(target.composition_key)
assert sum(target.n_measurements)==122
assert target.composition_key.equals(target.composition_key.sort_values(ignore_index=True))

# Separate logged raw measurements from per-DOI aggregations. The legacy source
# DOI is *not* silently overwritten using R01's attribution alternatives.
source=source.copy()
source['log10_sigma']=np.log10(source.conductivity_S_cm.astype(float))
source['doi_token']=source.doi.astype(str).str.strip().str.lower()
rows=[];dupdetail=[]
for key,g in source.groupby('composition_key',sort=True):
 vals=g.log10_sigma.to_numpy(float)
 med=float(np.median(vals));mean=float(np.mean(vals))
 perdoi=g.groupby('doi_token',sort=True).log10_sigma.median()
 doi_mean=float(perdoi.mean());doi_med=float(perdoi.median())
 base=target.loc[target.composition_key==key].iloc[0]
 assert abs(med-base.log10_sigma)<1e-9,(key,med,base.log10_sigma)
 assert abs(10**med-base.sigma)<1e-9
 assert len(g)==base.n_measurements
 assert abs(float(g.conductivity_S_cm.min())-base.sigma_min)<1e-12
 assert abs(float(g.conductivity_S_cm.max())-base.sigma_max)<1e-12
 assert abs(float(vals.max()-vals.min())-base.duplicate_log10_range)<1e-10
 ndoi=g.doi_token.nunique()
 comps=g.conductivity_component.astype(str).str.strip().str.lower().nunique()
 temps=g.temperature_C.nunique()
 rows.append(dict(composition_key=key,composition=base.composition,chemistry_group=base.chemistry_group,
    n_measurements=len(g),n_publications=ndoi,n_component_labels=comps,n_temperature_values=temps,
    min_temperature_C=float(g.temperature_C.min()),max_temperature_C=float(g.temperature_C.max()),
    min_S_cm=float(g.conductivity_S_cm.min()),max_S_cm=float(g.conductivity_S_cm.max()),
    fold_max_to_min=float(g.conductivity_S_cm.max()/g.conductivity_S_cm.min()),
    within_log10_range=float(vals.max()-vals.min()),
    median_log10=med,geom_mean_log10=mean,doi_balanced_geom_mean_log10=doi_mean,
    doi_balanced_median_log10=doi_med,
    diff_geom_mean_minus_median_log10=mean-med,
    diff_doi_geom_mean_minus_median_log10=doi_mean-med,
    diff_doi_median_minus_median_log10=doi_med-med,
    source_dois=';'.join(sorted(g.doi_token.unique())),
    source_record_ids=';'.join(sorted(g.record_id))))
 if len(g)>1:
  for _,rec in g.iterrows():
   dupdetail.append({'composition_key':key,'composition':base.composition,'record_id':rec.record_id,
     'reported_sigma_S_cm':rec.conductivity_S_cm,'source_temperature_C':rec.temperature_C,
     'source_component_label':rec.conductivity_component,'source_doi_from_frozen_ledger':rec.doi,
     'verified_evidence':rec.evidence_class,'source_location':rec.source_location})
alt=pd.DataFrame(rows).set_index('composition_key').loc[target.composition_key].reset_index()
assert len(alt)==107
rep=alt[alt.n_measurements>1].copy()
assert len(rep)==9 and int(rep.n_measurements.sum())==24
assert (rep.n_publications>1).sum()==8 and (rep.n_component_labels>1).sum()==7
assert (rep.n_temperature_values>1).sum()==3
assert (abs(alt.doi_balanced_median_log10-alt.median_log10)<1e-10).all()
rep.sort_values('within_log10_range',ascending=False).to_csv(OUT/'R05_REPEAT_FORMULA_DISPERSION_9.csv',index=False)
alt.to_csv(OUT/'R05_ALL_107_AGGREGATION_ALTERNATIVES.csv',index=False)
pd.DataFrame(dupdetail).to_csv(OUT/'R05_ORIGINAL_24_REPEATED_SOURCE_MEASUREMENTS.csv',index=False)

# Frozen per-repeat chemistry-nested predictions: score against alternative y.
# This does NOT refit the model and must not be called CV with redefined labels.
freeze=pd.read_csv(FROZEN[2]);choices={
 'frozen_log_median':'median_log10',
 'log_geometric_mean':'geom_mean_log10',
 'doi_balanced_log_geometric_mean':'doi_balanced_geom_mean_log10'}
assert set(freeze['composition_key'])==set(target.composition_key)
for name,grp in freeze.groupby(['scheme','repeat','model']):
 assert grp.composition_key.nunique()==107 and len(grp)==107,('frozen OOF is incomplete',name)
 # deterministic frozen held-out y parity
 assert cmp(grp.set_index('composition_key').loc[target.composition_key].y_true, target.log10_sigma)
altidx=alt.set_index('composition_key')
scan=[]
for (scheme,repeat,modelname),g in freeze.groupby(['scheme','repeat','model']):
 z=g.set_index('composition_key').loc[target.composition_key]
 for nm,field in choices.items():
  yt=altidx.loc[target.composition_key,field].to_numpy(float);yp=z.y_pred.to_numpy(float)
  scan.append({'scheme':scheme,'repeat':repeat,'model':modelname,'target_definition':nm,
   'r2_fixed_predictions':r2_score(yt,yp),'mae_fixed_predictions':mean_absolute_error(yt,yp),
   'rmse_fixed_predictions':mean_squared_error(yt,yp)**.5})
pd.DataFrame(scan).to_csv(OUT/'R05_FROZEN_NESTED_OOF_LABEL_ONLY_RESCORING.csv',index=False)

# Matched fixed-model refits, same 107 features, same exact folds and fixed
# groups across labels. These results are *not* a newly tuned nested CV or
# independent validation. The retained primary R2 must not be replaced.
X=add_features(target)[FEATURES]
assert X.shape==(107,len(FEATURES))
schemes=['chemistry_grouped','publication_grouped','chemistry_publication_connected']
fits=[];changes=[]
for scheme in schemes:
 groups=np.asarray(groups_for_scheme(target,scheme))
 ng=len(np.unique(groups))
 assert ng>=5
 for repeat in range(5):
  cv=GroupKFold(n_splits=5,shuffle=True,random_state=SEED+20261025+repeat)
  folds=list(cv.split(X,np.asarray(target.log10_sigma),groups))
  for tr,te in folds:
   assert set(groups[tr]).isdisjoint(groups[te])
   if scheme in ('publication_grouped','chemistry_publication_connected'):
    train_dois=set().union(*(doi_set(v) for v in target.iloc[tr].primary_source_dois))
    test_dois=set().union(*(doi_set(v) for v in target.iloc[te].primary_source_dois))
    assert train_dois.isdisjoint(test_dois), 'DOI leakage in source-grouped validation'
  if scheme in ('chemistry_grouped','chemistry_publication_connected'):
   for tr,te in folds:
    assert set(target.iloc[tr].chemistry_group).isdisjoint(target.iloc[te].chemistry_group), 'Chemistry leakage'
  for nm,field in choices.items():
   y=alt[field].to_numpy(float)
   pred=np.full(107,np.nan)
   for fold,(tr,te) in enumerate(folds):
    seed=SEED+30000+repeat*100+fold
    et=model('extra_trees',seed,200)
    xg=model('xgboost',seed+1)
    et.fit(X.iloc[tr],y[tr]);xg.fit(X.iloc[tr],y[tr]);pred[te]=.5*(et.predict(X.iloc[te])+xg.predict(X.iloc[te]))
   assert np.isfinite(pred).all()
   fits.append({'scheme':scheme,'repeat':repeat,'n_groups':ng,'n_targets':107,
    'target_definition':nm,'r2':r2_score(y,pred),'mae_log10':mean_absolute_error(y,pred),
    'rmse_log10':mean_squared_error(y,pred)**.5})
  print('R05 fixed-model refit completed',scheme,'repeat',repeat,flush=True)
fit_df=pd.DataFrame(fits)
fit_df.to_csv(OUT/'R05_MATCHED_GROUPED_FIXED_MODEL_REPEATS.csv',index=False)
summary=fit_df.groupby(['scheme','target_definition'],sort=True).agg(
 n_repeat=('repeat','size'),n_targets=('n_targets','first'),n_groups=('n_groups','first'),
 r2_mean=('r2','mean'),r2_sd=('r2','std'),mae_mean=('mae_log10','mean'),mae_sd=('mae_log10','std'),
 rmse_mean=('rmse_log10','mean')).reset_index()
summary.to_csv(OUT/'R05_MATCHED_GROUPED_FIXED_MODEL_SUMMARY.csv',index=False)
pivot=fit_df.pivot(index=['scheme','repeat'],columns='target_definition',values=['r2','mae_log10'])
changes=[]
for (scheme,repeat), row in pivot.iterrows():
 base_r2=float(row[('r2','frozen_log_median')]);base_mae=float(row[('mae_log10','frozen_log_median')])
 for nm in choices:
  if nm=='frozen_log_median':continue
  changes.append({'scheme':scheme,'repeat':repeat,'target_definition':nm,
   'delta_r2_vs_median':float(row[('r2',nm)]-base_r2),
   'delta_mae_log10_vs_median':float(row[('mae_log10',nm)]-base_mae)})
pd.DataFrame(changes).to_csv(OUT/'R05_MATCHED_GROUPED_PAIRED_CHANGES.csv',index=False)

# View-only temperature / measured-component subset comparisons (shared keys
# only); R01 nested strict-total sensitivity remains the authoritative study.
subset=[]
component_total={ 'total','total conductivity','total ionic conductivity','total na-ion conductivity','ionic/total conductivity'}
for name, mask in [('exact_25C',np.isclose(source.temperature_C,25)),
 ('source_labeled_explicit_total',source.conductivity_component.astype(str).str.lower().str.strip().isin(component_total))]:
 filtered=source[mask].copy()
 for key,g in filtered.groupby('composition_key'):
  full=altidx.loc[key]
  subval=float(np.median(g.log10_sigma))
  subset.append({'subset':name,'composition_key':key,'subset_n_measurements':len(g),
   'full_n_measurements':int(full.n_measurements),'subset_median_log10':subval,
   'full_median_log10':float(full.median_log10),
   'delta_subset_minus_full_log10':subval-float(full.median_log10)})
subsets=pd.DataFrame(subset)
subsets.to_csv(OUT/'R05_WITHIN_FORMULA_TEMPERATURE_COMPONENT_OVERLAP.csv',index=False)

# Figure S41. Each repeat group gives full observed range, frozen median dot,
# and alternative geometric mean; visually separate aggregate from observation.
fig,ax=plt.subplots(figsize=(8.5,4.6),dpi=170)
order=rep.sort_values('within_log10_range',ascending=True).copy()
for i,row in enumerate(order.itertuples(index=False)):
 low=np.log10(row.min_S_cm);hi=np.log10(row.max_S_cm)
 ax.plot([low,hi],[i,i],lw=3,color='#899aaa',solid_capstyle='round')
 ax.plot(row.median_log10,i,'o',ms=6.5,color='#174f73')
 ax.plot(row.geom_mean_log10,i,'|',ms=13,mew=2,color='#c46c32')
def formula_mathtext(formula):
 return re.sub(r'([A-Z][a-z]?)([0-9]+(?:\.[0-9]+)?)',lambda m:m.group(1)+'$_{'+m.group(2)+'}$',str(formula))
ax.set_yticks(np.arange(len(order)),[formula_mathtext(c) for c in order.composition])
ax.tick_params(axis='y',labelsize=7.5)
ax.set_xlabel('log$_{10}$ of literature conductivity (S cm$^{-1}$)')
ax.set_title('Within-formula literature spread (nine repeated compositions)',fontsize=11)
ax.grid(axis='x',alpha=.18)
ax.plot([],[],'o',color='#174f73',label='Frozen median-log target')
ax.plot([],[],'|',ms=12,mew=2,color='#c46c32',label='Alternative log-mean')
ax.legend(loc='lower right',frameon=False,fontsize=7)
fig.tight_layout()
fig.savefig(OUT/'FIG_S41_R05_WITHIN_FORMULA_DISPERSION.png',dpi=170,bbox_inches='tight')
plt.close(fig)

# Final invariants and source preservation.
AFTER={str(p.relative_to(R)):sha(p) for p in FROZEN}
assert BEFORE==AFTER, 'R05 attempted to change frozen research files'
chg=alt[abs(alt.geom_mean_log10-alt.median_log10)>1e-10]
chgdoi=alt[abs(alt.doi_balanced_geom_mean_log10-alt.median_log10)>1e-10]
repeat_ranges=rep.within_log10_range.to_numpy(float)
status={
 'audit_status':'PASS', 'analysis_category':'post-selection target-aggregation sensitivity, not new nested tuning',
 'record_count':len(source),'unique_target_count':len(alt),
 'repeated_composition_count':len(rep),'repeated_measurement_count':int(rep.n_measurements.sum()),
 'repeated_surplus_count':int((rep.n_measurements-1).sum()),
 'multi_publication_repeat_formulas':int(sum(rep.n_publications>1)),
 'mixed_component_label_repeat_formulas':int(sum(rep.n_component_labels>1)),
 'different_temperature_repeat_formulas':int(sum(rep.n_temperature_values>1)),
 'median_duplicate_fold_spread':float(np.median(rep.fold_max_to_min)),
 'max_duplicate_fold_spread':float(np.max(rep.fold_max_to_min)),
 'median_duplicate_log10_range':float(np.median(repeat_ranges)),
 'max_duplicate_log10_range':float(np.max(repeat_ranges)),
 'formula_with_max_dispersion':str(rep.loc[rep.within_log10_range.idxmax(),'composition_key']),
 'raw_geometric_mean_changed_targets':len(chg),
 'doi_balanced_log_mean_changed_targets':len(chgdoi),
 'max_abs_alternative_target_shift_log10':float(np.max(abs(alt.geom_mean_log10-alt.median_log10))),
 'max_abs_doi_balanced_target_shift_log10':float(np.max(abs(alt.doi_balanced_geom_mean_log10-alt.median_log10))),
 'frozen_primary_median_exactly_reproduced':True,
 'independent_nested_cv_performed':False,
 'new_fixed_parameter_grouped_refits_performed':True,
 'new_grouped_refits_do_not_replace_primary_nested_scores':True,
 'original_122_source_or_107_target_records_modified':False,
 'original_model_rankings_or_atomistics_modified':False,
 'frozen_input_sha256':BEFORE,
 'environment_versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,
   'scipy':scipy.__version__,'sklearn':sklearn.__version__,'xgboost':xgboost.__version__},
 'fixed_refit_summary':summary.to_dict(orient='records'),
 'source_caveat':'source DOI from frozen ledger used for grouping; R01 alternative attribution and component corrections remain separate',
}
(OUT/'R05_AUDIT_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print('\n=== R05 FIXED GROUPED REFIT SUMMARY ===')
print(summary[['scheme','target_definition','r2_mean','mae_mean']].to_string(index=False))
print('\n=== R05 STATUS ===')
print(json.dumps({k:v for k,v in status.items() if k in ['audit_status','repeated_composition_count','median_duplicate_fold_spread','max_duplicate_fold_spread','raw_geometric_mean_changed_targets','max_abs_alternative_target_shift_log10']},indent=2))
