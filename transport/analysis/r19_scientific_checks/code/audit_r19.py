#!/usr/bin/env python3
"""R19: verify repeat-level nested grouped uncertainty without model training."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[4]; HERE=ROOT/'transport/analysis/r19_scientific_checks'
OUT=HERE/'evidence';FIG=HERE/'figures'
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
SRC={
'nested':ROOT/'ml/results/nested_cv/model_benchmark_nested_repeats.csv',
'folds':ROOT/'ml/results/nested_cv/group_split_folds.csv',
'groups':ROOT/'ml/results/nested_cv/group_split_summary.csv',
'published':ROOT/'ml/results/primary_grouped_metrics.csv',
'r02_nested':ROOT/'transport/analysis/chemistry_group_checks/evidence/R02_RETAINED_NESTED_CONNECTED_FIVE_REPEATS.csv',
'r02_oof_equal':ROOT/'transport/analysis/chemistry_group_checks/evidence/R02_GROUP_EQUAL_WEIGHTING_BY_REPEAT.csv',
'r02x_loco':ROOT/'transport/analysis/connected_component_checks/evidence/R02X_LOCO_COMPONENT_METRICS.csv'
}
for key,path in SRC.items():assert path.is_file(),(key,str(path))
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
d=pd.read_csv(SRC['nested']);f=pd.read_csv(SRC['folds']);g=pd.read_csv(SRC['groups']);pub=pd.read_csv(SRC['published'])
schemes=['chemistry_grouped','publication_grouped','chemistry_publication_connected']
p=d[d.model=='et_xgb_blend_50_50'].copy()
assert len(d)==45 and len(p)==15 and len(f)==75
assert not d[['scheme','repeat','model']].duplicated().any()
assert not f[['scheme','repeat','fold']].duplicated().any()
for k,ff in f.groupby(['scheme','repeat']):
 assert len(ff)==5 and set(ff.fold)==set(range(5))
 assert ff.held_out_targets.sum()==107 and ((ff.training_targets+ff.held_out_targets)==107).all()
 assert (ff.training_groups>0).all() and (ff.held_out_groups>0).all()
fold=f.groupby(['scheme','repeat'],as_index=False).agg(heldout_min=('held_out_targets','min'),heldout_max=('held_out_targets','max'),training_min=('training_targets','min'),training_max=('training_targets','max'))
p=p.merge(fold,on=['scheme','repeat'],validate='one_to_one').merge(g[['scheme','n_groups','largest_group_targets','singleton_groups']],on='scheme',validate='many_to_one').sort_values(['scheme','repeat']).reset_index(drop=True)
p.to_csv(OUT/'R19_PRIMARY_FIVE_REPEAT_METRICS_AND_FOLD_SIZES.csv',index=False,float_format='%.15g')
rows=[]
for scheme in schemes:
 dd=p[p.scheme==scheme];assert len(dd)==5 and set(dd.repeat)==set(range(5))
 v=dd.r2.to_numpy(float); pp=pub[pub.scheme==scheme].iloc[0]
 assert abs(np.mean(v)-pp.r2_mean)<1e-12
 assert abs(np.std(v,ddof=1)-pp.r2_sd)<1e-12
 assert abs(dd.mae.mean()-pp.mae_mean)<1e-12
 assert abs(dd.rmse.mean()-pp.rmse_mean)<1e-12
 rows.append(dict(scheme=scheme,n_targets=107,n_repeats=5,folds_per_repeat=5,n_groups=int(dd.n_groups.iloc[0]),largest_group_n=int(dd.largest_group_targets.iloc[0]),singletons=int(dd.singleton_groups.iloc[0]),r2_mean=float(np.mean(v)),r2_sample_sd=float(np.std(v,ddof=1)),r2_median=float(np.median(v)),r2_min=float(v.min()),r2_max=float(v.max()),worst_repeat=int(dd.loc[dd.r2.idxmin(),'repeat']),mae_mean=float(dd.mae.mean()),mae_sample_sd=float(dd.mae.std(ddof=1)),mae_min=float(dd.mae.min()),mae_max=float(dd.mae.max()),min_heldout_fold_n=int(dd.heldout_min.min()),max_heldout_fold_n=int(dd.heldout_max.max()),min_train_fold_n=int(dd.training_min.min()),max_train_fold_n=int(dd.training_max.max())))
s=pd.DataFrame(rows)
s.to_csv(OUT/'R19_PRIMARY_REPEAT_SD_RANGE_3_SCHEMES.csv',index=False,float_format='%.15g')
r2=pd.read_csv(SRC['r02_nested']).sort_values('repeat').reset_index(drop=True)
sub=p[p.scheme=='chemistry_publication_connected'].sort_values('repeat').reset_index(drop=True)
for col in ['r2','mae','rmse','spearman']:assert np.max(np.abs(r2[col]-sub[col]))<1e-12
fix=pd.read_csv(SRC['r02_oof_equal']);loco=pd.read_csv(SRC['r02x_loco'])
assert len(fix)==10 and fix.repeat.nunique()==10
assert len(loco)==19 and loco.n_targets.sum()==107 and (loco.n_targets==1).sum()==11
assert (loco.baseline_minus_model_mae>0).sum()==11 and (loco.baseline_minus_model_mae<0).sum()==8
context={'fixed_oof_group_equal_mae_mean':float(fix.group_equal_mae.mean()),'fixed_oof_group_equal_baseline_mae_mean':float(fix.group_equal_baseline_mae.mean()),'fixed_oof_n_repeats':10,'loco_group_equal_mae':float(loco.model_mae.mean()),'loco_group_equal_baseline_mae':float(loco.baseline_mae.mean()),'loco_components':19,'singletons':11,'model_better_components':11,'model_worse_components':8,'warning':'These fixed-model OOF and LOCO diagnostics use distinct protocols and are NOT independent uncertainty intervals for the five-repeat nested estimates.'}
(OUT/'R19_SEPARATE_GROUP_WEIGHTING_CONTEXT.json').write_text(json.dumps(context,indent=2)+'\n')
# All original repeat scores visible. Colored lines indicate descriptive min-max, not CIs.
labels=['Chemistry (40 groups)','Publication (34 groups)','Connected (19 groups)']
fig,ax=plt.subplots(figsize=(8.5,4.1))
for i,key in enumerate(schemes):
 dd=p[p.scheme==key].sort_values('repeat');v=dd.r2.to_numpy()
 ax.plot([v.min(),v.max()],[i,i],lw=2.6,alpha=.7,zorder=1)
 ax.scatter(v,[i]*5,s=66,zorder=2,edgecolors='white',linewidths=.6)
 ax.scatter([v.mean()],[i],s=100,marker='D',facecolors='white',edgecolors='#202020',linewidths=1.2,zorder=3)
 if key=='publication_grouped':
  x=dd[dd.repeat==3].iloc[0].r2
  ax.annotate('Repeat 3: R² = 0.102',(x,i),xytext=(x+.07,i-.30),arrowprops=dict(arrowstyle='-',lw=.8),fontsize=9)
ax.set_yticks(range(3),labels);ax.set_xlim(.04,.74);ax.set_ylim(2.6,-.65)
ax.set_xlabel('R² for 107 held-out composition predictions per nested repeat')
ax.grid(axis='x',alpha=.2)
fig.text(.04,.02,'Circles = five repeated partition evaluations; white diamond = repeat mean; line = observed range. Not confidence intervals.',fontsize=8.5)
fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(FIG/'FIG_S43_R19_NESTED_REPEAT_DISPERSION.png',dpi=200);plt.close(fig)
status={'status':'PASS','source_sha256':{n:sha(x) for n,x in SRC.items()},'nested_metrics_rows':len(d),'blend_repeat_rows':len(p),'n_distinct_compositions':107,'n_repeat_by_scheme':5,'n_folds_per_repeat':5,'published_means_sd_exactly_reproduced':True,'r02_connected_nested_matches':True,'publication_repeat3_r2':float(p[(p.scheme=='publication_grouped')&(p.repeat==3)].iloc[0].r2),'connected_max_heldout_fold_n':int(s[s.scheme=='chemistry_publication_connected'].iloc[0].max_heldout_fold_n),'model_fits_executed':0,'scientific_simulations_executed':0,'interpretation':'Sample SD across five overlapping repeated partitions of same 107 formulas is descriptive, NOT a confidence interval or external-validation uncertainty; fixed-model 10 repeats and LOCO are separate analyses.'}
(OUT/'R19_AUDIT_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(s[['scheme','r2_mean','r2_sample_sd','r2_min','r2_max','mae_mean','mae_sample_sd','min_heldout_fold_n','max_heldout_fold_n']].to_string(index=False))
print('R19 AUDIT: PASS; 107 targets x 5 repeats x 3 protocols; no fitting')
