#!/usr/bin/env python3
"""Read-only science audit. Uses stored OOF predictions and stored MD curves.

No ML training, CHGNet, MD trajectory simulation, DFT, or remote access.
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'ml' / 'scripts'))
from modeling import SEED, groups_for_scheme

raw = pd.read_csv(ROOT / 'data/curated/analysis_dataset.csv')
assert len(raw) == 107 and raw.composition_key.is_unique
ref = pd.read_csv(ROOT / 'data/literature/source_references.csv')
assert len(ref) == 122
Y = raw.log10_sigma.to_numpy(float)
original_keys = raw.composition_key.to_numpy()

# 10 repeats x 3 grouped protocols, fixed-parameter diagnostic OOF fits.
oof = pd.read_csv(ROOT / 'ml/results/grouped_validation/oof_predictions.csv')
oof = oof[oof.model == 'et_xgb_blend'].copy()
assert len(oof) == 3 * 10 * 107
scheme_rows, group_rows, target_rows, groups_large = [], [], [], {}

for scheme in ['chemistry_grouped', 'publication_grouped', 'chemistry_publication_connected']:
    group_ids = groups_for_scheme(raw, scheme)
    group_map = dict(zip(original_keys, group_ids))
    group_sizes = pd.Series(group_ids).value_counts().sort_values(ascending=False)
    largest = group_sizes.index[0]
    groups_large[scheme] = (str(largest), int(group_sizes.iloc[0]))
    baseline_by_repeat = {}
    for repeat in range(10):
        split = GroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
        pbase = np.full(len(raw), np.nan)
        for tr, te in split.split(raw, Y, group_ids):
            assert set(group_ids[tr]).isdisjoint(set(group_ids[te]))
            pbase[te] = Y[tr].mean()
        baseline_by_repeat[repeat] = dict(zip(original_keys, pbase))

    scheme_predictions = oof[oof.scheme == scheme].copy()
    scheme_predictions['group'] = scheme_predictions.composition_key.map(group_map)
    assert not scheme_predictions['group'].isna().any()
    scheme_predictions['baseline'] = scheme_predictions.apply(
        lambda z: baseline_by_repeat[z['repeat']][z['composition_key']], axis=1
    )
    for repeat, g in scheme_predictions.groupby('repeat'):
        assert len(g) == 107 and g.composition_key.is_unique
        y, p, b = [g[c].to_numpy(float) for c in ('y_true', 'y_pred', 'baseline')]
        mask = (g.group != largest).to_numpy(bool)
        major = ~mask
        for name, submask in [('all', np.ones(len(g), bool)), ('largest_group_only', major), ('exclude_largest_group_score_only', mask)]:
            ys = y[submask]; ps = p[submask]; bs = b[submask]
            if len(ys) < 2: continue
            scheme_rows.append(dict(scheme=scheme, repeat=int(repeat), panel=name,
                                    n_targets=len(ys), r2=r2_score(ys, ps),
                                    mae=mean_absolute_error(ys, ps),
                                    rmse=np.sqrt(mean_squared_error(ys, ps)),
                                    baseline_r2=r2_score(ys, bs),
                                    baseline_mae=mean_absolute_error(ys, bs),
                                    baseline_rmse=np.sqrt(mean_squared_error(ys, bs))))
        for k, x in g.groupby('group'):
            yp=x.y_true.to_numpy(float); pp=x.y_pred.to_numpy(float)
            group_rows.append(dict(scheme=scheme, repeat=int(repeat), group=str(k),
                                   n=len(x), mae=float(np.mean(np.abs(yp-pp))),
                                   rmse=float(np.sqrt(np.mean((yp-pp)**2))),
                                   mean_residual=float(np.mean(yp-pp)),
                                   r2=(r2_score(yp, pp) if len(yp)>=2 else np.nan)))
    tg = scheme_predictions.groupby('composition_key', as_index=False).agg(y_true=('y_true','first'),
                     y_pred_mean=('y_pred','mean'), y_pred_sd=('y_pred','std'),
                     baseline_mean=('baseline','mean'), group=('group','first'))
    for _, z in tg.iterrows():
        target_rows.append(dict(scheme=scheme, composition_key=z.composition_key,
                                group=z.group, y_true=z.y_true, y_pred_mean=z.y_pred_mean,
                                y_pred_sd=z.y_pred_sd, residual=z.y_true-z.y_pred_mean,
                                abs_error=abs(z.y_true-z.y_pred_mean), baseline_mean=z.baseline_mean))

sch = pd.DataFrame(scheme_rows)
sch.to_csv(OUT/'ML_FIXED_OOF_GROUP_SENSITIVITY_BY_REPEAT.csv',index=False)
summary = sch.groupby(['scheme','panel'],as_index=False).agg(n_targets=('n_targets','first'),
    n_repeats=('repeat','nunique'),r2_mean=('r2','mean'),r2_sd=('r2','std'),
    mae_mean=('mae','mean'),rmse_mean=('rmse','mean'),
    baseline_r2_mean=('baseline_r2','mean'),baseline_mae_mean=('baseline_mae','mean'))
summary.to_csv(OUT/'ML_FIXED_OOF_ROBUSTNESS_SUMMARY.csv', index=False)
groups=pd.DataFrame(group_rows)
groups.to_csv(OUT/'ML_GROUP_ERRORS_BY_REPEAT.csv',index=False)
group_summary=groups.groupby(['scheme','group'],as_index=False).agg(n=('n','first'),
    mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),
    mean_residual=('mean_residual','mean'))
group_summary.to_csv(OUT/'ML_GROUP_ERRORS_SUMMARY.csv',index=False)
pd.DataFrame(target_rows).merge(raw[['composition_key','composition','chemistry_group','primary_source_dois','conductivity_components']],
           on='composition_key',how='left').to_csv(OUT/'ML_TARGET_ERRORS_107.csv',index=False)
# Distinct groups should be treated as the units for a group-balanced MAE.
groupbalanced=groups.groupby(['scheme','repeat']).mae.mean().groupby('scheme').agg(['mean','std'])
groupbalanced.to_csv(OUT/'ML_GROUP_BALANCED_MAE.csv')

# New, isolated local fixed-parameter stress test: refit after excluding the
# largest group completely. No hyperparameter selection or new MD simulations.
# This is DISTINCT from the OOF scoring-only exclusion above.
from modeling import FEATURES, model
new_heldout_rows=[]
new_heldout_predictions=[]
for scheme in ['chemistry_grouped','publication_grouped','chemistry_publication_connected']:
    ids=groups_for_scheme(raw,scheme)
    sizes=pd.Series(ids).value_counts()
    largest=sizes.index[0]
    testmask=(ids==largest)
    trainmask=~testmask
    Xtrain=raw.loc[trainmask] if set(FEATURES).issubset(raw.columns) else None
    # Feature pipeline uses deterministic nominal-composition descriptors.
    if Xtrain is None:
        from generate_features import add_features
        f=add_features(raw)
    else: f=raw
    Xtr=f.loc[trainmask,FEATURES]; Xte=f.loc[testmask,FEATURES]
    ytr=Y[trainmask]; yte=Y[testmask]
    et=model('extra_trees', SEED+1,200)
    xg=model('xgboost', SEED+2,200)
    et.fit(Xtr,ytr); xg.fit(Xtr,ytr)
    pred=0.5*(et.predict(Xte)+xg.predict(Xte))
    baseline=np.full(len(yte), ytr.mean())
    for label,predvec in [('fixed_ET_XGB',pred),('train_mean',baseline)]:
        new_heldout_rows.append(dict(scheme=scheme,held_out_group=str(largest),
            n_train=len(ytr),n_test=len(yte),model=label,
            r2=r2_score(yte,predvec),mae=mean_absolute_error(yte,predvec),
            rmse=np.sqrt(mean_squared_error(yte,predvec))))
    for key,y,pred_value in zip(original_keys[testmask],yte,pred):
        new_heldout_predictions.append(dict(scheme=scheme,composition_key=key,
                                           y_true=y,y_pred=pred_value,group=str(largest)))
pd.DataFrame(new_heldout_rows).to_csv(OUT/'ML_LARGEST_GROUP_HELDOUT_REFIT.csv',index=False)
pd.DataFrame(new_heldout_predictions).to_csv(OUT/'ML_LARGEST_GROUP_HELDOUT_PREDICTIONS.csv',index=False)

# Independently recompute Aug 15 TAMSD diffusion fit-window slopes from stored
# precomputed time-origin-averaged Na MSD data, NOT from inaccessible .traj data.
md = ROOT/'chgnet/md_multitemp'
expected = pd.read_csv(md/'processed/md_finalists_15_summary.csv')
fits=[]; run_rows=[]
win=[(2,6),(4,8),(6,10),(8,12),(10,14)]
for _, z in expected.iterrows():
    run_dir=md/'runs'/f'{z.structure_id}_{int(z.temperature_K)}K'
    if int(z.temperature_K)==800:
        if z.finalist_label=='F2':
            p=ROOT/'chgnet/md_800K/runs/pilot/ga_ord04_800K/analysis/na_tamsd.csv'
        else:
            p=ROOT/'chgnet/md_800K/runs/campaign'/f'{z.structure_id}_800K'/'analysis/na_tamsd.csv'
    else:
        p=run_dir/'analysis/na_tamsd.csv'
    assert p.is_file(),str(p)
    d=pd.read_csv(p)
    assert {'lag_ps','msd_A2'}.issubset(d.columns)
    assert d.lag_ps.is_monotonic_increasing
    window_vals=[]
    for lo,hi in win:
        s=d[(d.lag_ps>=lo-1e-8)&(d.lag_ps<=hi+1e-8)]
        assert len(s)>10,(p,lo,hi,len(s))
        slope,inter=np.polyfit(s.lag_ps,s.msd_A2,1)
        yhat=slope*s.lag_ps+inter
        r2=1-np.sum((s.msd_A2-yhat)**2)/np.sum((s.msd_A2-s.msd_A2.mean())**2)
        D=slope/6*1e-4
        assert D>0
        fits.append(dict(finalist=z.finalist_label,temperature_K=int(z.temperature_K),
            window=f'{lo}-{hi}',D_cm2_s=D,fit_R2=r2,n_lags=len(s)))
        window_vals.append(D)
    cv=float(np.std(window_vals)/np.mean(window_vals))
    stored=z.D_window_CV
    run_rows.append(dict(finalist=z.finalist_label, temperature_K=int(z.temperature_K),
                         D_reported_cm2_s=z.D_Na_cm2_s,mean_window_D_cm2_s=np.mean(window_vals),
                         window_CV_recomputed=cv,window_CV_reported=stored,
                         abs_cv_delta=abs(cv-stored)))
pd.DataFrame(fits).to_csv(OUT/'MD_AUGUST_TAMSD_RECOMPUTED_FIT_WINDOWS.csv',index=False)
aug_summary=pd.DataFrame(run_rows)
aug_summary.to_csv(OUT/'MD_AUGUST_TAMSD_CV_CHECK.csv',index=False)

# Recompute all 15 Arrhenius fits from existing 45-run D; no new MD.
combined=pd.read_csv(ROOT/'transport/results/replicate_md_45_run_combined.csv')
assert len(combined)==45
assert combined.groupby(['finalist','seed']).size().eq(3).all()
reported=pd.read_csv(ROOT/'transport/results/replicate_md_seed_level_arrhenius.csv')
kb=8.617333262145e-5
arr=[]
for (fin,seed), group in combined.groupby(['finalist','seed']):
    assert set(group.target_temperature_K) == {600.,800.,1000.}
    g=group.sort_values('target_temperature_K')
    temp=g.production_temperature_mean_K.to_numpy(float)
    diffusion=g.D_Na_cm2_s.to_numpy(float)
    assert (diffusion>0).all()
    x=1/temp; y=np.log(diffusion); a,b=np.polyfit(x,y,1)
    r2=1-np.sum((y-(a*x+b))**2)/np.sum((y-y.mean())**2)
    ea=-a*kb; valid=bool(ea>0 and r2>=.9)
    arr.append(dict(finalist=fin,seed=int(seed),Ea_eV=ea,arrhenius_R2=r2,
                    reportable=valid,temperature_monotonic_D=bool(np.all(np.diff(diffusion)>0))))
arr=pd.DataFrame(arr).sort_values(['finalist','seed'])
c=arr.merge(reported,on=['finalist','seed'],suffixes=('_calc','_reported'))
assert np.max(abs(c.Ea_eV_calc-c.Ea_eV_reported))<1e-10
assert np.max(abs(c.arrhenius_R2_calc-c.arrhenius_R2_reported))<1e-10
assert (c.reportable_calc==c.reportable_reported).all()
arr.to_csv(OUT/'MD_ARRHENIUS_45_SUMMARY_VERIFICATION.csv',index=False)

# Cross-fidelity finalists table: strict distinction DFT geometry vs CHGNet MD.
cond=pd.read_csv(ROOT/'transport/results/replicate_md_3seed_condition_stats.csv')
dft=pd.read_csv(ROOT/'dft/qe_evidence/finalist_dft_status.csv').rename(columns={'dft_finalist':'finalist'})
struct=pd.read_csv(ROOT/'validation/structural_strengthening/figure6_chgnet_dft_validation/Figure6_authoritative_source_metrics.csv')
eac=pd.read_csv(ROOT/'transport/results/replicate_md_meanD_arrhenius.csv')
d800=cond[cond.target_temperature_K==800].copy()
panel=dft.merge(d800[['finalist','n','D_mean_cm2_s','D_sd_cm2_s','D_between_seed_CV']],on='finalist',how='left')
panel=panel.merge(eac[['finalist','Ea_meanD_eV','arrhenius_R2_meanD']],on='finalist',how='left')
panel=panel.merge(arr.groupby('finalist',as_index=False).agg(accepted_seed_fits=('reportable','sum'),seeds=('seed','nunique'),D_temp_monotonic_seeds=('temperature_monotonic_D','sum')),on='finalist',how='left')
panel=panel.merge(struct,on='finalist',how='left')
panel['interpretation']='CHGNet-MD screening only; DFT geometry is not a conductivity validation'
panel.loc[panel.dft_status=='NOT_CONVERGED','interpretation']='CHGNet-MD screening only; no accepted DFT geometry'
panel.to_csv(OUT/'CHGNET_DFT_CROSS_FIDELITY_FINALISTS.csv',index=False)

# Explanatory immutable evidence calculation record.
status={
 'literature_measurements':len(ref),'composition_targets':len(raw),
 'group_counts':{sch:len(set(groups_for_scheme(raw,sch))) for sch in ['chemistry_grouped','publication_grouped','chemistry_publication_connected']},
 'largest_groups':groups_large,
 'fixed_oof_rows':len(oof),
 'august_msd_runs_reanalyzed_from_saved_tamsd':len(aug_summary),
 'all_45_run_summary_rows':len(combined),
 'accepted_seed_arrhenius_fits':int(arr.reportable.sum()),
 'nonmonotonic_seed_temperature_diffusivity':int((~arr.temperature_monotonic_D).sum()),
 'raw_traj_present':bool(list(ROOT.rglob('*.traj'))),
 'notice':'Raw trajectory frame reanalysis is NOT completed. Only 15 stored August TAMSD traces plus derived 45-run summaries are available.'
}
(OUT/'EVIDENCE_AUDIT_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print('SCIENCE_AUDIT_PASS')
print(json.dumps(status,indent=2))
print('\nGROUP VALIDATION\n',summary.to_string(index=False))
print('\nGROUP BALANCED MAE\n',groupbalanced.to_string())
print('\nHELDOUT REFIT\n',pd.DataFrame(new_heldout_rows).to_string(index=False))
print('\nAUG CV DELTA MAX:',aug_summary.abs_cv_delta.max())
print('\nCROSS FIDELITY\n',panel[['finalist','dft_status','D_mean_cm2_s','D_between_seed_CV','Ea_meanD_eV','accepted_seed_fits','seeds']].to_string(index=False))
