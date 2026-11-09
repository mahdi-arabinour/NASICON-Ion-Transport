#!/usr/bin/env python3
"""R02: independently audit the accepted 122-measurement NASICON connected-group
validation without any model fitting or simulation.

Inputs: frozen canonical composition targets, nested-CV split summaries, and the
saved fixed-parameter out-of-fold (OOF) predictions. Reconstructs the source
chemistry/DOI graph, cross-checks published artifacts and reports component-
weighted metrics and score-only holdout sensitivities.

Run from the repository root:
    python transport/analysis/chemistry_group_checks/code/audit_connected_group_r02.py

No saved source data, model parameters, model predictions, results, or other
research outputs are modified. Only writes under transport/analysis/chemistry_group_checks/evidence and
transport/analysis/chemistry_group_checks/figures.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'transport/analysis/chemistry_group_checks/evidence'
FIG = ROOT / 'transport/analysis/chemistry_group_checks/figures'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SCHEME = 'chemistry_publication_connected'
SEED = 314159


def insist(condition, description):
    if not condition:
        raise AssertionError(description)


def digest(path):
    h = sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(2 ** 20)
            if not b: break
            h.update(b)
    return h.hexdigest()


def doi_list(value):
    if pd.isna(value): return set()
    return {token.strip().lower() for token in re.split(r'[;|,\s]+', str(value))
            if token.strip() and token.strip().lower() not in {'nan', 'none'}}


def graph_components(df):
    # Separately implemented union-find, checked against the retained modeling
    # implementation. Shared chemistry keys or DOI keys imply a single group.
    n = len(df)
    root = list(range(n))
    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    def merge(a, b):
        x, y = find(a), find(b)
        if x != y: root[x] = y
    seen = {}
    for i, row in df.reset_index(drop=True).iterrows():
        tokens = {'chem:' + str(row.chemistry_group)}
        tokens.update('doi:' + d for d in doi_list(row.primary_source_dois))
        for t in tokens:
            if t in seen: merge(i, seen[t])
            else: seen[t] = i
    # Component labels don't need numeric equality; same pairwise membership.
    roots = [find(i) for i in range(n)]
    return roots


def metric(y, p):
    return dict(r2=float(r2_score(y, p)), mae=float(mean_absolute_error(y, p)),
                rmse=float(np.sqrt(mean_squared_error(y, p))))


def summary(frame, keys, columns):
    return frame.groupby(keys, as_index=False).agg(**columns)


def main():
    src = {
      'targets': ROOT/'data/curated/analysis_dataset.csv',
      'fixed_oof': ROOT/'ml/results/grouped_validation/oof_predictions.csv',
      'nested_repeats': ROOT/'ml/results/nested_cv/model_benchmark_nested_repeats.csv',
      'split_folds': ROOT/'ml/results/nested_cv/group_split_folds.csv',
      'split_summary': ROOT/'ml/results/nested_cv/group_split_summary.csv',
      'previous_oof_summary': ROOT/'transport/analysis/group_and_transport_sensitivities/ML_FIXED_OOF_ROBUSTNESS_SUMMARY.csv',
      'previous_component_errors': ROOT/'transport/analysis/group_and_transport_sensitivities/ML_GROUP_ERRORS_BY_REPEAT.csv',
      'previous_group_balanced': ROOT/'transport/analysis/group_and_transport_sensitivities/ML_GROUP_BALANCED_MAE.csv',
      'previous_heldout': ROOT/'transport/analysis/group_and_transport_sensitivities/ML_LARGEST_GROUP_HELDOUT_REFIT.csv',
    }
    for name, p in src.items(): insist(p.is_file(), f'Missing frozen input: {name}: {p}')
    df = pd.read_csv(src['targets'])
    insist(len(df)==107 and df.composition_key.is_unique,'Exactly 107 unique targets')
    insist({'composition_key','primary_source_dois','chemistry_group','log10_sigma'}.issubset(df.columns), 'Target columns')
    sys.path.insert(0, str(ROOT/'ml/scripts'))
    from modeling import groups_for_scheme
    saved_groups = np.asarray(groups_for_scheme(df, SCHEME))
    independent = graph_components(df)
    for i in range(len(df)):
        for j in range(i+1,len(df)):
            insist((saved_groups[i]==saved_groups[j])==(independent[i]==independent[j]), f'Graph partition differs: {i},{j}')
    ids = pd.Series(saved_groups)
    counts = ids.value_counts().sort_values(ascending=False)
    largest = counts.index[0]
    insist(len(counts)==19 and counts.max()==55 and int((counts==1).sum())==11,'Accepted 19/55/11 component sizes')
    largest = int(largest)
    ytruth = dict(zip(df.composition_key, df.log10_sigma))
    indexed = df.assign(component=saved_groups, source_dois=df.primary_source_dois.fillna('').astype(str))
    component_rows = []
    for g,part in indexed.groupby('component', sort=True):
        pub=set().union(*[doi_list(x) for x in part.source_dois])
        component_rows.append(dict(component_id=int(g), n_targets=len(part),
                                   n_chemistry_groups=part.chemistry_group.nunique(),
                                   n_dois=len(pub), chemistry_groups=';'.join(sorted(part.chemistry_group.unique())),
                                   dois=';'.join(sorted(pub)), largest_component=bool(g==largest)))
    comp_meta=pd.DataFrame(component_rows)
    biggest=comp_meta[comp_meta.largest_component].iloc[0]
    insist(biggest.n_chemistry_groups==12 and biggest.n_dois==28,'55-target component has 12 families and 28 DOIs')
    members=indexed[['component','composition_key','chemistry_group','primary_source_dois','log10_sigma']].copy()
    members.columns=['component_id','composition_key','chemistry_group','primary_source_dois','log10_sigma']
    members.to_csv(OUT/'R02_COMPONENT_MEMBERS_107.csv',index=False)

    split = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    ref_fold=pd.read_csv(src['split_folds']).query('scheme == @SCHEME').copy()
    insist(len(ref_fold)==25,'Stored outer CV has 25 joint-connected folds')
    fold_rows=[]
    chem=df.chemistry_group.astype(str).to_numpy()
    dois=[doi_list(d) for d in df.primary_source_dois]
    for repeat in range(5):
        cv=GroupKFold(n_splits=5,shuffle=True,random_state=SEED+repeat)
        counts_in_test=np.zeros(len(df),dtype=int)
        for fold,(tr,te) in enumerate(cv.split(df,df.log10_sigma,saved_groups)):
            counts_in_test[te]+=1
            train_groups=set(saved_groups[tr]);test_groups=set(saved_groups[te])
            train_chem=set(chem[tr]);test_chem=set(chem[te])
            train_dois=set().union(*(dois[k] for k in tr))
            test_dois=set().union(*(dois[k] for k in te))
            insist(train_groups.isdisjoint(test_groups),'Cross-fold component leakage')
            insist(train_chem.isdisjoint(test_chem),'Cross-fold chemistry leakage')
            insist(train_dois.isdisjoint(test_dois),'Cross-fold DOI leakage')
            z=dict(scheme=SCHEME,repeat=repeat,fold=fold,training_targets=len(tr),held_out_targets=len(te),
                   training_groups=len(train_groups),held_out_groups=len(test_groups),
                   largest_held_out_group=int(pd.Series(saved_groups[te]).value_counts().max()),
                   contains_55_component=bool(largest in test_groups),
                   holdout_fraction=float(len(te)/len(df)),
                   shared_chemistry_count=len(train_chem & test_chem),shared_doi_count=len(train_dois & test_dois))
            frozen=ref_fold.query('repeat == @repeat and fold == @fold')
            insist(len(frozen)==1,'Missing source fold')
            for col in ['training_targets','held_out_targets','training_groups','held_out_groups','largest_held_out_group']:
                insist(int(frozen.iloc[0][col])==z[col],f'Frozen fold mismatch {repeat} {fold} {col}')
            fold_rows.append(z)
        insist(np.all(counts_in_test==1),f'Full OOF coverage repeat {repeat}')
    fold_frame=pd.DataFrame(fold_rows)
    insist(fold_frame.contains_55_component.sum()==5,'55-target component tested exactly once per repeat')
    fold_frame.to_csv(OUT/'R02_NESTED_OUTER_FOLD_LEAKAGE_AUDIT.csv',index=False)

    oof = pd.read_csv(src['fixed_oof'])
    oof = oof[(oof.scheme == SCHEME) & (oof.model == 'et_xgb_blend')].copy()
    insist(len(oof)==10*107,'Frozen fixed-model OOF has 10 repeats x 107 targets')
    insist(oof.repeat.nunique()==10 and set(oof.repeat)==set(range(10)), 'Fixed OOF repeat range')
    gmap=dict(zip(df.composition_key,saved_groups))
    oof['component_id']=oof.composition_key.map(gmap)
    insist(oof.component_id.notna().all(),'All predictions mapped to components')
    insist(np.allclose(oof.y_true,[ytruth[k] for k in oof.composition_key],rtol=0,atol=1e-12), 'Saved target labels unchanged')
    insist(oof.y_pred.notna().all(),'All saved predictions finite')
    per_repeat=[]; per_group=[]; leave_one=[]
    for repeat in range(10):
        x=oof[oof.repeat==repeat].copy()
        insist(len(x)==107 and x.composition_key.is_unique,f'OOF repeat {repeat} complete')
        cv=GroupKFold(n_splits=5,shuffle=True,random_state=SEED+repeat)
        baseline_map={}; fold_map={}; fold_train_map={}
        for fold,(tr,te) in enumerate(cv.split(df,df.log10_sigma,saved_groups)):
            insist(set(saved_groups[tr]).isdisjoint(set(saved_groups[te])), 'OOF group separation')
            train_mean=float(df.log10_sigma.iloc[tr].mean())
            for k in te:
                comp=df.composition_key.iloc[k]
                baseline_map[comp]=train_mean
                fold_map[comp]=fold
                fold_train_map[comp]=len(tr)
        x['baseline']=x.composition_key.map(baseline_map)
        x['fold']=x.composition_key.map(fold_map)
        x['train_n']=x.composition_key.map(fold_train_map)
        insist(x.baseline.notna().all(),'Baseline coverage')
        for label,mask in [('all_107',x.component_id>=0),('largest_55',x.component_id==largest),('other_52',x.component_id!=largest)]:
            z=x[mask]
            a=metric(z.y_true,z.y_pred)
            b=metric(z.y_true,z.baseline)
            per_repeat.append(dict(repeat=repeat,panel=label,n_targets=len(z),**a,
                                   baseline_r2=b['r2'],baseline_mae=b['mae'],baseline_rmse=b['rmse']))
        for gid, subgroup in x.groupby('component_id'):
            yt=subgroup.y_true.to_numpy();yp=subgroup.y_pred.to_numpy();bb=subgroup.baseline.to_numpy()
            per_group.append(dict(repeat=repeat,component_id=int(gid),n_targets=len(subgroup),
                                  mae=float(np.mean(np.abs(yt-yp))),baseline_mae=float(np.mean(np.abs(yt-bb))),
                                  rmse=float(np.sqrt(np.mean((yt-yp)**2))),
                                  signed_mean_residual=float(np.mean(yt-yp)),
                                  r2=float(r2_score(yt,yp)) if len(subgroup)>=2 else np.nan))
        for gid,sz in counts.items():
            remain=x[x.component_id != gid]
            a=metric(remain.y_true,remain.y_pred)
            leave_one.append(dict(repeat=repeat,removed_component_id=int(gid),removed_group_n=int(sz),
                                  remaining_n=len(remain),**a))
    repeats=pd.DataFrame(per_repeat)
    previous=pd.read_csv(src['previous_oof_summary']).query('scheme == @SCHEME')
    mapping={'all_107':'all','largest_55':'largest_group_only','other_52':'exclude_largest_group_score_only'}
    for tag,orig_tag in mapping.items():
        a=repeats[repeats.panel==tag];b=previous[previous.panel==orig_tag].iloc[0]
        insist(len(a)==10 and int(b.n_targets)==int(a.n_targets.iloc[0]),'Prior panel coverage')
        for col in ['r2','mae','rmse','baseline_r2','baseline_mae']:
            insist(np.isclose(a[col].mean(),b[col+'_mean'],rtol=1e-12,atol=1e-12),f'Baseline audit mismatch {tag},{col}')
    repeats.to_csv(OUT/'R02_FIXED_OOF_PANELS_BY_REPEAT.csv',index=False)
    groups=pd.DataFrame(per_group)
    prev_group=pd.read_csv(src['previous_component_errors'])
    prev_group=prev_group[prev_group.scheme==SCHEME]
    for _,row in groups.iterrows():
        q=prev_group[(prev_group['repeat']==row['repeat']) & (prev_group['group'].astype(str)==str(int(row['component_id'])))]
        insist(len(q)==1 and np.isclose(q.iloc[0].mae,row['mae'],rtol=1e-12,atol=1e-12),f'Frozen group score mismatch {row.to_dict()}, {q.to_dict(orient="records")}')
    groups.to_csv(OUT/'R02_COMPONENT_METRICS_BY_REPEAT.csv',index=False)
    macro = groups.groupby('repeat',as_index=False).agg(
        group_equal_mae=('mae','mean'),group_equal_baseline_mae=('baseline_mae','mean'),
        worst_component_mae=('mae','max'),best_component_mae=('mae','min'))
    assert len(macro)==10
    prior_bal=pd.read_csv(src['previous_group_balanced'])
    old_bal=float(prior_bal[prior_bal.scheme==SCHEME]['mean'].iloc[0])
    insist(np.isclose(macro.group_equal_mae.mean(),old_bal,atol=1e-12),'Group-balanced MAE crosscheck')
    macro.to_csv(OUT/'R02_GROUP_EQUAL_WEIGHTING_BY_REPEAT.csv',index=False)
    grouped_summary=groups.groupby('component_id',as_index=False).agg(n_targets=('n_targets','first'),
                mean_mae=('mae','mean'),sd_mae=('mae','std'),
                mean_baseline_mae=('baseline_mae','mean'),
                mean_bias=('signed_mean_residual','mean'),
                mean_r2_when_defined=('r2','mean'))
    grouped_summary['mae_improvement_vs_fold_train_mean']=grouped_summary.mean_baseline_mae - grouped_summary.mean_mae
    grouped_summary=grouped_summary.merge(comp_meta,on=['component_id','n_targets'],validate='1:1')
    grouped_summary.sort_values(['n_targets','component_id'],ascending=[False,True]).to_csv(OUT/'R02_COMPONENT_PERFORMANCE.csv',index=False)
    hold=pd.DataFrame(leave_one)
    hold.to_csv(OUT/'R02_LEAVE_ONE_COMPONENT_SCORE_ONLY.csv',index=False)
    loo=hold.groupby('removed_component_id',as_index=False).agg(
       removed_group_n=('removed_group_n','first'),remaining_n=('remaining_n','first'),
       mae_mean=('mae','mean'),r2_mean=('r2','mean'))
    loo.sort_values('removed_group_n',ascending=False).to_csv(OUT/'R02_LEAVE_ONE_COMPONENT_SUMMARY.csv',index=False)
    nested=pd.read_csv(src['nested_repeats']).query('scheme == @SCHEME and model == "et_xgb_blend_50_50"').copy()
    insist(len(nested)==5,'Nested selected model has 5 repeats')
    nested.to_csv(OUT/'R02_RETAINED_NESTED_CONNECTED_FIVE_REPEATS.csv',index=False)
    refit=pd.read_csv(src['previous_heldout']).query('scheme == @SCHEME').copy()
    insist(len(refit)==2,'Fixed-model largest-group refit availability')
    insist((refit.n_train==52).all() and (refit.n_test==55).all(),'Largest component refit counts')
    refit.to_csv(OUT/'R02_PREEXISTING_HELDOUT_REFIT_SEPARATE.csv',index=False)

    # Distinct validation scales: nested for primary result, fixed-OOF for
    # group diagnostics, previously performed refit for a post-hoc stress test.
    nested_r2=float(nested.r2.mean())
    nested_sd=float(nested.r2.std(ddof=1))
    stats={
      'baseline':'NASICON_122_R01_FINAL_INTEGRATED_VERIFIED_20261024.tar.gz',
      'scheme':SCHEME,'n_source_measurements':122,'n_targets':len(df),
      'n_connected_groups':len(counts),'singleton_groups':int((counts==1).sum()),
      'largest_group_id':largest,'largest_group_n':int(counts.iloc[0]),
      'largest_group_fraction':float(counts.iloc[0]/len(df)),
      'largest_group_n_chemistry_families':int(biggest.n_chemistry_groups),
      'largest_group_n_source_dois':int(biggest.n_dois),
      'five_repeat_nested':{'r2_mean':nested_r2,'r2_sd_over_repeats':nested_sd,
                            'mae_mean':float(nested.mae.mean()), 'n_repeats':len(nested)},
      'nested_fold_audit':{
         'n_folds':len(fold_frame),'test_min':int(fold_frame.held_out_targets.min()),
         'test_max':int(fold_frame.held_out_targets.max()),
         'train_min':int(fold_frame.training_targets.min()),
         'train_max':int(fold_frame.training_targets.max()),
         'folds_with_largest_component':int(fold_frame.contains_55_component.sum()),
         'chemistry_and_doi_overlap_count':int(fold_frame.shared_chemistry_count.sum()+fold_frame.shared_doi_count.sum())},
      'fixed_parameter_oof':{},
      'equal_weighted_group_mae':float(macro.group_equal_mae.mean()),
      'equal_weighted_group_mae_sd_over_10_repeats':float(macro.group_equal_mae.std(ddof=1)),
      'equal_weighted_baseline_mae':float(macro.group_equal_baseline_mae.mean()),
      'n_groups_better_than_training_mean_mae':int((grouped_summary.mae_improvement_vs_fold_train_mean>0).sum()),
      'n_groups_worse_than_training_mean_mae':int((grouped_summary.mae_improvement_vs_fold_train_mean<0).sum()),
      'posthoc_52_train_55_test_refit':{},
      'test_scope_note':'Nested 5-repeat group-level OOF predictions are not retained for joint-connected scheme. Fixed 10-repeat OOF group breakdown cannot be advertised as nested; post hoc 52/55 refit is not an untouched test.',
      'no_model_fitting_done':True,
      'no_original_research_files_modified':True,
      'input_sha256':{name:digest(path) for name,path in src.items()},
    }
    for tag,sub in repeats.groupby('panel'):
        stats['fixed_parameter_oof'][tag]={
            'n_targets':int(sub.n_targets.iloc[0]),'r2_mean':float(sub.r2.mean()),
            'r2_sd_over_repeats':float(sub.r2.std(ddof=1)),
            'mae_mean':float(sub.mae.mean()),'mae_sd_over_repeats':float(sub.mae.std(ddof=1)),
            'baseline_mae_mean':float(sub.baseline_mae.mean()),
            'min_r2_across_repeats':float(sub.r2.min()),'max_r2_across_repeats':float(sub.r2.max())}
    for _,row in refit.iterrows():
        stats['posthoc_52_train_55_test_refit'][row.model]={
           'r2':float(row.r2), 'mae':float(row.mae),'rmse':float(row.rmse)}

    # Four simple publication-useful graphics; no new analysis fit.
    counts_df=grouped_summary.sort_values('n_targets',ascending=True)
    fig,axs=plt.subplots(1,2,figsize=(11.5,6.3),layout='constrained')
    yy=np.arange(len(counts_df))
    axs[0].barh(yy, counts_df.n_targets)
    axs[0].set_yticks(yy,[f'C{v}' for v in counts_df.component_id])
    axs[0].set_title('Connected-component sizes (107 targets)')
    axs[0].set_xlabel('Targets in component')
    axs[1].scatter(counts_df.mean_mae,yy,label='Fixed OOF model MAE',marker='o')
    axs[1].scatter(counts_df.mean_baseline_mae,yy,label='Training-mean baseline',marker='x')
    axs[1].set_yticks(yy,[f'C{v}' for v in counts_df.component_id])
    axs[1].set_xlabel('Mean absolute log10-conductivity error')
    axs[1].set_title('Ten-repeat component-level errors')
    axs[1].legend(loc='lower right',fontsize=8)
    for a in axs:a.grid(axis='x',alpha=.18)
    fig.savefig(FIG/'R02_CONNECTED_COMPONENT_SIZES_AND_ERRORS.png',dpi=170)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for label in ['all_107','largest_55','other_52']:
        sub=repeats[repeats.panel==label].sort_values('repeat')
        axs[0].plot(sub.repeat,sub.mae,marker='o',label=label.replace('_',' '))
        axs[1].plot(sub.repeat,sub.r2,marker='o',label=label.replace('_',' '))
    axs[0].set_ylabel('Fixed-model out-of-fold MAE [log10 S/cm]')
    axs[1].set_ylabel('Fixed-model out-of-fold R2')
    for a in axs:
        a.set_xlabel('Resampling repeat (same 107 observations)')
        a.set_xticks(range(10));a.grid(alpha=.2)
    axs[0].legend(fontsize=8)
    fig.savefig(FIG/'R02_FIXED_OOF_PANEL_SENSITIVITY.png',dpi=170)
    plt.close(fig)

    (OUT/'R02_AUDIT_STATUS.json').write_text(json.dumps(stats,indent=2)+'\n')
    for key in ['nested_fold_audit','five_repeat_nested','fixed_parameter_oof','equal_weighted_group_mae','equal_weighted_baseline_mae','n_groups_better_than_training_mean_mae','n_groups_worse_than_training_mean_mae']:
        print(key,stats[key])
    print('R02_RECONSTRUCTION_STATUS=PASS')
    return stats


if __name__=='__main__':
    main()
