#!/usr/bin/env python3
"""Check whether exact prediction ties affect the reported screening ranks."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ml' / 'scripts'))
from generate_features import add_features
from modeling import FEATURES, SEED, XGB_PARAMS, model


train = add_features(pd.read_csv(ROOT / 'data/curated/analysis_dataset.csv'))
candidates = add_features(pd.read_csv(ROOT / 'screening/composition_space/candidate_universe.csv'))
reported = pd.read_csv(ROOT / 'screening/predictions/candidate_predictions.csv')
selected = pd.read_csv(ROOT / 'screening/selected_10/selected_candidates.csv')

X = train[FEATURES]
y = train.log10_sigma.to_numpy(float)
X_candidates = candidates[FEATURES]
reported = reported.set_index('candidate_id').loc[candidates.candidate_id].reset_index()
if not np.array_equal(reported.candidate_id.to_numpy(), candidates.candidate_id.to_numpy()):
    raise ValueError('Candidate order differs from the published score file')

predictions = {'et': [], 'xgb': [], 'preferred': []}
for run in range(10):
    seed = SEED + 37 * run
    et = model('extra_trees', seed, 200)
    xgb = XGBRegressor(random_state=seed + 10000, **XGB_PARAMS)
    et.fit(X, y)
    xgb.fit(X, y)
    p_et = et.predict(X_candidates)
    p_xgb = xgb.predict(X_candidates)
    predictions['et'].append(p_et)
    predictions['xgb'].append(p_xgb)
    predictions['preferred'].append(0.5 * (p_et + p_xgb))

summary = {}
per_seed = []
tie_medians = {}
for name, results in predictions.items():
    matrix = np.stack(results)
    expected = reported[f'{name}_pred_mean'].to_numpy(float)
    score_error = float(np.max(np.abs(matrix.mean(axis=0) - expected)))
    if score_error > 1e-6:
        raise ValueError(f'{name} recomputed scores do not match the release: {score_error}')

    # Rebuild the original ordinal ranks, then use average ranks for exact ties.
    ordinal = np.argsort(np.argsort(-matrix, axis=1), axis=1) + 1
    midpoint = rankdata(-matrix, method='average', axis=1)
    ordinal_median = np.median(ordinal, axis=0)
    midpoint_median = np.median(midpoint, axis=0)
    rank_error = float(np.max(np.abs(
        ordinal_median - reported[f'{name}_rank_median'].to_numpy(float)
    )))
    if rank_error > 1e-8:
        raise ValueError(f'{name} historical ranks did not reproduce: {rank_error}')

    tie_medians[name] = midpoint_median
    changes = midpoint_median - ordinal_median
    for run, row in enumerate(matrix):
        values, counts = np.unique(row, return_counts=True)
        per_seed.append({
            'model': name,
            'seed': SEED + 37 * run,
            'unique_scores': len(values),
            'tied_entries': int(np.sum(counts[counts > 1])),
            'tie_groups': int(np.count_nonzero(counts > 1)),
            'largest_tie_group': int(max(counts)),
        })
    summary[name] = {
        'max_prediction_reconstruction_error': score_error,
        'n_candidates_with_changed_median_rank': int(np.count_nonzero(changes)),
        'largest_absolute_median_rank_change': float(np.max(np.abs(changes))),
        'min_distinct_scores_per_seed': int(min(np.unique(row).size for row in matrix)),
        'max_distinct_scores_per_seed': int(max(np.unique(row).size for row in matrix)),
    }

unseen = ~candidates.in_122_training_data.astype(bool)
old = reported.loc[unseen].sort_values(
    ['preferred_rank_median', 'preferred_pred_mean'], ascending=[True, False], kind='stable'
)
new = reported.loc[unseen, ['candidate_id', 'composition', 'preferred_pred_mean']].copy()
new['tie_aware_preferred_rank_median'] = tie_medians['preferred'][unseen.to_numpy()]
new = new.sort_values(
    ['tie_aware_preferred_rank_median', 'preferred_pred_mean'],
    ascending=[True, False], kind='stable'
)
for cutoff in (10, 50, 100):
    first = set(old.head(cutoff).candidate_id)
    second = set(new.head(cutoff).candidate_id)
    summary[f'primary_ensemble_top{cutoff}'] = {
        'membership_unchanged': first == second,
        'removed_ids': sorted(first - second),
        'added_ids': sorted(second - first),
    }

idx = {cid: i for i, cid in enumerate(candidates.candidate_id)}
selected_rows = []
for candidate_id in selected.candidate_id:
    i = idx[candidate_id]
    row = {'candidate_id': candidate_id, 'composition': candidates.iloc[i].composition}
    for name in ('et', 'xgb', 'preferred'):
        row[f'{name}_original_median_rank'] = float(reported.iloc[i][f'{name}_rank_median'])
        row[f'{name}_tie_aware_median_rank'] = float(tie_medians[name][i])
    selected_rows.append(row)
summary['investigated_candidates'] = {
    'number': len(selected_rows),
    'primary_median_ranks_unchanged': all(
        x['preferred_original_median_rank'] == x['preferred_tie_aware_median_rank']
        for x in selected_rows
    ),
    'original_top50_members': int(sum(x in set(old.head(50).candidate_id) for x in selected.candidate_id)),
    'tie_aware_top50_members': int(sum(x in set(new.head(50).candidate_id) for x in selected.candidate_id)),
}
summary['scope'] = (
    'Fixed-model refit and exact-score tie sensitivity; historical screening and '
    'atomistic selections remain unchanged. Average ranks share a position for exact ties.'
)

out = ROOT / 'ml/results/model_comparison'
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(per_seed).to_csv(out / 'rank_tie_audit_by_seed.csv', index=False)
pd.DataFrame(selected_rows).to_csv(out / 'rank_tie_audit_selected_candidates.csv', index=False)
(out / 'rank_tie_audit_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('RANK_TIE_AUDIT: PASS')
print('ENSEMBLE_TOP50_UNCHANGED:', summary['primary_ensemble_top50']['membership_unchanged'])
print('SELECTED_ENSEMBLE_RANKS_UNCHANGED:', summary['investigated_candidates']['primary_median_ranks_unchanged'])
