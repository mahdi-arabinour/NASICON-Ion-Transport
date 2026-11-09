#!/usr/bin/env python3
"""Synchronize every candidate-facing table to the active 122-record ML scores.

The ten atomistic material IDs and their original chemical comparison purposes
are retained.  The model supplies quantitative scores; it does not supply a
unique automatic 10-from-50 chemical-diversity optimizer.  No MD/DFT artifacts
are modified.
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PRED = ROOT / 'screening/predictions/candidate_predictions.csv'
SEL = ROOT / 'screening/selected_10/selected_candidates.csv'
REVIEW = ROOT / 'screening/selected_10/evidence/candidate_review.csv'
NOVELTY = ROOT / 'screening/selected_10/novelty/CANDIDATE_NOVELTY_MATRIX.csv'
OUT = ROOT / 'screening/selected_10'
DFT_SOURCE = ROOT / 'dft/qe_evidence/finalist_dft_status.csv'

pred = pd.read_csv(PRED)
assert len(pred) == 38325 and pred.candidate_id.nunique() == 38325
assert int(pred.in_122_training_data.sum()) == 34
eligible = pred.loc[~pred.in_122_training_data].copy()
assert len(eligible) == 38291
assert pred.composition_key.nunique() == 38325
selected = pd.read_csv(SEL)
assert len(selected) == 10 and selected.candidate_id.nunique() == 10
assert selected.candidate_id.isin(pred.candidate_id).all()
# Read-only, recorded DFT outcomes: F4 was attempted but did not converge;
# the other five materials were never submitted to the DFT stage.
dft = pd.read_csv(DFT_SOURCE).fillna('')
assert len(dft) == 5 and dft.dft_finalist.is_unique and dft.candidate_id.is_unique
assert set(dft.dft_finalist)=={'F1','F2','F3','F4','F5'}
assert set(dft.dft_status)=={'CONVERGED','NOT_CONVERGED'}
assert (dft.dft_status=='CONVERGED').sum()==4
assert set(dft.candidate_id).issubset(set(selected.candidate_id))
for r in dft.itertuples(index=False):
    if r.dft_status == 'CONVERGED':
        assert (ROOT / r.accepted_dft_structure).is_file()
    else:
        assert r.accepted_dft_structure == ''
dft_ix=dft.set_index('candidate_id')
def add_dft_status(frame):
    frame['dft_finalist'] = frame.candidate_id.map(dft_ix.dft_finalist).fillna('')
    frame['dft_status'] = frame.candidate_id.map(dft_ix.dft_status).fillna('NOT_ATTEMPTED')
    frame['dft_attempted'] = frame.dft_status != 'NOT_ATTEMPTED'
    return frame

# Membership is defined by ACTUAL position after sorting, not by a rank <= 50
# shortcut that can misclassify ties at the cutoff.
top_et = eligible.sort_values(['et_rank_median', 'et_pred_mean'], ascending=[True, False]).head(50).copy()
top_blend = eligible.sort_values(['preferred_rank_median', 'preferred_pred_mean'], ascending=[True, False]).head(50).copy()
selected_ids = set(selected.candidate_id)
top_et['investigated_chgnet'] = top_et.candidate_id.isin(selected_ids)
assert int(top_et.investigated_chgnet.sum()) == 10
top_et.insert(0,'discovery_position', range(1,len(top_et)+1))
columns_top = ['discovery_position','candidate_id', 'composition', 'et_rank_median', 'et_pred_mean',
               'preferred_rank_median', 'ad_status', 'investigated_chgnet']
# The ensemble is primary for prediction: it had the highest repeated grouped
# R2 across the chemistry, DOI and connected evaluation schemes. ExtraTrees is
# preserved as a clearly labeled sensitivity comparison, not as a replacement.
top_blend.insert(0,'discovery_position', range(1, len(top_blend)+1))
columns_blend = ['discovery_position','candidate_id','composition','preferred_rank_median',
                 'preferred_pred_mean','et_rank_median','ad_status','investigated_chgnet']
top_blend['investigated_chgnet'] = top_blend.candidate_id.isin(selected_ids)
top_blend[columns_blend].to_csv(OUT/'top50_comparison.csv', index=False)
top_et[columns_top].to_csv(OUT/'top50_extratrees_comparison.csv', index=False)
top100_blend=eligible.sort_values(['preferred_rank_median','preferred_pred_mean'],
                                   ascending=[True, False]).head(100).copy()
top100_blend.insert(0,'discovery_position',range(1,len(top100_blend)+1))
top100_blend['investigated_chgnet']=top100_blend.candidate_id.isin(selected_ids)
top100_blend[columns_blend].to_csv(OUT/'top100_ensemble_comparison.csv',index=False)
et_ids = set(top_et.candidate_id)
blend_ids = set(top_blend.candidate_id)
blend100_ids=set(top100_blend.candidate_id)
assert len(selected_ids & blend_ids)==9
assert selected_ids.issubset(blend100_ids)
# Explicit unique discovery-pool positions; the full-grid median ranks differ
# numerically due to ties, averaging across seeds and excluded training overlaps.
ensemble_order=eligible.sort_values(['preferred_rank_median','preferred_pred_mean'],ascending=[True,False])
et_order=eligible.sort_values(['et_rank_median','et_pred_mean'],ascending=[True,False])
ensemble_position={cid:i for i,cid in enumerate(ensemble_order.candidate_id,1)}
et_position={cid:i for i,cid in enumerate(et_order.candidate_id,1)}
comparison=selected[['shortlist_priority','candidate_id','composition']].copy()
comparison['ensemble_discovery_position']=comparison.candidate_id.map(ensemble_position).astype(int)
comparison['ensemble_full_grid_median_rank']=comparison.candidate_id.map(pred.set_index('candidate_id').preferred_rank_median)
comparison['in_ensemble_top50']=comparison.candidate_id.isin(blend_ids)
comparison['in_ensemble_top100']=comparison.candidate_id.isin(blend100_ids)
comparison['et_discovery_position']=comparison.candidate_id.map(et_position).astype(int)
comparison['et_full_grid_median_rank']=comparison.candidate_id.map(pred.set_index('candidate_id').et_rank_median)
comparison['in_et_top50']=comparison.candidate_id.isin(set(top_et.candidate_id))
comparison['ad_status']=comparison.candidate_id.map(pred.set_index('candidate_id').ad_status)
comparison = add_dft_status(comparison)
comparison.to_csv(OUT/'selected_10_rank_comparison.csv', index=False)


# Quantities that are calculated from the 122 model must always be overwritten
# from candidate_predictions.csv. Never overwrite qualitative review judgments
# or frozen atomic-structure selections with ML predictions.
pred_ix = pred.set_index('candidate_id', verify_integrity=True)
update = {
    'et_pred_mean': 'et_pred_mean',
    'et_rank_median': 'et_rank_median',
    'ad_status': 'ad_status',
    'preferred_pred_mean': 'preferred_pred_mean',
    'preferred_rank_median': 'preferred_rank_median',
    'xgb_rank_median': 'xgb_rank_median',
    'model_rank_disagreement': 'model_rank_disagreement',
}

def sync_table(frame):
    missing = set(frame.candidate_id) - set(pred_ix.index)
    assert not missing, f'Unknown ML candidate IDs: {sorted(missing)}'
    for col, prediction_col in update.items():
        if col in frame.columns:
            frame[col] = frame.candidate_id.map(pred_ix[prediction_col])
    if 'et_rank_range' in frame.columns:
        lo = frame.candidate_id.map(pred_ix.et_rank_min).astype(int)
        hi = frame.candidate_id.map(pred_ix.et_rank_max).astype(int)
        frame['et_rank_range'] = lo.astype(str) + '-' + hi.astype(str)
    return frame

selected = add_dft_status(sync_table(selected))
selected.to_csv(SEL, index=False)

# The existing review includes another ten HOLD / DEPRIORITIZE cases. They are
# genuine members of the model universe and must not remain unscored.
if REVIEW.exists():
    review20 = sync_table(pd.read_csv(REVIEW))
    assert len(review20) == 20 and review20.candidate_id.nunique() == 20
    for c in ('et_rank_median', 'preferred_rank_median'):
        assert review20[c].notna().all()
    review20.to_csv(REVIEW, index=False)

if NOVELTY.exists():
    novelty = pd.read_csv(NOVELTY)
    assert novelty.candidate_id.isin(pred_ix.index).all()
    if 'et_rank_median' in novelty.columns:
        novelty['et_rank_median'] = novelty.candidate_id.map(pred_ix.et_rank_median)
        novelty.to_csv(NOVELTY, index=False)

score_columns = [
    'candidate_id', 'et_pred_mean', 'et_pred_sd', 'et_rank_median', 'et_rank_min', 'et_rank_max',
    'xgb_pred_mean', 'xgb_pred_sd', 'xgb_rank_median', 'xgb_rank_min', 'xgb_rank_max',
    'preferred_pred_mean', 'preferred_pred_sd', 'preferred_rank_median',
    'preferred_rank_min', 'preferred_rank_max', 'model_rank_disagreement',
    'ad_status', 'nn1_zdist', 'nn5_mean_zdist', 'features_outside_training_range',
]
source_cols = ['candidate_id'] + [c for c in selected.columns if c not in score_columns]
review = selected[source_cols].merge(pred[score_columns], on='candidate_id', validate='one_to_one')
review['et_rank_percentile'] = 100 * review.et_rank_median / len(pred)
review['preferred_rank_percentile'] = 100 * review.preferred_rank_median / len(pred)
review['retained_in_top50_et'] = review.candidate_id.isin(et_ids)
review['retained_in_top50_blend'] = review.candidate_id.isin(blend_ids)
assert review.retained_in_top50_et.all()

publish_columns = [
    'shortlist_priority', 'candidate_id', 'composition',
    'preferred_pred_mean', 'preferred_rank_median',
    'et_pred_mean', 'et_rank_median', 'xgb_rank_median',
    'model_rank_disagreement', 'ad_status', 'nn1_zdist',
    'retained_in_top50_blend', 'dft_finalist', 'dft_status',
]
review[publish_columns].to_csv(OUT / 'selected_candidates_scored.csv', index=False)

roles = {
  1: 'Dilute Ga3+ in Zr host: matched Ga/In comparison',
  2: 'Dilute In3+ in the same Zr/Si/P/Na host: matched Ga/In comparison',
  3: 'Ca2+ at 0.10 in Zr: concentration comparison with 0.05 Ca',
  4: 'Zn2+ in Hf; the Zr-containing Zn example has different loading and is not a matched host control',
  5: 'Y3+ substitution in Zr: trivalent reference chemistry, not an Sr-matched control',
  6: 'Ca2+ at 0.05 in Zr: concentration comparison with 0.10 Ca',
  7: 'Sr2+ in Zr: separate alkaline-earth reference chemistry',
  8: 'Ca2+ at 0.05 in Hf: Zr/Hf framework contrast',
  9: 'Ca2+ at 0.10 in Hf: two-factor Ca-loading / host contrast',
 10: 'Zn2+ in Zr; Hf-bearing example has different Zn loading and Na compensation',
}
rows = review.sort_values('shortlist_priority')
md = [
    '# 122-measurement NASICON screening: top-100 analysis region and CHGNet chemistry panel',
    '',
    '## Screening inputs and top-100 analysis-pool definition',
    '',
    '122 literature conductivity measurements yield 107 targets and ten features. Ten-seed ExtraTrees and XGBoost models score all 38,325 nominal formulas. Of these, 34 match a training target, leaving 38,291 discovery-eligible formulas. The equal-weight ensemble performs best on the three reported repeated grouped-validation schemes and is the primary ranking. Sort unseen candidates by ten-seed full-grid median *ensemble* rank, breaking ties by higher ensemble mean log10 conductivity, to obtain the primary `top100_ensemble_comparison.csv`. The first 50 are a nested output in `top50_comparison.csv`; `top50_extratrees_comparison.csv` documents model-choice sensitivity. All ranks refer to the complete 38,325-formula universe.',
    '',
    'The documented design grid contains 41,625 nominal combinations and retains all 38,325 distinct formulas after charge neutrality and the sodium range restriction. There are no additional unexplained omissions. See `../composition_space/ENUMERATION.md`.',
    '',
    '## Ten CHGNet-investigated compositions and primary-model ranking',
    '',
    'All ten investigated compositions occur in the primary ensemble top 100 and nine in its first 50. The remaining Ca0.10/Hf member is ensemble discovery-pool position 72 (full-grid median rank 74.5); it is retained for the Ca-loading and host-chemistry comparisons, not misdescribed as primary top-50. All ten appear in the separate ExtraTrees top 50, lie inside the descriptor applicability domain, and can be represented with exact 20-formula-unit occupations. The panel contains matched dilute Ga/In, a four-case Ca dose-by-Zr/Hf framework comparison, Y and Sr references, and two nonmatched Zn chemistry examples. There is no uniquely specified optimization algorithm that selects these ten; model rankings are not dated prospective evidence.',
    '',
    '| ID | Formula | ET median rank | Equal-weight blend rank | AD | Comparison role | DFT finalist | DFT status |',
    '|---:|---|---:|---:|---|---|---|---|',
]
for row in rows.itertuples():
    pr=int(row.shortlist_priority)
    md.append(f'| {pr} | `{row.composition}` | {row.et_rank_median:g} | {row.preferred_rank_median:g} | {row.ad_status} | {roles[pr]} | {row.dft_finalist or chr(45)} | {row.dft_status} |')
md += [
    '',
    '## Model-based checks',
    '',
    f'- Ten studied materials in the primary ensemble top 50: **{int(rows.retained_in_top50_blend.sum())}/10**.',
    f'- In the primary ensemble top 100: **{len(blend100_ids & selected_ids)}/10**.',
    f'- In the secondary ExtraTrees top 50: **{int(rows.retained_in_top50_et.sum())}/10**.',
    f'- In the actual ExtraTrees top ten: **{len(selected_ids & set(top_et.head(10).candidate_id))}/10**.',
    f'- Inside the present descriptor applicability domain: **{int((rows.ad_status=="inside").sum())}/10**.',
    '',
    'The formula ranked first under ExtraTrees contains Al; it was not investigated atomistically. The Al formula also appears in the primary ensemble top50 but is not its leading row. Top rank alone does not optimize mechanistic contrast. ML scores do not establish experimental transport performance or phase stability.',
    '',
    '**Reporting boundary:** this is a present-model evaluation of the ten materials with completed physical calculations; it does not imply that a unique numerical algorithm selected exactly these ten compositions. Retained CHGNet, MD and DFT outputs are not modified.',
]
(OUT / 'SELECTION_RATIONALE.md').write_text('\n'.join(md)+'\n', encoding='utf-8')

summary = {
    'data_measurements': 122, 'data_targets': 107, 'features': 10,
    'candidate_universe': 38325, 'discovery_eligible_unseen': 38291, 'already_measured_grid_compositions': 34, 'top100_pool_size': 100, 'top50_pool_size': 50,
    'selected_candidate_count': 10,
    'et_selected_top50': int(rows.retained_in_top50_et.sum()),
    'primary_model': 'et_xgb_blend_50_50',
    'primary_selected_top50': int(rows.retained_in_top50_blend.sum()),
    'primary_selected_top100': int(len(blend100_ids & selected_ids)),
    'blend_selected_top50': int(rows.retained_in_top50_blend.sum()),
    'selected_current_et_top10': len(selected_ids & set(top_et.head(10).candidate_id)),
    'selected_inside_ad122': int((rows.ad_status=='inside').sum()),
    'dft_attempted': int(rows.dft_attempted.sum()),
    'dft_converged': int((rows.dft_status=='CONVERGED').sum()),
    'dft_not_converged': int((rows.dft_status=='NOT_CONVERGED').sum()),
    'excluded_chgnet_rerun': True,
    'selection_interpretation': 'Primary ensemble top100 includes all ten studied chemistries; the first 50 includes nine. The independent ExtraTrees top50 includes all ten. Compositionally matched and nonmatched chemistry examples do not imply a prospectively recorded ten-member optimizer.',
}
(OUT / 'scoring_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary, indent=2))
print('CANDIDATE_REVIEW_ROWS_REFRESHED=', len(review20) if REVIEW.exists() else 0)
