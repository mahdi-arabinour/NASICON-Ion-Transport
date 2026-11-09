#!/usr/bin/env python3
"""Dependency-light audit of the released ML, 50 ranked pool, and review scores.

This checks the existing scientific outputs. It does not refit a model, change
any data, or claim that the current 122-model selected historical MD inputs.
"""
from pathlib import Path
from collections import defaultdict
import csv
import json
import math
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
errors=[]
checks=[]

def records(relative_path):
    with (ROOT / relative_path).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))

def require(condition, message):
    (checks if condition else errors).append(message)

def equal_numbers(x,y):
    try:return math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-9)
    except (TypeError,ValueError):return False

raw=records('data/literature/source_references.csv')
training=records('data/curated/analysis_dataset.csv')
universe=records('screening/composition_space/candidate_universe.csv')
full=records('screening/predictions/candidate_predictions.csv')
selected=records('screening/selected_10/selected_candidates.csv')
review=records('screening/selected_10/evidence/candidate_review.csv')
scored=records('screening/selected_10/selected_candidates_scored.csv')
top50=records('screening/selected_10/top50_comparison.csv')
novelty=records('screening/selected_10/novelty/CANDIDATE_NOVELTY_MATRIX.csv')
nested=records('ml/results/nested_cv/model_benchmark_nested_summary.csv')
primary=records('ml/results/primary_grouped_metrics.csv')
require(len(raw)==122 and len({r['record_id'] for r in raw})==122,'122 unique source measurement IDs')
require(all(r['evidence_class']=='A1_FULL_PRIMARY_VERIFIED' and len(r)==10 for r in raw), '122 A1 primary-source verified measurements; single evidence_class field')
require(len(training)==107 and len({r['composition_key'] for r in training})==107,'107 unique target keys')
require(len(universe)==38325 and len({r['candidate_id'] for r in universe})==38325,'38,325 unique candidate formula IDs')
require(len(full)==38325 and len({r['candidate_id'] for r in full})==38325,'38,325 unique ML prediction IDs')
# Generic score columns are removed; family names must be unambiguous.
require(len(full[0])==26 and not any(set(('pred_mean','pred_sd','rank_median',
 'rank_min','rank_max','top10_freq','top50_freq')) & set(r) for r in full),
 'Canonical predictions have 26 distinct, model-qualified fields')
require(len(selected)==10 and len({r['candidate_id'] for r in selected})==10,'10 unique physical-study candidate IDs')
require(len(review)==20 and len({r['candidate_id'] for r in review})==20,'20 unique scored candidate-review IDs')
by_key=defaultdict(list)
for r in raw:by_key[r['composition_key']].append(r)
require(set(by_key)=={r['composition_key'] for r in training},'All 107 targets correspond exactly to source compositions')
for row in training:
    members=by_key[row['composition_key']]
    expected=statistics.median([math.log10(float(r['conductivity_S_cm'])) for r in members])
    if not equal_numbers(expected,row['log10_sigma']) or len(members)!=int(row['n_measurements']):
        errors.append('Training aggregate differs from source measurements: '+row['composition_key'])
require(not any(s.startswith('Training aggregate') for s in errors),'All 107 targets equal source median(log10 conductivity)')
lookup={r['candidate_id']:r for r in full}
ref={r['candidate_id']:r for r in universe}
require(set(lookup)==set(ref),'Universe and prediction IDs match exactly')
for cid,r in lookup.items():
    if cid not in ref:continue
    if r['composition']!=ref[cid]['composition'] or r['composition_key']!=ref[cid]['composition_key']:
        errors.append('Formula/key mismatch in candidate: '+cid)
require(not any(s.startswith('Formula/key mismatch') for s in errors),'Candidate formulas and canonical keys agree')
eligible=[row for row in full if row['in_122_training_data'].lower()=='false']
require(len(eligible)==38291,'38,291 unseen discovery-eligible formulas')
require(sum(row['in_122_training_data'].lower()=='true' for row in full)==34,'34 already measured formulas retained and flagged')
expected50=sorted(eligible,key=lambda x:(float(x['preferred_rank_median']),-float(x['preferred_pred_mean'])))[:50]
expected_et50=sorted(eligible,key=lambda x:(float(x['et_rank_median']),-float(x['et_pred_mean'])))[:50]
expected_blend100=sorted(eligible,key=lambda x:(float(x['preferred_rank_median']),-float(x['preferred_pred_mean'])))[:100]
selected_ids={r['candidate_id'] for r in selected}
require([r['candidate_id'] for r in top50]==[r['candidate_id'] for r in expected50],
        'Primary ensemble Top50 table matches validated-model sorting and tie-break')
require(len(selected_ids & {r['candidate_id'] for r in expected50})==9,
        '9 of 10 CHGNet compositions are in primary ensemble top 50')
require(selected_ids.issubset({r['candidate_id'] for r in expected_blend100}),
        'All 10 CHGNet compositions are in primary ensemble top 100')
require(selected_ids.issubset({r['candidate_id'] for r in expected_et50}),
        'All 10 CHGNet compositions are in secondary ExtraTrees top 50')
for r in top50:
    cid=r['candidate_id'];p=lookup[cid]
    for key in ('et_rank_median','preferred_pred_mean','preferred_rank_median'):
        if not equal_numbers(r[key],p[key]):errors.append('Top50 score mismatch '+cid+' '+key)
    if r['ad_status']!=p['ad_status']:errors.append('Top50 AD mismatch '+cid)
    if (r['investigated_chgnet'].lower()=='true')!=(cid in selected_ids):
        errors.append('Top50 selection flag mismatch '+cid)
require(not any(s.startswith('Top50 ') for s in errors),'Primary Top50 predictions and flags agree with ensemble')
secondary50=records('screening/selected_10/top50_extratrees_comparison.csv')
require([r['candidate_id'] for r in secondary50]==[r['candidate_id'] for r in expected_et50],
        'Secondary ExtraTrees top50 exported and labeled separately')
primary100=records('screening/selected_10/top100_ensemble_comparison.csv')
require([r['candidate_id'] for r in primary100]==[r['candidate_id'] for r in expected_blend100],
        'Primary ensemble top100 exported for ten-member comparison panel')
comparison=records('screening/selected_10/selected_10_rank_comparison.csv')
model_ens_pos={r['candidate_id']:i for i,r in enumerate(sorted(eligible,key=lambda x:(float(x['preferred_rank_median']),-float(x['preferred_pred_mean']))),1)}
model_et_pos={r['candidate_id']:i for i,r in enumerate(sorted(eligible,key=lambda x:(float(x['et_rank_median']),-float(x['et_pred_mean']))),1)}
# DFT stage statuses have one canonical archived map, not inferred from ranks.
dft_rows=records('dft/qe_evidence/finalist_dft_status.csv')
dft_by_id={r['candidate_id']:r for r in dft_rows}
require(len(dft_rows)==5 and len(dft_by_id)==5 and {r['dft_finalist'] for r in dft_rows}=={'F1','F2','F3','F4','F5'},
        'Five unique attempted DFT finalists have canonical IDs')
require(sum(r['dft_status']=='CONVERGED' for r in dft_rows)==4 and
        sum(r['dft_status']=='NOT_CONVERGED' for r in dft_rows)==1 and
        all((ROOT/r['accepted_dft_structure']).is_file() if r['dft_status']=='CONVERGED'
            else not r['accepted_dft_structure'] for r in dft_rows),
        'Four accepted DFT geometries; F4 not converged')
for table_name,rows in [('Selected',selected),('Comparison',comparison),('Scored',scored)]:
    for row in rows:
        source=dft_by_id.get(row['candidate_id'])
        status=source['dft_status'] if source else 'NOT_ATTEMPTED'
        final=source['dft_finalist'] if source else ''
        if row.get('dft_status')!=status or row.get('dft_finalist')!=final:
            errors.append(table_name+' DFT mapping differs '+row['candidate_id'])
        if 'dft_attempted' in row and row['dft_attempted'].lower()!=str(bool(source)).lower():
            errors.append(table_name+' DFT attempt flag differs '+row['candidate_id'])
require(not any(' DFT ' in s for s in errors),'Ten-candidate DFT statuses agree across all exported candidate tables')
require(len(comparison)==10 and {r['candidate_id'] for r in comparison}==selected_ids and all(
 int(r['ensemble_discovery_position'])==model_ens_pos[r['candidate_id']] and
 int(r['et_discovery_position'])==model_et_pos[r['candidate_id']] and
 (r['in_ensemble_top50'].lower()=='true')==(model_ens_pos[r['candidate_id']]<=50) and
 (r['in_et_top50'].lower()=='true')==(model_et_pos[r['candidate_id']]<=50)
 for r in comparison),'Ten-case discovery-pool positions and model-specific cutoffs agree')
models=[('et_pred_mean','et_pred_mean'),('et_rank_median','et_rank_median'),
 ('preferred_pred_mean','preferred_pred_mean'),
 ('preferred_rank_median','preferred_rank_median'),
 ('xgb_rank_median','xgb_rank_median'),
 ('model_rank_disagreement','model_rank_disagreement')]
for group_name,group in (('Selected',selected),('Review',review)):
    for row in group:
        cid=row['candidate_id']
        if cid not in lookup:
            errors.append(group_name+' missing prediction '+cid)
            continue
        p=lookup[cid]
        for own,canonical in models:
            if own not in row or not equal_numbers(row[own],p[canonical]):
                errors.append(group_name+' mismatching ML cell '+cid+' '+own)
        expected_range=f"{int(p['et_rank_min'])}-{int(p['et_rank_max'])}"
        if row.get('et_rank_range')!=expected_range:
            errors.append(group_name+' mismatching rank range '+cid)
        if row.get('ad_status')!=p['ad_status']:
            errors.append(group_name+' mismatching AD '+cid)
require(not any(s.startswith('Selected ') for s in errors),'All ten selected candidate scores reflect model output')
require(not any(s.startswith('Review ') for s in errors),'All twenty candidate review scores reflect model output')
for item,field_map in ((scored,{'et_rank_median':'et_rank_median','preferred_rank_median':'preferred_rank_median','et_pred_mean':'et_pred_mean','preferred_pred_mean':'preferred_pred_mean'}),(novelty,{'et_rank_median':'et_rank_median'})):
    for row in item:
        cid=row['candidate_id']
        if cid not in lookup:errors.append('Other review entry missing prediction '+cid);continue
        for own,canonical in field_map.items():
            if not equal_numbers(row[own],lookup[cid][canonical]):
                errors.append('Other review score mismatch '+cid+' '+own)
require(not any(s.startswith('Other review') for s in errors),'All other candidate scoring/novelty tables agree')
require(len(scored[0])==14,'Selected-candidate public scoring has 14 nonredundant fields')
blend50={r['candidate_id'] for r in sorted(eligible,key=lambda x:(float(x['preferred_rank_median']),-float(x['preferred_pred_mean'])))[:50]}
for row in scored:
    cid=row['candidate_id']
    if (row['retained_in_top50_blend'].lower()=='true')!=(cid in blend50):
        errors.append('Ranked blend flag disagreement '+cid)
require(not any(s.startswith('Ranked ') for s in errors),'Top50 membership uses exact sorted set')
by_scheme={r['scheme']:r for r in primary}
for row in nested:
    if row['model']!='et_xgb_blend_50_50':continue
    match=by_scheme.get(row['scheme'])
    if match is None:errors.append('No primary metric for nested scheme '+row['scheme']);continue
    for c in ['r2_mean','r2_sd','mae_mean','rmse_mean','spearman_mean']:
        if not equal_numbers(match[c],row[c]):errors.append('Preferred grouped metric mismatch '+row['scheme']+' '+c)
require(not any(s.startswith(('Preferred ','No primary')) for s in errors),'Primary grouped metrics match nested-validation summary')
# Finalist decision/review tables are also model-facing. Their physical MD
# and DFT fields remain authoritative simulation evidence, not ML outputs.
finalist_tables=(
    records('structures/finalists_5/selection/Table_finalist_decision_matrix.csv'),
    records('structures/finalists_5/selection/Table_finalist_review.csv'),
)
for table_name,tbl in zip(('decision', 'review'), finalist_tables):
    require(len(tbl)==10 and {row['candidate_id'] for row in tbl}==selected_ids,
            f'{table_name} finalist table contains the ten investigated composition IDs')
    for row in tbl:
        cid=row['candidate_id'];model=lookup[cid]
        for own,canonical in models:
            if own in row and not equal_numbers(row[own],model[canonical]):
                errors.append('Finalist ML value mismatch '+cid+' '+own)
        if row.get('ad_status')!=model['ad_status']:
            errors.append('Finalist AD mismatch '+cid)
        if 'et_rank_range' in row:
            expected=f"{int(model['et_rank_min'])}-{int(model['et_rank_max'])}"
            if row['et_rank_range']!=expected:
                errors.append('Finalist rank range mismatch '+cid)
        if 'ml_rank_percentile_within_10' in row or 'model_disagreement_high' in row:
            errors.append('Finalist ambiguous legacy rank field '+cid)
require(not any(s.startswith('Finalist ML') or s.startswith('Finalist AD') or s.startswith('Finalist rank') or s.startswith('Finalist ambiguous') for s in errors),
        'Both ten-composition finalist-review tables match current 122-model scores')

# A separately labeled model-benchmark table repeats the ten-current-model
# stability scores and is not allowed to drift from the canonical predictions.
benchmark=records('ml/results/model_comparison/model_benchmark_selected_candidate_stability.csv')
require(len(benchmark)==10 and {r['candidate_id'] for r in benchmark}==selected_ids,
        'Ten model-benchmark stability IDs match the investigated set')
for row in benchmark:
    p=lookup[row['candidate_id']]
    for key in ('et_rank_median','xgb_rank_median','preferred_rank_median','model_rank_disagreement','preferred_pred_mean'):
        if not equal_numbers(row[key],p[key]):
            errors.append('Benchmark current-model mismatch '+row['candidate_id']+' '+key)
require(not any(e.startswith('Benchmark') for e in errors),
        'Benchmark selected-candidate score rows match current 122 predictions')

summary=json.loads((ROOT/'screening/selected_10/scoring_summary.json').read_text())
checks_summary={'data_measurements':122,'data_targets':107,'candidate_universe':38325,
 'selected_candidate_count':10,'et_selected_top50':10,'blend_selected_top50':len(blend50 & selected_ids),
 'primary_model':'et_xgb_blend_50_50','primary_selected_top50':9,'primary_selected_top100':10,
 'dft_attempted':5,'dft_converged':4,'dft_not_converged':1}
for k,v in checks_summary.items():
    if summary.get(k)!=v:errors.append(f'Selection JSON mismatch {k}: {summary.get(k)} expected {v}')
require(not any(s.startswith('Selection JSON') for s in errors),'Summary JSON matches current output')
# Supplementary diagnostics are separate from the frozen screening ranks.
tie_report=json.loads((ROOT/'ml/results/model_comparison/rank_tie_audit_summary.json').read_text())
require(all(tie_report[f'primary_ensemble_top{k}']['membership_unchanged'] for k in (10,50,100)) and
        tie_report['investigated_candidates']['primary_median_ranks_unchanged'],
        'Tie-aware screening sensitivity preserves the primary ten, 50 and 100 membership')
blocks=records('ml/results/nested_cv/group_split_summary.csv')
expected_blocks={'chemistry_grouped':(40,15), 'publication_grouped':(34,22),
                 'chemistry_publication_connected':(19,55)}
require(len(blocks)==3 and all((b['scheme'] in expected_blocks and
        (int(b['n_groups']),int(b['largest_group_targets']))==expected_blocks[b['scheme']])
        for b in blocks), 'Held-out chemistry/publication component counts documented')
for x in checks:print('PASS',x)
for x in errors[:100]:print('FAIL',x,file=sys.stderr)
print(f'NASICON_122_ALIGNMENT: {len(checks)} checks, {len(errors)} errors')
sys.exit(1 if errors else 0)
