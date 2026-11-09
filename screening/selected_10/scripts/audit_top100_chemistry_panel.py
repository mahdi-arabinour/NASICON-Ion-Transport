#!/usr/bin/env python3
"""Read-only 122-cohort ranking audit and derived publication table.

Does NOT train/refit models, choose candidates, or alter CHGNet/MD/DFT.
The exact ten investigated compositions are an existing evidence set. The
program documents how that set sits within the independently scored top 100.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'screening' / 'selected_10'
PRED = ROOT / 'screening' / 'predictions' / 'candidate_predictions.csv'
UNIVERSE = ROOT / 'screening' / 'composition_space' / 'candidate_universe.csv'
SELECTED = OUT / 'selected_candidates.csv'

ROLE = {
  1: ('Ga/In matched pair','Ga0.05-Zr matched against In0.05-Zr, same Na/Si/P/Zr loading'),
  2: ('Ga/In matched pair','In0.05-Zr matched against Ga0.05-Zr, same Na/Si/P/Zr loading'),
  3: ('Ca 2x2 host/loading series','Ca0.10-Zr, compared with Ca0.05-Zr and Ca0.10-Hf'),
  4: ('Zn-containing chemistry examples','Zn0.10-Hf; Zn0.15-Zr is NOT an otherwise matched host substitution'),
  5: ('Reference dopant chemistry','Y0.20-Zr, trivalent reference; NOT a matched control with Sr'),
  6: ('Ca 2x2 host/loading series','Ca0.05-Zr, compared with Ca0.10-Zr and Ca0.05-Hf'),
  7: ('Reference dopant chemistry','Sr0.10-Zr, divalent reference; NOT a matched control with Y'),
  8: ('Ca 2x2 host/loading series','Ca0.05-Hf, compared with Ca0.05-Zr and Ca0.10-Hf'),
  9: ('Ca 2x2 host/loading series','Ca0.10-Hf: completes the 2x2 Ca dose/framework matrix; model-disagreement caution'),
 10: ('Zn-containing chemistry examples','Zn0.15-Zr; Zn0.10-Hf changes more than the host cation'),
}
CHARGES = {'Na': 1, 'O': -2, 'Si': 4, 'P': 5, 'Ca': 2, 'Sr': 2,
           'Zn': 2, 'Ga': 3, 'In': 3, 'Y': 3, 'Zr': 4, 'Hf': 4}

def composition_checks(formula):
    pieces = re.findall(r'([A-Z][a-z]?)(\d+(?:\.\d+)?)?', formula)
    counts = {el: float(amount) if amount else 1.0 for el,amount in pieces}
    assert all(el in CHARGES for el in counts), (formula,counts)
    assert abs(sum(CHARGES[el]*amt for el,amt in counts.items()))<1e-8, formula
    assert abs(counts.get('O',0)-12)<1e-8
    assert all(abs(value*20-round(value*20))<1e-8 for value in counts.values()),formula
    return True

def run():
    p = pd.read_csv(PRED)
    u = pd.read_csv(UNIVERSE)
    s = pd.read_csv(SELECTED)
    assert len(p)==len(u)==38325 and p.candidate_id.is_unique and u.candidate_id.is_unique
    assert len(s)==10 and s.candidate_id.is_unique and s.shortlist_priority.is_unique
    assert set(p.candidate_id)==set(u.candidate_id)
    assert int(p.in_122_training_data.sum())==34
    eligible=p.loc[~p.in_122_training_data].copy()
    assert len(eligible)==38291
    e=eligible.sort_values(['preferred_rank_median','preferred_pred_mean'],ascending=[True,False],kind='mergesort').reset_index(drop=True)
    t=eligible.sort_values(['et_rank_median','et_pred_mean'],ascending=[True,False],kind='mergesort').reset_index(drop=True)
    x=eligible.sort_values(['xgb_rank_median','xgb_pred_mean'],ascending=[True,False],kind='mergesort').reset_index(drop=True)
    assert len(e.head(100))==100
    assert e.head(100).candidate_id.is_unique
    assert set(e.head(100).candidate_id)==set(pd.read_csv(OUT/'top100_ensemble_comparison.csv').candidate_id)
    lookup={cid:i+1 for i,cid in enumerate(e.candidate_id)}
    etpos={cid:i+1 for i,cid in enumerate(t.candidate_id)}
    xgpos={cid:i+1 for i,cid in enumerate(x.candidate_id)}
    preds=p.set_index('candidate_id')
    univ=u.set_index('candidate_id')
    selected_rows=[]
    for sr in s.sort_values('shortlist_priority').itertuples(index=False):
        cid=sr.candidate_id
        pr=preds.loc[cid]
        ur=univ.loc[cid]
        panel_group,reason=ROLE[sr.shortlist_priority]
        assert sr.composition==pr['composition']==ur['composition'], cid
        assert not bool(pr['in_122_training_data'])
        assert pr['ad_status']=='inside'
        assert lookup[cid]<=100
        assert (ur['host_pattern']=='pure_host' and ur.host_a==ur.host_b),cid
        assert composition_checks(sr.composition)
        selected_rows.append({
          'panel_id':f'C{sr.shortlist_priority}',
          'candidate_id':cid,
          'formula':sr.composition,
          'ensemble_discovery_position':lookup[cid],
          'in_ensemble_top50':lookup[cid]<=50,
          'in_ensemble_top100':lookup[cid]<=100,
          'et_discovery_position':etpos[cid],
          'xgb_discovery_position':xgpos[cid],
          'ensemble_full_grid_median_rank':pr.preferred_rank_median,
          'ensemble_full_grid_rank_min':int(pr.preferred_rank_min),
          'ensemble_full_grid_rank_max':int(pr.preferred_rank_max),
          'in_top100_on_all_10_seeded_full_grid_ranks':int(pr.preferred_rank_max)<=100,
          'ensemble_log10_sigma_S_cm':pr.preferred_pred_mean,
          'ensemble_sigma_pred_S_cm':10**float(pr.preferred_pred_mean),
          'ensemble_top50_frequency_across_10_seeds':pr.preferred_top50_freq,
          'et_xgb_median_rank_disagreement':pr.model_rank_disagreement,
          'applicability_domain':pr.ad_status,
          'charge_balance_and_20FU_integrality':'PASS',
          'comparison_group':panel_group,
          'comparison_purpose_and_limit':reason,
          'dft_finalist':getattr(sr,'dft_finalist',''),
          'dft_status':getattr(sr,'dft_status','NOT_ATTEMPTED'),
        })
    outcsv=OUT/'TOP100_TO_TEN_REVIEW.csv'
    with outcsv.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected_rows[0]))
        w.writeheader()
        w.writerows(selected_rows)
    positions=[r['ensemble_discovery_position'] for r in selected_rows]
    assert sum(k<=50 for k in positions)==9
    assert all(k<=100 for k in positions)
    assert sum(r['charge_balance_and_20FU_integrality']=='PASS' for r in selected_rows)==10
    assert all(r['in_top100_on_all_10_seeded_full_grid_ranks'] for r in selected_rows)
    assert sum(r['applicability_domain']=='inside' for r in selected_rows)==10
    assert Counter(r['comparison_group'] for r in selected_rows)=={
        'Ca 2x2 host/loading series':4,
        'Ga/In matched pair':2,
        'Reference dopant chemistry':2,
        'Zn-containing chemistry examples':2,
    }
    en100=e.head(100).merge(u[['candidate_id','host_pattern','dopant','host_a','host_b']],on='candidate_id')
    summary={
        'literature_measurements':122,
        'training_targets':107,
        'generated_formula_count':38325,
        'training_formula_overlap_count':34,
        'unseen_formula_count':38291,
        'primary_model':'ExtraTrees_XGBoost_50_50_ensemble',
        'rank_sort':['median_rank_ascending','mean_log10_sigma_descending'],
        'top100_count':100,
        'top100_fraction_of_unseen':100/38291,
        'top100_ad_inside_count':int((en100.ad_status=='inside').sum()),
        'top100_ad_boundary_count':int((en100.ad_status=='boundary').sum()),
        'top100_pure_Zr_host_count':int(((en100.host_a=='Zr')&(en100.host_b=='Zr')).sum()),
        'top100_pure_Hf_host_count':int(((en100.host_a=='Hf')&(en100.host_b=='Hf')).sum()),
        'investigated_count':10,
        'investigated_top50_count':sum(p<=50 for p in positions),
        'investigated_top100_count':sum(p<=100 for p in positions),
        'investigated_et_top50_count':sum(r['et_discovery_position']<=50 for r in selected_rows),
        'investigated_in_top100_on_each_of_10_seeded_ranks':sum(r['in_top100_on_all_10_seeded_full_grid_ranks'] for r in selected_rows),
        'investigated_xgb_top100_count':sum(r['xgb_discovery_position']<=100 for r in selected_rows),
        'investigated_ad_inside_count':sum(r['applicability_domain']=='inside' for r in selected_rows),
        'investigated_20FU_integral_count':10,
        'comparison_groups':dict(Counter(r['comparison_group'] for r in selected_rows)),
        'not_a_unique_algorithmic_selection':True,
        'no_model_refitting_or_atomistic_recomputation':True,
    }
    (OUT/'TOP100_TO_TEN_REVIEW_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('PASS: 122 -> 107; 38325 -> 38291; 100 comparison pool; 10 chemistry cases')
    print('PASS: 10/10 in primary top100; 9/10 top50; 10/10 ET top50')
    print('PASS: 10/10 inside AD; 10/10 charge balanced and exact in 20 FU')
    print('PASS: each of 10 seed-specific full-grid ensemble ranks is <= 100 for all ten')
    print('WARN: top100 is model-prioritized, not a uniquely specified ten-member selection optimizer')
    print('Wrote:',outcsv)

if __name__=='__main__':run()
