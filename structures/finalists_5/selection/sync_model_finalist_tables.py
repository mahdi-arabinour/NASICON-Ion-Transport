#!/usr/bin/env python3
"""Replace out-of-date ML-only finalist-review fields with active 122-model scores.

Preserves all CHGNet, MD, structural-QC and DFT evidence and the five physical
finalists. Derives descriptive within-ten ranks and the two-axis Pareto flag
from the current model + retained MD result. No past decision is reconstructed.
"""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
SCORE=pd.read_csv(ROOT/'screening/predictions/candidate_predictions.csv').set_index('candidate_id',verify_integrity=True)
MD=pd.read_csv(ROOT/'chgnet/md_800K/processed/md_800K_all10_summary.csv').set_index('candidate_id',verify_integrity=True)
FILENAMES=('Table_finalist_decision_matrix.csv','Table_finalist_review.csv')
REPLACE={
 'et_pred_mean':'et_pred_mean',
 'et_rank_median':'et_rank_median',
 'ad_status':'ad_status',
 'preferred_pred_mean':'preferred_pred_mean',
 'preferred_rank_median':'preferred_rank_median',
 'xgb_rank_median':'xgb_rank_median',
 'model_rank_disagreement':'model_rank_disagreement',
}

for filename in FILENAMES:
    path=HERE/filename
    tbl=pd.read_csv(path)
    assert len(tbl)==10 and tbl.candidate_id.nunique()==10
    assert tbl.candidate_id.isin(SCORE.index).all()
    for own,model_col in REPLACE.items():
        if own in tbl.columns:
            tbl[own]=tbl.candidate_id.map(SCORE[model_col])
    if 'et_rank_range' in tbl.columns:
        lo=tbl.candidate_id.map(SCORE.et_rank_min).astype(int)
        hi=tbl.candidate_id.map(SCORE.et_rank_max).astype(int)
        tbl['et_rank_range']=lo.astype(str)+'-'+hi.astype(str)
    # This old boolean had no reproducible threshold; the full continuous
    # 122-model rank disagreement already conveys the information accurately.
    tbl.drop(columns=['model_disagreement_high'],errors='ignore',inplace=True)
    if 'ml_rank_percentile_within_10' in tbl.columns:
        tbl.drop(columns=['ml_rank_percentile_within_10'],inplace=True)
    if 'ml_md_rank_gap' in tbl.columns:
        tbl.drop(columns=['ml_md_rank_gap'],inplace=True)
    if 'preferred_rank_median' in tbl.columns:
        tbl['current_blend_order_within10']=tbl.preferred_rank_median.rank(method='first',ascending=True).astype(int)
        if 'md_rank_within_10' in tbl.columns:
            tbl['current_blend_md_rank_gap']=(tbl.current_blend_order_within10-tbl.md_rank_within_10).abs().astype(int)
            # True iff no competing composition is as good on both axes and
            # strictly better on at least one axis.
            tbl['pareto_front']=[not any(
                (int(z.current_blend_order_within10)<=int(r.current_blend_order_within10)) and
                (int(z.md_rank_within_10)<=int(r.md_rank_within_10)) and
                ((int(z.current_blend_order_within10)<int(r.current_blend_order_within10)) or
                 (int(z.md_rank_within_10)<int(r.md_rank_within_10)))
                for z in tbl.itertuples()) for r in tbl.itertuples()]
    # Verify MD measurements and ranks are read-only and match retained physical dataset.
    if 'D_Na_800K_cm2_s' in tbl.columns:
        for row in tbl.itertuples():
            ref=MD.loc[row.candidate_id]
            assert abs(float(row.D_Na_800K_cm2_s)-float(ref.D_Na_800K_cm2_s))<1e-12
            assert int(row.D_800K_rank)==int(ref.D_800K_rank)
    tbl.to_csv(path,index=False)
    print('SYNCED',filename,len(tbl),'candidate rows')

review=pd.read_csv(HERE/'Table_finalist_review.csv')
review=review.merge(pd.read_csv(HERE/'Table_finalist_decision_matrix.csv')[
    ['candidate_id','candidate_label','et_rank_median','current_blend_md_rank_gap']],on='candidate_id',validate='one_to_one')
md=['# Ten-material CHGNet-MD evidence: current 122-model scoring',
    '',
    'The model-derived ranks in this review come from the 122-measurement, 107-target ExtraTrees/XGBoost analysis. The MD diffusivities, structural orderings, chemistry assessments, and DFT advancement records are independent retained simulation evidence. A two-axis Pareto annotation is descriptive, not a rule asserted to have prospectively selected the five DFT finalists.',
    '',
    '| Label | Composition | 122 ET rank | 122 blend rank | XGBoost rank | 800 K MD rank | D(800 K), cm^2/s | Pareto |',
    '|---|---|---:|---:|---:|---:|---:|---|']
for r in review.itertuples():
    md.append(f'| {r.candidate_label} | `{r.formula}` | {r.et_rank_median:g} | {r.preferred_rank_median:g} | {r.xgb_rank_median:g} | {int(r.D_800K_rank)} | {r.D_Na_800K_cm2_s:.4e} | {bool(r.pareto_front)} |')
md += ['', 'The present 122-model rankings describe current relative screening support. They are not evidence that the current model alone selected the previously completed CHGNet, MD or first-principles calculations. Values of experimental pellet conductivity are not inferred directly from MD tracer diffusivities.', '']
(HERE/'DFT_FINALIST_EVIDENCE_REVIEW.md').write_text('\n'.join(md),encoding='utf-8')
print('REVIEW_WRITTEN',HERE/'DFT_FINALIST_EVIDENCE_REVIEW.md')
