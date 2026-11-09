#!/usr/bin/env python3
"""Read-only scientific integrity checks for total-conductivity evidence."""
from pathlib import Path
import hashlib
import csv
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'ml/results/total_conductivity'
CURATED=ROOT/'data/curated/total_conductivity'

checks=0
def check(condition,message):
 global checks
 if not bool(condition):
  raise AssertionError(message)
 checks+=1

inputs=pd.read_csv(RESULTS/'FROZEN_SOURCE_HASHES.csv')
for row in inputs.itertuples():
 p=ROOT/row.path
 check(p.is_file(),f'missing frozen source: {row.path}')
 check(hashlib.sha256(p.read_bytes()).hexdigest()==row.sha256,f'changed frozen source: {row.path}')

# The byte hashes above describe the amended release metadata files. These
# independent historical column digests safeguard the numerical responses,
# historical temperature/endpoint labels, and model DOI grouping that were
# frozen before the direct-source locator corrections.
freeze=json.loads((ROOT/'validation/FROZEN_SCIENTIFIC_COLUMN_HASHES.json').read_text(encoding='utf-8'))
for rel, spec in freeze['datasets'].items():
    with (ROOT/rel).open(newline='',encoding='utf-8-sig') as f:
        frozen_rows=list(csv.DictReader(f))
    check(len(frozen_rows)==spec['row_count'],f'frozen source row count: {rel}')
    fields=spec['fields']
    check(all(set(fields)<=set(row) for row in frozen_rows),f'frozen source column set: {rel}')
    payload=json.dumps([{key:row[key] for key in fields} for row in frozen_rows],
                       ensure_ascii=False,separators=(',',':')).encode('utf-8')
    check(hashlib.sha256(payload).hexdigest()==spec['sha256'],
          f'frozen numerical/model-group columns changed: {rel}')

records=pd.read_csv(CURATED/'source_component_classification.csv')
meas=pd.read_csv(CURATED/'total_66_measurements.csv')
total=pd.read_csv(CURATED/'total_58_targets.csv')
t25=pd.read_csv(CURATED/'total_25C_49_targets.csv')
all25=pd.read_csv(CURATED/'exact_25C_92_targets_ledger_DOI.csv')
check(len(records)==122,'122 original measurements')
check(records.record_id.is_unique,'record ids unique')
check(len(meas)==66 and meas.composition_key.nunique()==58,'total 66 / 58')
check(len(total)==58 and total.n_measurements.sum()==66,'total composition-level 58')
check(len(t25)==49 and t25.n_measurements.sum()==54,'strict 25 C 54 / 49')
check(len(all25)==92 and all25.n_measurements.sum()==104,'coded 25 C 104 / 92')
check(int((records.total_classification=='EXPLICIT_TOTAL_COMPONENT_LABEL').sum())==58,'58 explicit total')
check(int((records.total_classification=='AUTHOR_RECONCILED_SOURCE_TABLE').sum())==8,'8 table reconciliations')
check(meas.record_id.isin(records.record_id).all(),'subset records from frozen source')
check(records.loc[records.record_id=='NASICON_RAW_0268','record_model_doi_U2017'].iloc[0]=='10.1002/aenm.201601196','U2017 DOI')
check(records.loc[records.record_id=='NASICON_RAW_0268','record_model_doi_U2019'].iloc[0]=='10.1002/aenm.201902373','U2019 DOI')

folds=pd.read_csv(RESULTS/'nested_folds_main.csv')
oof=pd.read_csv(RESULTS/'nested_oof_main_225fold_9630oof.csv')
metrics=pd.read_csv(RESULTS/'nested_metrics_main.csv')
check(len(folds)==225,'225 main outer folds')
check(len(oof)==9630,'9630 OOF predictions')
check(len(metrics)==135,'135 model-repeat scores')
check(oof[['cohort','scheme','repeat','model','composition_key']].duplicated().sum()==0,'OOF prediction uniqueness')
check(oof[['y_true','y_pred']].notna().all().all(),'finite OOF')
check(oof[['y_true','y_pred']].apply(np.isfinite).all().all(),'finite predictions')
check(metrics.groupby(['cohort','scheme','model']).repeat.nunique().eq(5).all(),'five repeats per group')
check(folds.groupby(['cohort','scheme','repeat']).fold.nunique().eq(5).all(),'five outer folds per repeat')
for row in metrics.itertuples():
 preds=oof.loc[(oof.cohort==row.cohort)&(oof.scheme==row.scheme)&(oof.repeat==row.repeat)&(oof.model==row.model)]
 y=preds.y_true.to_numpy(float);p=preds.y_pred.to_numpy(float)
 from sklearn.metrics import r2_score,mean_absolute_error
 check(abs(r2_score(y,p)-row.r2)<1e-10,f'R2 mismatch {row.cohort} {row.scheme} {row.repeat} {row.model}')
 check(abs(mean_absolute_error(y,p)-row.mae)<1e-10,f'MAE mismatch {row.cohort} {row.scheme} {row.repeat} {row.model}')

compare=pd.read_csv(ROOT/'validation/table_s25_checks.csv')
check(len(compare)==10,'S25 expected ten rows')
check(compare.match_3decimals.sum()==10,'10 / 10 source-rounded SI Table S25 mean R2 agreements')
check(abs(float(compare.loc[compare.cohort=='total_58_U2019','manuscript_mean_r2'].iloc[0])-.048)<1e-12,'U2019 displayed as source-rounded 0.048')
rank=pd.read_csv(RESULTS/'total_58_selected_10_rank_sensitivity.csv')
check(len(rank)==10,'10 frozen selected candidates')
check(int(rank.total_top50.sum())==6,'six of ten total top50')
check(int(rank.total_top100.sum())==7,'seven of ten total top100')
check(len(pd.read_csv(RESULTS/'total_58_full_grid_predictions.csv'))==38325,'full-grid predictions count')

# The 92-target analysis is additional, not mixed into the 225/9630/135 totals.
a25=pd.read_csv(RESULTS/'coded_25C_metrics.csv')
b25=pd.read_csv(RESULTS/'coded_25C_oof.csv')
c25=pd.read_csv(RESULTS/'coded_25C_folds.csv')
check(len(a25)==30 and len(b25)==2760 and len(c25)==50,'separately retained exact-25 C grouped validation')

print(f'PASS: {checks} read-only checks; 66/58, 54/49, 104/92; 225 folds, 9630 OOF, 135 scores, 6 top50 / 7 top100')
