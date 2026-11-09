#!/usr/bin/env python3
"""Read-only R05 verification of saved outputs and SHA-256-locked frozen inputs."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[4]
O=R/'transport/analysis/aggregation_sensitivity/results'
S=json.loads((O/'R05_AUDIT_STATUS.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
for relative,digest in S['frozen_input_sha256'].items():
 p=R/relative
 assert p.exists() and sha(p)==digest, 'Changed frozen file: '+relative
src=pd.read_csv(R/'data/literature/source_references.csv');target=pd.read_csv(R/'data/curated/analysis_dataset.csv')
a=pd.read_csv(O/'R05_ALL_107_AGGREGATION_ALTERNATIVES.csv')
d=pd.read_csv(O/'R05_REPEAT_FORMULA_DISPERSION_9.csv')
r=pd.read_csv(O/'R05_MATCHED_GROUPED_FIXED_MODEL_REPEATS.csv')
sum_=pd.read_csv(O/'R05_MATCHED_GROUPED_FIXED_MODEL_SUMMARY.csv')
assert len(src)==122 and len(target)==len(a)==107 and len(d)==9
assert (src.evidence_class=='A1_FULL_PRIMARY_VERIFIED').all()
assert (a.composition_key==target.composition_key).all()
assert np.allclose(a.median_log10,target.log10_sigma,rtol=1e-11,atol=1e-11)
assert int((d.n_measurements-1).sum())==15
assert int((d.n_publications>1).sum())==8 and int((d.n_component_labels>1).sum())==7
assert int((d.n_temperature_values>1).sum())==3
assert 5.7<d.fold_max_to_min.max()<5.8
assert len(r)==45 and len(sum_)==9
assert (r.groupby(['scheme','target_definition']).size()==5).all()
for row in sum_.itertuples(index=False):
 grp=r[(r.scheme==row.scheme)&(r.target_definition==row.target_definition)]
 assert abs(grp.r2.mean()-row.r2_mean)<1e-10
 assert abs(grp.mae_log10.mean()-row.mae_mean)<1e-10
assert S['audit_status']=='PASS' and S['original_model_rankings_or_atomistics_modified'] is False
print('R05 VERIFY: PASS — 122 frozen source values; 107 unchanged targets; 9 repeated formulas; 45 matched diagnostic rows; frozen SHA-256 integrity PASS')
