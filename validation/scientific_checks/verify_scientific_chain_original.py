#!/usr/bin/env python3
"""Audit retained 122-target selection and 45-run MD data. No model or simulation execution."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[2]
ranks=pd.read_csv(r/'screening/selected_10/selected_10_rank_comparison.csv')
md=pd.read_csv(r/'transport/results/replicate_md_45_run_combined.csv')
a=pd.read_csv(r/'transport/results/replicate_md_seed_level_arrhenius.csv')
g=pd.read_csv(r/'ml/results/nested_cv/group_split_summary.csv')
assert len(ranks)==10 and ranks.candidate_id.nunique()==10
assert int(ranks.in_ensemble_top50.sum())==9 and int(ranks.in_ensemble_top100.sum())==10
assert len(md)==45 and md.groupby(['finalist','seed']).size().eq(3).all()
assert set(md.seed.astype(str))=={'20260810','20260811','20260812'}
assert set(md.target_temperature_K.astype(int))=={600,800,1000}
assert len(a)==15 and int(a.reportable.sum())==7
assert len(g)==3 and int(g.loc[g.scheme=='chemistry_publication_connected','n_groups'].iloc[0])==19
print('PASS: frozen ten, retrospective ranking count, 45 MD grid, 7/15 fits, connected groups')
