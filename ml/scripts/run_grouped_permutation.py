#!/usr/bin/env python3
"""Recompute 122-target chemistry-held-out reduced-tree target-permutation null.

Same 10 descriptors, sklearn group split and ET/XGB architecture as the
released code. This reduced-tree (30/30) diagnostic is NOT the primary CV
estimate; its random-label null is directly reproducible from this script.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ml' / 'scripts'))
from generate_features import add_features
from modeling import FEATURES, SEED, XGB_PARAMS, groups_for_scheme, model

DATA = add_features(pd.read_csv(ROOT / 'data' / 'curated' / 'analysis_dataset.csv'))
X = DATA[FEATURES]
y = DATA.log10_sigma.to_numpy(float)
groups = groups_for_scheme(DATA, 'chemistry_grouped')
cv = list(GroupKFold(n_splits=min(5, len(np.unique(groups))), shuffle=True,
                        random_state=SEED).split(X, y, groups))


def grouped_r2(y_fit):
    pred = np.full(len(y_fit), np.nan)
    for fold, (tr, te) in enumerate(cv):
        et = model('extra_trees', SEED + fold, trees=30)
        xparams = {**XGB_PARAMS, 'n_estimators': 30}
        xg = XGBRegressor(random_state=SEED + 1 + fold, **xparams)
        et.fit(X.iloc[tr], y_fit[tr])
        xg.fit(X.iloc[tr], y_fit[tr])
        pred[te] = 0.5 * (et.predict(X.iloc[te]) + xg.predict(X.iloc[te]))
    return float(r2_score(y_fit, pred))


observed = grouped_r2(y)
rng = np.random.default_rng(SEED + 505)
null = []
for k in range(1, 101):
    null.append({'permutation': k, 'null_r2': grouped_r2(rng.permutation(y))})

scores = np.array([r['null_r2'] for r in null])
p_emp = float((1 + (scores >= observed).sum()) / (len(scores) + 1))
out = ROOT / 'ml' / 'results' / 'model_comparison'
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(null).to_csv(out / 'null_distribution.csv', index=False)
metadata = {
    'observed_grouped_r2': observed,
    'n_permutations': 100,
    'trees_per_component_per_fold': 30,
    'null_r2_mean': float(scores.mean()),
    'null_r2_sd': float(scores.std(ddof=1)),
    'null_r2_max': float(scores.max()),
    'empirical_p': p_emp,
    'data_measurements': int(pd.read_csv(ROOT/'data/literature/source_references.csv').shape[0]),
    'data_targets': len(DATA),
    'method': ('Five chemistry-grouped shuffled GroupKFold folds, SEED=314159; 30 ET trees + '
               '30 XGBoost estimators with the original fixed hyperparameters; one full OOF R2 '
               'per random permutation of the 107 target labels, keeping the composition features '
               'and chemistry-fold assignments fixed. Permutation seed=SEED+505.'),
    'scope_note': ('Reduced-tree, newly reconstructed reproducible null diagnostic; '
                   'not a substitute for the full nested grouped model evaluation.'),
}
(out / 'null_test.json').write_text(json.dumps(metadata, indent=2) + '\n')
print(json.dumps(metadata, indent=2))
