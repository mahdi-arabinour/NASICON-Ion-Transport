#!/usr/bin/env python3
"""Prespecified target-definition sensitivity analyses from accepted source measurements."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ml' / 'scripts'))
from generate_features import add_features
from modeling import FEATURES, SEED, groups_for_scheme, metrics, model

refs = pd.read_csv(ROOT / 'data/literature/source_references.csv')
primary = pd.read_csv(ROOT / 'data/curated/analysis_dataset.csv')
meta = primary.set_index('composition_key')[['composition','chemistry_group']]


def is_explicit_total(s):
    s = str(s).strip().lower()
    if 'pending' in s:
        return False
    # strict explicit-total definition; generic 'ionic conductivity' is not assumed total
    return s in {
        'total', 'total conductivity', 'total ionic conductivity',
        'total na-ion conductivity', 'ionic/total conductivity'
    }


def aggregate_measurements(sub):
    rows = []
    for key, g in sub.groupby('composition_key', sort=True):
        vals = g.conductivity_S_cm.astype(float).to_numpy()
        logvals = np.log10(vals)
        sigma = float(10 ** np.median(logvals))
        dois = sorted({str(x).strip().lower() for x in g.doi.dropna() if str(x).strip()})
        rows.append({
            'composition_key': key,
            'composition': meta.loc[key, 'composition'],
            'sigma': sigma,
            'log10_sigma': float(np.log10(sigma)),
            'n_measurements': int(len(g)),
            'sigma_min': float(vals.min()), 'sigma_max': float(vals.max()),
            'duplicate_log10_range': float(logvals.max() - logvals.min()),
            'temperature_C_min': float(g.temperature_C.min()),
            'temperature_C_max': float(g.temperature_C.max()),
            'primary_source_dois': ';'.join(dois),
            'conductivity_components': ';'.join(sorted(set(g.conductivity_component.astype(str)))),
            'chemistry_group': meta.loc[key, 'chemistry_group'],
        })
    return pd.DataFrame(rows)

sets = {
    'primary_all_20_30C': primary.copy(),
    'exact_25C': aggregate_measurements(refs[np.isclose(refs.temperature_C.astype(float), 25.0)]),
    'explicit_total': aggregate_measurements(refs[refs.conductivity_component.map(is_explicit_total)]),
    'explicit_total_exact_25C': aggregate_measurements(
        refs[np.isclose(refs.temperature_C.astype(float), 25.0) & refs.conductivity_component.map(is_explicit_total)]
    ),
}

out_rows = []
for set_name, raw in sets.items():
    if set_name != 'primary_all_20_30C':
        raw.to_csv(ROOT / 'ml/results/sensitivity' / f'sensitivity_{set_name}.csv', index=False)
    df = add_features(raw)
    X = df[FEATURES]
    y = df.log10_sigma.to_numpy(float)
    for scheme in ['chemistry_grouped', 'publication_grouped']:
        groups = groups_for_scheme(df, scheme)
        if len(np.unique(groups)) < 3:
            continue
        for rep in range(5):
            cv = GroupKFold(n_splits=min(5, len(np.unique(groups))), shuffle=True, random_state=SEED + 20000 + rep)
            pred = np.full(len(df), np.nan)
            for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
                et = model('extra_trees', SEED + 21000 + rep * 100 + fold, 100)
                et.fit(X.iloc[tr], y[tr])
                pred[te] = et.predict(X.iloc[te])
            out_rows.append({
                'dataset': set_name, 'n_compositions': len(df), 'n_measurements': int(raw.n_measurements.sum()),
                'scheme': scheme, 'repeat': rep, 'n_groups': int(len(np.unique(groups))), **metrics(y, pred)
            })

res = pd.DataFrame(out_rows)
res.to_csv(ROOT / 'ml/results/sensitivity/target_sensitivity_repeats.csv', index=False)
summary = res.groupby(['dataset','n_compositions','n_measurements','scheme']).agg(
    r2_mean=('r2','mean'), r2_sd=('r2','std'), mae_mean=('mae','mean'), mae_sd=('mae','std'),
    rmse_mean=('rmse','mean'), spearman_mean=('spearman','mean'), n_groups=('n_groups','first')
).reset_index()
summary.to_csv(ROOT / 'ml/results/sensitivity/target_sensitivity_summary.csv', index=False)
print(summary.to_string(index=False))
