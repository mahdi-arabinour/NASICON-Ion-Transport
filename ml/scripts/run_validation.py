#!/usr/bin/env python3
"""Repeated leakage-resistant validation for the finalized model family."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
from generate_features import add_features
from modeling import FEATURES, SEED, groups_for_scheme, metrics, model

raw = pd.read_csv(ROOT / "data" / "curated" / "analysis_dataset.csv")
df = add_features(raw)
y = df.log10_sigma.to_numpy(float)
X = df[FEATURES]

schemes = [
    "chemistry_grouped",
    "publication_grouped",
    "chemistry_publication_connected",
]
models = ["random_forest", "extra_trees", "xgboost", "et_xgb_blend"]
rows, oof_rows = [], []

for scheme in schemes:
    groups = groups_for_scheme(df, scheme)
    for rep in range(10):
        cv = GroupKFold(
            n_splits=min(5, len(np.unique(groups))),
            shuffle=True,
            random_state=SEED + rep,
        )
        preds = {name: np.full(len(df), np.nan) for name in models}
        for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
            seed = SEED + rep * 100 + fold
            rf = model("random_forest", seed, 200)
            et = model("extra_trees", seed + 1, 200)
            xg = model("xgboost", seed + 2, 200)
            rf.fit(X.iloc[tr], y[tr])
            et.fit(X.iloc[tr], y[tr])
            xg.fit(X.iloc[tr], y[tr])
            prf = rf.predict(X.iloc[te])
            pet = et.predict(X.iloc[te])
            pxg = xg.predict(X.iloc[te])
            preds["random_forest"][te] = prf
            preds["extra_trees"][te] = pet
            preds["xgboost"][te] = pxg
            preds["et_xgb_blend"][te] = 0.5 * (pet + pxg)
        for name, pred in preds.items():
            rows.append({
                "scheme": scheme,
                "repeat": rep,
                "model": name,
                **metrics(y, pred),
                "n_groups": int(len(np.unique(groups))),
                "largest_group": int(pd.Series(groups).value_counts().max()),
            })
            for i, value in enumerate(pred):
                oof_rows.append({
                    "scheme": scheme,
                    "repeat": rep,
                    "model": name,
                    "composition_key": df.iloc[i].composition_key,
                    "y_true": y[i],
                    "y_pred": value,
                    "residual": y[i] - value,
                })

res = pd.DataFrame(rows)
res.to_csv(ROOT / "ml" / "results" / "model_comparison" / "model_comparison_repeats.csv", index=False)
summary = res.groupby(["scheme", "model"]).agg(
    r2_mean=("r2", "mean"),
    r2_sd=("r2", "std"),
    mae_mean=("mae", "mean"),
    mae_sd=("mae", "std"),
    rmse_mean=("rmse", "mean"),
    rmse_sd=("rmse", "std"),
    spearman_mean=("spearman", "mean"),
    spearman_sd=("spearman", "std"),
    n_groups=("n_groups", "first"),
    largest_group=("largest_group", "first"),
).reset_index()
summary.to_csv(ROOT / "ml" / "results" / "model_comparison" / "model_comparison_summary.csv", index=False)
pd.DataFrame(oof_rows).to_csv(ROOT / "ml" / "results" / "grouped_validation" / "oof_predictions.csv", index=False)
print(summary.to_string(index=False))
