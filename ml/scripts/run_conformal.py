#!/usr/bin/env python3
"""Nested chemistry-group conformal prediction for the finalized ET/XGB blend."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
from generate_features import add_features
from modeling import FEATURES, SEED, XGB_CANDIDATE_PARAMS


def conformal_quantile(values, alpha):
    values = np.sort(np.asarray(values, float))
    n = len(values)
    k = max(1, min(int(np.ceil((n + 1) * (1 - alpha))), n))
    return float(values[k - 1])


def select_xgb_params(X, y, groups, seed):
    cv = GroupKFold(
        n_splits=min(3, len(np.unique(groups))), shuffle=True, random_state=seed
    )
    best_score, best_params = -np.inf, None
    for params in XGB_CANDIDATE_PARAMS:
        scores = []
        for tr, te in cv.split(X, y, groups):
            m = XGBRegressor(random_state=seed, **params)
            m.fit(X.iloc[tr], y[tr])
            scores.append(r2_score(y[te], m.predict(X.iloc[te])))
        score = float(np.mean(scores))
        if score > best_score:
            best_score, best_params = score, params
    return best_params


def fit_blend(X, y, seed, xgb_params):
    et = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=3,
        max_features=0.8,
        max_depth=8,
        n_jobs=1,
        random_state=seed,
    )
    xg = XGBRegressor(random_state=seed + 1, **xgb_params)
    et.fit(X, y)
    xg.fit(X, y)
    return et, xg


def predict_blend(models, X):
    et, xg = models
    return 0.5 * (et.predict(X) + xg.predict(X))


df = add_features(pd.read_csv(ROOT / "data" / "curated" / "analysis_dataset.csv"))
X = df[FEATURES]
y = df.log10_sigma.to_numpy(float)
groups = df.chemistry_group.astype(str).to_numpy()
rows = []

for rep in range(10):
    outer = GroupKFold(n_splits=5, shuffle=True, random_state=SEED + 7000 + rep)
    for fold, (outer_train, outer_test) in enumerate(outer.split(X, y, groups)):
        inner_groups = groups[outer_train]
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.25,
            random_state=SEED + 9000 + rep * 100 + fold,
        )
        proper_rel, cal_rel = next(
            splitter.split(X.iloc[outer_train], y[outer_train], inner_groups)
        )
        proper_idx = outer_train[proper_rel]
        cal_idx = outer_train[cal_rel]

        # Hyperparameter choice uses only proper-training groups; calibration and
        # outer-test groups remain untouched by model selection and fitting.
        best_params = select_xgb_params(
            X.iloc[proper_idx],
            y[proper_idx],
            groups[proper_idx],
            SEED + 12000 + rep * 100 + fold,
        )
        models = fit_blend(
            X.iloc[proper_idx], y[proper_idx], SEED + 14000 + rep * 100 + fold, best_params
        )
        cal_pred = predict_blend(models, X.iloc[cal_idx])
        abs_error = np.abs(y[cal_idx] - cal_pred)
        by_family = pd.DataFrame({"group": groups[cal_idx], "residual": abs_error})
        group_scores = by_family.groupby("group").residual.max().to_numpy()
        q80 = conformal_quantile(group_scores, 0.20)
        q90 = conformal_quantile(group_scores, 0.10)

        test_pred = predict_blend(models, X.iloc[outer_test])
        test_err = np.abs(y[outer_test] - test_pred)
        for idx, pred, err in zip(outer_test, test_pred, test_err):
            rows.append({
                "repeat": rep,
                "fold": fold,
                "composition_key": df.iloc[idx].composition_key,
                "chemistry_group": groups[idx],
                "y_true": y[idx],
                "y_pred": float(pred),
                "abs_residual": float(err),
                "q80_log10": q80,
                "q90_log10": q90,
                "covered80": bool(err <= q80),
                "covered90": bool(err <= q90),
                "n_calibration_groups": len(group_scores),
            })

c = pd.DataFrame(rows)
c.to_csv(ROOT / "ml" / "results" / "conformal" / "conformal_group_heldout_predictions.csv", index=False)
r = c.groupby("repeat").agg(
    coverage80=("covered80", "mean"),
    coverage90=("covered90", "mean"),
    q80_median=("q80_log10", "median"),
    q90_median=("q90_log10", "median"),
).reset_index()
r.to_csv(ROOT / "ml" / "results" / "conformal" / "conformal_group_heldout_summary_by_repeat.csv", index=False)
summary = {
    "model": "equal-weight Extra Trees/XGBoost blend",
    "method": "nested chemistry-group split conformal; maximum absolute residual per calibration chemistry group",
    "evaluation": "outer chemistry groups excluded from model selection, fitting, and interval calibration",
    "n_repeats": 10,
    "coverage80_mean": float(r.coverage80.mean()),
    "coverage80_sd": float(r.coverage80.std(ddof=1)),
    "coverage90_mean": float(r.coverage90.mean()),
    "coverage90_sd": float(r.coverage90.std(ddof=1)),
    "q80_log10_median": float(c.q80_log10.median()),
    "q90_log10_median": float(c.q90_log10.median()),
}
with open(ROOT / "ml" / "results" / "conformal" / "conformal_intervals.json", "w") as handle:
    json.dump(summary, handle, indent=2)
    handle.write("\n")
print(json.dumps(summary, indent=2))
