from __future__ import annotations

import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

FEATURES = [
    "mobile_na", "m_site_radius_mean", "m_site_radius_std", "m_site_entropy",
    "m_site_en_var", "m_site_ox_mean", "m_site_aliovalent_fraction",
    "m_site_species_count", "si_fraction", "bond_ionicity_mean",
]

# Deliberately compact alternative descriptor audit. These additional statistics
# are tested, but are not retained if they fail leakage-resistant validation.
EXPANDED_FEATURES = FEATURES + [
    "m_site_en_mean", "m_site_radius_range", "m_site_en_range", "m_site_ox_std",
    "m_site_dopant_fraction", "m_site_charge_mismatch_abs",
    "tetra_radius_mean", "tetra_radius_std",
]

XGB_PARAMS = {
    "n_estimators": 450,
    "max_depth": 1,
    "learning_rate": 0.07,
    "subsample": 1.0,
    "colsample_bytree": 0.7,
    "min_child_weight": 4,
    "reg_lambda": 15.0,
    "reg_alpha": 0.2,
    "objective": "reg:squarederror",
    "n_jobs": 1,
    "verbosity": 0,
}

# Small fixed candidate set used only inside nested training folds.
XGB_CANDIDATE_PARAMS = [
    {**XGB_PARAMS, "n_estimators": 320},
    dict(XGB_PARAMS),
    {
        **XGB_PARAMS,
        "n_estimators": 320,
        "learning_rate": 0.10,
        "colsample_bytree": 0.85,
        "min_child_weight": 2,
        "reg_alpha": 0.7,
    },
    {
        **XGB_PARAMS,
        "learning_rate": 0.04,
        "colsample_bytree": 1.0,
        "min_child_weight": 2,
    },
]

SEED = 314159


def doi_set(value):
    if pd.isna(value):
        return set()
    return {
        x.strip().lower()
        for x in re.split(r"[;|,\s]+", str(value))
        if x.strip() and x.strip().lower() not in {"nan", "none"}
    }


def _connected_components(df, include_chemistry=False):
    """Build leakage-control groups from shared publication and chemistry links."""
    n = len(df)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    seen = {}
    for i, row in df.reset_index(drop=True).iterrows():
        keys = ["doi:" + d for d in doi_set(row.primary_source_dois)]
        if include_chemistry:
            keys = ["chem:" + str(row.chemistry_group)] + keys
        if not keys:
            keys = [f"row:{i}"]
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i

    roots, out = {}, []
    for i in range(n):
        root = find(i)
        roots.setdefault(root, len(roots))
        out.append(roots[root])
    return np.asarray(out)


def publication_groups(df):
    return _connected_components(df, include_chemistry=False)


def chemistry_publication_connected_groups(df):
    return _connected_components(df, include_chemistry=True)


def groups_for_scheme(df, scheme):
    if scheme == "chemistry_grouped":
        return df.chemistry_group.astype(str).to_numpy()
    if scheme == "publication_grouped":
        return publication_groups(df)
    if scheme == "chemistry_publication_connected":
        return chemistry_publication_connected_groups(df)
    raise ValueError(f"Unknown validation scheme: {scheme}")


def model(name, seed, trees=200):
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=trees,
            min_samples_leaf=3,
            max_features=0.8,
            max_depth=8,
            random_state=seed,
            n_jobs=1,
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=trees,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=seed,
            n_jobs=1,
        )
    if name == "xgboost":
        return XGBRegressor(random_state=seed, **XGB_PARAMS)
    raise ValueError(name)


def predict(name, Xtr, ytr, Xte, seed, trees=200):
    if name in {"extra_trees", "random_forest", "xgboost"}:
        m = model(name, seed, trees)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if name == "et_xgb_blend":
        et = model("extra_trees", seed, trees)
        xg = model("xgboost", seed + 1, trees)
        et.fit(Xtr, ytr)
        xg.fit(Xtr, ytr)
        return 0.5 * (et.predict(Xte) + xg.predict(Xte))
    raise ValueError(name)


def metrics(y, p):
    return {
        "r2": r2_score(y, p),
        "mae": mean_absolute_error(y, p),
        "rmse": mean_squared_error(y, p) ** 0.5,
        "spearman": spearmanr(y, p).statistic,
    }


def grouped_oof(df, name="extra_trees", scheme="chemistry_grouped", repeat=0, trees=200):
    X = df[FEATURES]
    y = df.log10_sigma.to_numpy(float)
    groups = groups_for_scheme(df, scheme)
    cv = GroupKFold(
        n_splits=min(5, len(np.unique(groups))),
        shuffle=True,
        random_state=SEED + repeat,
    )
    p = np.full(len(df), np.nan)
    for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
        p[te] = predict(
            name,
            X.iloc[tr],
            y[tr],
            X.iloc[te],
            SEED + repeat * 100 + fold,
            trees,
        )
    return p
