#!/usr/bin/env python3
"""Reproducible model-class, descriptor-set, and model-choice audit.

The audit never changes the released ten-candidate structure set. Its purpose is
to quantify predictive performance and model-choice sensitivity before CHGNet.
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GridSearchCV, KFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
from generate_features import add_features
from modeling import (
    EXPANDED_FEATURES,
    FEATURES,
    SEED,
    XGB_CANDIDATE_PARAMS,
    XGB_PARAMS,
    groups_for_scheme,
)

warnings.filterwarnings("ignore")
RESULTS = ROOT / "ml" / "results" / "model_comparison"
NESTED_RESULTS = ROOT / "ml" / "results" / "nested_cv"
PREDICTIONS = ROOT / "screening" / "predictions" / "candidate_predictions.csv"
SELECTED = ROOT / "screening" / "selected_10" / "selected_candidates.csv"
RESULTS.mkdir(parents=True, exist_ok=True)
NESTED_RESULTS.mkdir(parents=True, exist_ok=True)
PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
N_REPEATS = 10
NESTED_REPEATS = 5


def metric_row(y, p):
    return {
        "r2": r2_score(y, p),
        "mae": mean_absolute_error(y, p),
        "rmse": mean_squared_error(y, p) ** 0.5,
        "spearman": spearmanr(y, p).statistic,
    }


def xgb(seed, params=None):
    return XGBRegressor(random_state=seed, **(XGB_PARAMS if params is None else params))


def algorithm_screen(df):
    """Compare six regressors under identical repeated chemistry-grouped splits."""
    X = df[FEATURES]
    y = df.log10_sigma.to_numpy(float)
    groups = groups_for_scheme(df, "chemistry_grouped")
    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, max_features=0.8,
            n_jobs=1, random_state=SEED,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=3, max_features=0.8,
            max_depth=8, n_jobs=1, random_state=SEED,
        ),
        "xgboost": xgb(SEED),
        "svr": Pipeline([
            ("scale", StandardScaler()),
            ("model", SVR(C=18.646, gamma=0.005354, epsilon=0.22264, kernel="rbf")),
        ]),
        "knn": Pipeline([
            ("scale", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=7, weights="distance", p=2)),
        ]),
        "mlp": Pipeline([
            ("scale", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(16,), alpha=0.1, learning_rate_init=0.001,
                max_iter=500, early_stopping=True, n_iter_no_change=40,
                random_state=SEED,
            )),
        ]),
    }
    rows = []
    for repeat in range(N_REPEATS):
        cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
        for name, base in models.items():
            pred = np.full(len(df), np.nan)
            for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
                estimator = clone(base)
                for key in ("random_state", "model__random_state"):
                    try:
                        estimator.set_params(**{key: SEED + repeat * 100 + fold})
                    except ValueError:
                        pass
                estimator.fit(X.iloc[tr], y[tr])
                pred[te] = estimator.predict(X.iloc[te])
            rows.append({"repeat": repeat, "model": name, **metric_row(y, pred)})
    repeats = pd.DataFrame(rows)
    summary = repeats.groupby("model").agg(
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        mae_mean=("mae", "mean"), rmse_mean=("rmse", "mean"),
        spearman_mean=("spearman", "mean"),
    ).reset_index().sort_values("r2_mean", ascending=False)
    repeats.to_csv(RESULTS / "model_benchmark_algorithm_repeats.csv", index=False)
    summary.to_csv(RESULTS / "model_benchmark_algorithm_summary.csv", index=False)
    return summary


def feature_screen(df):
    """Test compact descriptors against a physically motivated expanded set."""
    y = df.log10_sigma.to_numpy(float)
    feature_sets = {
        "compact_10": (FEATURES, XGB_PARAMS),
        "composition_stats_18": (
            EXPANDED_FEATURES,
            {**XGB_PARAMS, "reg_lambda": 30.0, "learning_rate": 0.10, "colsample_bytree": 1.0},
        ),
    }
    rows = []
    for feature_set, (columns, params) in feature_sets.items():
        X = df[columns]
        for scheme in ["chemistry_grouped", "publication_grouped", "chemistry_publication_connected"]:
            groups = groups_for_scheme(df, scheme)
            for repeat in range(N_REPEATS):
                pred = np.full(len(df), np.nan)
                cv = GroupKFold(
                    n_splits=min(5, len(np.unique(groups))),
                    shuffle=True,
                    random_state=SEED + repeat,
                )
                for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
                    estimator = XGBRegressor(
                        random_state=SEED + repeat * 100 + fold, **params
                    )
                    estimator.fit(X.iloc[tr], y[tr])
                    pred[te] = estimator.predict(X.iloc[te])
                rows.append({
                    "feature_set": feature_set, "scheme": scheme, "repeat": repeat,
                    **metric_row(y, pred),
                })
    repeats = pd.DataFrame(rows)
    summary = repeats.groupby(["feature_set", "scheme"]).agg(
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        mae_mean=("mae", "mean"), rmse_mean=("rmse", "mean"),
        spearman_mean=("spearman", "mean"),
    ).reset_index()
    repeats.to_csv(RESULTS / "model_benchmark_feature_repeats.csv", index=False)
    summary.to_csv(RESULTS / "model_benchmark_feature_summary.csv", index=False)
    return summary


def select_xgb_params(X, y, groups, seed):
    """Choose among a small fixed XGBoost candidate set using grouped inner CV."""
    cv = GroupKFold(
        n_splits=min(3, len(np.unique(groups))), shuffle=True, random_state=seed
    )
    best_score, best_params = -np.inf, None
    for params in XGB_CANDIDATE_PARAMS:
        scores = []
        for tr, te in cv.split(X, y, groups):
            estimator = xgb(seed, params)
            estimator.fit(X.iloc[tr], y[tr])
            scores.append(r2_score(y[te], estimator.predict(X.iloc[te])))
        score = float(np.mean(scores))
        if score > best_score:
            best_score, best_params = score, params
    return best_params


def nested_model_choice(df):
    """Nested comparison of Extra Trees, tuned XGBoost, and their 50/50 blend."""
    X = df[FEATURES]
    y = df.log10_sigma.to_numpy(float)
    rows, oof_rows = [], []
    schemes = ["chemistry_grouped", "publication_grouped", "chemistry_publication_connected"]
    for scheme in schemes:
        groups = groups_for_scheme(df, scheme)
        for repeat in range(NESTED_REPEATS):
            outer = GroupKFold(
                n_splits=min(5, len(np.unique(groups))),
                shuffle=True,
                random_state=SEED + repeat,
            )
            p_et = np.full(len(df), np.nan)
            p_xgb = np.full(len(df), np.nan)
            fold_id = np.full(len(df), -1, dtype=int)
            for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
                best_params = select_xgb_params(
                    X.iloc[tr], y[tr], groups[tr], SEED + 10000 + repeat * 100 + fold
                )
                et = ExtraTreesRegressor(
                    n_estimators=200, min_samples_leaf=3, max_features=0.8,
                    max_depth=8, n_jobs=1,
                    random_state=SEED + repeat * 100 + fold,
                )
                xg = xgb(SEED + 20000 + repeat * 100 + fold, best_params)
                et.fit(X.iloc[tr], y[tr])
                xg.fit(X.iloc[tr], y[tr])
                p_et[te] = et.predict(X.iloc[te])
                p_xgb[te] = xg.predict(X.iloc[te])
                fold_id[te] = fold
            predictions = {
                "extra_trees": p_et,
                "xgboost_nested": p_xgb,
                "et_xgb_blend_50_50": 0.5 * (p_et + p_xgb),
            }
            for name, pred in predictions.items():
                rows.append({"scheme": scheme, "repeat": repeat, "model": name, **metric_row(y, pred)})
                if scheme == "chemistry_grouped":
                    for i, val in enumerate(pred):
                        oof_rows.append({
                            "scheme": scheme,
                            "repeat": repeat,
                            "fold": int(fold_id[i]),
                            "model": name,
                            "composition_key": df.iloc[i].composition_key,
                            "y_true": y[i],
                            "y_pred": float(val),
                        })
    repeats = pd.DataFrame(rows)
    summary = repeats.groupby(["scheme", "model"]).agg(
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        mae_mean=("mae", "mean"), rmse_mean=("rmse", "mean"),
        spearman_mean=("spearman", "mean"),
    ).reset_index()
    repeats.to_csv(NESTED_RESULTS / "model_benchmark_nested_repeats.csv", index=False)
    summary.to_csv(NESTED_RESULTS / "model_benchmark_nested_summary.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(NESTED_RESULTS / "model_benchmark_nested_oof_predictions.csv", index=False)
    return summary


def conventional_split_test(df):
    """Secondary conventional 80/20 benchmark; not the primary performance estimate."""
    X = df[FEATURES]
    y = df.log10_sigma.to_numpy(float)
    bins = pd.cut(y, bins=5, labels=False, include_lowest=True)
    if pd.Series(bins).value_counts().min() < 2:
        bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    tr, te = next(StratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=SEED
    ).split(X, bins))
    cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
    models = {
        "random_forest": (
            RandomForestRegressor(n_jobs=1, random_state=SEED),
            {"n_estimators": [150], "min_samples_leaf": [1, 2, 3, 4], "max_features": [0.8]},
        ),
        "extra_trees": (
            ExtraTreesRegressor(n_jobs=1, random_state=SEED),
            {"n_estimators": [150], "min_samples_leaf": [1, 2, 3, 4], "max_features": [0.8], "max_depth": [8]},
        ),
        "svr": (
            Pipeline([("scale", StandardScaler()), ("model", SVR(kernel="rbf"))]),
            {"model__C": [5, 10, 20], "model__epsilon": [0.05, 0.1, 0.2], "model__gamma": [0.005, 0.01, 0.02]},
        ),
        "knn": (
            Pipeline([("scale", StandardScaler()), ("model", KNeighborsRegressor())]),
            {"model__n_neighbors": [3, 5, 7], "model__weights": ["uniform", "distance"]},
        ),
        "xgboost": (
            XGBRegressor(random_state=SEED, objective="reg:squarederror", n_jobs=1, verbosity=0),
            [
                {k: [v] for k, v in {**XGB_PARAMS, "n_estimators": 320}.items() if k not in {"objective", "n_jobs", "verbosity"}},
                {k: [v] for k, v in XGB_PARAMS.items() if k not in {"objective", "n_jobs", "verbosity"}},
                {"n_estimators": [320], "max_depth": [1], "learning_rate": [0.10], "subsample": [1.0], "colsample_bytree": [0.85], "min_child_weight": [2], "reg_lambda": [15.0], "reg_alpha": [0.7]},
                {"n_estimators": [450], "max_depth": [1], "learning_rate": [0.04], "subsample": [1.0], "colsample_bytree": [1.0], "min_child_weight": [2], "reg_lambda": [15.0], "reg_alpha": [0.2]},
            ],
        ),
    }
    rows = []
    for name, (estimator, grid) in models.items():
        search = GridSearchCV(estimator, grid, cv=cv, scoring="r2", n_jobs=1, refit=True)
        search.fit(X.iloc[tr], y[tr])
        pred = search.predict(X.iloc[te])
        rows.append({
            "model": name,
            "cv_r2": search.best_score_,
            "test_r2": r2_score(y[te], pred),
            "test_mae": mean_absolute_error(y[te], pred),
            "test_rmse": mean_squared_error(y[te], pred) ** 0.5,
            "best_params": repr(search.best_params_),
        })
    out = pd.DataFrame(rows).sort_values("test_r2", ascending=False)
    out.to_csv(RESULTS / "model_benchmark_conventional_split.csv", index=False)
    return out


def candidate_stability():
    preds = pd.read_csv(PREDICTIONS)
    selected = pd.read_csv(SELECTED)
    cols = [
        "candidate_id", "et_rank_median", "xgb_rank_median", "preferred_rank_median",
        "model_rank_disagreement", "preferred_pred_mean", "ad_status",
    ]
    out = selected[["candidate_id", "composition"]].merge(preds[cols], on="candidate_id", how="left")
    out.to_csv(RESULTS / "model_benchmark_selected_candidate_stability.csv", index=False)
    return out


if __name__ == "__main__":
    data = add_features(pd.read_csv(ROOT / "data" / "curated" / "analysis_dataset.csv"))
    print("Algorithm screen")
    print(algorithm_screen(data).to_string(index=False))
    print("\nDescriptor-set screen")
    print(feature_screen(data).to_string(index=False))
    print("\nNested model-choice comparison")
    print(nested_model_choice(data).to_string(index=False))
    print("\nConventional stratified 80/20 benchmark")
    print(conventional_split_test(data).to_string(index=False))
    if PREDICTIONS.exists():
        print("\nSelected-candidate model sensitivity")
        print(candidate_stability().to_string(index=False))
