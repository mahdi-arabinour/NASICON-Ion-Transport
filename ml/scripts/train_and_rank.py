#!/usr/bin/env python3
"""Train the 122-record ExtraTrees/XGBoost models and score 38,325 formulas.

Preserve separate ExtraTrees, XGBoost, and 50/50 blend scores, rank ranges,
and applicability-domain assessments. Physical simulation results are
not changed by this composition-only model fitting stage.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
from generate_features import add_features
from modeling import FEATURES, SEED, XGB_PARAMS, model

train = add_features(pd.read_csv(ROOT / "data" / "curated" / "analysis_dataset.csv"))
cand = add_features(pd.read_csv(ROOT / "screening" / "composition_space" / "candidate_universe.csv"))
X = train[FEATURES]
y = train.log10_sigma.to_numpy(float)
Xc = cand[FEATURES]

et_preds, xgb_preds, blend_preds = [], [], []
for k in range(10):
    seed = SEED + k * 37
    et = model("extra_trees", seed, 200)
    xg = XGBRegressor(random_state=seed + 10000, **XGB_PARAMS)
    et.fit(X, y)
    xg.fit(X, y)
    pe = et.predict(Xc)
    px = xg.predict(Xc)
    et_preds.append(pe)
    xgb_preds.append(px)
    blend_preds.append(0.5 * (pe + px))

PET = np.vstack(et_preds)
PXGB = np.vstack(xgb_preds)
PBLEND = np.vstack(blend_preds)


def ranks(pred_matrix):
    return np.argsort(np.argsort(-pred_matrix, axis=1), axis=1) + 1


RET, RXGB, RBLEND = ranks(PET), ranks(PXGB), ranks(PBLEND)

out = cand[["candidate_id", "composition", "composition_key", "in_122_training_data"]].copy()
# Constituent models.
out["et_pred_mean"] = PET.mean(0)
out["et_pred_sd"] = PET.std(0, ddof=1)
out["et_rank_median"] = np.median(RET, axis=0)
out["et_rank_min"] = RET.min(0)
out["et_rank_max"] = RET.max(0)
out["xgb_pred_mean"] = PXGB.mean(0)
out["xgb_pred_sd"] = PXGB.std(0, ddof=1)
out["xgb_rank_median"] = np.median(RXGB, axis=0)
out["xgb_rank_min"] = RXGB.min(0)
out["xgb_rank_max"] = RXGB.max(0)
# Finalized preferred predictor.
out["preferred_pred_mean"] = PBLEND.mean(0)
out["preferred_pred_sd"] = PBLEND.std(0, ddof=1)
out["preferred_rank_median"] = np.median(RBLEND, axis=0)
out["preferred_rank_min"] = RBLEND.min(0)
out["preferred_rank_max"] = RBLEND.max(0)
out["preferred_top10_freq"] = (RBLEND <= 10).mean(0)
out["preferred_top50_freq"] = (RBLEND <= 50).mean(0)
out["model_rank_disagreement"] = np.abs(out["et_rank_median"] - out["xgb_rank_median"])

# Applicability-domain diagnostic in standardized descriptor space.
scaler = StandardScaler().fit(X)
Xt = scaler.transform(X)
Xcand = scaler.transform(Xc)
train_nn = NearestNeighbors(n_neighbors=2).fit(Xt)
train_d = train_nn.kneighbors(Xt)[0][:, -1]
q95 = float(np.quantile(train_d, 0.95))
q99 = float(np.quantile(train_d, 0.99))
nn = NearestNeighbors(n_neighbors=5).fit(Xt)
dist = nn.kneighbors(Xcand)[0]
mins = X.min().to_numpy()
maxs = X.max().to_numpy()
raw = Xc.to_numpy()
outside = ((raw < mins) | (raw > maxs)).sum(axis=1)
out["nn1_zdist"] = dist[:, 0]
out["nn5_mean_zdist"] = dist.mean(axis=1)
out["features_outside_training_range"] = outside
out["ad_status"] = np.where(
    (out.nn1_zdist <= q95) & (outside == 0),
    "inside",
    np.where((out.nn1_zdist <= q99) & (outside <= 1), "boundary", "outside"),
)

out = out.sort_values(
    ["preferred_rank_median", "preferred_pred_mean"], ascending=[True, False]
)
out.to_csv(ROOT / "screening" / "predictions" / "candidate_predictions.csv", index=False)
print(out.head(20).to_string(index=False))
