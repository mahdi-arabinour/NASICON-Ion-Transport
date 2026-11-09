#!/usr/bin/env python3
"""Generate publication-oriented pre-CHGNet figures from released CSV results."""
from pathlib import Path
import argparse
import json
import re
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap
from sklearn.inspection import partial_dependence
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))
from generate_features import add_features
from modeling import FEATURES, SEED, XGB_PARAMS, model

RES = ROOT / "ml" / "results" / "model_comparison"
parser = argparse.ArgumentParser(description='Regenerate the older ML analysis figure edition without altering final manuscript images')
parser.add_argument('--output-dir', type=Path, required=True, help='Output directory outside the frozen repository')
options = parser.parse_args()
OUT = options.output_dir.expanduser().resolve()
MAIN = OUT / "main"
SUPP = OUT / "supplementary"
for path in (MAIN, SUPP):
    path.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.labelsize": 8.4,
    "axes.titlesize": 9.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

COL = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#222222",
    "gray": "#777777",
    "light": "#D9D9D9",
    "verylight": "#F2F2F2",
}


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.7)
    ax.grid(False)


def panel(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="top", ha="left")


def save(fig, stem, where=MAIN):
    for ext, dpi in [("pdf", None), ("svg", None), ("png", 300)]:
        kwargs = {}
        if dpi:
            kwargs["dpi"] = dpi
        fig.savefig(where / f"{stem}.{ext}", **kwargs)
    plt.close(fig)


def compact_formula(text):
    return re.sub(r"O12$", "", str(text))


D = pd.read_csv(ROOT / "data" / "curated" / "analysis_dataset.csv")
S = pd.read_csv(ROOT / "data" / "literature" / "source_references.csv")
F = pd.read_csv(ROOT / "ml" / "results" / "grouped_validation" / "analysis_features.csv")
ALG = pd.read_csv(RES / "model_benchmark_algorithm_summary.csv")
FSET = pd.read_csv(RES / "model_benchmark_feature_summary.csv")
NEST = pd.read_csv(ROOT / "ml" / "results" / "nested_cv" / "model_benchmark_nested_summary.csv")
NOOF = pd.read_csv(ROOT / "ml" / "results" / "nested_cv" / "model_benchmark_nested_oof_predictions.csv")
MCR = pd.read_csv(RES / "model_comparison_repeats.csv")
OOF = pd.read_csv(ROOT / "ml" / "results" / "grouped_validation" / "oof_predictions.csv")
TS = pd.read_csv(ROOT / "ml" / "results" / "sensitivity" / "target_sensitivity_summary.csv")
NULL = pd.read_csv(RES / "null_distribution.csv")
NULLMETA = json.loads((RES / "null_test.json").read_text())
CONF = pd.read_csv(ROOT / "ml" / "results" / "conformal" / "conformal_group_heldout_predictions.csv")
CONFR = pd.read_csv(ROOT / "ml" / "results" / "conformal" / "conformal_group_heldout_summary_by_repeat.csv")
CP = pd.read_csv(ROOT / "screening" / "predictions" / "candidate_predictions.csv")
SEL = pd.read_csv(ROOT / "screening" / "selected_10" / "selected_candidates.csv")
CONV = pd.read_csv(RES / "model_benchmark_conventional_split.csv")

FLAB = {
    "mobile_na": "Na content",
    "m_site_radius_mean": "Mean M-site radius",
    "m_site_radius_std": "M-site radius spread",
    "m_site_entropy": "M-site configurational entropy",
    "m_site_en_var": "M-site electronegativity variance",
    "m_site_ox_mean": "Mean M-site oxidation state",
    "m_site_aliovalent_fraction": "Aliovalent M-site fraction",
    "m_site_species_count": "M-site species count",
    "si_fraction": "Si fraction",
    "bond_ionicity_mean": "Mean bond ionicity",
}

# Fit finalized models once for descriptive SHAP/PDP analysis.
X = F[FEATURES]
y = F.log10_sigma.to_numpy(float)
et_full = model("extra_trees", SEED, 200)
xg_full = XGBRegressor(random_state=SEED, **XGB_PARAMS)
et_full.fit(X, y)
xg_full.fit(X, y)
shap_et = np.asarray(shap.TreeExplainer(et_full).shap_values(X))
shap_xg = np.asarray(shap.TreeExplainer(xg_full).shap_values(X))
shap_blend = 0.5 * (shap_et + shap_xg)
shap_imp = np.abs(shap_blend).mean(axis=0)
shap_summary = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": shap_imp})
shap_summary.to_csv(RES / "preferred_ensemble_shap_summary.csv", index=False)

# -----------------------------------------------------------------------------
# FIGURE 1: Discovery framework + experimental landscape
# -----------------------------------------------------------------------------
fig = plt.figure(figsize=(7.15, 5.75), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[0.82, 1.0])
ax = fig.add_subplot(gs[0, :])
ax.set_axis_off()
panel(ax, "a", x=-0.02, y=1.04)
ax.set_title("Leakage-resistant NASICON discovery framework", pad=3)
steps = [
    (f"{len(S)}\nmeasurements", COL["sky"]),
    (f"{len(D)}\ncompositions", COL["sky"]),
    ("10 ML\nfeatures", COL["green"]),
    ("ET + XGB\nblend", COL["green"]),
    ("38,325\nformulas", COL["orange"]),
    ("10 fixed\n100 orderings", COL["orange"]),
    ("CHGNet\nthen DFT", COL["purple"]),
]
xs = np.linspace(0.075, 0.925, len(steps))
for i, ((label, color), x0) in enumerate(zip(steps, xs)):
    w = 0.105 if i < 6 else 0.125
    box = FancyBboxPatch(
        (x0 - w / 2, 0.42), w, 0.30,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        transform=ax.transAxes, facecolor=color, edgecolor="white",
        linewidth=0.8, alpha=1.0, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x0, 0.57, label, transform=ax.transAxes, ha="center", va="center",
            fontsize=7.0, color="white" if color != COL["sky"] else COL["black"], zorder=3)
    if i < len(steps) - 1:
        arrow = FancyArrowPatch(
            (x0 + w / 2 + 0.006, 0.57),
            (xs[i + 1] - (0.105 if i + 1 < 6 else 0.125) / 2 - 0.006, 0.57),
            transform=ax.transAxes, arrowstyle="-|>", mutation_scale=9,
            linewidth=0.9, color=COL["gray"], zorder=-5,
        )
        ax.add_patch(arrow)
ax.text(0.43, 0.23, "chemistry-grouped | publication-grouped | connected stress test",
        transform=ax.transAxes, ha="center", va="center", fontsize=7.1,
        color=COL["black"])
ax.text(0.43, 0.10, "nested model choice + group-aware conformal calibration",
        transform=ax.transAxes, ha="center", va="center", fontsize=7.1,
        color=COL["black"])
ax.plot([0.845, 0.845], [0.05, 0.85], transform=ax.transAxes, color=COL["gray"],
        ls="--", lw=0.8)
ax.text(0.85, 0.87, "pre-CHGNet release boundary", transform=ax.transAxes,
        fontsize=6.6, color=COL["gray"], ha="left")

ax = fig.add_subplot(gs[1, 0]); panel(ax, "b")
ax.hist(D.log10_sigma, bins=14, color=COL["blue"], alpha=0.86,
        edgecolor="white", linewidth=0.5)
ax.axvline(D.log10_sigma.median(), color=COL["black"], ls="--", lw=1)
ax.set_xlabel(r"log$_{10}$ conductivity (S cm$^{-1}$)")
ax.set_ylabel("Unique compositions")
ax.set_title("Experimental target distribution")
clean(ax)

ax = fig.add_subplot(gs[1, 1]); panel(ax, "c")
counts = D.chemistry_group.value_counts().sort_values(ascending=False).head(10).sort_values()
ax.barh(counts.index, counts.values, color=COL["green"], alpha=0.85)
ax.set_xlabel("Unique compositions")
ax.set_title("Largest chemistry families")
clean(ax)

ax = fig.add_subplot(gs[1, 2]); panel(ax, "d")
sc = ax.scatter(F.si_fraction, F.mobile_na, c=F.log10_sigma, cmap="viridis",
                s=22 + 12 * np.clip(F.n_measurements - 1, 0, 4),
                edgecolor="white", linewidth=0.3, alpha=0.9)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label(r"log$_{10}$ conductivity")
ax.set_xlabel("Si fraction")
ax.set_ylabel("Na per formula unit")
ax.set_title("Measured composition space")
clean(ax)
save(fig, "Fig01_discovery_framework_and_data")

# -----------------------------------------------------------------------------
# FIGURE 2: Validation, algorithms, descriptor audit
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(7.15, 5.8), constrained_layout=True)
ax = axs[0, 0]; panel(ax, "a")
q = NOOF[(NOOF.scheme == "chemistry_grouped") & (NOOF.model == "et_xgb_blend_50_50")]
agg = q.groupby("composition_key").agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).reset_index()
ax.scatter(agg.y_true, agg.y_pred, s=25, color=COL["blue"], alpha=0.78,
           edgecolor="white", linewidth=0.35)
lo = min(agg.y_true.min(), agg.y_pred.min()); hi = max(agg.y_true.max(), agg.y_pred.max())
ax.plot([lo, hi], [lo, hi], "--", color=COL["black"], lw=0.9)
met = NEST[(NEST.scheme == "chemistry_grouped") & (NEST.model == "et_xgb_blend_50_50")].iloc[0]
ax.text(0.04, 0.96, f"nested grouped R² = {met.r2_mean:.3f} ± {met.r2_sd:.3f}\n"
        f"MAE = {met.mae_mean:.3f}; Spearman = {met.spearman_mean:.3f}",
        transform=ax.transAxes, va="top", fontsize=7.2)
ax.set_xlabel(r"Measured log$_{10}$ conductivity")
ax.set_ylabel(r"OOF predicted log$_{10}$ conductivity")
ax.set_title("Preferred ensemble: unseen chemistry")
clean(ax)

ax = axs[0, 1]; panel(ax, "b")
alg_order = ["xgboost", "extra_trees", "svr", "random_forest", "knn"]
alg_labels = ["XGB", "ET", "SVR", "RF", "KNN"]
qa = ALG.set_index("model").loc[alg_order]
pos = np.arange(len(qa))
bar_colors = [COL["orange"], COL["blue"], COL["green"], COL["gray"], COL["purple"]]
ax.bar(pos, qa.r2_mean, yerr=qa.r2_sd, capsize=2.5, color=bar_colors, alpha=0.9)
ax.axhline(0, color=COL["black"], lw=0.6)
ax.set_xticks(pos, alg_labels)
ax.set_ylabel(r"Repeated chemistry-grouped $R^2$")
ax.set_ylim(0.35, 0.70)
mlp_row = ALG[ALG.model == "mlp"].iloc[0]
ax.text(0.98, 0.05, f"MLP unstable: R² = {mlp_row.r2_mean:.2f} ± {mlp_row.r2_sd:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.7, color=COL["red"])
ax.set_title("Algorithm audit under unseen chemistry")
clean(ax)

ax = axs[1, 0]; panel(ax, "c")
scheme_order = ["chemistry_grouped", "publication_grouped", "chemistry_publication_connected"]
scheme_labels = ["Chemistry", "Publication", "Connected\nstress test"]
models = ["extra_trees", "xgboost_nested", "et_xgb_blend_50_50"]
model_labels = ["Extra Trees", "XGBoost", "50/50 blend"]
model_colors = [COL["blue"], COL["orange"], COL["green"]]
width = 0.23
for j, (m, lab, col) in enumerate(zip(models, model_labels, model_colors)):
    qm = NEST[NEST.model == m].set_index("scheme").loc[scheme_order]
    ax.bar(np.arange(3) + (j - 1) * width, qm.r2_mean, width,
           yerr=qm.r2_sd, capsize=2, label=lab, color=col, alpha=0.88)
ax.set_xticks(np.arange(3), scheme_labels)
ax.set_ylim(0.45, 0.70)
ax.set_ylabel(r"Nested $R^2$")
ax.set_title("Generalization across leakage controls")
ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=6.5)
clean(ax)

ax = axs[1, 1]; panel(ax, "d")
fs_order = ["chemistry_grouped", "publication_grouped", "chemistry_publication_connected"]
compact = FSET[FSET.feature_set == "compact_10"].set_index("scheme").loc[fs_order]
expanded = FSET[FSET.feature_set == "composition_stats_18"].set_index("scheme").loc[fs_order]
xx = np.arange(3)
ax.bar(xx - 0.18, compact.r2_mean, 0.36, yerr=compact.r2_sd, capsize=2,
       color=COL["blue"], alpha=0.88, label="Compact 10")
ax.bar(xx + 0.18, expanded.r2_mean, 0.36, yerr=expanded.r2_sd, capsize=2,
       color=COL["light"], edgecolor=COL["gray"], alpha=0.95, label="Expanded 18")
ax.set_xticks(xx, scheme_labels)
ax.set_ylim(0.50, 0.69)
ax.set_ylabel(r"XGBoost $R^2$")
ax.set_title("Feature-engineering audit rejects added complexity")
ax.legend(frameon=False, loc="lower left")
clean(ax)
save(fig, "Fig02_validation_and_model_audit")

# -----------------------------------------------------------------------------
# FIGURE 3: Ensemble interpretability + non-random signal
# -----------------------------------------------------------------------------
fig = plt.figure(figsize=(8.2, 6.1), constrained_layout=True)
gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.05, 1.10])
order_idx = np.argsort(shap_imp)[::-1]
top_idx = order_idx[:6]

ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
ypos = np.arange(len(top_idx))[::-1]
ax.barh(ypos, shap_imp[top_idx][::-1], color=COL["blue"], alpha=0.88)
ax.set_yticks(ypos, [FLAB[FEATURES[i]] for i in top_idx][::-1])
ax.set_xlabel("Mean |ensemble SHAP|\n(log$_{10}$ S cm$^{-1}$)")
ax.set_title("Ensemble SHAP importance", fontsize=8.2)
clean(ax)

ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
# Compact beeswarm-style plot: jittered rows; color is standardized feature value.
rng = np.random.default_rng(SEED)
for row, idx in enumerate(top_idx[::-1]):
    vals = shap_blend[:, idx]
    feat = F[FEATURES[idx]].to_numpy(float)
    z = (feat - np.nanmin(feat)) / max(np.nanmax(feat) - np.nanmin(feat), 1e-12)
    jitter = rng.normal(0, 0.08, len(vals))
    ax.scatter(vals, np.full(len(vals), row) + jitter, c=z, cmap="coolwarm",
               vmin=0, vmax=1, s=11, alpha=0.70, edgecolor="none")
ax.axvline(0, color=COL["gray"], lw=0.7)
ax.set_yticks(np.arange(len(top_idx)), [FLAB[FEATURES[i]] for i in top_idx[::-1]])
ax.set_xlabel("Ensemble SHAP value")
ax.set_title("SHAP directionality", fontsize=8.2)
clean(ax)

ax = fig.add_subplot(gs[0, 2]); panel(ax, "c")
ax.hist(NULL.null_r2, bins=18, color=COL["blue"], alpha=0.48, edgecolor=COL["gray"], linewidth=0.35)
obs = float(NULLMETA["observed_grouped_r2"])
ax.axvline(obs, color=COL["red"], lw=2)
pval = float(NULLMETA.get("empirical_p", NULLMETA.get("empirical_p_value", NULLMETA.get("p_value", np.nan))))
ax.text(0.04, 0.95, f"observed grouped R² = {obs:.2f}\nempirical p = {pval:.4f}",
        transform=ax.transAxes, va="top", fontsize=7.1)
ax.axvline(float(NULL.null_r2.mean()), color=COL["gray"], lw=1.0, ls="--")
ax.set_xlim(-0.45, 0.68)
ax.set_xlabel(r"Target-permutation $R^2$")
ax.set_ylabel("Permutations")
ax.set_title("Grouped null test", fontsize=8.2)
clean(ax)

# Partial dependence for the three strongest ensemble features.
for j, idx in enumerate(top_idx[:3]):
    ax = fig.add_subplot(gs[1, j]); panel(ax, chr(ord("d") + j))
    feat = FEATURES[idx]
    pd_et = partial_dependence(et_full, X, [idx], kind="average", grid_resolution=40)
    pd_xg = partial_dependence(xg_full, X, [idx], kind="average", grid_resolution=40)
    xgrid = pd_et["grid_values"][0]
    # Grids are usually identical; interpolate XGB if needed.
    y_et = pd_et["average"][0]
    xg_grid = pd_xg["grid_values"][0]
    y_xg = np.interp(xgrid, xg_grid, pd_xg["average"][0])
    avg = 0.5 * (y_et + y_xg)
    ax.plot(xgrid, avg, color=[COL["green"], COL["orange"], COL["purple"]][j], lw=1.8)
    ymin, ymax = avg.min(), avg.max(); span = max(ymax - ymin, 0.05)
    ax.plot(F[feat], np.full(len(F), ymin - 0.06 * span), "|", color=COL["gray"],
            alpha=0.25, markersize=4)
    ax.set_xlabel(FLAB[feat])
    ax.set_ylabel("Ensemble response\n(log$_{10}$ S cm$^{-1}$)")
    ax.set_title(FLAB[feat], fontsize=8.2)
    clean(ax)
save(fig, "Fig03_ensemble_interpretability_and_signal")

# -----------------------------------------------------------------------------
# FIGURE 4: Robustness, experimental heterogeneity, conformal calibration
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(7.15, 5.8), constrained_layout=True)
ax = axs[0, 0]; panel(ax, "a")
nom = np.array([0.80, 0.90])
emp = np.array([CONFR.coverage80.mean(), CONFR.coverage90.mean()])
emp_sd = np.array([CONFR.coverage80.std(ddof=1), CONFR.coverage90.std(ddof=1)])
ax.plot([0.76, 0.97], [0.76, 0.97], "--", color=COL["gray"], lw=0.9)
ax.errorbar(nom, emp, yerr=emp_sd, fmt="o", capsize=3, color=COL["blue"], ms=5)
for n, e in zip(nom, emp):
    ax.annotate(f"{e:.3f}", (n, e), xytext=(4, 4), textcoords="offset points", fontsize=7)
ax.set_xlim(0.76, 0.94); ax.set_ylim(0.76, 0.99)
ax.set_xlabel("Nominal coverage")
ax.set_ylabel("Held-out chemistry coverage")
ax.set_title("Nested group-conformal calibration")
clean(ax)

ax = axs[0, 1]; panel(ax, "b")
q0 = CONF[CONF.repeat == 0].copy().sort_values("y_true").reset_index(drop=True)
# Thin to 36 evenly spaced examples for visual legibility.
ids = np.unique(np.linspace(0, len(q0) - 1, min(36, len(q0))).astype(int))
q0 = q0.iloc[ids].reset_index(drop=True)
xx = np.arange(len(q0))
covered = q0.covered90.astype(bool).to_numpy()
cols = np.where(covered, COL["blue"], COL["red"])
for i, row in q0.iterrows():
    ax.vlines(i, row.y_pred - row.q90_log10, row.y_pred + row.q90_log10,
              color=cols[i], lw=1.0, alpha=0.75)
ax.scatter(xx, q0.y_pred, s=12, color=COL["black"], zorder=3, label="prediction")
ax.scatter(xx, q0.y_true, s=13, facecolor="white", edgecolor=COL["orange"],
           linewidth=0.8, zorder=4, label="measured")
ax.set_xlabel("Held-out compositions (sorted by measured value)")
ax.set_ylabel(r"log$_{10}$ conductivity")
ax.set_title("90% intervals on unseen chemistry")
ax.legend(frameon=False, ncol=2, loc="lower right")
clean(ax)

ax = axs[1, 0]; panel(ax, "c")
torder = ["primary_all_20_30C", "exact_25C", "explicit_total", "explicit_total_exact_25C"]
tl = ["All 20-30 C", "Exact 25 C", "Explicit total", "Total + 25 C"]
chem = TS[TS.scheme == "chemistry_grouped"].set_index("dataset").loc[torder]
pub = TS[TS.scheme == "publication_grouped"].set_index("dataset").loc[torder]
xx = np.arange(4)
ax.bar(xx - 0.18, chem.r2_mean, 0.36, yerr=chem.r2_sd, capsize=2,
       color=COL["blue"], alpha=0.88, label="Chemistry grouped")
ax.bar(xx + 0.18, pub.r2_mean, 0.36, yerr=pub.r2_sd, capsize=2,
       color=COL["green"], alpha=0.88, label="Publication grouped")
ax.axhline(0, color=COL["gray"], lw=0.6)
ax.set_xticks(xx, tl, rotation=18, ha="right")
ax.set_ylabel(r"$R^2$")
ax.set_title("Target-definition sensitivity")
ax.legend(frameon=False, loc="lower left")
clean(ax)

ax = axs[1, 1]; panel(ax, "d")
dup = D[D.n_measurements > 1].copy()
ax.scatter(dup.duplicate_log10_range, dup.n_measurements, s=25,
           color=COL["orange"], alpha=0.75, edgecolor="white", linewidth=0.3)
ax.axvline(dup.duplicate_log10_range.median(), color=COL["gray"], ls="--", lw=0.8)
ax.set_xlabel("Within-composition literature range\n(log$_{10}$ conductivity)")
ax.set_ylabel("Accepted measurements")
ax.set_title("Observed experimental heterogeneity")
clean(ax)
save(fig, "Fig04_uncertainty_and_target_robustness")

# -----------------------------------------------------------------------------
# FIGURE 5: Candidate triage + model disagreement
# -----------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(7.15, 6.1), constrained_layout=True)
selected_ids = set(SEL.candidate_id)
selp = SEL[["shortlist_priority", "candidate_id", "composition"]].merge(
    CP, on=["candidate_id", "composition"], how="left"
).sort_values("preferred_rank_median")

ax = axs[0, 0]; panel(ax, "a")
ax.scatter(CP.nn1_zdist, CP.preferred_pred_mean, s=7, color=COL["gray"], alpha=0.14,
           rasterized=True)
ax.scatter(selp.nn1_zdist, selp.preferred_pred_mean, s=38, color=COL["orange"],
           edgecolor="white", linewidth=0.5, label="Advanced to structure screen", zorder=4)
ax.set_xlabel("Nearest-neighbor distance\nin standardized descriptor space")
ax.set_ylabel(r"Preferred-ensemble log$_{10}$ conductivity")
ax.set_title("Prediction-applicability trade space")
ax.legend(frameon=False, loc="lower left")
clean(ax)

ax = axs[0, 1]; panel(ax, "b")
# Rank scatter on logarithmic axes with selected candidates emphasized.
ax.scatter(CP.et_rank_median, CP.xgb_rank_median, s=7, color=COL["gray"], alpha=0.12,
           rasterized=True)
ax.scatter(selp.et_rank_median, selp.xgb_rank_median, s=40, color=COL["orange"],
           edgecolor="white", linewidth=0.5, zorder=4)
max_rank = max(CP.et_rank_median.max(), CP.xgb_rank_median.max())
ax.plot([1, max_rank], [1, max_rank], "--", color=COL["black"], lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log")
rho = spearmanr(CP.et_rank_median, CP.xgb_rank_median).statistic
ax.text(0.04, 0.95, f"all-candidate Spearman rho = {rho:.3f}", transform=ax.transAxes,
        va="top", fontsize=6.7, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
ax.set_xlabel("Extra Trees median rank")
ax.set_ylabel("XGBoost median rank")
ax.set_title("Model-choice disagreement is explicit")
clean(ax)

ax = axs[1, 0]; panel(ax, "c")
ypos = np.arange(len(selp))
for i, (_, row) in enumerate(selp.iterrows()):
    ax.hlines(i, min(row.et_rank_median, row.xgb_rank_median),
              max(row.et_rank_median, row.xgb_rank_median), color=COL["light"], lw=2)
ax.scatter(selp.et_rank_median, ypos, color=COL["blue"], s=22, label="Extra Trees", zorder=3)
ax.scatter(selp.xgb_rank_median, ypos, color=COL["orange"], s=22, marker="s", label="XGBoost", zorder=3)
ax.scatter(selp.preferred_rank_median, ypos, color=COL["green"], s=26, marker="D", label="50/50 blend", zorder=4)
labels = [f"C{int(p)}" for p in selp.shortlist_priority]
ax.set_yticks(ypos, labels)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Median rank among 38,325 candidates (log scale)")
ax.set_title("Ten-candidate rank sensitivity")
ax.set_ylim(len(selp) - 0.5, -1.15)
ax.legend(frameon=False, ncol=3, fontsize=5.8, loc="upper right")
clean(ax)

ax = axs[1, 1]; panel(ax, "d")
lo_pred = np.minimum(selp.et_pred_mean, selp.xgb_pred_mean)
hi_pred = np.maximum(selp.et_pred_mean, selp.xgb_pred_mean)
xerr = np.vstack([selp.preferred_pred_mean - lo_pred, hi_pred - selp.preferred_pred_mean])
ax.errorbar(selp.preferred_pred_mean, ypos, xerr=xerr, fmt="D", ms=4,
            color=COL["green"], ecolor=COL["gray"], capsize=2,
            label="blend with ET-XGB span")
ax.set_yticks(ypos, labels)
ax.invert_yaxis()
ax.set_xlabel(r"Predicted log$_{10}$ conductivity (S cm$^{-1}$)")
ax.set_title("Prediction magnitude + model span")
clean(ax)
save(fig, "Fig05_candidate_prioritization_and_model_disagreement")

# -----------------------------------------------------------------------------
# SUPPLEMENTARY FIGURES
# -----------------------------------------------------------------------------
# S1 repeated validation distributions for preferred fixed blend.
fig, axs = plt.subplots(1, 3, figsize=(7.15, 2.6), constrained_layout=True)
for i, (scheme, title) in enumerate(zip(
    ["chemistry_grouped", "publication_grouped", "chemistry_publication_connected"],
    ["Chemistry grouped", "Publication grouped", "Connected stress test"],
)):
    ax = axs[i]; panel(ax, chr(97 + i))
    q = MCR[(MCR.scheme == scheme) & (MCR.model == "et_xgb_blend")]
    jitter = np.random.default_rng(20 + i).normal(0, 0.035, len(q))
    ax.boxplot(q.r2, positions=[0], widths=0.35, patch_artist=True,
               boxprops=dict(facecolor=COL["sky"], alpha=0.55),
               medianprops=dict(color=COL["black"]))
    ax.scatter(jitter, q.r2, s=14, color=COL["blue"], alpha=0.7)
    ax.set_xticks([]); ax.set_ylabel(r"$R^2$" if i == 0 else "")
    ax.set_title(title); clean(ax)
save(fig, "FigS01_validation_repeat_distributions", SUPP)

# S2 residual diagnostics.
fig, axs = plt.subplots(1, 3, figsize=(7.15, 2.7), constrained_layout=True)
for i, (scheme, title) in enumerate(zip(
    ["chemistry_grouped", "publication_grouped", "chemistry_publication_connected"],
    ["Chemistry grouped", "Publication grouped", "Connected stress test"],
)):
    ax = axs[i]; panel(ax, chr(97 + i))
    q = OOF[(OOF.scheme == scheme) & (OOF.model == "et_xgb_blend")]
    aggq = q.groupby("composition_key").agg(y_true=("y_true", "first"), pred=("y_pred", "mean")).reset_index()
    residual = aggq.y_true - aggq.pred
    ax.scatter(aggq.pred, residual, s=17, color=COL["blue"], alpha=0.7,
               edgecolor="white", linewidth=0.25)
    ax.axhline(0, color=COL["black"], ls="--", lw=0.8)
    ax.set_xlabel("Mean OOF prediction")
    ax.set_ylabel("Residual" if i == 0 else "")
    ax.set_title(title); clean(ax)
save(fig, "FigS02_residual_diagnostics", SUPP)

# S3 duplicate measurement variability.
fig, axs = plt.subplots(1, 2, figsize=(7.15, 3.0), constrained_layout=True)
ax = axs[0]; panel(ax, "a")
dup = D[D.n_measurements > 1].sort_values("duplicate_log10_range")
yd = np.arange(len(dup))
ax.hlines(yd, np.log10(dup.sigma_min), np.log10(dup.sigma_max), color=COL["gray"], lw=1.5)
ax.plot(dup.log10_sigma, yd, "o", color=COL["blue"], ms=3.5)
ax.set_yticks(yd, [compact_formula(c) for c in dup.composition], fontsize=5.5)
ax.set_xlabel(r"log$_{10}$ conductivity")
ax.set_title("Repeated-composition literature spread")
clean(ax)
ax = axs[1]; panel(ax, "b")
ax.scatter(D.n_measurements, D.duplicate_log10_range, s=23, color=COL["orange"], alpha=0.75)
ax.set_xlabel("Accepted measurements per composition")
ax.set_ylabel("Within-composition log range")
ax.set_title("Measurement heterogeneity")
clean(ax)
save(fig, "FigS03_duplicate_measurement_variability", SUPP)

# S4 metadata.
fig, axs = plt.subplots(1, 2, figsize=(7.15, 3.0), constrained_layout=True)
ax = axs[0]; panel(ax, "a")
def compcat(v):
    s = str(v).lower()
    if "total" in s:
        return "Explicit total"
    if "not_reported" in s or "not reported" in s or "pending" in s:
        return "Component unspecified"
    return "Reported ionic"
cc = S.conductivity_component.map(compcat).value_counts()
ax.bar(cc.index, cc.values, color=[COL["green"], COL["gray"], COL["blue"]][:len(cc)])
ax.set_ylabel("Measurements"); ax.tick_params(axis="x", rotation=18)
ax.set_title("Conductivity-component reporting"); clean(ax)
ax = axs[1]; panel(ax, "b")
ec = S.evidence_class.replace({
    "A1_FULL_PRIMARY_VERIFIED": "A1: author-verified",
}).value_counts()
ax.bar(ec.index, ec.values, color=[COL["blue"]] * len(ec))
ax.set_ylim(0, max(130, 1.12 * ec.max()))
ax.set_xlim(-0.85, 0.85)
for index, value in enumerate(ec.values):
    ax.text(index, value + 2, f"n={value}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("Measurements"); ax.tick_params(axis="x", rotation=8)
ax.set_title("Author-confirmed source evidence"); clean(ax)
save(fig, "FigS04_measurement_metadata", SUPP)

# S5 conventional split benchmark.
fig, ax = plt.subplots(figsize=(7.15, 3.1), constrained_layout=True); panel(ax, "a")
qc = CONV.sort_values("test_r2", ascending=False)
ax.bar(np.arange(len(qc)), qc.test_r2, color=[COL["orange"], COL["blue"], COL["green"], COL["gray"], COL["purple"]][:len(qc)])
ax.set_xticks(np.arange(len(qc)), qc.model.str.replace("_", " "), rotation=15, ha="right")
ax.set_ylabel(r"Held-out test $R^2$")
ax.set_title("Secondary stratified 80/20 benchmark")
clean(ax)
save(fig, "FigS05_conventional_split_benchmark", SUPP)

# S6 conformal repeat stability.
fig, axs = plt.subplots(1, 2, figsize=(7.15, 3.0), constrained_layout=True)
ax = axs[0]; panel(ax, "a")
ax.plot(CONFR.repeat, CONFR.coverage80, "o-", label="80%", color=COL["sky"])
ax.plot(CONFR.repeat, CONFR.coverage90, "s-", label="90%", color=COL["blue"])
ax.axhline(0.8, ls="--", color=COL["sky"], lw=0.8); ax.axhline(0.9, ls="--", color=COL["blue"], lw=0.8)
ax.set_xlabel("Repeat"); ax.set_ylabel("Held-out coverage"); ax.set_ylim(0.76, 1.01)
ax.legend(frameon=False); ax.set_title("Coverage stability"); clean(ax)
ax = axs[1]; panel(ax, "b")
ax.plot(CONFR.repeat, CONFR.q80_median, "o-", label="80%", color=COL["sky"])
ax.plot(CONFR.repeat, CONFR.q90_median, "s-", label="90%", color=COL["orange"])
ax.set_xlabel("Repeat"); ax.set_ylabel("Median half-width (log units)")
ax.legend(frameon=False); ax.set_title("Calibrated interval widths"); clean(ax)
save(fig, "FigS06_conformal_repeat_stability", SUPP)

# S7 candidate domain summary.
fig, axs = plt.subplots(1, 2, figsize=(7.15, 3.0), constrained_layout=True)
ax = axs[0]; panel(ax, "a")
ax.hist(CP.preferred_pred_mean, bins=45, color=COL["light"], edgecolor="white")
for value in selp.preferred_pred_mean:
    ax.axvline(value, color=COL["red"], alpha=0.28, lw=0.7)
ax.set_xlabel("Preferred-ensemble predicted log conductivity"); ax.set_ylabel("Candidates")
ax.set_title("38,325-candidate score distribution"); clean(ax)
ax = axs[1]; panel(ax, "b")
ad = CP.ad_status.value_counts().reindex(["inside", "boundary", "outside"]).fillna(0)
ax.bar(ad.index, ad.values, color=[COL["green"], COL["orange"], COL["red"]])
ax.set_ylabel("Candidates"); ax.set_title("Applicability-domain classification"); clean(ax)
save(fig, "FigS07_candidate_domain_summary", SUPP)

# S8 selected candidate rank disagreement.
fig, ax = plt.subplots(figsize=(7.15, 3.7), constrained_layout=True); panel(ax, "a")
q = selp.sort_values("model_rank_disagreement", ascending=False)
yq = np.arange(len(q))
ax.barh(yq, q.model_rank_disagreement, color=COL["purple"], alpha=0.82)
ax.set_yticks(yq, [f"C{int(p)}  {compact_formula(c)}" for p, c in zip(q.shortlist_priority, q.composition)])
ax.invert_yaxis(); ax.set_xlabel("|ET median rank - XGB median rank|")
ax.set_title("Model-choice sensitivity among advanced candidates"); clean(ax)
save(fig, "FigS08_selected_candidate_rank_robustness", SUPP)

# S9 all descriptor-target relationships.
fig, axs = plt.subplots(2, 5, figsize=(7.15, 4.2), constrained_layout=True)
for i, feat in enumerate(FEATURES):
    ax = axs.flat[i]
    ax.scatter(F[feat], F.log10_sigma, s=9, alpha=0.42, color=COL["blue"])
    z = F[[feat, "log10_sigma"]].dropna().sort_values(feat)
    z["bin"] = pd.qcut(z[feat], q=min(5, z[feat].nunique()), duplicates="drop")
    g = z.groupby("bin", observed=True).agg(x=(feat, "median"), yy=("log10_sigma", "median")).reset_index()
    ax.plot(g.x, g.yy, "o-", color=COL["orange"], lw=1.0, ms=3)
    ax.set_title(FLAB[feat], fontsize=7.3)
    ax.set_ylabel("log conductivity" if i % 5 == 0 else "")
    clean(ax)
save(fig, "FigS09_descriptor_target_relationships", SUPP)

# S10 advanced candidates in measured composition space.
fig, ax = plt.subplots(figsize=(7.15, 3.6), constrained_layout=True); panel(ax, "a")
ax.scatter(F.si_fraction, F.mobile_na, c=F.log10_sigma, cmap="viridis", s=23,
           alpha=0.58, edgecolor="none", label="Training compositions")
candfeat = add_features(pd.read_csv(ROOT / "screening" / "composition_space" / "candidate_universe.csv"))[["candidate_id", "si_fraction", "mobile_na"]]
ssel = SEL[["shortlist_priority", "candidate_id", "composition"]].merge(candfeat, on="candidate_id", how="left")
ax.scatter(ssel.si_fraction, ssel.mobile_na, s=58, facecolor="none", edgecolor=COL["red"],
           linewidth=1.2, label="Advanced candidates")
for _, row in ssel.iterrows():
    ax.annotate(f"C{int(row.shortlist_priority)}", (row.si_fraction, row.mobile_na),
                xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=COL["red"])
ax.set_xlabel("Si fraction"); ax.set_ylabel("Na per formula unit")
ax.set_title("Advanced candidates relative to measured composition space")
ax.legend(frameon=False); clean(ax)
save(fig, "FigS10_selected_candidates_composition_space", SUPP)

# Machine-readable figure index and captions.
entries = [
    ("Fig01_discovery_framework_and_data", "main", "Discovery workflow and experimental data landscape."),
    ("Fig02_validation_and_model_audit", "main", "Nested leakage-resistant validation, algorithm comparison, and descriptor audit."),
    ("Fig03_ensemble_interpretability_and_signal", "main", "Ensemble SHAP interpretation, grouped null test, and partial dependence."),
    ("Fig04_uncertainty_and_target_robustness", "main", "Group-conformal calibration, target-definition sensitivity, and experimental heterogeneity."),
    ("Fig05_candidate_prioritization_and_model_disagreement", "main", "Candidate prioritization, applicability domain, and explicit model-choice disagreement."),
    ("FigS01_validation_repeat_distributions", "supplementary", "Repeated validation distributions for the preferred fixed blend."),
    ("FigS02_residual_diagnostics", "supplementary", "Out-of-fold residual diagnostics across leakage-control schemes."),
    ("FigS03_duplicate_measurement_variability", "supplementary", "Variability among repeated literature measurements."),
    ("FigS04_measurement_metadata", "supplementary", "Conductivity-component reporting and source-evidence classes."),
    ("FigS05_conventional_split_benchmark", "supplementary", "Secondary stratified 80/20 model benchmark."),
    ("FigS06_conformal_repeat_stability", "supplementary", "Conformal coverage and interval-width stability across repeats."),
    ("FigS07_candidate_domain_summary", "supplementary", "Candidate score and applicability-domain distributions."),
    ("FigS08_selected_candidate_rank_robustness", "supplementary", "Model-choice rank disagreement for advanced candidates."),
    ("FigS09_descriptor_target_relationships", "supplementary", "Observed descriptor-target relationships for all ten descriptors."),
    ("FigS10_selected_candidates_composition_space", "supplementary", "Advanced candidates in the measured Na-Si composition space."),
]
pd.DataFrame(entries, columns=["figure", "section", "description"]).to_csv(OUT / "FIGURE_INDEX.csv", index=False)
manifest = {
    "main_figures": 5,
    "supplementary_figures": 10,
    "formats": ["PDF vector", "SVG vector", "PNG 300 dpi"],
    "preferred_model": "equal-weight Extra Trees/XGBoost blend",
    "data_rows": int(len(D)),
    "source_measurements": int(len(S)),
    "candidate_pool": int(len(CP)),
    "selected_candidates": int(len(SEL)),
}
(OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
