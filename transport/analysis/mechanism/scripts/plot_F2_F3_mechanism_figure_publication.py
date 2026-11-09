import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(
    os.environ.get(
        "NASICON_MECHANISM_OUTPUT_ROOT",
        str(
            Path(__file__).resolve().parents[1]
            / "reproduced"
        ),
    )
).expanduser().resolve()
DATA = ROOT / "source_data"
FIG = ROOT / "figures"

PERSISTENCE = DATA / "F2_F3_800K_cage_persistence_by_seed.csv"
COUPLING = DATA / "F2_F3_800K_displacement_cage_coupling_by_seed.csv"

FIG.mkdir(parents=True, exist_ok=True)

p = pd.read_csv(PERSISTENCE)
c = pd.read_csv(COUPLING)

# Primary mechanistic cutoff selected from the common Na–O RDF first minimum.
c = c[np.isclose(c["cutoff_A"], 3.95)].copy()

candidate_order = ["F2", "F3"]

colors = {
    "F2": "#1f77b4",
    "F3": "#d62728",
}

seed_styles = {
    "20260811": "-",
    "20260812": "--",
}

fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7))

# ============================================================
# Panel A: cage persistence
# ============================================================
ax = axes[0]

for candidate in candidate_order:
    sub = p[p["candidate"] == candidate]

    for seed in sorted(sub["seed"].astype(str).unique()):
        s = sub[sub["seed"].astype(str) == seed].sort_values("lag_ps")
        ax.plot(
            s["lag_ps"],
            s["retained_fraction"],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby("lag_ps", as_index=False)["retained_fraction"]
        .mean()
        .sort_values("lag_ps")
    )

    ax.plot(
        mean["lag_ps"],
        mean["retained_fraction"],
        color=colors[candidate],
        linewidth=2.4,
    )

ax.set_xlim(0, 16)
ax.set_ylim(0.45, 1.01)
ax.set_xlabel("Lag time (ps)")
ax.set_ylabel("Original O-cage retained")
ax.text(
    0.02, 0.98, "A",
    transform=ax.transAxes,
    fontsize=12,
    fontweight="bold",
    va="top",
)

# ============================================================
# Panel B: displacement-cage Spearman rho
# ============================================================
ax = axes[1]

for candidate in candidate_order:
    sub = c[c["candidate"] == candidate]

    for seed in sorted(sub["seed"].astype(str).unique()):
        s = sub[sub["seed"].astype(str) == seed].sort_values("lag_ps")
        ax.plot(
            s["lag_ps"],
            s["spearman_displacement_retained"],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            marker="o",
            markersize=3.8,
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby("lag_ps", as_index=False)["spearman_displacement_retained"]
        .mean()
        .sort_values("lag_ps")
    )

    ax.plot(
        mean["lag_ps"],
        mean["spearman_displacement_retained"],
        color=colors[candidate],
        linewidth=2.4,
        marker="o",
        markersize=4.8,
    )

ax.set_xticks([4, 8, 12])
ax.set_xlim(3.2, 12.8)
ax.set_ylim(-0.98, -0.82)
ax.set_xlabel("Lag time (ps)")
ax.set_ylabel("Spearman $\\rho$")
ax.text(
    0.02, 0.98, "B",
    transform=ax.transAxes,
    fontsize=12,
    fontweight="bold",
    va="top",
)

# ============================================================
# Panel C: high-mobility cage retention
# ============================================================
ax = axes[2]

metric = "retained_highest_displacement_quartile"

for candidate in candidate_order:
    sub = c[c["candidate"] == candidate]

    for seed in sorted(sub["seed"].astype(str).unique()):
        s = sub[sub["seed"].astype(str) == seed].sort_values("lag_ps")
        ax.plot(
            s["lag_ps"],
            s[metric],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            marker="o",
            markersize=3.8,
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby("lag_ps", as_index=False)[metric]
        .mean()
        .sort_values("lag_ps")
    )

    ax.plot(
        mean["lag_ps"],
        mean[metric],
        color=colors[candidate],
        linewidth=2.4,
        marker="o",
        markersize=4.8,
    )

ax.set_xticks([4, 8, 12])
ax.set_xlim(3.2, 12.8)
ax.set_ylim(0.00, 0.43)
ax.set_xlabel("Lag time (ps)")
ax.set_ylabel("O-cage retention\n(top displacement quartile)")
ax.text(
    0.02, 0.98, "C",
    transform=ax.transAxes,
    fontsize=12,
    fontweight="bold",
    va="top",
)

# ============================================================
# Global formatting
# ============================================================
for ax in axes:
    ax.tick_params(direction="out", length=3.5, width=0.8, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

legend_handles = [
    Line2D([0], [0], color=colors["F2"], lw=2.6, label="F2 mean"),
    Line2D([0], [0], color=colors["F3"], lw=2.6, label="F3 mean"),
    Line2D([0], [0], color="black", lw=1.1, linestyle="-", label="Seed 20260811"),
    Line2D([0], [0], color="black", lw=1.1, linestyle="--", label="Seed 20260812"),
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=4,
    frameon=False,
    fontsize=8,
    handlelength=2.4,
    columnspacing=1.4,
)

fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90), w_pad=2.2)

base = FIG / "F2_F3_800K_mechanism_publication"

fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")

plt.close(fig)

print("FIGURE_GENERATION=PASS")
for suffix in (".pdf", ".svg", ".png"):
    path = base.with_suffix(suffix)
    print(f"WROTE {path}")
