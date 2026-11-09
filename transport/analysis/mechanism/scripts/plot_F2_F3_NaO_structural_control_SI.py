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

RDF = (
    DATA
    / "F2_F3_800K_NaO_RDF_by_seed.csv"
)

CN = (
    DATA
    / "F2_F3_800K_NaO_coordination_summary_by_seed.csv"
)

rdf = pd.read_csv(RDF)
cn = pd.read_csv(CN)

candidate_order = [
    "F2",
    "F3",
]

colors = {
    "F2": "#1f77b4",
    "F3": "#d62728",
}

seed_styles = {
    "20260811": "-",
    "20260812": "--",
}

fig, axes = plt.subplots(
    1,
    2,
    figsize=(7.4, 3.5),
)

# ============================================================
# Panel A: Na-O RDF
# ============================================================

ax = axes[0]

for candidate in candidate_order:

    sub = rdf[
        rdf["candidate"] == candidate
    ]

    for seed in sorted(
        sub["seed"].astype(str).unique()
    ):

        ss = sub[
            sub["seed"].astype(str) == seed
        ].sort_values(
            "r_A"
        )

        ax.plot(
            ss["r_A"],
            ss["g_NaO"],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby(
            "r_A",
            as_index=False,
        )["g_NaO"]
        .mean()
        .sort_values(
            "r_A"
        )
    )

    ax.plot(
        mean["r_A"],
        mean["g_NaO"],
        color=colors[candidate],
        linewidth=2.4,
    )

ax.axvline(
    3.95,
    color="0.35",
    linestyle=":",
    linewidth=1.0,
)

ax.text(
    3.95,
    2.90,
    "3.95 Å",
    ha="center",
    va="top",
    fontsize=8,
)

ax.set_xlim(
    1.5,
    5.5,
)

ax.set_ylim(
    0,
    3.0,
)

ax.set_xlabel(
    "Na–O distance (Å)"
)

ax.set_ylabel(
    r"$g_{\mathrm{Na-O}}(r)$"
)

ax.text(
    0.02,
    0.98,
    "A",
    transform=ax.transAxes,
    fontsize=12,
    fontweight="bold",
    va="top",
)

# ============================================================
# Panel B: coordination sensitivity
# ============================================================

ax = axes[1]

for candidate in candidate_order:

    sub = cn[
        cn["candidate"] == candidate
    ]

    for seed in sorted(
        sub["seed"].astype(str).unique()
    ):

        ss = sub[
            sub["seed"].astype(str) == seed
        ].sort_values(
            "cutoff_A"
        )

        ax.plot(
            ss["cutoff_A"],
            ss["mean_CN"],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            marker="o",
            markersize=3.6,
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby(
            "cutoff_A",
            as_index=False,
        )["mean_CN"]
        .mean()
        .sort_values(
            "cutoff_A"
        )
    )

    ax.plot(
        mean["cutoff_A"],
        mean["mean_CN"],
        color=colors[candidate],
        linewidth=2.4,
        marker="o",
        markersize=4.8,
    )

ax.axvline(
    3.95,
    color="0.35",
    linestyle=":",
    linewidth=1.0,
)

ax.set_xticks(
    [
        3.85,
        3.95,
        4.05,
    ]
)

ax.set_xlim(
    3.82,
    4.08,
)

ax.set_ylim(
    10.0,
    12.0,
)

ax.set_xlabel(
    "Na–O cutoff (Å)"
)

ax.set_ylabel(
    "Mean Na–O coordination number"
)

ax.text(
    0.02,
    0.98,
    "B",
    transform=ax.transAxes,
    fontsize=12,
    fontweight="bold",
    va="top",
)

# ============================================================
# Global formatting
# ============================================================

for ax in axes:

    ax.tick_params(
        direction="out",
        length=3.5,
        width=0.8,
        labelsize=8.5,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(
            0.8
        )

legend_handles = [
    Line2D(
        [0],
        [0],
        color=colors["F2"],
        linewidth=2.6,
        label="F2 mean",
    ),
    Line2D(
        [0],
        [0],
        color=colors["F3"],
        linewidth=2.6,
        label="F3 mean",
    ),
    Line2D(
        [0],
        [0],
        color="black",
        linewidth=1.1,
        linestyle="-",
        label="Seed 20260811",
    ),
    Line2D(
        [0],
        [0],
        color="black",
        linewidth=1.1,
        linestyle="--",
        label="Seed 20260812",
    ),
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(
        0.5,
        1.015,
    ),
    ncol=4,
    frameon=False,
    fontsize=8,
    handlelength=2.3,
    columnspacing=1.2,
)

fig.tight_layout(
    rect=(
        0.0,
        0.0,
        1.0,
        0.88,
    ),
    w_pad=2.2,
)

base = (
    FIG
    / "F2_F3_800K_NaO_structural_control_SI"
)

fig.savefig(
    base.with_suffix(".pdf"),
    bbox_inches="tight",
)

fig.savefig(
    base.with_suffix(".svg"),
    bbox_inches="tight",
)

fig.savefig(
    base.with_suffix(".png"),
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

print("FIGURE_GENERATION=PASS")
print("FIGURE_ROLE=SUPPORTING_INFORMATION_STRUCTURAL_CONTROL")

for suffix in (
    ".pdf",
    ".svg",
    ".png",
):
    print(
        f"WROTE {base.with_suffix(suffix)}"
    )
