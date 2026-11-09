import os
from pathlib import Path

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

HET = (
    DATA
    / "F2_F3_800K_displacement_heterogeneity_by_seed.csv"
)

SURV = (
    DATA
    / "F2_F3_800K_exact_displacement_survival_8ps_by_seed.csv"
)

h = pd.read_csv(HET)
s8 = pd.read_csv(SURV)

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
    3,
    figsize=(10.8, 3.7),
)

# ============================================================
# Panel A: non-Gaussian parameter
# ============================================================

ax = axes[0]

for candidate in candidate_order:
    sub = h[
        h["candidate"] == candidate
    ]

    for seed in sorted(
        sub["seed"].astype(str).unique()
    ):
        ss = sub[
            sub["seed"].astype(str) == seed
        ].sort_values(
            "lag_ps"
        )

        ax.plot(
            ss["lag_ps"],
            ss["alpha2_3D"],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby(
            "lag_ps",
            as_index=False,
        )["alpha2_3D"]
        .mean()
        .sort_values(
            "lag_ps"
        )
    )

    ax.plot(
        mean["lag_ps"],
        mean["alpha2_3D"],
        color=colors[candidate],
        linewidth=2.4,
    )

ax.set_xlim(
    0,
    16,
)

ax.set_ylim(
    0,
    1.70,
)

ax.set_xlabel(
    "Lag time (ps)"
)

ax.set_ylabel(
    r"Non-Gaussian parameter, $\alpha_2$"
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
# Panel B: >4 Å displacement population
# ============================================================

ax = axes[1]

metric = "fraction_r_gt_4A"

for candidate in candidate_order:
    sub = h[
        h["candidate"] == candidate
    ]

    for seed in sorted(
        sub["seed"].astype(str).unique()
    ):
        ss = sub[
            sub["seed"].astype(str) == seed
        ].sort_values(
            "lag_ps"
        )

        ax.plot(
            ss["lag_ps"],
            ss[metric],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby(
            "lag_ps",
            as_index=False,
        )[metric]
        .mean()
        .sort_values(
            "lag_ps"
        )
    )

    ax.plot(
        mean["lag_ps"],
        mean[metric],
        color=colors[candidate],
        linewidth=2.4,
    )

ax.set_xlim(
    0,
    16,
)

ax.set_ylim(
    0,
    0.40,
)

ax.set_xlabel(
    "Lag time (ps)"
)

ax.set_ylabel(
    r"Fraction of events with $r>4$ Å"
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
# Panel C: exact empirical displacement survival at 8 ps
# ============================================================

ax = axes[2]

for candidate in candidate_order:
    sub = s8[
        s8["candidate"] == candidate
    ]

    for seed in sorted(
        sub["seed"].astype(str).unique()
    ):
        ss = sub[
            sub["seed"].astype(str) == seed
        ].sort_values(
            "threshold_R_A"
        )

        positive = (
            ss["fraction_r_gt_R"] > 0
        )

        ax.plot(
            ss.loc[
                positive,
                "threshold_R_A",
            ],
            ss.loc[
                positive,
                "fraction_r_gt_R",
            ],
            color=colors[candidate],
            linestyle=seed_styles[seed],
            linewidth=1.0,
            alpha=0.60,
        )

    mean = (
        sub.groupby(
            "threshold_R_A",
            as_index=False,
        )["fraction_r_gt_R"]
        .mean()
        .sort_values(
            "threshold_R_A"
        )
    )

    positive = (
        mean["fraction_r_gt_R"] > 0
    )

    ax.plot(
        mean.loc[
            positive,
            "threshold_R_A",
        ],
        mean.loc[
            positive,
            "fraction_r_gt_R",
        ],
        color=colors[candidate],
        linewidth=2.4,
    )

ax.axvline(
    4.0,
    color="0.4",
    linewidth=0.8,
    linestyle=":",
)

ax.set_yscale(
    "log"
)

ax.set_xlim(
    0,
    10,
)

ax.set_ylim(
    1e-4,
    1.05,
)

ax.set_xlabel(
    "Displacement threshold, R (Å)"
)

ax.set_ylabel(
    r"Fraction of events with $r>R$"
)

ax.text(
    0.02,
    0.98,
    "C",
    transform=ax.transAxes,
    fontsize=12,
    fontweight="bold",
    va="top",
)

ax.text(
    0.97,
    0.95,
    "8 ps",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=8.5,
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
        lw=2.6,
        label="F2 mean",
    ),
    Line2D(
        [0],
        [0],
        color=colors["F3"],
        lw=2.6,
        label="F3 mean",
    ),
    Line2D(
        [0],
        [0],
        color="black",
        lw=1.1,
        linestyle="-",
        label="Seed 20260811",
    ),
    Line2D(
        [0],
        [0],
        color="black",
        lw=1.1,
        linestyle="--",
        label="Seed 20260812",
    ),
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(
        0.5,
        1.01,
    ),
    ncol=4,
    frameon=False,
    fontsize=8,
    handlelength=2.4,
    columnspacing=1.4,
)

fig.tight_layout(
    rect=(
        0.0,
        0.0,
        1.0,
        0.90,
    ),
    w_pad=2.2,
)

base = (
    FIG
    / "F2_F3_800K_transport_heterogeneity_final_exact"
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
print("PANEL_C_SOURCE=EXACT_EMPIRICAL_SURVIVAL")

for suffix in (
    ".pdf",
    ".svg",
    ".png",
):
    print(
        f"WROTE {base.with_suffix(suffix)}"
    )
