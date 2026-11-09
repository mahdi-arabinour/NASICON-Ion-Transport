import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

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

GRID_FILE = (
    DATA
    / "F2_F3_800K_Na_density_grid20_by_seed.csv"
)

df = pd.read_csv(
    GRID_FILE
)

GRID_N = 20

if len(df) != 4 * GRID_N ** 3:
    raise RuntimeError(
        f"Unexpected grid row count: {len(df)}"
    )

def load_grid(candidate, seed):
    sub = df[
        (df["candidate"] == candidate)
        & (df["seed"].astype(str) == str(seed))
    ].copy()

    if len(sub) != GRID_N ** 3:
        raise RuntimeError(
            f"{candidate} seed {seed}: "
            f"expected {GRID_N**3} rows, found {len(sub)}"
        )

    grid = np.zeros(
        (
            GRID_N,
            GRID_N,
            GRID_N,
        ),
        dtype=float,
    )

    for row in sub.itertuples(
        index=False
    ):
        grid[
            int(row.i),
            int(row.j),
            int(row.k),
        ] = float(
            row.probability
        )

    if not np.isclose(
        grid.sum(),
        1.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{candidate} seed {seed}: "
            f"grid probability sum={grid.sum()}"
        )

    return grid

grids = {}

for candidate in (
    "F2",
    "F3",
):
    for seed in (
        "20260811",
        "20260812",
    ):
        grids[
            (
                candidate,
                seed,
            )
        ] = load_grid(
            candidate,
            seed,
        )

means = {
    candidate: 0.5 * (
        grids[
            (
                candidate,
                "20260811",
            )
        ]
        + grids[
            (
                candidate,
                "20260812",
            )
        ]
    )
    for candidate in (
        "F2",
        "F3",
    )
}

def projections(grid):
    return {
        "xy": grid.sum(
            axis=2
        ),
        "xz": grid.sum(
            axis=1
        ),
        "yz": grid.sum(
            axis=0
        ),
    }

proj_f2 = projections(
    means["F2"]
)

proj_f3 = projections(
    means["F3"]
)

proj_diff = {
    name: (
        proj_f3[name]
        - proj_f2[name]
    )
    for name in (
        "xy",
        "xz",
        "yz",
    )
}

for name in (
    "xy",
    "xz",
    "yz",
):
    for candidate, proj in (
        ("F2", proj_f2[name]),
        ("F3", proj_f3[name]),
    ):
        if not np.isclose(
            proj.sum(),
            1.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"{candidate} {name} projection "
                f"sum={proj.sum()}"
            )

    if not np.isclose(
        proj_diff[name].sum(),
        0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{name} difference projection "
            f"sum={proj_diff[name].sum()}"
        )

prob_vmax = max(
    float(
        np.max(x)
    )
    for x in (
        *proj_f2.values(),
        *proj_f3.values(),
    )
)

diff_limit = max(
    float(
        np.max(
            np.abs(x)
        )
    )
    for x in proj_diff.values()
)

print(
    f"SHARED_PROBABILITY_VMAX={prob_vmax:.9f}"
)

print(
    f"SHARED_DIFFERENCE_ABS_LIMIT={diff_limit:.9f}"
)

fig, axes = plt.subplots(
    3,
    3,
    figsize=(8.5, 8.0),
    constrained_layout=True,
)

projection_info = [
    (
        "xy",
        r"$f_x$",
        r"$f_y$",
    ),
    (
        "xz",
        r"$f_x$",
        r"$f_z$",
    ),
    (
        "yz",
        r"$f_y$",
        r"$f_z$",
    ),
]

row_data = [
    (
        "F2 two-seed mean",
        proj_f2,
    ),
    (
        "F3 two-seed mean",
        proj_f3,
    ),
    (
        "F3 - F2",
        proj_diff,
    ),
]

panel_letters = iter(
    "ABCDEFGHI"
)

prob_im = None
diff_im = None

for row_index, (
    row_label,
    row_maps,
) in enumerate(
    row_data
):

    for col_index, (
        name,
        xlabel,
        ylabel,
    ) in enumerate(
        projection_info
    ):

        ax = axes[
            row_index,
            col_index,
        ]

        data = row_maps[
            name
        ].T

        if row_index < 2:

            im = ax.imshow(
                data,
                origin="lower",
                extent=(
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                ),
                aspect="equal",
                interpolation="nearest",
                vmin=0.0,
                vmax=prob_vmax,
                cmap="viridis",
            )

            prob_im = im

        else:

            im = ax.imshow(
                data,
                origin="lower",
                extent=(
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                ),
                aspect="equal",
                interpolation="nearest",
                cmap="RdBu_r",
                norm=TwoSlopeNorm(
                    vmin=-diff_limit,
                    vcenter=0.0,
                    vmax=diff_limit,
                ),
            )

            diff_im = im

        ax.set_xlim(
            0,
            1,
        )

        ax.set_ylim(
            0,
            1,
        )

        ax.set_xticks(
            [
                0.0,
                0.5,
                1.0,
            ]
        )

        ax.set_yticks(
            [
                0.0,
                0.5,
                1.0,
            ]
        )

        ax.set_xlabel(
            xlabel
        )

        ax.set_ylabel(
            ylabel
        )

        if row_index == 0:
            ax.set_title(
                f"{name} projection"
            )

        ax.text(
            0.03,
            0.97,
            next(
                panel_letters
            ),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="black",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.75,
                "pad": 1.0,
            },
        )

        if col_index == 0:
            ax.text(
                -0.32,
                0.5,
                row_label,
                transform=ax.transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontsize=9,
            )

        ax.tick_params(
            direction="out",
            length=3.0,
            width=0.8,
            labelsize=8,
        )

        for spine in ax.spines.values():
            spine.set_linewidth(
                0.8
            )

cbar_prob = fig.colorbar(
    prob_im,
    ax=axes[
        0:2,
        :
    ].ravel().tolist(),
    fraction=0.025,
    pad=0.02,
)

cbar_prob.set_label(
    "Projected Na probability",
    fontsize=9,
)

cbar_prob.ax.tick_params(
    labelsize=8
)

cbar_diff = fig.colorbar(
    diff_im,
    ax=axes[
        2,
        :
    ].ravel().tolist(),
    fraction=0.025,
    pad=0.02,
)

cbar_diff.set_label(
    "Projected probability difference (F3 - F2)",
    fontsize=9,
)

cbar_diff.ax.tick_params(
    labelsize=8
)

base = (
    FIG
    / "F2_F3_800K_Na_density_projection_SI"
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

plt.close(
    fig
)

print("FIGURE_GENERATION=PASS")
print("DENSITY_GRID=20x20x20")
print("DENSITY_SMOOTHING=NONE")
print("DENSITY_COORDINATES=CANDIDATE_LOCAL_FRACTIONAL")
print("DISCRETE_SITE_ASSIGNMENT_USED=NO")

for suffix in (
    ".pdf",
    ".svg",
    ".png",
):
    print(
        f"WROTE {base.with_suffix(suffix)}"
    )
