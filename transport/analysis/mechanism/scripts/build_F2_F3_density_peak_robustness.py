import os
from pathlib import Path
import csv
import hashlib
import sys

import numpy as np
from ase.io.trajectory import Trajectory
from scipy.ndimage import maximum_filter

REPO_ROOT = Path(
    os.environ.get(
        "NASICON_PIPELINE_ROOT",
        str(Path(__file__).resolve().parents[2]),
    )
).expanduser().resolve()

sys.path.insert(
    0,
    str(REPO_ROOT / "transport" / "scripts"),
)

from mechanism_preprocessing import (
    unwrap_positions,
    remove_framework_drift,
)

RAW_MD_ROOT = os.environ.get(
    "NASICON_MD_RUN_ROOT"
)

if not RAW_MD_ROOT:
    raise RuntimeError(
        "NASICON_MD_RUN_ROOT is required and must point "
        "to the external MD runs directory."
    )

RUN_ROOT = Path(
    RAW_MD_ROOT
).expanduser().resolve()

MECHANISM_ROOT = Path(
    os.environ.get(
        "NASICON_MECHANISM_OUTPUT_ROOT",
        str(REPO_ROOT / "mechanism" / "reproduced"),
    )
).expanduser().resolve()

OUT_ROOT = (
    MECHANISM_ROOT
    / "source_data"
)

PEAK_OUT = (
    OUT_ROOT
    / "F2_F3_800K_density_peak_inventory_grid_sensitivity.csv"
)

ROBUST_OUT = (
    OUT_ROOT
    / "F2_F3_800K_density_peak_robustness.csv"
)

PROD_START = 250

GRID_SIZES = (
    16,
    20,
    24,
)

TOP_K_VALUES = (
    10,
    20,
    30,
)

MATCH_RADII_A = (
    0.75,
    1.00,
    1.25,
    1.50,
)

LOCKED_GRID20 = {
    ("F2", "20260811"): {
        "peak_count": 55,
        "threshold": 2.67848094e-03,
    },
    ("F2", "20260812"): {
        "peak_count": 58,
        "threshold": 2.71250489e-03,
    },
    ("F3", "20260811"): {
        "peak_count": 53,
        "threshold": 2.64886629e-03,
    },
    ("F3", "20260812"): {
        "peak_count": 53,
        "threshold": 2.62464808e-03,
    },
}

def normalize_grid(counts):
    counts = np.asarray(
        counts,
        dtype=float,
    )

    total = float(
        np.sum(counts)
    )

    if total <= 0:
        raise RuntimeError(
            "Zero density grid"
        )

    return counts / total

def extract_peaks(probability):
    positive = probability[
        probability > 0
    ]

    if positive.size == 0:
        raise RuntimeError(
            "Density grid has no positive bins"
        )

    threshold = float(
        np.percentile(
            positive,
            95.0,
        )
    )

    filtered = maximum_filter(
        probability,
        size=3,
        mode="wrap",
    )

    local_max = (
        probability
        == filtered
    )

    peak_mask = (
        local_max
        & (
            probability
            >= threshold
        )
    )

    indices = np.argwhere(
        peak_mask
    )

    strengths = probability[
        peak_mask
    ]

    order = np.argsort(
        strengths
    )[::-1]

    indices = indices[
        order
    ]

    strengths = strengths[
        order
    ]

    n = probability.shape[0]

    coords = (
        indices.astype(float)
        + 0.5
    ) / float(n)

    return (
        threshold,
        indices,
        coords,
        strengths,
    )

def directional_nearest_distances(
    query_coords,
    reference_coords,
    cell,
):
    delta = (
        query_coords[:, None, :]
        - reference_coords[None, :, :]
    )

    delta -= np.round(
        delta
    )

    cart = (
        delta
        @ cell
    )

    distances = np.linalg.norm(
        cart,
        axis=2,
    )

    return np.min(
        distances,
        axis=1,
    )

fractional_points = {}
cells = {}

print("=" * 118)
print("F2/F3 800 K DISCRETE DENSITY-PEAK ROBUSTNESS NEGATIVE CONTROL")
print("=" * 118)

for candidate in (
    "F2",
    "F3",
):

    paths = sorted(
        RUN_ROOT.glob(
            f"{candidate}_800K_seed2026081[12]/*/md.traj"
        )
    )

    if len(paths) != 2:
        raise RuntimeError(
            f"{candidate}: expected 2 trajectories, found {len(paths)}"
        )

    for path in paths:

        seed = path.parent.parent.name.split(
            "seed"
        )[-1]

        traj = Trajectory(
            str(path)
        )

        frames = [
            traj[i]
            for i in range(
                len(traj)
            )
        ]

        if len(frames) != 1251:
            raise RuntimeError(
                f"{candidate} seed {seed}: "
                f"expected 1251 frames, found {len(frames)}"
            )

        positions, max_cell_change = unwrap_positions(
            frames
        )

        corrected, symbols, drift = remove_framework_drift(
            positions,
            frames,
        )

        na_idx = np.where(
            symbols == "Na"
        )[0]

        prod = corrected[
            PROD_START:,
            na_idx,
            :
        ]

        if len(prod) != 1001:
            raise RuntimeError(
                f"{candidate} seed {seed}: "
                f"expected 1001 production frames, found {len(prod)}"
            )

        cell = np.asarray(
            frames[
                PROD_START
            ].cell.array,
            dtype=float,
        )

        inv_cell = np.linalg.inv(
            cell
        )

        frac = (
            prod.reshape(
                -1,
                3,
            )
            @ inv_cell
        )

        frac = np.mod(
            frac,
            1.0,
        )

        fractional_points[
            (
                candidate,
                seed,
            )
        ] = frac

        cells[
            (
                candidate,
                seed,
            )
        ] = cell

        print(
            f"{candidate} seed {seed}: "
            f"Na={len(na_idx)} "
            f"events={len(frac)} "
            f"max_cell_change={max_cell_change:.3e} A"
        )

peak_sets = {}
peak_rows = []

print()
print("=" * 118)
print("PERIODIC LOCAL-MAXIMUM EXTRACTION")
print("=" * 118)

for grid_n in GRID_SIZES:

    print()
    print(
        f"GRID={grid_n}x{grid_n}x{grid_n}"
    )

    for candidate in (
        "F2",
        "F3",
    ):

        for seed in (
            "20260811",
            "20260812",
        ):

            frac = fractional_points[
                (
                    candidate,
                    seed,
                )
            ]

            counts, _ = np.histogramdd(
                frac,
                bins=(
                    grid_n,
                    grid_n,
                    grid_n,
                ),
                range=(
                    (0.0, 1.0),
                    (0.0, 1.0),
                    (0.0, 1.0),
                ),
            )

            probability = normalize_grid(
                counts
            )

            (
                threshold,
                indices,
                coords,
                strengths,
            ) = extract_peaks(
                probability
            )

            peak_sets[
                (
                    candidate,
                    seed,
                    grid_n,
                )
            ] = {
                "threshold": threshold,
                "indices": indices,
                "coords": coords,
                "strengths": strengths,
            }

            print(
                f"  {candidate} seed {seed}: "
                f"peaks={len(coords)} "
                f"positive-bin-p95={threshold:.10e}"
            )

            if grid_n == 20:

                locked = LOCKED_GRID20[
                    (
                        candidate,
                        seed,
                    )
                ]

                if len(coords) != locked[
                    "peak_count"
                ]:
                    raise RuntimeError(
                        f"{candidate} seed {seed}: "
                        f"20^3 peak count {len(coords)} "
                        f"!= locked {locked['peak_count']}"
                    )

                if not np.isclose(
                    threshold,
                    locked[
                        "threshold"
                    ],
                    atol=5e-11,
                ):
                    raise RuntimeError(
                        f"{candidate} seed {seed}: "
                        f"20^3 threshold {threshold:.12e} "
                        f"!= locked {locked['threshold']:.12e}"
                    )

            for rank, (
                idx,
                coord,
                strength,
            ) in enumerate(
                zip(
                    indices,
                    coords,
                    strengths,
                ),
                start=1,
            ):

                peak_rows.append(
                    {
                        "candidate": candidate,
                        "seed": seed,
                        "temperature_K": 800,
                        "grid_n": grid_n,
                        "positive_bin_p95_threshold": threshold,
                        "total_peak_count": len(coords),
                        "rank": rank,
                        "i": int(
                            idx[0]
                        ),
                        "j": int(
                            idx[1]
                        ),
                        "k": int(
                            idx[2]
                        ),
                        "fx": float(
                            coord[0]
                        ),
                        "fy": float(
                            coord[1]
                        ),
                        "fz": float(
                            coord[2]
                        ),
                        "peak_probability": float(
                            strength
                        ),
                    }
                )

robust_rows = []

print()
print("=" * 118)
print("TOP-k WITHIN-CANDIDATE SEED MATCHING")
print("=" * 118)

for candidate in (
    "F2",
    "F3",
):

    mean_cell = 0.5 * (
        cells[
            (
                candidate,
                "20260811",
            )
        ]
        + cells[
            (
                candidate,
                "20260812",
            )
        ]
    )

    print()
    print(
        candidate
    )

    for grid_n in GRID_SIZES:

        a_all = peak_sets[
            (
                candidate,
                "20260811",
                grid_n,
            )
        ]["coords"]

        b_all = peak_sets[
            (
                candidate,
                "20260812",
                grid_n,
            )
        ]["coords"]

        for top_k in TOP_K_VALUES:

            if (
                len(a_all) < top_k
                or len(b_all) < top_k
            ):
                raise RuntimeError(
                    f"{candidate} grid {grid_n}: "
                    f"not enough peaks for top-{top_k}"
                )

            a = a_all[
                :top_k
            ]

            b = b_all[
                :top_k
            ]

            a_to_b = directional_nearest_distances(
                a,
                b,
                mean_cell,
            )

            b_to_a = directional_nearest_distances(
                b,
                a,
                mean_cell,
            )

            print(
                f"  grid={grid_n:2d} "
                f"top_k={top_k:2d}"
            )

            for direction, distances in (
                (
                    "20260811_to_20260812",
                    a_to_b,
                ),
                (
                    "20260812_to_20260811",
                    b_to_a,
                ),
            ):

                match = {
                    radius: float(
                        np.mean(
                            distances <= radius
                        )
                    )
                    for radius in MATCH_RADII_A
                }

                p90 = float(
                    np.percentile(
                        distances,
                        90.0,
                    )
                )

                max_distance = float(
                    np.max(
                        distances
                    )
                )

                mean_distance = float(
                    np.mean(
                        distances
                    )
                )

                median_distance = float(
                    np.median(
                        distances
                    )
                )

                print(
                    f"    {direction}: "
                    f"match0.75={match[0.75]:.3f} "
                    f"match1.00={match[1.00]:.3f} "
                    f"match1.25={match[1.25]:.3f} "
                    f"match1.50={match[1.50]:.3f} "
                    f"p90={p90:.3f} A "
                    f"max={max_distance:.3f} A"
                )

                robust_rows.append(
                    {
                        "candidate": candidate,
                        "temperature_K": 800,
                        "grid_n": grid_n,
                        "top_k": top_k,
                        "direction": direction,
                        "query_peak_count": top_k,
                        "reference_peak_count": top_k,
                        "nearest_mean_A": mean_distance,
                        "nearest_median_A": median_distance,
                        "nearest_p90_A": p90,
                        "nearest_max_A": max_distance,
                        "matched_within_0p75A": match[
                            0.75
                        ],
                        "matched_within_1p00A": match[
                            1.00
                        ],
                        "matched_within_1p25A": match[
                            1.25
                        ],
                        "matched_within_1p50A": match[
                            1.50
                        ],
                    }
                )

with PEAK_OUT.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            peak_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        peak_rows
    )

with ROBUST_OUT.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            robust_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        robust_rows
    )

print()
print("=" * 118)

for path in (
    PEAK_OUT,
    ROBUST_OUT,
):

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    print(
        f"WROTE {path}"
    )

    print(
        f"SHA256 {digest}  {path}"
    )

print()
print("PERIODIC_LOCAL_MAX_FILTER=size3_mode_wrap")
print("PEAK_THRESHOLD=POSITIVE_BIN_95TH_PERCENTILE")
print("GRID_SENSITIVITY=16_20_24")
print("RANK_SENSITIVITY=TOP10_TOP20_TOP30")
print("MATCHING=DIRECTIONAL_INDEPENDENT_NEAREST_NEIGHBOR")
print("MATCHING_ONE_TO_ONE=NO")
print("LOCKED_GRID20_PEAK_COUNTS_MATCH=YES")
print("LOCKED_GRID20_THRESHOLDS_MATCH=YES")
print("DENSITY_PEAK_ROBUSTNESS_ANALYSIS=PASS")
print("=" * 118)
