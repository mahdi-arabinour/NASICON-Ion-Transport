import os
from pathlib import Path
import csv
import hashlib
import sys

import numpy as np
from ase.io.trajectory import Trajectory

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

PROD_START = 250
FRAME_DT_PS = 0.02

LAGS_PS = np.arange(
    0.1,
    16.0 + 1e-12,
    0.1,
)

HIST_LAGS_PS = [
    2.0,
    8.0,
    12.0,
]

HIST_MIN_A = 0.0
HIST_MAX_A = 14.0
HIST_DR_A = 0.1

HIST_EDGES = np.arange(
    HIST_MIN_A,
    HIST_MAX_A + HIST_DR_A,
    HIST_DR_A,
)

HIST_CENTERS = 0.5 * (
    HIST_EDGES[:-1]
    + HIST_EDGES[1:]
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

lag_rows = []
hist_rows = []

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
        seed_dir = path.parent.parent.name
        seed = seed_dir.split(
            "seed"
        )[-1]

        traj = Trajectory(
            str(path)
        )

        frames = [
            traj[i]
            for i in range(len(traj))
        ]

        if len(frames) != 1251:
            raise RuntimeError(
                f"{path}: expected 1251 frames, found {len(frames)}"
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
                f"{path}: expected 1001 production frames, found {len(prod)}"
            )

        print(
            f"PROCESSING {candidate} seed {seed} "
            f"Na={len(na_idx)} "
            f"production_frames={len(prod)}"
        )

        for lag_ps in LAGS_PS:
            lag = int(
                round(
                    lag_ps
                    / FRAME_DT_PS
                )
            )

            disp = (
                prod[lag:]
                - prod[:-lag]
            )

            r2 = np.sum(
                disp * disp,
                axis=2,
            ).ravel()

            r = np.sqrt(
                r2
            )

            mean_r2 = float(
                np.mean(r2)
            )

            mean_r4 = float(
                np.mean(
                    r2 * r2
                )
            )

            if mean_r2 <= 0:
                alpha2 = np.nan
            else:
                alpha2 = (
                    3.0
                    * mean_r4
                    / (
                        5.0
                        * mean_r2
                        * mean_r2
                    )
                    - 1.0
                )

            lag_rows.append(
                {
                    "candidate": candidate,
                    "seed": seed,
                    "temperature_K": 800,
                    "lag_ps": float(
                        lag_ps
                    ),
                    "event_count": int(
                        r.size
                    ),
                    "mean_r2_A2": mean_r2,
                    "alpha2_3D": float(
                        alpha2
                    ),
                    "median_r_A": float(
                        np.median(r)
                    ),
                    "p90_r_A": float(
                        np.percentile(
                            r,
                            90.0,
                        )
                    ),
                    "p99_r_A": float(
                        np.percentile(
                            r,
                            99.0,
                        )
                    ),
                    "max_r_A": float(
                        np.max(r)
                    ),
                    "fraction_r_gt_2A": float(
                        np.mean(
                            r > 2.0
                        )
                    ),
                    "fraction_r_gt_4A": float(
                        np.mean(
                            r > 4.0
                        )
                    ),
                    "fraction_r_gt_6A": float(
                        np.mean(
                            r > 6.0
                        )
                    ),
                    "fraction_r_gt_8A": float(
                        np.mean(
                            r > 8.0
                        )
                    ),
                    "max_cell_change": float(
                        max_cell_change
                    ),
                    "framework_drift_final_A": float(
                        np.linalg.norm(
                            drift[-1]
                        )
                    ),
                }
            )

            if any(
                np.isclose(
                    lag_ps,
                    x,
                )
                for x in HIST_LAGS_PS
            ):
                hist, _ = np.histogram(
                    r,
                    bins=HIST_EDGES,
                )

                outside = int(
                    np.sum(
                        r >= HIST_MAX_A
                    )
                )

                if outside != 0:
                    raise RuntimeError(
                        f"{candidate} seed {seed} lag {lag_ps}: "
                        f"{outside} events outside histogram range"
                    )

                probability = (
                    hist.astype(float)
                    / float(r.size)
                )

                density = (
                    probability
                    / HIST_DR_A
                )

                for center, count, prob, pdf in zip(
                    HIST_CENTERS,
                    hist,
                    probability,
                    density,
                ):
                    hist_rows.append(
                        {
                            "candidate": candidate,
                            "seed": seed,
                            "temperature_K": 800,
                            "lag_ps": float(
                                lag_ps
                            ),
                            "bin_center_A": float(
                                center
                            ),
                            "bin_width_A": HIST_DR_A,
                            "count": int(
                                count
                            ),
                            "probability": float(
                                prob
                            ),
                            "radial_probability_density_per_A": float(
                                pdf
                            ),
                        }
                    )

lag_path = (
    OUT_ROOT
    / "F2_F3_800K_displacement_heterogeneity_by_seed.csv"
)

hist_path = (
    OUT_ROOT
    / "F2_F3_800K_radial_displacement_distribution_by_seed.csv"
)

with lag_path.open(
    "w",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(
            lag_rows[0].keys()
        ),
    )
    writer.writeheader()
    writer.writerows(
        lag_rows
    )

with hist_path.open(
    "w",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(
            hist_rows[0].keys()
        ),
    )
    writer.writeheader()
    writer.writerows(
        hist_rows
    )

print()
print(
    f"WROTE {lag_path}"
)
print(
    f"ROWS {len(lag_rows)}"
)

print(
    f"WROTE {hist_path}"
)
print(
    f"ROWS {len(hist_rows)}"
)

for path in (
    lag_path,
    hist_path,
):
    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    print(
        f"SHA256 {digest}  {path}"
    )
