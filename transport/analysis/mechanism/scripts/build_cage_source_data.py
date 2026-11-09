import os
from pathlib import Path
import csv
import hashlib
import sys

import numpy as np
from ase.io.trajectory import Trajectory
from scipy.stats import spearmanr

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

PRIMARY_CUTOFF = 3.95

CUTOFFS = [
    3.85,
    3.95,
    4.05,
]

COUPLING_LAGS_PS = [
    4.0,
    8.0,
    12.0,
]

PERSISTENCE_LAGS_PS = np.arange(
    0.1,
    16.0 + 1e-12,
    0.1,
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

persistence_rows = []
coupling_rows = []

for candidate in ("F2", "F3"):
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
        seed = seed_dir.split("seed")[-1]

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

        o_idx = np.where(
            symbols == "O"
        )[0]

        cell = np.asarray(
            frames[0].cell.array,
            dtype=float,
        )

        inv_cell = np.linalg.inv(
            cell
        )

        prod_corrected = corrected[
            PROD_START:
        ]

        n_prod = len(frames) - PROD_START

        if n_prod != 1001:
            raise RuntimeError(
                f"{path}: expected 1001 production frames, found {n_prod}"
            )

        cage_by_cutoff = {
            cutoff: []
            for cutoff in CUTOFFS
        }

        for frame_i in range(
            PROD_START,
            len(frames),
        ):
            pos = np.asarray(
                frames[frame_i].positions,
                dtype=float,
            )

            frac = (
                pos @ inv_cell
            )

            delta = (
                frac[o_idx][None, :, :]
                - frac[na_idx][:, None, :]
            )

            delta -= np.round(
                delta
            )

            distances = np.linalg.norm(
                delta @ cell,
                axis=2,
            )

            for cutoff in CUTOFFS:
                cage_by_cutoff[
                    cutoff
                ].append(
                    distances < cutoff
                )

        cage_by_cutoff = {
            cutoff: np.asarray(
                cage_by_cutoff[cutoff],
                dtype=bool,
            )
            for cutoff in CUTOFFS
        }

        primary_cages = cage_by_cutoff[
            PRIMARY_CUTOFF
        ]

        for lag_ps in PERSISTENCE_LAGS_PS:
            lag = int(
                round(
                    lag_ps / FRAME_DT_PS
                )
            )

            a = primary_cages[:-lag]
            b = primary_cages[lag:]

            intersection = np.sum(
                a & b,
                axis=2,
            ).astype(float)

            initial = np.sum(
                a,
                axis=2,
            ).astype(float)

            union = np.sum(
                a | b,
                axis=2,
            ).astype(float)

            retained = (
                intersection / initial
            )

            jaccard = (
                intersection / union
            )

            unchanged = np.all(
                a == b,
                axis=2,
            )

            persistence_rows.append(
                {
                    "candidate": candidate,
                    "seed": seed,
                    "temperature_K": 800,
                    "cutoff_A": PRIMARY_CUTOFF,
                    "lag_ps": float(lag_ps),
                    "retained_fraction": float(
                        np.mean(retained)
                    ),
                    "jaccard_similarity": float(
                        np.mean(jaccard)
                    ),
                    "unchanged_cage_fraction": float(
                        np.mean(unchanged)
                    ),
                    "event_count": int(
                        retained.size
                    ),
                }
            )

        for cutoff in CUTOFFS:
            cages = cage_by_cutoff[
                cutoff
            ]

            for lag_ps in COUPLING_LAGS_PS:
                lag = int(
                    round(
                        lag_ps / FRAME_DT_PS
                    )
                )

                disp = (
                    prod_corrected[
                        lag:,
                        na_idx,
                        :
                    ]
                    - prod_corrected[
                        :-lag,
                        na_idx,
                        :
                    ]
                )

                r = np.linalg.norm(
                    disp,
                    axis=2,
                ).ravel()

                a = cages[:-lag]
                b = cages[lag:]

                intersection = np.sum(
                    a & b,
                    axis=2,
                ).astype(float)

                initial = np.sum(
                    a,
                    axis=2,
                ).astype(float)

                union = np.sum(
                    a | b,
                    axis=2,
                ).astype(float)

                retained = (
                    intersection / initial
                ).ravel()

                jaccard = (
                    intersection / union
                ).ravel()

                rho_retained, _ = spearmanr(
                    r,
                    retained,
                )

                rho_jaccard, _ = spearmanr(
                    r,
                    jaccard,
                )

                q25 = float(
                    np.percentile(
                        r,
                        25.0,
                    )
                )

                q75 = float(
                    np.percentile(
                        r,
                        75.0,
                    )
                )

                low = (
                    r <= q25
                )

                high = (
                    r >= q75
                )

                tail4 = (
                    r > 4.0
                )

                coupling_rows.append(
                    {
                        "candidate": candidate,
                        "seed": seed,
                        "temperature_K": 800,
                        "cutoff_A": cutoff,
                        "lag_ps": lag_ps,
                        "spearman_displacement_retained": float(
                            rho_retained
                        ),
                        "spearman_displacement_jaccard": float(
                            rho_jaccard
                        ),
                        "displacement_q25_A": q25,
                        "displacement_q75_A": q75,
                        "retained_lowest_displacement_quartile": float(
                            np.mean(
                                retained[low]
                            )
                        ),
                        "retained_highest_displacement_quartile": float(
                            np.mean(
                                retained[high]
                            )
                        ),
                        "jaccard_lowest_displacement_quartile": float(
                            np.mean(
                                jaccard[low]
                            )
                        ),
                        "jaccard_highest_displacement_quartile": float(
                            np.mean(
                                jaccard[high]
                            )
                        ),
                        "fraction_events_r_gt_4A": float(
                            np.mean(
                                tail4
                            )
                        ),
                        "retained_for_r_gt_4A": float(
                            np.mean(
                                retained[tail4]
                            )
                        ),
                        "jaccard_for_r_gt_4A": float(
                            np.mean(
                                jaccard[tail4]
                            )
                        ),
                        "event_count": int(
                            r.size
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

persistence_path = (
    OUT_ROOT
    / "F2_F3_800K_cage_persistence_by_seed.csv"
)

coupling_path = (
    OUT_ROOT
    / "F2_F3_800K_displacement_cage_coupling_by_seed.csv"
)

with persistence_path.open(
    "w",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(
            persistence_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        persistence_rows
    )

with coupling_path.open(
    "w",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(
            coupling_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        coupling_rows
    )

print(
    f"WROTE {persistence_path}"
)
print(
    f"ROWS {len(persistence_rows)}"
)

print(
    f"WROTE {coupling_path}"
)
print(
    f"ROWS {len(coupling_rows)}"
)

for path in (
    persistence_path,
    coupling_path,
):
    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    print(
        f"SHA256 {digest}  {path}"
    )
