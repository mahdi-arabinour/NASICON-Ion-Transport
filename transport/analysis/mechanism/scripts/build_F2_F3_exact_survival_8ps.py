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

OUT = (
    MECHANISM_ROOT
    / "source_data"
    / "F2_F3_800K_exact_displacement_survival_8ps_by_seed.csv"
)

PROD_START = 250
FRAME_DT_PS = 0.02
LAG_PS = 8.0
LAG_FRAMES = int(round(LAG_PS / FRAME_DT_PS))

# Exact empirical survival evaluated on a regular threshold grid.
# 0.05 A includes the important 4 and 8 A thresholds exactly.
THRESHOLDS_A = np.arange(
    0.0,
    10.0 + 1e-12,
    0.05,
)

EXPECTED = {
    ("F2", "20260811", 4.0): 0.139429,
    ("F2", "20260812", 4.0): 0.107598,
    ("F3", "20260811", 4.0): 0.183558,
    ("F3", "20260812", 4.0): 0.209600,

    ("F2", "20260811", 8.0): 0.000121,
    ("F2", "20260812", 8.0): 0.000096,
    ("F3", "20260811", 8.0): 0.011723,
    ("F3", "20260812", 8.0): 0.018076,
}

rows = []

print("=" * 100)
print("EXACT 8 ps EMPIRICAL DISPLACEMENT-SURVIVAL ANALYSIS")
print("=" * 100)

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

        seed = path.parent.parent.name.split("seed")[-1]

        traj = Trajectory(str(path))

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

        disp = (
            prod[LAG_FRAMES:]
            - prod[:-LAG_FRAMES]
        )

        r = np.linalg.norm(
            disp,
            axis=2,
        ).ravel()

        total = int(r.size)

        expected_events = (
            (1001 - LAG_FRAMES)
            * len(na_idx)
        )

        if total != expected_events:
            raise RuntimeError(
                f"{candidate} seed {seed}: "
                f"event count {total} != expected {expected_events}"
            )

        print()
        print(
            f"{candidate} seed {seed}: "
            f"Na={len(na_idx)} "
            f"events={total} "
            f"max_r={np.max(r):.6f} A"
        )

        for threshold in THRESHOLDS_A:

            exceed = int(
                np.count_nonzero(
                    r > threshold
                )
            )

            fraction = (
                exceed
                / total
            )

            rows.append(
                {
                    "candidate": candidate,
                    "seed": seed,
                    "temperature_K": 800,
                    "lag_ps": LAG_PS,
                    "threshold_R_A": float(threshold),
                    "event_count": total,
                    "exceedance_count": exceed,
                    "fraction_r_gt_R": float(fraction),
                    "max_cell_change": float(max_cell_change),
                    "framework_drift_final_A": float(
                        np.linalg.norm(
                            drift[-1]
                        )
                    ),
                }
            )

        for threshold in (4.0, 8.0):

            observed = float(
                np.mean(
                    r > threshold
                )
            )

            expected = EXPECTED[
                (
                    candidate,
                    seed,
                    threshold,
                )
            ]

            print(
                f"  P(r>{threshold:.0f} A) "
                f"observed={observed:.9f} "
                f"locked={expected:.6f}"
            )

            if not np.isclose(
                observed,
                expected,
                atol=5e-7,
            ):
                raise RuntimeError(
                    f"{candidate} seed {seed}: "
                    f"P(r>{threshold}) mismatch"
                )

with OUT.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(rows)

expected_rows = (
    2
    * 2
    * len(THRESHOLDS_A)
)

if len(rows) != expected_rows:
    raise RuntimeError(
        f"row count {len(rows)} != expected {expected_rows}"
    )

digest = hashlib.sha256(
    OUT.read_bytes()
).hexdigest()

print()
print("=" * 100)
print(f"WROTE {OUT}")
print(f"ROWS {len(rows)}")
print(f"SHA256 {digest}  {OUT}")
print("EXACT_SURVIVAL_VERIFICATION=PASS")
print("LOCKED_4A_TAIL_VALUES_MATCH=YES")
print("LOCKED_8A_TAIL_VALUES_MATCH=YES")
print("=" * 100)
