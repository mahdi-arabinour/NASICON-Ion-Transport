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
GRID_N = 20

GRID_OUT = (
    OUT_ROOT
    / "F2_F3_800K_Na_density_grid20_by_seed.csv"
)

METRICS_OUT = (
    OUT_ROOT
    / "F2_F3_800K_Na_density_metrics.csv"
)

LOCKED_WITHIN = {
    ("F2", "20260811", "20260812"): {
        "pearson": 0.935280,
        "cosine": 0.939062,
        "hellinger": 0.207661,
        "js": 0.037884,
    },
    ("F3", "20260811", "20260812"): {
        "pearson": 0.922973,
        "cosine": 0.927442,
        "hellinger": 0.226446,
        "js": 0.045386,
    },
}

LOCKED_OCCUPANCY = {
    ("F2", "20260811"): 0.1930,
    ("F2", "20260812"): 0.1893,
    ("F3", "20260811"): 0.1980,
    ("F3", "20260812"): 0.1916,
}

LOCKED_CROSS = {
    ("20260811", "20260811"): {
        "pearson": 0.874607,
        "js": 0.065417,
        "tv": 0.260150,
    },
    ("20260811", "20260812"): {
        "pearson": 0.894464,
        "js": 0.056038,
        "tv": 0.237944,
    },
    ("20260812", "20260811"): {
        "pearson": 0.872975,
        "js": 0.065443,
        "tv": 0.254168,
    },
    ("20260812", "20260812"): {
        "pearson": 0.888534,
        "js": 0.056998,
        "tv": 0.236842,
    },
}

LOCKED_MEAN = {
    "pearson": 0.915082,
    "js": 0.041045,
    "tv": 0.207158,
}

LOCKED_AGGREGATE = {
    "mean_within_js": 0.041635,
    "mean_cross_js": 0.060974,
    "cross_to_within_js_ratio": 1.464492,
    "mean_within_tv": 0.189315,
    "mean_cross_tv": 0.247276,
    "cross_to_within_tv_ratio": 1.306162,
}

def normalize(x):
    x = np.asarray(x, dtype=float)
    total = float(np.sum(x))
    if total <= 0:
        raise RuntimeError("Cannot normalize zero grid")
    return x / total

def pearson(p, q):
    return float(
        np.corrcoef(
            p.ravel(),
            q.ravel(),
        )[0, 1]
    )

def cosine(p, q):
    a = p.ravel()
    b = q.ravel()
    return float(
        np.dot(a, b)
        / (
            np.linalg.norm(a)
            * np.linalg.norm(b)
        )
    )

def hellinger(p, q):
    p = normalize(p)
    q = normalize(q)
    return float(
        np.sqrt(
            0.5
            * np.sum(
                (
                    np.sqrt(p)
                    - np.sqrt(q)
                ) ** 2
            )
        )
    )

def js_divergence(p, q):
    p = normalize(p)
    q = normalize(q)
    m = 0.5 * (p + q)

    p_mask = p > 0
    q_mask = q > 0

    kl_pm = np.sum(
        p[p_mask]
        * np.log(
            p[p_mask]
            / m[p_mask]
        )
    )

    kl_qm = np.sum(
        q[q_mask]
        * np.log(
            q[q_mask]
            / m[q_mask]
        )
    )

    return float(
        0.5
        * (
            kl_pm
            + kl_qm
        )
    )

def total_variation(p, q):
    p = normalize(p)
    q = normalize(q)
    return float(
        0.5
        * np.sum(
            np.abs(
                p - q
            )
        )
    )

def compare(p, q):
    return {
        "pearson": pearson(p, q),
        "cosine": cosine(p, q),
        "hellinger": hellinger(p, q),
        "js": js_divergence(p, q),
        "tv": total_variation(p, q),
    }

grids = {}
grid_rows = []

print("=" * 112)
print("F2/F3 800 K Na-DENSITY ANALYSIS — 20x20x20 PERIODIC FRACTIONAL GRID")
print("=" * 112)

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

        seed = path.parent.parent.name.split("seed")[-1]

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
                f"{candidate} seed {seed}: "
                f"expected 1001 production frames, found {len(prod)}"
            )

        cell = np.asarray(
            frames[PROD_START].cell.array,
            dtype=float,
        )

        inv_cell = np.linalg.inv(
            cell
        )

        frac = (
            prod.reshape(-1, 3)
            @ inv_cell
        )

        frac = np.mod(
            frac,
            1.0,
        )

        counts, _ = np.histogramdd(
            frac,
            bins=(
                GRID_N,
                GRID_N,
                GRID_N,
            ),
            range=(
                (0.0, 1.0),
                (0.0, 1.0),
                (0.0, 1.0),
            ),
        )

        probability = normalize(
            counts
        )

        grids[
            (
                candidate,
                seed,
            )
        ] = probability

        occupancy = float(
            np.mean(
                counts > 0
            )
        )

        print()
        print(
            f"{candidate} seed {seed}: "
            f"Na={len(na_idx)} "
            f"events={frac.shape[0]} "
            f"occupied_grid_fraction={occupancy:.6f} "
            f"max_cell_change={max_cell_change:.3e}"
        )

        locked_occ = LOCKED_OCCUPANCY[
            (
                candidate,
                seed,
            )
        ]

        if not np.isclose(
            occupancy,
            locked_occ,
            atol=5e-5,
        ):
            raise RuntimeError(
                f"{candidate} seed {seed}: "
                f"occupancy mismatch "
                f"{occupancy:.8f} vs locked {locked_occ:.8f}"
            )

        for i in range(GRID_N):
            for j in range(GRID_N):
                for k in range(GRID_N):

                    grid_rows.append(
                        {
                            "candidate": candidate,
                            "seed": seed,
                            "temperature_K": 800,
                            "grid_n": GRID_N,
                            "i": i,
                            "j": j,
                            "k": k,
                            "fx_center": (i + 0.5) / GRID_N,
                            "fy_center": (j + 0.5) / GRID_N,
                            "fz_center": (k + 0.5) / GRID_N,
                            "count": int(
                                counts[
                                    i,
                                    j,
                                    k,
                                ]
                            ),
                            "probability": float(
                                probability[
                                    i,
                                    j,
                                    k,
                                ]
                            ),
                        }
                    )

metrics_rows = []

print()
print("=" * 112)
print("WITHIN-CANDIDATE SEED REPRODUCIBILITY")
print("=" * 112)

within_metrics = {}

for candidate in (
    "F2",
    "F3",
):

    p = grids[
        (
            candidate,
            "20260811",
        )
    ]

    q = grids[
        (
            candidate,
            "20260812",
        )
    ]

    m = compare(
        p,
        q,
    )

    within_metrics[
        candidate
    ] = m

    print(
        f"{candidate}: "
        f"Pearson={m['pearson']:.6f} "
        f"cosine={m['cosine']:.6f} "
        f"Hellinger={m['hellinger']:.6f} "
        f"JS={m['js']:.6f} "
        f"TV={m['tv']:.6f}"
    )

    locked = LOCKED_WITHIN[
        (
            candidate,
            "20260811",
            "20260812",
        )
    ]

    for name in (
        "pearson",
        "cosine",
        "hellinger",
        "js",
    ):
        if not np.isclose(
            m[name],
            locked[name],
            atol=5e-6,
        ):
            raise RuntimeError(
                f"{candidate} {name}: "
                f"{m[name]:.9f} != locked {locked[name]:.9f}"
            )

    metrics_rows.append(
        {
            "comparison_type": "within_candidate_seed",
            "candidate_1": candidate,
            "seed_1": "20260811",
            "candidate_2": candidate,
            "seed_2": "20260812",
            **m,
        }
    )

print()
print("=" * 112)
print("F2-vs-F3 CROSS-SEED COMPARISONS")
print("=" * 112)

cross_metrics = []

for f2_seed in (
    "20260811",
    "20260812",
):

    for f3_seed in (
        "20260811",
        "20260812",
    ):

        m = compare(
            grids[
                (
                    "F2",
                    f2_seed,
                )
            ],
            grids[
                (
                    "F3",
                    f3_seed,
                )
            ],
        )

        cross_metrics.append(
            m
        )

        print(
            f"F2 {f2_seed} vs F3 {f3_seed}: "
            f"Pearson={m['pearson']:.6f} "
            f"cosine={m['cosine']:.6f} "
            f"Hellinger={m['hellinger']:.6f} "
            f"JS={m['js']:.6f} "
            f"TV={m['tv']:.6f}"
        )

        locked = LOCKED_CROSS[
            (
                f2_seed,
                f3_seed,
            )
        ]

        for name in (
            "pearson",
            "js",
            "tv",
        ):
            if not np.isclose(
                m[name],
                locked[name],
                atol=5e-6,
            ):
                raise RuntimeError(
                    f"cross {f2_seed}/{f3_seed} {name}: "
                    f"{m[name]:.9f} != locked {locked[name]:.9f}"
                )

        metrics_rows.append(
            {
                "comparison_type": "cross_candidate_seed",
                "candidate_1": "F2",
                "seed_1": f2_seed,
                "candidate_2": "F3",
                "seed_2": f3_seed,
                **m,
            }
        )

f2_mean = 0.5 * (
    grids[
        (
            "F2",
            "20260811",
        )
    ]
    + grids[
        (
            "F2",
            "20260812",
        )
    ]
)

f3_mean = 0.5 * (
    grids[
        (
            "F3",
            "20260811",
        )
    ]
    + grids[
        (
            "F3",
            "20260812",
        )
    ]
)

mean_metrics = compare(
    f2_mean,
    f3_mean,
)

print()
print("=" * 112)
print("TWO-SEED MEAN DENSITY COMPARISON")
print("=" * 112)

print(
    f"F2 mean vs F3 mean: "
    f"Pearson={mean_metrics['pearson']:.6f} "
    f"cosine={mean_metrics['cosine']:.6f} "
    f"Hellinger={mean_metrics['hellinger']:.6f} "
    f"JS={mean_metrics['js']:.6f} "
    f"TV={mean_metrics['tv']:.6f}"
)

for name in (
    "pearson",
    "js",
    "tv",
):
    if not np.isclose(
        mean_metrics[name],
        LOCKED_MEAN[name],
        atol=5e-6,
    ):
        raise RuntimeError(
            f"mean density {name}: "
            f"{mean_metrics[name]:.9f} "
            f"!= locked {LOCKED_MEAN[name]:.9f}"
        )

metrics_rows.append(
    {
        "comparison_type": "candidate_mean",
        "candidate_1": "F2",
        "seed_1": "two_seed_mean",
        "candidate_2": "F3",
        "seed_2": "two_seed_mean",
        **mean_metrics,
    }
)

within_js = np.mean(
    [
        within_metrics["F2"]["js"],
        within_metrics["F3"]["js"],
    ]
)

within_tv = np.mean(
    [
        within_metrics["F2"]["tv"],
        within_metrics["F3"]["tv"],
    ]
)

cross_js = np.mean(
    [
        x["js"]
        for x in cross_metrics
    ]
)

cross_tv = np.mean(
    [
        x["tv"]
        for x in cross_metrics
    ]
)

js_ratio = (
    cross_js
    / within_js
)

tv_ratio = (
    cross_tv
    / within_tv
)

print()
print("=" * 112)
print("WITHIN-SEED NOISE vs CROSS-CANDIDATE DIFFERENCE")
print("=" * 112)

print(
    f"mean_within_JS={within_js:.6f}"
)
print(
    f"mean_cross_JS={cross_js:.6f}"
)
print(
    f"cross/within_JS_ratio={js_ratio:.6f}"
)

print(
    f"mean_within_TV={within_tv:.6f}"
)
print(
    f"mean_cross_TV={cross_tv:.6f}"
)
print(
    f"cross/within_TV_ratio={tv_ratio:.6f}"
)

observed_aggregate = {
    "mean_within_js": within_js,
    "mean_cross_js": cross_js,
    "cross_to_within_js_ratio": js_ratio,
    "mean_within_tv": within_tv,
    "mean_cross_tv": cross_tv,
    "cross_to_within_tv_ratio": tv_ratio,
}

for name, locked in LOCKED_AGGREGATE.items():

    if not np.isclose(
        observed_aggregate[name],
        locked,
        atol=5e-6,
    ):
        raise RuntimeError(
            f"{name}: "
            f"{observed_aggregate[name]:.9f} "
            f"!= locked {locked:.9f}"
        )

with GRID_OUT.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            grid_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        grid_rows
    )

with METRICS_OUT.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            metrics_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        metrics_rows
    )

print()
print("=" * 112)

for path in (
    GRID_OUT,
    METRICS_OUT,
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
print("DENSITY_GRID_SIZE=20x20x20")
print("DENSITY_SMOOTHING=NONE")
print("LOCKED_WITHIN_SEED_METRICS_MATCH=YES")
print("LOCKED_CROSS_CANDIDATE_METRICS_MATCH=YES")
print("LOCKED_CANDIDATE_MEAN_METRICS_MATCH=YES")
print("LOCKED_AGGREGATE_METRICS_MATCH=YES")
print("NA_DENSITY_SOURCE_DATA_GENERATION=PASS")
print("=" * 112)
