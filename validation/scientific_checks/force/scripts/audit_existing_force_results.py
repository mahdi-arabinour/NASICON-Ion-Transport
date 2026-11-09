from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


snapshot_path = Path(sys.argv[1])
seed_path = Path(sys.argv[2])
composition_path = Path(sys.argv[3])
raw_dir = Path(sys.argv[4])

metrics = [
    "all_component_mae_eV_per_A",
    "all_component_rmse_eV_per_A",
    "na_component_mae_eV_per_A",
    "na_component_rmse_eV_per_A",
    "global_flattened_cosine",
    "max_atom_vector_error_eV_per_A",
]


def close(a, b, atol=2e-12, rtol=2e-12):
    return math.isclose(
        float(a),
        float(b),
        abs_tol=atol,
        rel_tol=rtol,
    )


with snapshot_path.open(newline="") as fh:
    snapshots = list(csv.DictReader(fh, delimiter="\t"))

if len(snapshots) != 12:
    raise SystemExit(
        f"FATAL: snapshot metric row count {len(snapshots)} != 12"
    )

if len({row["run_id"] for row in snapshots}) != 12:
    raise SystemExit("FATAL: snapshot run IDs are not unique")

groups = defaultdict(list)

for row in snapshots:
    run_id = row["run_id"]
    candidate = row["candidate"]
    seed = row["seed"]
    frame = int(row["frame_index"])
    time_ps = float(row["absolute_time_ps"])
    natoms = int(row["natoms"])
    na_atoms = int(row["na_atoms"])

    if candidate == "F2":
        if natoms != 409 or na_atoms != 69:
            raise SystemExit(
                f"FATAL: F2 atom count mismatch: "
                f"{run_id}: {natoms}/{na_atoms}"
            )
    elif candidate == "F3":
        if natoms != 406 or na_atoms != 66:
            raise SystemExit(
                f"FATAL: F3 atom count mismatch: "
                f"{run_id}: {natoms}/{na_atoms}"
            )
    else:
        raise SystemExit(
            f"FATAL: unexpected candidate: {candidate}"
        )

    expected_times = {
        500: 10.0,
        750: 15.0,
        1000: 20.0,
    }

    if frame not in expected_times:
        raise SystemExit(
            f"FATAL: unexpected frame: {run_id}: {frame}"
        )

    if not close(time_ps, expected_times[frame]):
        raise SystemExit(
            f"FATAL: frame/time mismatch: "
            f"{run_id}: {frame}/{time_ps}"
        )

    raw_path = raw_dir / f"{run_id}_forces.tsv"

    if not raw_path.is_file():
        raise SystemExit(
            f"FATAL: raw-force table missing: {run_id}"
        )

    with raw_path.open(newline="") as fh:
        raw_rows = list(
            csv.DictReader(fh, delimiter="\t")
        )

    if len(raw_rows) != natoms:
        raise SystemExit(
            f"FATAL: raw-force atom count mismatch: "
            f"{run_id}: {len(raw_rows)} != {natoms}"
        )

    indices = [
        int(raw["atom_index_1based"])
        for raw in raw_rows
    ]

    if indices != list(range(1, natoms + 1)):
        raise SystemExit(
            f"FATAL: raw-force atom index ordering mismatch: {run_id}"
        )

    elements = np.asarray(
        [raw["element"] for raw in raw_rows]
    )

    chgnet = np.asarray(
        [
            [
                float(raw["chgnet_fx_eV_per_A"]),
                float(raw["chgnet_fy_eV_per_A"]),
                float(raw["chgnet_fz_eV_per_A"]),
            ]
            for raw in raw_rows
        ],
        dtype=float,
    )

    dft = np.asarray(
        [
            [
                float(raw["dft_fx_eV_per_A"]),
                float(raw["dft_fy_eV_per_A"]),
                float(raw["dft_fz_eV_per_A"]),
            ]
            for raw in raw_rows
        ],
        dtype=float,
    )

    stored_delta = np.asarray(
        [
            [
                float(raw["delta_fx_eV_per_A"]),
                float(raw["delta_fy_eV_per_A"]),
                float(raw["delta_fz_eV_per_A"]),
            ]
            for raw in raw_rows
        ],
        dtype=float,
    )

    stored_norm = np.asarray(
        [
            float(raw["delta_vector_norm_eV_per_A"])
            for raw in raw_rows
        ],
        dtype=float,
    )

    if not np.isfinite(chgnet).all():
        raise SystemExit(
            f"FATAL: non-finite CHGNet force: {run_id}"
        )

    if not np.isfinite(dft).all():
        raise SystemExit(
            f"FATAL: non-finite DFT force: {run_id}"
        )

    delta = chgnet - dft

    if not np.allclose(
        delta,
        stored_delta,
        atol=2e-12,
        rtol=2e-12,
    ):
        raise SystemExit(
            f"FATAL: stored force delta mismatch: {run_id}"
        )

    vector_norm = np.linalg.norm(delta, axis=1)

    if not np.allclose(
        vector_norm,
        stored_norm,
        atol=2e-12,
        rtol=2e-12,
    ):
        raise SystemExit(
            f"FATAL: stored vector-norm mismatch: {run_id}"
        )

    na_mask = elements == "Na"

    if int(np.count_nonzero(na_mask)) != na_atoms:
        raise SystemExit(
            f"FATAL: Na count mismatch: {run_id}"
        )

    all_mae = float(
        np.mean(np.abs(delta))
    )

    all_rmse = float(
        np.sqrt(np.mean(delta * delta))
    )

    na_delta = delta[na_mask]

    na_mae = float(
        np.mean(np.abs(na_delta))
    )

    na_rmse = float(
        np.sqrt(np.mean(na_delta * na_delta))
    )

    denominator = float(
        np.linalg.norm(chgnet.ravel())
        * np.linalg.norm(dft.ravel())
    )

    if denominator == 0.0:
        raise SystemExit(
            f"FATAL: zero cosine denominator: {run_id}"
        )

    cosine = float(
        np.dot(
            chgnet.ravel(),
            dft.ravel(),
        )
        / denominator
    )

    max_atom = float(
        np.max(vector_norm)
    )

    recomputed = {
        "all_component_mae_eV_per_A": all_mae,
        "all_component_rmse_eV_per_A": all_rmse,
        "na_component_mae_eV_per_A": na_mae,
        "na_component_rmse_eV_per_A": na_rmse,
        "global_flattened_cosine": cosine,
        "max_atom_vector_error_eV_per_A": max_atom,
    }

    for metric, value in recomputed.items():
        if not close(row[metric], value):
            raise SystemExit(
                f"FATAL: snapshot metric mismatch: "
                f"{run_id}/{metric}"
            )

    if not (-1.000000000001 <= cosine <= 1.000000000001):
        raise SystemExit(
            f"FATAL: invalid cosine: {run_id}: {cosine}"
        )

    if (
        float(
            row["max_position_input_vs_trajectory_A"]
        )
        > 5.0e-12
    ):
        raise SystemExit(
            f"FATAL: geometry position integrity failed: {run_id}"
        )

    if (
        float(
            row["max_cell_input_vs_trajectory_A"]
        )
        > 5.0e-12
    ):
        raise SystemExit(
            f"FATAL: geometry cell integrity failed: {run_id}"
        )

    groups[(candidate, seed)].append(row)


expected_groups = {
    ("F2", "20260811"),
    ("F2", "20260812"),
    ("F3", "20260811"),
    ("F3", "20260812"),
}

if set(groups) != expected_groups:
    raise SystemExit(
        f"FATAL: unexpected seed groups: {sorted(groups)}"
    )

for key, rows in groups.items():
    if len(rows) != 3:
        raise SystemExit(
            f"FATAL: seed group does not contain "
            f"3 snapshots: {key}/{len(rows)}"
        )


with seed_path.open(newline="") as fh:
    seed_rows = list(
        csv.DictReader(fh, delimiter="\t")
    )

if len(seed_rows) != 4:
    raise SystemExit(
        f"FATAL: seed metric row count {len(seed_rows)} != 4"
    )

seed_lookup = {
    (row["candidate"], row["seed"]): row
    for row in seed_rows
}

if set(seed_lookup) != expected_groups:
    raise SystemExit(
        "FATAL: seed metric table group mismatch"
    )

for key, source_rows in groups.items():
    reported = seed_lookup[key]

    if int(reported["snapshot_count"]) != 3:
        raise SystemExit(
            f"FATAL: seed snapshot count mismatch: {key}"
        )

    for metric in metrics:
        expected = float(
            np.mean(
                [
                    float(row[metric])
                    for row in source_rows
                ]
            )
        )

        if not close(
            reported[metric],
            expected,
        ):
            raise SystemExit(
                f"FATAL: seed aggregation mismatch: "
                f"{key}/{metric}"
            )


with composition_path.open(newline="") as fh:
    composition_rows = list(
        csv.DictReader(fh, delimiter="\t")
    )

if len(composition_rows) != 12:
    raise SystemExit(
        f"FATAL: composition row count "
        f"{len(composition_rows)} != 12"
    )

seen = set()

for row in composition_rows:
    candidate = row["candidate"]
    metric = row["metric"]
    key = (candidate, metric)

    if key in seen:
        raise SystemExit(
            f"FATAL: duplicate composition metric: {key}"
        )

    seen.add(key)

    if candidate not in {"F2", "F3"}:
        raise SystemExit(
            f"FATAL: unexpected composition: {candidate}"
        )

    if metric not in metrics:
        raise SystemExit(
            f"FATAL: unexpected metric: {metric}"
        )

    if int(row["independent_seed_count"]) != 2:
        raise SystemExit(
            f"FATAL: independent-seed count mismatch: {key}"
        )

    if int(row["snapshots_per_seed"]) != 3:
        raise SystemExit(
            f"FATAL: snapshots-per-seed mismatch: {key}"
        )

    seed1 = float(
        seed_lookup[
            (candidate, "20260811")
        ][metric]
    )

    seed2 = float(
        seed_lookup[
            (candidate, "20260812")
        ][metric]
    )

    mean = float(
        np.mean([seed1, seed2])
    )

    sample_sd = float(
        np.std(
            [seed1, seed2],
            ddof=1,
        )
    )

    checks = {
        "seed20260811_mean": seed1,
        "seed20260812_mean": seed2,
        "composition_mean": mean,
        "sample_sd_across_seed_means": sample_sd,
    }

    for field, expected in checks.items():
        if not close(
            row[field],
            expected,
        ):
            raise SystemExit(
                f"FATAL: composition aggregation mismatch: "
                f"{key}/{field}"
            )


expected_seen = {
    (candidate, metric)
    for candidate in ("F2", "F3")
    for metric in metrics
}

if seen != expected_seen:
    raise SystemExit(
        "FATAL: incomplete composition metric grid"
    )


print("INDEPENDENT_RAW_FORCE_RECOMPUTATION=PASS")
print("SNAPSHOT_METRIC_RECOMPUTATION=PASS")
print("SEED_AGGREGATION_RECOMPUTATION=PASS")
print("COMPOSITION_AGGREGATION_RECOMPUTATION=PASS")
print("ATOM_INDEX_INTEGRITY=PASS")
print("ATOM_COUNT_INTEGRITY=PASS")
print("NA_COUNT_INTEGRITY=PASS")
print("FRAME_TIME_INTEGRITY=PASS")
print("GEOMETRY_INTEGRITY_REPORTED_PASS=YES")
print("FORMAL_P_VALUES_COMPUTED=NO")
print("POSTHOC_SNAPSHOT_REPLACEMENT=NO")
print("INDEPENDENT_POST_RUN_AUDIT=PASS")
