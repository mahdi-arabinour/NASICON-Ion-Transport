#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io.trajectory import Trajectory


EXPECTED_RAW_SCOPE_SHA256 = (
    "15789c10b92150ce9ad613e837e62f43"
    "b2544671b6c062fe06380d6315d1980a"
)

EXPECTED_PROTOCOL_SHA256 = (
    "9eb6609399b130dc34c91a612f26351b"
    "6c23af600a1fcfb306e0b46cbf1c591e"
)

EXPECTED_PATH_PREFIX = "/mnt/old_nasicon_root/"

EXPECTED_CANDIDATES = ("F1", "F2", "F3", "F4", "F5")
EXPECTED_TEMPERATURES = (600, 800, 1000)
EXPECTED_SEEDS = ("20260811", "20260812")

EXPECTED_TRAJECTORY_COUNT = 30
EXPECTED_FRAME_COUNT = 1251

REFERENCE_FRAME_INDEX = 250
FIRST_ANALYSIS_FRAME_INDEX = 251
LAST_ANALYSIS_FRAME_INDEX = 1250
ANALYZED_FRAME_COUNT = 1000

FRAME_INTERVAL_PS = 0.02
REFERENCE_TIME_PS = 5.00
FIRST_ANALYSIS_TIME_PS = 5.02
LAST_ANALYSIS_TIME_PS = 25.00

LOCAL_PAIR_CUTOFF_A = 3.0
LOCAL_PAIR_MIN_DISTANCE_A = 1.0e-8

CELL_ATOL_A = 1.0e-12
CELL_RTOL = 1.0e-12

QUANTILE = 0.95
QUANTILE_METHOD = "linear"

TRAJECTORY_METRICS = (
    "framework_rmsd_mean_A",
    "framework_rmsd_p95_A",
    "framework_rmsd_max_A",
    "framework_rmsd_final_A",
    "reference_local_pair_count",
    "local_pair_abs_fractional_distortion_mean",
    "local_pair_abs_fractional_distortion_p95",
    "local_pair_abs_fractional_distortion_max",
    "local_pair_abs_fractional_distortion_final_mean",
)


def fatal(message: str) -> None:
    raise RuntimeError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def fmt_float(value: float) -> str:
    return format(float(value), ".17g")


def q95(values: np.ndarray) -> float:
    return float(
        np.quantile(
            values,
            QUANTILE,
            method=QUANTILE_METHOD,
        )
    )


def read_scope(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        rows = list(
            csv.DictReader(
                fh,
                delimiter="\t",
            )
        )

    required = {
        "candidate",
        "temperature_K",
        "seed",
        "run_id",
        "trajectory_path",
        "trajectory_sha256",
        "trajectory_size_bytes",
    }

    if not rows:
        fatal("raw-scope manifest is empty")

    missing = required - set(rows[0])

    if missing:
        fatal(
            f"raw-scope manifest missing fields: "
            f"{sorted(missing)}"
        )

    return rows


def validate_scope(
    rows: list[dict[str, str]],
) -> None:
    if len(rows) != EXPECTED_TRAJECTORY_COUNT:
        fatal(
            f"expected {EXPECTED_TRAJECTORY_COUNT} "
            f"scope rows, found {len(rows)}"
        )

    expected = {
        (
            candidate,
            temperature,
            seed,
        )
        for candidate in EXPECTED_CANDIDATES
        for temperature in EXPECTED_TEMPERATURES
        for seed in EXPECTED_SEEDS
    }

    actual = {
        (
            row["candidate"],
            int(row["temperature_K"]),
            row["seed"],
        )
        for row in rows
    }

    if actual != expected:
        fatal(
            "raw-scope condition grid does not equal "
            "F1-F5 x 600/800/1000 K x "
            "20260811/20260812"
        )

    run_ids = [
        row["run_id"]
        for row in rows
    ]

    if len(set(run_ids)) != EXPECTED_TRAJECTORY_COUNT:
        fatal("raw-scope run IDs are not unique")


def resolve_trajectory_path(
    path_text: str,
) -> Path:
    """Map the locked historical path onto an optional source mount."""
    if not path_text.startswith(EXPECTED_PATH_PREFIX):
        fatal(
            "trajectory path is outside locked "
            f"historical prefix: {path_text}"
        )

    source_mount_text = os.environ.get(
        "NASICON_FRAMEWORK_SOURCE_MOUNT",
        EXPECTED_PATH_PREFIX.rstrip("/"),
    )

    source_mount = Path(
        source_mount_text
    ).expanduser().resolve()

    relative_path = path_text[
        len(EXPECTED_PATH_PREFIX):
    ]

    return source_mount / relative_path


def preflight_trajectory_files(
    rows: list[dict[str, str]],
) -> None:
    for row in rows:
        path_text = row["trajectory_path"]
        path = resolve_trajectory_path(
            path_text
        )

        if not path.is_file():
            fatal(f"trajectory missing: {path}")

        actual_size = path.stat().st_size
        expected_size = int(
            row["trajectory_size_bytes"]
        )

        if actual_size != expected_size:
            fatal(
                f"trajectory size mismatch: "
                f"{row['run_id']}"
            )

        actual_sha = sha256(path)

        if actual_sha != row["trajectory_sha256"]:
            fatal(
                f"trajectory SHA256 mismatch: "
                f"{row['run_id']}"
            )


def verify_atom_state(
    atoms,
    reference_symbols: list[str],
    reference_cell: np.ndarray,
    reference_pbc: np.ndarray,
    run_id: str,
    frame_index: int,
) -> None:
    symbols = atoms.get_chemical_symbols()

    if symbols != reference_symbols:
        fatal(
            f"{run_id}: atom identity/order changed "
            f"at frame {frame_index}"
        )

    cell = np.asarray(
        atoms.cell.array,
        dtype=float,
    )

    if not np.isfinite(cell).all():
        fatal(
            f"{run_id}: non-finite cell at "
            f"frame {frame_index}"
        )

    if not np.allclose(
        cell,
        reference_cell,
        atol=CELL_ATOL_A,
        rtol=CELL_RTOL,
    ):
        fatal(
            f"{run_id}: cell changed beyond locked "
            f"tolerance at frame {frame_index}"
        )

    pbc = np.asarray(
        atoms.pbc,
        dtype=bool,
    )

    if not np.array_equal(
        pbc,
        reference_pbc,
    ):
        fatal(
            f"{run_id}: PBC state changed at "
            f"frame {frame_index}"
        )

    positions = np.asarray(
        atoms.positions,
        dtype=float,
    )

    if not np.isfinite(positions).all():
        fatal(
            f"{run_id}: non-finite coordinate at "
            f"frame {frame_index}"
        )


def analyze_one_trajectory(
    row: dict[str, str],
) -> dict[str, object]:
    path = resolve_trajectory_path(
        row["trajectory_path"]
    )

    run_id = row["run_id"]

    trajectory = Trajectory(
        str(path),
        mode="r",
    )

    try:
        frame_count = len(trajectory)

        if frame_count != EXPECTED_FRAME_COUNT:
            fatal(
                f"{run_id}: expected "
                f"{EXPECTED_FRAME_COUNT} frames, "
                f"found {frame_count}"
            )

        reference = trajectory[
            REFERENCE_FRAME_INDEX
        ]

        reference_symbols = (
            reference.get_chemical_symbols()
        )

        reference_cell = np.asarray(
            reference.cell.array,
            dtype=float,
        )

        reference_pbc = np.asarray(
            reference.pbc,
            dtype=bool,
        )

        if reference_pbc.shape != (3,):
            fatal(
                f"{run_id}: unexpected PBC shape"
            )

        if not bool(np.all(reference_pbc)):
            fatal(
                f"{run_id}: protocol requires "
                "periodicity in XYZ"
            )

        if not np.isfinite(reference_cell).all():
            fatal(
                f"{run_id}: non-finite reference cell"
            )

        if abs(
            float(
                np.linalg.det(
                    reference_cell
                )
            )
        ) <= 1.0e-12:
            fatal(
                f"{run_id}: invalid reference cell"
            )

        reference_positions = np.asarray(
            reference.positions,
            dtype=float,
        )

        if not np.isfinite(
            reference_positions
        ).all():
            fatal(
                f"{run_id}: non-finite reference "
                "coordinates"
            )

        framework_mask = np.asarray(
            [
                symbol != "Na"
                for symbol in reference_symbols
            ],
            dtype=bool,
        )

        framework_indices = np.flatnonzero(
            framework_mask
        )

        framework_count = int(
            framework_indices.size
        )

        if framework_count == 0:
            fatal(
                f"{run_id}: no non-Na framework atoms"
            )

        reference_framework_positions = (
            reference_positions[
                framework_indices
            ]
        )

        pair_i_all, pair_j_all = (
            np.triu_indices(
                framework_count,
                k=1,
            )
        )

        reference_pair_vectors = (
            reference_framework_positions[
                pair_j_all
            ]
            - reference_framework_positions[
                pair_i_all
            ]
        )

        _, reference_pair_distances_all = (
            find_mic(
                reference_pair_vectors,
                cell=reference_cell,
                pbc=reference_pbc,
            )
        )

        reference_pair_distances_all = (
            np.asarray(
                reference_pair_distances_all,
                dtype=float,
            )
        )

        pair_mask = (
            (
                reference_pair_distances_all
                > LOCAL_PAIR_MIN_DISTANCE_A
            )
            & (
                reference_pair_distances_all
                <= LOCAL_PAIR_CUTOFF_A
            )
        )

        pair_i = pair_i_all[
            pair_mask
        ]

        pair_j = pair_j_all[
            pair_mask
        ]

        reference_pair_distances = (
            reference_pair_distances_all[
                pair_mask
            ]
        )

        pair_count = int(
            reference_pair_distances.size
        )

        if pair_count == 0:
            fatal(
                f"{run_id}: no fixed reference "
                "local pairs within cutoff"
            )

        rmsd_values = np.empty(
            ANALYZED_FRAME_COUNT,
            dtype=np.float64,
        )

        pair_distortion_values = np.empty(
            (
                ANALYZED_FRAME_COUNT,
                pair_count,
            ),
            dtype=np.float64,
        )

        analyzed_index = 0

        for frame_index in range(
            EXPECTED_FRAME_COUNT
        ):
            atoms = trajectory[
                frame_index
            ]

            verify_atom_state(
                atoms=atoms,
                reference_symbols=reference_symbols,
                reference_cell=reference_cell,
                reference_pbc=reference_pbc,
                run_id=run_id,
                frame_index=frame_index,
            )

            if (
                frame_index
                < FIRST_ANALYSIS_FRAME_INDEX
            ):
                continue

            positions = np.asarray(
                atoms.positions,
                dtype=float,
            )

            framework_positions = (
                positions[
                    framework_indices
                ]
            )

            raw_displacements = (
                framework_positions
                - reference_framework_positions
            )

            mic_displacements, _ = find_mic(
                raw_displacements,
                cell=reference_cell,
                pbc=reference_pbc,
            )

            mic_displacements = np.asarray(
                mic_displacements,
                dtype=float,
            )

            translation = np.mean(
                mic_displacements,
                axis=0,
            )

            corrected = (
                mic_displacements
                - translation
            )

            squared_norms = np.sum(
                corrected * corrected,
                axis=1,
            )

            rmsd = float(
                np.sqrt(
                    np.mean(
                        squared_norms
                    )
                )
            )

            rmsd_values[
                analyzed_index
            ] = rmsd

            pair_vectors = (
                framework_positions[
                    pair_j
                ]
                - framework_positions[
                    pair_i
                ]
            )

            _, pair_distances = find_mic(
                pair_vectors,
                cell=reference_cell,
                pbc=reference_pbc,
            )

            pair_distances = np.asarray(
                pair_distances,
                dtype=float,
            )

            fractional_distortion = (
                np.abs(
                    pair_distances
                    - reference_pair_distances
                )
                / reference_pair_distances
            )

            if not np.isfinite(
                fractional_distortion
            ).all():
                fatal(
                    f"{run_id}: non-finite local-pair "
                    f"distortion at frame {frame_index}"
                )

            pair_distortion_values[
                analyzed_index,
                :,
            ] = fractional_distortion

            analyzed_index += 1

        if analyzed_index != ANALYZED_FRAME_COUNT:
            fatal(
                f"{run_id}: analyzed-frame count "
                f"{analyzed_index} != "
                f"{ANALYZED_FRAME_COUNT}"
            )

        if not np.isfinite(
            rmsd_values
        ).all():
            fatal(
                f"{run_id}: non-finite RMSD value"
            )

        pair_flat = (
            pair_distortion_values.ravel()
        )

        output = {
            "candidate": row["candidate"],
            "temperature_K": int(
                row["temperature_K"]
            ),
            "seed": row["seed"],
            "run_id": run_id,
            "trajectory_sha256": (
                row["trajectory_sha256"]
            ),
            "frame_count": frame_count,
            "framework_atom_count": (
                framework_count
            ),
            "reference_frame_index": (
                REFERENCE_FRAME_INDEX
            ),
            "reference_time_ps": (
                REFERENCE_TIME_PS
            ),
            "analysis_first_frame_index": (
                FIRST_ANALYSIS_FRAME_INDEX
            ),
            "analysis_last_frame_index": (
                LAST_ANALYSIS_FRAME_INDEX
            ),
            "analyzed_frame_count": (
                analyzed_index
            ),
            "framework_rmsd_mean_A": float(
                np.mean(
                    rmsd_values
                )
            ),
            "framework_rmsd_p95_A": q95(
                rmsd_values
            ),
            "framework_rmsd_max_A": float(
                np.max(
                    rmsd_values
                )
            ),
            "framework_rmsd_final_A": float(
                rmsd_values[-1]
            ),
            "reference_local_pair_count": (
                pair_count
            ),
            "local_pair_abs_fractional_distortion_mean": float(
                np.mean(
                    pair_flat
                )
            ),
            "local_pair_abs_fractional_distortion_p95": q95(
                pair_flat
            ),
            "local_pair_abs_fractional_distortion_max": float(
                np.max(
                    pair_flat
                )
            ),
            "local_pair_abs_fractional_distortion_final_mean": float(
                np.mean(
                    pair_distortion_values[
                        -1,
                        :,
                    ]
                )
            ),
        }

        return output

    finally:
        trajectory.close()


def aggregate_conditions(
    trajectory_rows: list[
        dict[str, object]
    ],
) -> list[dict[str, object]]:
    groups: dict[
        tuple[str, int],
        dict[str, dict[str, object]],
    ] = defaultdict(dict)

    for row in trajectory_rows:
        key = (
            str(row["candidate"]),
            int(row["temperature_K"]),
        )

        seed = str(
            row["seed"]
        )

        if seed in groups[key]:
            fatal(
                f"duplicate seed in condition: "
                f"{key}/{seed}"
            )

        groups[key][seed] = row

    expected_condition_count = (
        len(EXPECTED_CANDIDATES)
        * len(EXPECTED_TEMPERATURES)
    )

    if len(groups) != expected_condition_count:
        fatal(
            f"expected {expected_condition_count} "
            f"candidate-temperature groups, "
            f"found {len(groups)}"
        )

    rows = []

    for candidate in EXPECTED_CANDIDATES:
        for temperature in EXPECTED_TEMPERATURES:
            key = (
                candidate,
                temperature,
            )

            seeds = groups.get(
                key,
                {},
            )

            if set(seeds) != set(
                EXPECTED_SEEDS
            ):
                fatal(
                    f"condition {key} does not contain "
                    "exactly both locked seeds"
                )

            row_11 = seeds[
                "20260811"
            ]

            row_12 = seeds[
                "20260812"
            ]

            for metric in TRAJECTORY_METRICS:
                value_11 = float(
                    row_11[
                        metric
                    ]
                )

                value_12 = float(
                    row_12[
                        metric
                    ]
                )

                values = np.asarray(
                    [
                        value_11,
                        value_12,
                    ],
                    dtype=float,
                )

                rows.append(
                    {
                        "candidate": candidate,
                        "temperature_K": (
                            temperature
                        ),
                        "metric": metric,
                        "seed20260811_value": (
                            value_11
                        ),
                        "seed20260812_value": (
                            value_12
                        ),
                        "seed_mean": float(
                            np.mean(
                                values
                            )
                        ),
                        "sample_sd_across_seeds": float(
                            np.std(
                                values,
                                ddof=1,
                            )
                        ),
                        "independent_seed_count": 2,
                    }
                )

    return rows


def stringify_row(
    row: dict[str, object],
) -> dict[str, str]:
    result = {}

    for key, value in row.items():
        if isinstance(
            value,
            (float, np.floating),
        ):
            result[key] = fmt_float(
                float(value)
            )
        else:
            result[key] = str(
                value
            )

    return result


def write_tsv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    if path.exists():
        fatal(
            f"refusing overwrite: {path}"
        )

    with path.open(
        "x",
        newline="",
    ) as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                stringify_row(
                    row
                )
            )


def write_method_record(
    path: Path,
    script_path: Path,
    raw_scope_path: Path,
    protocol_path: Path,
    trajectory_count: int,
    start_utc: str,
    end_utc: str,
) -> None:
    if path.exists():
        fatal(
            f"refusing overwrite: {path}"
        )

    text = "\n".join(
        [
            "NASICON FRAMEWORK-STABILITY ANALYSIS",
            "LOCKED METHOD RECORD",
            "====================",
            "",
            f"analysis_script={script_path}",
            f"analysis_script_sha256={sha256(script_path)}",
            f"raw_scope_sha256={sha256(raw_scope_path)}",
            f"protocol_lock_sha256={sha256(protocol_path)}",
            "",
            f"analysis_start_utc={start_utc}",
            f"analysis_end_utc={end_utc}",
            "",
            f"trajectory_count={trajectory_count}",
            "independent_seeds=20260811,20260812",
            "independent_seed_count=2",
            "candidates=F1,F2,F3,F4,F5",
            "temperatures_K=600,800,1000",
            "",
            "reference_frame_index=250",
            "reference_time_ps=5.00",
            "analysis_frame_indices=251-1250",
            "analysis_time_ps=5.02-25.00",
            "analyzed_frames_per_trajectory=1000",
            "",
            "framework_atoms=ALL_NON_NA",
            "periodic_displacement=ASE_FIND_MIC",
            "whole_framework_translation_removed=YES",
            "rotational_alignment=NO",
            "cell_rescaling=NO",
            "affine_deformation_removal=NO",
            "",
            "cell_absolute_tolerance_A=1e-12",
            "cell_relative_tolerance=1e-12",
            "",
            "primary_metric=TRANSLATION_CORRECTED_FRAMEWORK_RMSD",
            "rmsd_mean_aggregation=MEAN_OVER_1000_POST_REFERENCE_FRAMES",
            "rmsd_p95_aggregation=95TH_PERCENTILE_OVER_1000_POST_REFERENCE_FRAMES",
            "rmsd_max_aggregation=MAX_OVER_1000_POST_REFERENCE_FRAMES",
            "rmsd_final_definition=FRAME_1250",
            "",
            "reference_local_pair_cutoff_A=3.0",
            "reference_local_pair_min_distance_A=1e-8",
            "reference_local_pair_set=FROZEN_AT_FRAME_250",
            "local_pair_distortion=ABS_D_MINUS_D0_DIVIDED_BY_D0",
            "local_pair_mean_aggregation=MEAN_OVER_ALL_FIXED_PAIR_X_POST_REFERENCE_FRAME_VALUES",
            "local_pair_p95_aggregation=95TH_PERCENTILE_OVER_ALL_FIXED_PAIR_X_POST_REFERENCE_FRAME_VALUES",
            "local_pair_max_aggregation=MAX_OVER_ALL_FIXED_PAIR_X_POST_REFERENCE_FRAME_VALUES",
            "local_pair_final_mean_definition=MEAN_OVER_FIXED_PAIRS_AT_FRAME_1250",
            "",
            "quantile_probability=0.95",
            "quantile_method=linear",
            "",
            "condition_aggregation=SEED_LEVEL",
            "condition_seed_mean=ARITHMETIC_MEAN_OF_TWO_SEED_TRAJECTORY_VALUES",
            "condition_sample_sd=NUMPY_STD_DDOF_1_OVER_TWO_SEED_TRAJECTORY_VALUES",
            "",
            "formal_p_values=NO",
            "confidence_intervals=NO",
            "binary_stability_threshold=NO",
            "posthoc_trajectory_exclusion=NO",
            "posthoc_seed_exclusion=NO",
            "stored_force_values_used=NO",
            "new_MD_run=NO",
            "new_QE_run=NO",
            "new_CHGNet_run=NO",
            "",
        ]
    )

    path.write_text(
        text
    )


def write_bundle_manifest(
    bundle: Path,
    filenames: list[str],
) -> None:
    manifest = (
        bundle
        / "FRAMEWORK_STABILITY_RESULT_BUNDLE_SHA256.txt"
    )

    if manifest.exists():
        fatal(
            f"refusing overwrite: {manifest}"
        )

    lines = []

    for name in filenames:
        path = bundle / name

        lines.append(
            f"{sha256(path)}  {name}"
        )

    manifest.write_text(
        "\n".join(lines) + "\n"
    )


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "usage: "
            "analyze_framework_stability_locked_v1.py "
            "<raw_scope.tsv> "
            "<protocol_lock.txt> "
            "<output_bundle_dir>",
            file=sys.stderr,
        )

        return 2

    raw_scope_path = Path(
        sys.argv[1]
    )

    protocol_path = Path(
        sys.argv[2]
    )

    output_bundle = Path(
        sys.argv[3]
    )

    pending_bundle = output_bundle.with_name(
        output_bundle.name
        + ".pending"
    )

    if output_bundle.exists():
        fatal(
            f"final output bundle already exists: "
            f"{output_bundle}"
        )

    if pending_bundle.exists():
        fatal(
            f"pending output bundle already exists: "
            f"{pending_bundle}"
        )

    if sha256(
        raw_scope_path
    ) != EXPECTED_RAW_SCOPE_SHA256:
        fatal(
            "raw-scope SHA256 does not match "
            "locked implementation"
        )

    if sha256(
        protocol_path
    ) != EXPECTED_PROTOCOL_SHA256:
        fatal(
            "protocol SHA256 does not match "
            "locked implementation"
        )

    scope_rows = read_scope(
        raw_scope_path
    )

    validate_scope(
        scope_rows
    )

    preflight_trajectory_files(
        scope_rows
    )

    scope_rows.sort(
        key=lambda row: (
            int(
                row["candidate"][1:]
            ),
            int(
                row["temperature_K"]
            ),
            int(
                row["seed"]
            ),
        )
    )

    analysis_start_utc = utc_now()

    trajectory_results = []

    for row in scope_rows:
        trajectory_results.append(
            analyze_one_trajectory(
                row
            )
        )

    if (
        len(trajectory_results)
        != EXPECTED_TRAJECTORY_COUNT
    ):
        fatal(
            "analysis did not produce exactly "
            "30 trajectory rows"
        )

    condition_results = (
        aggregate_conditions(
            trajectory_results
        )
    )

    expected_condition_rows = (
        len(EXPECTED_CANDIDATES)
        * len(EXPECTED_TEMPERATURES)
        * len(TRAJECTORY_METRICS)
    )

    if (
        len(condition_results)
        != expected_condition_rows
    ):
        fatal(
            f"condition table has "
            f"{len(condition_results)} rows, "
            f"expected {expected_condition_rows}"
        )

    analysis_end_utc = utc_now()

    pending_bundle.mkdir(
        parents=True,
        exist_ok=False,
    )

    trajectory_file = (
        pending_bundle
        / "trajectory_framework_metrics.tsv"
    )

    condition_file = (
        pending_bundle
        / "condition_framework_metrics.tsv"
    )

    method_file = (
        pending_bundle
        / "FRAMEWORK_STABILITY_METHOD_RECORD.txt"
    )

    trajectory_fields = [
        "candidate",
        "temperature_K",
        "seed",
        "run_id",
        "trajectory_sha256",
        "frame_count",
        "framework_atom_count",
        "reference_frame_index",
        "reference_time_ps",
        "analysis_first_frame_index",
        "analysis_last_frame_index",
        "analyzed_frame_count",
        "framework_rmsd_mean_A",
        "framework_rmsd_p95_A",
        "framework_rmsd_max_A",
        "framework_rmsd_final_A",
        "reference_local_pair_count",
        "local_pair_abs_fractional_distortion_mean",
        "local_pair_abs_fractional_distortion_p95",
        "local_pair_abs_fractional_distortion_max",
        "local_pair_abs_fractional_distortion_final_mean",
    ]

    condition_fields = [
        "candidate",
        "temperature_K",
        "metric",
        "seed20260811_value",
        "seed20260812_value",
        "seed_mean",
        "sample_sd_across_seeds",
        "independent_seed_count",
    ]

    write_tsv(
        trajectory_file,
        trajectory_fields,
        trajectory_results,
    )

    write_tsv(
        condition_file,
        condition_fields,
        condition_results,
    )

    write_method_record(
        method_file,
        Path(__file__),
        raw_scope_path,
        protocol_path,
        len(trajectory_results),
        analysis_start_utc,
        analysis_end_utc,
    )

    bundle_files = [
        "trajectory_framework_metrics.tsv",
        "condition_framework_metrics.tsv",
        "FRAMEWORK_STABILITY_METHOD_RECORD.txt",
    ]

    write_bundle_manifest(
        pending_bundle,
        bundle_files,
    )

    for path in pending_bundle.iterdir():
        os.chmod(
            path,
            0o444,
        )

    os.replace(
        pending_bundle,
        output_bundle,
    )

    print(
        "FRAMEWORK_STABILITY_ANALYSIS_COMPLETE=YES"
    )

    print(
        "TRAJECTORY_METRIC_ROWS=30"
    )

    print(
        f"CONDITION_METRIC_ROWS="
        f"{expected_condition_rows}"
    )

    print(
        "INDEPENDENT_REPLICATE_UNIT=SEED"
    )

    print(
        "FORMAL_P_VALUES_COMPUTED=NO"
    )

    print(
        "STORED_FORCE_VALUES_USED=NO"
    )

    print(
        "SCIENTIFIC_SIMULATION_RUN=NO"
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(
            main()
        )
    except Exception as exc:
        print(
            f"FATAL: {exc}",
            file=sys.stderr,
        )

        raise SystemExit(1)
