#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import os
import math
import sys
from collections import defaultdict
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

EXPECTED_TRAJECTORY_RESULT_SHA256 = (
    "b91125ad8ee1d2978ac0fb8f77cbdfb"
    "2067388b945eb7922b9c9060a066e439e"
)

EXPECTED_CONDITION_RESULT_SHA256 = (
    "f4cc6691700753c349f6faaac0c571d7"
    "7bd6a6a2146e7f476e8d04d13021f21d"
)

EXPECTED_CANDIDATES = ("F1", "F2", "F3", "F4", "F5")
EXPECTED_TEMPERATURES = (600, 800, 1000)
EXPECTED_SEEDS = ("20260811", "20260812")

EXPECTED_TRAJECTORY_COUNT = 30
EXPECTED_CONDITION_COUNT = 15
EXPECTED_CONDITION_METRIC_ROWS = 135
EXPECTED_FRAME_COUNT = 1251

REFERENCE_FRAME = 250
FIRST_FRAME = 251
LAST_FRAME = 1250
ANALYZED_FRAMES = 1000

PAIR_CUTOFF_A = 3.0
PAIR_MIN_A = 1.0e-8

CELL_ATOL_A = 1.0e-12
CELL_RTOL = 1.0e-12

FLOAT_RTOL = 1.0e-12
FLOAT_ATOL = 1.0e-12

METRICS = (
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


def die(message: str) -> None:
    raise RuntimeError(message)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as fh:
        while True:
            block = fh.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def close_enough(a: float, b: float) -> bool:
    return math.isclose(
        float(a),
        float(b),
        rel_tol=FLOAT_RTOL,
        abs_tol=FLOAT_ATOL,
    )


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(
            csv.DictReader(
                fh,
                delimiter="\t",
            )
        )


def verify_frame(
    atoms,
    symbols: list[str],
    cell: np.ndarray,
    pbc: np.ndarray,
    run_id: str,
    frame_index: int,
) -> None:
    if atoms.get_chemical_symbols() != symbols:
        die(
            f"{run_id}: atom identity/order mismatch "
            f"at frame {frame_index}"
        )

    frame_cell = np.asarray(
        atoms.cell.array,
        dtype=float,
    )

    if not np.allclose(
        frame_cell,
        cell,
        atol=CELL_ATOL_A,
        rtol=CELL_RTOL,
    ):
        die(
            f"{run_id}: cell mismatch at "
            f"frame {frame_index}"
        )

    frame_pbc = np.asarray(
        atoms.pbc,
        dtype=bool,
    )

    if not np.array_equal(
        frame_pbc,
        pbc,
    ):
        die(
            f"{run_id}: PBC mismatch at "
            f"frame {frame_index}"
        )

    positions = np.asarray(
        atoms.positions,
        dtype=float,
    )

    if not np.isfinite(positions).all():
        die(
            f"{run_id}: nonfinite coordinates "
            f"at frame {frame_index}"
        )


def resolve_trajectory_path(
    path_text: str,
) -> Path:
    """Map the locked historical path onto an optional source mount."""
    historical_prefix = "/mnt/old_nasicon_root/"

    if not path_text.startswith(historical_prefix):
        die(
            "trajectory path is outside locked "
            f"historical prefix: {path_text}"
        )

    source_mount_text = os.environ.get(
        "NASICON_FRAMEWORK_SOURCE_MOUNT",
        historical_prefix.rstrip("/"),
    )

    source_mount = Path(
        source_mount_text
    ).expanduser().resolve()

    relative_path = path_text[
        len(historical_prefix):
    ]

    return source_mount / relative_path


def recompute_trajectory(
    scope_row: dict[str, str],
) -> dict[str, float | int | str]:
    run_id = scope_row["run_id"]
    path = resolve_trajectory_path(
        scope_row["trajectory_path"]
    )

    if file_sha256(path) != scope_row["trajectory_sha256"]:
        die(
            f"{run_id}: trajectory SHA256 mismatch"
        )

    trajectory = Trajectory(
        str(path),
        mode="r",
    )

    try:
        if len(trajectory) != EXPECTED_FRAME_COUNT:
            die(
                f"{run_id}: unexpected frame count"
            )

        ref = trajectory[REFERENCE_FRAME]

        symbols = ref.get_chemical_symbols()

        cell = np.asarray(
            ref.cell.array,
            dtype=float,
        )

        pbc = np.asarray(
            ref.pbc,
            dtype=bool,
        )

        if pbc.shape != (3,) or not bool(np.all(pbc)):
            die(
                f"{run_id}: protocol requires XYZ PBC"
            )

        if (
            not np.isfinite(cell).all()
            or abs(float(np.linalg.det(cell))) <= 1.0e-12
        ):
            die(
                f"{run_id}: invalid reference cell"
            )

        reference_positions = np.asarray(
            ref.positions,
            dtype=float,
        )

        framework_indices = np.asarray(
            [
                i
                for i, symbol in enumerate(symbols)
                if symbol != "Na"
            ],
            dtype=int,
        )

        if framework_indices.size == 0:
            die(
                f"{run_id}: no framework atoms"
            )

        ref_fw = reference_positions[
            framework_indices
        ]

        pi_all, pj_all = np.triu_indices(
            len(framework_indices),
            k=1,
        )

        ref_pair_vectors = (
            ref_fw[pj_all]
            - ref_fw[pi_all]
        )

        _, ref_pair_dist_all = find_mic(
            ref_pair_vectors,
            cell=cell,
            pbc=pbc,
        )

        ref_pair_dist_all = np.asarray(
            ref_pair_dist_all,
            dtype=float,
        )

        keep = (
            (ref_pair_dist_all > PAIR_MIN_A)
            & (ref_pair_dist_all <= PAIR_CUTOFF_A)
        )

        pi = pi_all[keep]
        pj = pj_all[keep]
        ref_pair_dist = ref_pair_dist_all[keep]

        if ref_pair_dist.size == 0:
            die(
                f"{run_id}: no reference local pairs"
            )

        rmsd = np.empty(
            ANALYZED_FRAMES,
            dtype=np.float64,
        )

        distortion = np.empty(
            (
                ANALYZED_FRAMES,
                len(ref_pair_dist),
            ),
            dtype=np.float64,
        )

        out_index = 0

        for frame_index in range(EXPECTED_FRAME_COUNT):
            atoms = trajectory[frame_index]

            verify_frame(
                atoms,
                symbols,
                cell,
                pbc,
                run_id,
                frame_index,
            )

            if frame_index < FIRST_FRAME:
                continue

            fw = np.asarray(
                atoms.positions,
                dtype=float,
            )[framework_indices]

            displacement = fw - ref_fw

            mic_displacement, _ = find_mic(
                displacement,
                cell=cell,
                pbc=pbc,
            )

            mic_displacement = np.asarray(
                mic_displacement,
                dtype=float,
            )

            center = mic_displacement.mean(
                axis=0
            )

            corrected = (
                mic_displacement
                - center
            )

            rmsd[out_index] = np.sqrt(
                np.mean(
                    np.sum(
                        corrected ** 2,
                        axis=1,
                    )
                )
            )

            pair_vectors = (
                fw[pj]
                - fw[pi]
            )

            _, pair_dist = find_mic(
                pair_vectors,
                cell=cell,
                pbc=pbc,
            )

            pair_dist = np.asarray(
                pair_dist,
                dtype=float,
            )

            distortion[out_index, :] = (
                np.abs(
                    pair_dist
                    - ref_pair_dist
                )
                / ref_pair_dist
            )

            out_index += 1

        if out_index != ANALYZED_FRAMES:
            die(
                f"{run_id}: analyzed frame count mismatch"
            )

        if (
            not np.isfinite(rmsd).all()
            or not np.isfinite(distortion).all()
        ):
            die(
                f"{run_id}: nonfinite recomputed metric"
            )

        flat = distortion.reshape(-1)

        return {
            "candidate": scope_row["candidate"],
            "temperature_K": int(
                scope_row["temperature_K"]
            ),
            "seed": scope_row["seed"],
            "run_id": run_id,
            "trajectory_sha256": (
                scope_row["trajectory_sha256"]
            ),
            "frame_count": EXPECTED_FRAME_COUNT,
            "framework_atom_count": int(
                framework_indices.size
            ),
            "reference_frame_index": REFERENCE_FRAME,
            "analysis_first_frame_index": FIRST_FRAME,
            "analysis_last_frame_index": LAST_FRAME,
            "analyzed_frame_count": ANALYZED_FRAMES,
            "framework_rmsd_mean_A": float(
                np.mean(rmsd)
            ),
            "framework_rmsd_p95_A": float(
                np.quantile(
                    rmsd,
                    0.95,
                    method="linear",
                )
            ),
            "framework_rmsd_max_A": float(
                np.max(rmsd)
            ),
            "framework_rmsd_final_A": float(
                rmsd[-1]
            ),
            "reference_local_pair_count": int(
                ref_pair_dist.size
            ),
            "local_pair_abs_fractional_distortion_mean": float(
                np.mean(flat)
            ),
            "local_pair_abs_fractional_distortion_p95": float(
                np.quantile(
                    flat,
                    0.95,
                    method="linear",
                )
            ),
            "local_pair_abs_fractional_distortion_max": float(
                np.max(flat)
            ),
            "local_pair_abs_fractional_distortion_final_mean": float(
                np.mean(
                    distortion[-1, :]
                )
            ),
        }

    finally:
        trajectory.close()


def verify_trajectory_result(
    recomputed: dict[str, float | int | str],
    frozen: dict[str, str],
) -> None:
    run_id = str(recomputed["run_id"])

    exact_fields = (
        "candidate",
        "seed",
        "run_id",
        "trajectory_sha256",
    )

    for field in exact_fields:
        if str(recomputed[field]) != frozen[field]:
            die(
                f"{run_id}: exact field mismatch: {field}"
            )

    exact_int_fields = (
        "temperature_K",
        "frame_count",
        "framework_atom_count",
        "reference_frame_index",
        "analysis_first_frame_index",
        "analysis_last_frame_index",
        "analyzed_frame_count",
        "reference_local_pair_count",
    )

    for field in exact_int_fields:
        if int(recomputed[field]) != int(
            float(frozen[field])
        ):
            die(
                f"{run_id}: integer field mismatch: {field}"
            )

    float_fields = (
        "framework_rmsd_mean_A",
        "framework_rmsd_p95_A",
        "framework_rmsd_max_A",
        "framework_rmsd_final_A",
        "local_pair_abs_fractional_distortion_mean",
        "local_pair_abs_fractional_distortion_p95",
        "local_pair_abs_fractional_distortion_max",
        "local_pair_abs_fractional_distortion_final_mean",
    )

    for field in float_fields:
        if not close_enough(
            float(recomputed[field]),
            float(frozen[field]),
        ):
            die(
                f"{run_id}: numeric metric mismatch: {field}"
            )


def recompute_conditions(
    trajectory_rows: list[
        dict[str, float | int | str]
    ],
) -> dict[
    tuple[str, int, str],
    dict[str, float],
]:
    grouped: dict[
        tuple[str, int],
        dict[str, dict[str, float | int | str]],
    ] = defaultdict(dict)

    for row in trajectory_rows:
        key = (
            str(row["candidate"]),
            int(row["temperature_K"]),
        )

        seed = str(row["seed"])

        if seed in grouped[key]:
            die(
                f"duplicate seed in condition {key}"
            )

        grouped[key][seed] = row

    if len(grouped) != EXPECTED_CONDITION_COUNT:
        die(
            "candidate-temperature condition count mismatch"
        )

    output = {}

    for candidate in EXPECTED_CANDIDATES:
        for temperature in EXPECTED_TEMPERATURES:
            seed_rows = grouped[
                (candidate, temperature)
            ]

            if set(seed_rows) != set(EXPECTED_SEEDS):
                die(
                    f"condition seed grid mismatch: "
                    f"{candidate}/{temperature}"
                )

            a = seed_rows["20260811"]
            b = seed_rows["20260812"]

            for metric in METRICS:
                values = np.asarray(
                    [
                        float(a[metric]),
                        float(b[metric]),
                    ],
                    dtype=float,
                )

                output[
                    (
                        candidate,
                        temperature,
                        metric,
                    )
                ] = {
                    "seed20260811_value": float(
                        values[0]
                    ),
                    "seed20260812_value": float(
                        values[1]
                    ),
                    "seed_mean": float(
                        np.mean(values)
                    ),
                    "sample_sd_across_seeds": float(
                        np.std(
                            values,
                            ddof=1,
                        )
                    ),
                }

    if len(output) != EXPECTED_CONDITION_METRIC_ROWS:
        die(
            "recomputed condition metric row count mismatch"
        )

    return output


def main() -> int:
    if len(sys.argv) != 6:
        print(
            "usage: audit_framework_stability_independent_v1.py "
            "<raw_scope.tsv> "
            "<protocol.txt> "
            "<frozen_trajectory_results.tsv> "
            "<frozen_condition_results.tsv> "
            "<audit_result.txt>",
            file=sys.stderr,
        )
        return 2

    raw_scope_path = Path(sys.argv[1])
    protocol_path = Path(sys.argv[2])
    frozen_trajectory_path = Path(sys.argv[3])
    frozen_condition_path = Path(sys.argv[4])
    audit_result_path = Path(sys.argv[5])

    if audit_result_path.exists():
        die(
            f"refusing overwrite: {audit_result_path}"
        )

    if file_sha256(raw_scope_path) != EXPECTED_RAW_SCOPE_SHA256:
        die("raw scope hash mismatch")

    if file_sha256(protocol_path) != EXPECTED_PROTOCOL_SHA256:
        die("protocol hash mismatch")

    if (
        file_sha256(frozen_trajectory_path)
        != EXPECTED_TRAJECTORY_RESULT_SHA256
    ):
        die(
            "frozen trajectory result hash mismatch"
        )

    if (
        file_sha256(frozen_condition_path)
        != EXPECTED_CONDITION_RESULT_SHA256
    ):
        die(
            "frozen condition result hash mismatch"
        )

    scope_rows = read_tsv(raw_scope_path)
    frozen_trajectory_rows = read_tsv(
        frozen_trajectory_path
    )
    frozen_condition_rows = read_tsv(
        frozen_condition_path
    )

    if len(scope_rows) != EXPECTED_TRAJECTORY_COUNT:
        die("raw scope row count mismatch")

    if (
        len(frozen_trajectory_rows)
        != EXPECTED_TRAJECTORY_COUNT
    ):
        die(
            "frozen trajectory result row count mismatch"
        )

    if (
        len(frozen_condition_rows)
        != EXPECTED_CONDITION_METRIC_ROWS
    ):
        die(
            "frozen condition result row count mismatch"
        )

    frozen_by_run = {
        row["run_id"]: row
        for row in frozen_trajectory_rows
    }

    if len(frozen_by_run) != EXPECTED_TRAJECTORY_COUNT:
        die(
            "frozen trajectory run IDs are not unique"
        )

    expected_grid = {
        (c, t, s)
        for c in EXPECTED_CANDIDATES
        for t in EXPECTED_TEMPERATURES
        for s in EXPECTED_SEEDS
    }

    actual_grid = {
        (
            row["candidate"],
            int(row["temperature_K"]),
            row["seed"],
        )
        for row in scope_rows
    }

    if actual_grid != expected_grid:
        die("scope condition grid mismatch")

    scope_rows.sort(
        key=lambda row: (
            int(row["candidate"][1:]),
            int(row["temperature_K"]),
            int(row["seed"]),
        )
    )

    recomputed_rows = []

    for scope_row in scope_rows:
        row = recompute_trajectory(
            scope_row
        )

        frozen = frozen_by_run.get(
            str(row["run_id"])
        )

        if frozen is None:
            die(
                f"missing frozen trajectory row: "
                f"{row['run_id']}"
            )

        verify_trajectory_result(
            row,
            frozen,
        )

        recomputed_rows.append(
            row
        )

    conditions = recompute_conditions(
        recomputed_rows
    )

    frozen_condition_by_key = {}

    for row in frozen_condition_rows:
        key = (
            row["candidate"],
            int(row["temperature_K"]),
            row["metric"],
        )

        if key in frozen_condition_by_key:
            die(
                f"duplicate frozen condition row: {key}"
            )

        frozen_condition_by_key[key] = row

    if set(frozen_condition_by_key) != set(conditions):
        die(
            "frozen/recomputed condition metric grid mismatch"
        )

    condition_value_fields = (
        "seed20260811_value",
        "seed20260812_value",
        "seed_mean",
        "sample_sd_across_seeds",
    )

    for key, recomputed in conditions.items():
        frozen = frozen_condition_by_key[key]

        if frozen["independent_seed_count"] != "2":
            die(
                f"frozen independent seed count mismatch: {key}"
            )

        for field in condition_value_fields:
            if not close_enough(
                recomputed[field],
                float(frozen[field]),
            ):
                die(
                    f"condition numeric mismatch: "
                    f"{key}/{field}"
                )

    text = "\n".join(
        [
            "NASICON INDEPENDENT FRAMEWORK RESULT AUDIT",
            "==========================================",
            "",
            "status=PASS",
            "",
            "raw_trajectory_count_recomputed=30",
            "trajectory_result_rows_compared=30",
            "condition_metric_rows_recomputed=135",
            "condition_metric_rows_compared=135",
            "",
            "trajectory_sha256_verification=PASS",
            "trajectory_condition_grid=PASS",
            "trajectory_metric_recomputation=PASS",
            "trajectory_numeric_comparison=PASS",
            "condition_metric_recomputation=PASS",
            "condition_numeric_comparison=PASS",
            "",
            "trajectory_numeric_rtol=1e-12",
            "trajectory_numeric_atol=1e-12",
            "condition_numeric_rtol=1e-12",
            "condition_numeric_atol=1e-12",
            "",
            "independent_replicate_unit=SEED",
            "independent_seed_count=2",
            "formal_p_values_computed=NO",
            "posthoc_stability_threshold_applied=NO",
            "",
            "source_result_files_modified=NO",
            "scientific_result_based_exclusion=NO",
            "trajectory_substitution=NO",
            "stored_force_values_used=NO",
            "new_MD_run=NO",
            "new_QE_run=NO",
            "new_CHGNet_run=NO",
            "",
        ]
    )

    audit_result_path.write_text(text)

    print("INDEPENDENT_FRAMEWORK_AUDIT=PASS")
    print("RAW_TRAJECTORIES_RECOMPUTED=30")
    print("TRAJECTORY_ROWS_MATCHED=30")
    print("CONDITION_ROWS_MATCHED=135")
    print("FORMAL_P_VALUES_COMPUTED=NO")
    print("SCIENTIFIC_VALUES_PRINTED=NO")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            f"FATAL: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
