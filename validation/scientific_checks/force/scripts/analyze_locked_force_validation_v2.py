from __future__ import annotations

import csv
import hashlib
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io.trajectory import Trajectory


LOCK_TSV = Path(sys.argv[1])
SNAPSHOT_MANIFEST = Path(sys.argv[2])
OLD_MOUNT = Path(sys.argv[3])
OLD_FV = Path(sys.argv[4])
RESULTS = Path(sys.argv[5])
METHOD_RECORD = Path(sys.argv[6])

RAW = RESULTS / "raw_forces"

SNAPSHOT_RESULTS = RESULTS / "snapshot_force_metrics.tsv"
SEED_RESULTS = RESULTS / "seed_force_metrics.tsv"
COMPOSITION_RESULTS = RESULTS / "composition_force_metrics.tsv"

RY_BOHR_TO_EV_ANG = 25.71103354524032

METRICS = [
    "all_component_mae_eV_per_A",
    "all_component_rmse_eV_per_A",
    "na_component_mae_eV_per_A",
    "na_component_rmse_eV_per_A",
    "global_flattened_cosine",
    "max_atom_vector_error_eV_per_A",
]


def fatal(message: str) -> None:
    raise SystemExit(f"FATAL: {message}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ffloat(value: float) -> str:
    return format(float(value), ".17g")


def normalize_time(value: str) -> str:
    return f"{float(value):.2f}"


def rebase_old_path(path_string: str) -> Path:
    """Read an included source file by repository-relative path, or report omission."""
    if path_string.startswith("NOT_DISTRIBUTED:"):
        fatal("Upstream calculation output is not distributed: " + path_string)
    candidate = Path(path_string)
    if candidate.is_absolute() or '..' in candidate.parts:
        fatal("Expected repository-relative source path: " + path_string)
    source = Path(__file__).resolve().parents[4] / candidate
    if not source.is_file():
        fatal("Source file is not present in the repository: " + path_string)
    return source


def parse_qe_input_geometry(path: Path, nat: int):
    lines = path.read_text().splitlines()

    positions = []
    symbols = []

    pos_index = None

    for i, line in enumerate(lines):
        if line.strip().lower().startswith("atomic_positions"):
            pos_index = i + 1
            break

    if pos_index is None:
        fatal(f"ATOMIC_POSITIONS not found: {path}")

    i = pos_index

    while i < len(lines) and len(positions) < nat:
        stripped = lines[i].strip()

        if stripped:
            parts = stripped.split()

            if len(parts) < 4:
                fatal(f"invalid atomic position line: {path}: {lines[i]}")

            symbols.append(parts[0])
            positions.append(
                [
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                ]
            )

        i += 1

    if len(positions) != nat:
        fatal(
            f"ATOMIC_POSITIONS count mismatch in {path}: "
            f"{len(positions)} != {nat}"
        )

    cell_index = None

    for i, line in enumerate(lines):
        if line.strip().lower().startswith("cell_parameters"):
            cell_index = i + 1
            break

    if cell_index is None:
        fatal(f"CELL_PARAMETERS not found: {path}")

    cell = []

    i = cell_index

    while i < len(lines) and len(cell) < 3:
        stripped = lines[i].strip()

        if stripped:
            parts = stripped.split()

            if len(parts) < 3:
                fatal(f"invalid cell line: {path}: {lines[i]}")

            cell.append(
                [
                    float(parts[0]),
                    float(parts[1]),
                    float(parts[2]),
                ]
            )

        i += 1

    if len(cell) != 3:
        fatal(f"CELL_PARAMETERS count mismatch: {path}")

    return symbols, np.asarray(positions), np.asarray(cell)


FORCE_LINE = re.compile(
    r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*"
    r"([+\-0-9.EeDd]+)\s+"
    r"([+\-0-9.EeDd]+)\s+"
    r"([+\-0-9.EeDd]+)"
)


def qfloat(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def parse_qe_forces(path: Path, nat: int) -> np.ndarray:
    lines = path.read_text(errors="strict").splitlines()

    headers = [
        i
        for i, line in enumerate(lines)
        if "Forces acting on atoms" in line
    ]

    if len(headers) != 1:
        fatal(
            f"expected exactly one QE force block in {path}, "
            f"found {len(headers)}"
        )

    forces = []
    atom_indices = []

    for line in lines[headers[0] + 1 :]:
        match = FORCE_LINE.search(line)

        if match:
            atom_indices.append(int(match.group(1)))
            forces.append(
                [
                    qfloat(match.group(2)),
                    qfloat(match.group(3)),
                    qfloat(match.group(4)),
                ]
            )

            if len(forces) == nat:
                break

    if len(forces) != nat:
        fatal(
            f"QE force count mismatch in {path}: "
            f"{len(forces)} != {nat}"
        )

    if atom_indices != list(range(1, nat + 1)):
        fatal(f"QE force atom ordering is not 1..N: {path}")

    arr = np.asarray(forces, dtype=float)

    if not np.isfinite(arr).all():
        fatal(f"non-finite QE force value: {path}")

    return arr * RY_BOHR_TO_EV_ANG


def load_manifest(path: Path):
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")

        if reader.fieldnames is None:
            fatal("snapshot manifest has no header")

        path_key = None

        for key in (
            "trajectory_path",
            "source_trajectory",
            "trajectory",
            "traj_path",
        ):
            if key in reader.fieldnames:
                path_key = key
                break

        if path_key is None:
            fatal(
                "snapshot manifest has no recognized trajectory path column: "
                + repr(reader.fieldnames)
            )

        rows = list(reader)

    mapping = {}

    for row in rows:
        key = (
            row["candidate"],
            row["seed"],
            int(row["frame_index"]),
            normalize_time(row["absolute_time_ps"]),
        )

        if key in mapping:
            fatal(f"duplicate snapshot-manifest key: {key}")

        mapping[key] = (row, path_key)

    if len(mapping) != 12:
        fatal(f"snapshot manifest contains {len(mapping)} unique rows, not 12")

    return mapping


manifest = load_manifest(SNAPSHOT_MANIFEST)

with LOCK_TSV.open(newline="") as fh:
    lock_rows = list(csv.DictReader(fh, delimiter="\t"))

if len(lock_rows) != 12:
    fatal(f"execution-output lock has {len(lock_rows)} rows, not 12")

run_ids = [row["run_id"] for row in lock_rows]

if len(set(run_ids)) != 12:
    fatal("execution-output lock does not contain 12 unique run IDs")

if RAW.exists():
    if not RAW.is_dir():
        fatal(f"raw-force path exists but is not a directory: {RAW}")

    if any(RAW.iterdir()):
        fatal(
            "raw-force directory is nonempty before first force access: "
            f"{RAW}"
        )
else:
    RAW.mkdir(parents=True, exist_ok=False)

snapshot_rows = []

for row in lock_rows:
    run_id = row["run_id"]
    candidate = row["candidate"]
    seed = row["seed"]
    frame = int(row["frame_index"])
    time_ps = normalize_time(row["absolute_time_ps"])

    key = (candidate, seed, frame, time_ps)

    if key not in manifest:
        fatal(f"locked snapshot absent from snapshot manifest: {key}")

    manifest_row, path_key = manifest[key]

    if manifest_row["trajectory_sha256"] != row["trajectory_sha256"]:
        fatal(f"trajectory hash disagreement between locks: {run_id}")

    trajectory = rebase_old_path(manifest_row[path_key])

    if not trajectory.is_file():
        fatal(f"trajectory missing: {trajectory}")

    trajectory_sha = sha256(trajectory)

    if trajectory_sha != row["trajectory_sha256"]:
        fatal(f"trajectory hash mismatch: {run_id}")

    run_dir = OLD_FV / "runs" / run_id

    input_path = (
        run_dir
        / f"{candidate}_seed{seed}_frame{frame:04d}_scf.in"
    )

    geometry_path = run_dir / "SNAPSHOT_GEOMETRY_FINGERPRINT.txt"
    output_path = Path(row["local_output_on_old_ebs"])

    if not input_path.is_file():
        fatal(f"QE input missing: {run_id}")

    if not geometry_path.is_file():
        fatal(f"geometry fingerprint missing: {run_id}")

    if not output_path.is_file():
        fatal(f"QE output missing: {run_id}")

    if sha256(input_path) != row["qe_input_sha256"]:
        fatal(f"QE input hash mismatch: {run_id}")

    if sha256(geometry_path) != row["geometry_sha256"]:
        fatal(f"geometry fingerprint hash mismatch: {run_id}")

    if sha256(output_path) != row["qe_output_sha256"]:
        fatal(f"QE output hash mismatch: {run_id}")

    tr = Trajectory(str(trajectory), mode="r")

    if len(tr) != 1251:
        tr.close()
        fatal(
            f"trajectory frame count mismatch: {run_id}: "
            f"{len(tr)} != 1251"
        )

    atoms = tr[frame]

    if atoms.calc is None:
        tr.close()
        fatal(f"stored calculator missing from trajectory frame: {run_id}")

    calc_class = (
        atoms.calc.__class__.__module__
        + "."
        + atoms.calc.__class__.__name__
    )

    if calc_class != "ase.calculators.singlepoint.SinglePointCalculator":
        tr.close()
        fatal(
            f"unexpected retained trajectory calculator: "
            f"{run_id}: {calc_class}"
        )

    if "forces" not in atoms.calc.results:
        tr.close()
        fatal(f"stored CHGNet forces absent: {run_id}")

    chgnet_forces = np.array(
        atoms.calc.results["forces"],
        dtype=float,
        copy=True,
    )

    symbols = atoms.get_chemical_symbols()
    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)

    tr.close()

    nat = len(symbols)

    if chgnet_forces.shape != (nat, 3):
        fatal(
            f"stored CHGNet force shape mismatch: "
            f"{run_id}: {chgnet_forces.shape}"
        )

    if not np.isfinite(chgnet_forces).all():
        fatal(f"non-finite stored CHGNet force: {run_id}")

    input_symbols, input_positions, input_cell = (
        parse_qe_input_geometry(input_path, nat)
    )

    if input_symbols != symbols:
        fatal(f"trajectory/QE atom symbol order mismatch: {run_id}")

    max_position_difference = float(
        np.max(np.abs(input_positions - positions))
    )

    max_cell_difference = float(
        np.max(np.abs(input_cell - cell))
    )

    if max_position_difference > 5.0e-12:
        fatal(
            f"trajectory/QE position mismatch: "
            f"{run_id}: {max_position_difference}"
        )

    if max_cell_difference > 5.0e-12:
        fatal(
            f"trajectory/QE cell mismatch: "
            f"{run_id}: {max_cell_difference}"
        )

    dft_forces = parse_qe_forces(output_path, nat)

    if dft_forces.shape != chgnet_forces.shape:
        fatal(f"CHGNet/DFT force shape mismatch: {run_id}")

    delta = chgnet_forces - dft_forces

    na_mask = np.asarray([symbol == "Na" for symbol in symbols])

    if not na_mask.any():
        fatal(f"no Na atoms found: {run_id}")

    all_component_mae = float(np.mean(np.abs(delta)))
    all_component_rmse = float(np.sqrt(np.mean(delta * delta)))

    na_delta = delta[na_mask]

    na_component_mae = float(np.mean(np.abs(na_delta)))
    na_component_rmse = float(
        np.sqrt(np.mean(na_delta * na_delta))
    )

    flat_chgnet = chgnet_forces.ravel()
    flat_dft = dft_forces.ravel()

    denominator = float(
        np.linalg.norm(flat_chgnet)
        * np.linalg.norm(flat_dft)
    )

    if denominator == 0.0:
        fatal(f"zero force norm prevents cosine metric: {run_id}")

    cosine = float(
        np.dot(flat_chgnet, flat_dft)
        / denominator
    )

    per_atom_error = np.linalg.norm(delta, axis=1)

    max_atom_error = float(np.max(per_atom_error))

    raw_path = RAW / f"{run_id}_forces.tsv"

    with raw_path.open("w", newline="") as fh:
        writer = csv.writer(
            fh,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writerow(
            [
                "atom_index_1based",
                "element",
                "chgnet_fx_eV_per_A",
                "chgnet_fy_eV_per_A",
                "chgnet_fz_eV_per_A",
                "dft_fx_eV_per_A",
                "dft_fy_eV_per_A",
                "dft_fz_eV_per_A",
                "delta_fx_eV_per_A",
                "delta_fy_eV_per_A",
                "delta_fz_eV_per_A",
                "delta_vector_norm_eV_per_A",
            ]
        )

        for i, symbol in enumerate(symbols):
            writer.writerow(
                [
                    i + 1,
                    symbol,
                    ffloat(chgnet_forces[i, 0]),
                    ffloat(chgnet_forces[i, 1]),
                    ffloat(chgnet_forces[i, 2]),
                    ffloat(dft_forces[i, 0]),
                    ffloat(dft_forces[i, 1]),
                    ffloat(dft_forces[i, 2]),
                    ffloat(delta[i, 0]),
                    ffloat(delta[i, 1]),
                    ffloat(delta[i, 2]),
                    ffloat(per_atom_error[i]),
                ]
            )

    snapshot_rows.append(
        {
            "run_id": run_id,
            "candidate": candidate,
            "seed": seed,
            "frame_index": str(frame),
            "absolute_time_ps": time_ps,
            "natoms": str(nat),
            "na_atoms": str(int(np.count_nonzero(na_mask))),
            "all_component_mae_eV_per_A": all_component_mae,
            "all_component_rmse_eV_per_A": all_component_rmse,
            "na_component_mae_eV_per_A": na_component_mae,
            "na_component_rmse_eV_per_A": na_component_rmse,
            "global_flattened_cosine": cosine,
            "max_atom_vector_error_eV_per_A": max_atom_error,
            "max_position_input_vs_trajectory_A": max_position_difference,
            "max_cell_input_vs_trajectory_A": max_cell_difference,
            "trajectory_sha256": trajectory_sha,
            "qe_input_sha256": row["qe_input_sha256"],
            "qe_output_sha256": row["qe_output_sha256"],
            "raw_force_table": str(raw_path),
        }
    )

snapshot_fields = [
    "run_id",
    "candidate",
    "seed",
    "frame_index",
    "absolute_time_ps",
    "natoms",
    "na_atoms",
    *METRICS,
    "max_position_input_vs_trajectory_A",
    "max_cell_input_vs_trajectory_A",
    "trajectory_sha256",
    "qe_input_sha256",
    "qe_output_sha256",
    "raw_force_table",
]

with SNAPSHOT_RESULTS.open("w", newline="") as fh:
    writer = csv.DictWriter(
        fh,
        fieldnames=snapshot_fields,
        delimiter="\t",
        lineterminator="\n",
    )

    writer.writeheader()

    for row in snapshot_rows:
        output = dict(row)

        for metric in METRICS:
            output[metric] = ffloat(output[metric])

        output["max_position_input_vs_trajectory_A"] = ffloat(
            output["max_position_input_vs_trajectory_A"]
        )

        output["max_cell_input_vs_trajectory_A"] = ffloat(
            output["max_cell_input_vs_trajectory_A"]
        )

        writer.writerow(output)

seed_groups = defaultdict(list)

for row in snapshot_rows:
    seed_groups[(row["candidate"], row["seed"])].append(row)

if set(seed_groups) != {
    ("F2", "20260811"),
    ("F2", "20260812"),
    ("F3", "20260811"),
    ("F3", "20260812"),
}:
    fatal(f"unexpected seed groups: {sorted(seed_groups)}")

seed_rows = []

for (candidate, seed), rows in sorted(seed_groups.items()):
    if len(rows) != 3:
        fatal(
            f"seed group does not contain 3 snapshots: "
            f"{candidate}/{seed}/{len(rows)}"
        )

    result = {
        "candidate": candidate,
        "seed": seed,
        "snapshot_count": "3",
    }

    for metric in METRICS:
        result[metric] = float(
            np.mean([row[metric] for row in rows])
        )

    seed_rows.append(result)

seed_fields = [
    "candidate",
    "seed",
    "snapshot_count",
    *METRICS,
]

with SEED_RESULTS.open("w", newline="") as fh:
    writer = csv.DictWriter(
        fh,
        fieldnames=seed_fields,
        delimiter="\t",
        lineterminator="\n",
    )

    writer.writeheader()

    for row in seed_rows:
        output = dict(row)

        for metric in METRICS:
            output[metric] = ffloat(output[metric])

        writer.writerow(output)

seed_lookup = {
    (row["candidate"], row["seed"]): row
    for row in seed_rows
}

composition_rows = []

for candidate in ("F2", "F3"):
    seed1 = seed_lookup[(candidate, "20260811")]
    seed2 = seed_lookup[(candidate, "20260812")]

    for metric in METRICS:
        values = np.asarray(
            [seed1[metric], seed2[metric]],
            dtype=float,
        )

        composition_rows.append(
            {
                "candidate": candidate,
                "metric": metric,
                "seed20260811_mean": values[0],
                "seed20260812_mean": values[1],
                "composition_mean": float(np.mean(values)),
                "sample_sd_across_seed_means": float(
                    np.std(values, ddof=1)
                ),
                "independent_seed_count": "2",
                "snapshots_per_seed": "3",
            }
        )

composition_fields = [
    "candidate",
    "metric",
    "seed20260811_mean",
    "seed20260812_mean",
    "composition_mean",
    "sample_sd_across_seed_means",
    "independent_seed_count",
    "snapshots_per_seed",
]

with COMPOSITION_RESULTS.open("w", newline="") as fh:
    writer = csv.DictWriter(
        fh,
        fieldnames=composition_fields,
        delimiter="\t",
        lineterminator="\n",
    )

    writer.writeheader()

    for row in composition_rows:
        output = dict(row)

        for field in (
            "seed20260811_mean",
            "seed20260812_mean",
            "composition_mean",
            "sample_sd_across_seed_means",
        ):
            output[field] = ffloat(output[field])

        writer.writerow(output)

METHOD_RECORD.write_text(
    "\n".join(
        [
            "NASICON FINITE-T FORCE VALIDATION",
            "LOCKED FORCE ANALYSIS METHOD RECORD",
            "===================================",
            "",
            "dft_reference=Quantum_ESPRESSO_retained_single_point_outputs",
            "chgnet_reference=original_stored_SinglePointCalculator_forces_from_retained_MD_trajectory",
            "chgnet_rerun=NO",
            "",
            f"ry_per_bohr_to_eV_per_A={RY_BOHR_TO_EV_ANG:.14f}",
            "",
            "delta_force_definition=CHGNet_minus_DFT",
            "force_posthoc_shift=NO",
            "mean_force_subtraction=NO",
            "force_rescaling=NO",
            "",
            "snapshot_metric_all_component_MAE=mean_abs_delta_over_3N_cartesian_components",
            "snapshot_metric_all_component_RMSE=sqrt_mean_delta_squared_over_3N_cartesian_components",
            "snapshot_metric_Na_component_MAE=mean_abs_delta_over_Na_cartesian_components",
            "snapshot_metric_Na_component_RMSE=sqrt_mean_delta_squared_over_Na_cartesian_components",
            "snapshot_metric_global_flattened_cosine=cosine_between_raw_CHGNet_and_DFT_3N_force_vectors",
            "snapshot_metric_max_atom_vector_error=max_atom_norm_of_CHGNet_minus_DFT",
            "",
            "seed_summary=arithmetic_mean_of_three_prelocked_snapshot_metrics",
            "composition_summary=both_seed_means_plus_arithmetic_mean_and_sample_SD_ddof1",
            "independent_replicate_unit=MD_seed",
            "snapshots_per_seed=3",
            "independent_seed_count_per_composition=2",
            "formal_p_values=NOT_COMPUTED",
            "significance_claims=NOT_MADE",
            "",
            "trajectory_QE_atom_order_validation=REQUIRED",
            "trajectory_QE_position_validation_tolerance_A=5e-12",
            "trajectory_QE_cell_validation_tolerance_A=5e-12",
            "",
            "posthoc_snapshot_replacement=NO",
            "old_ebs_modified=NO",
            "sealed_v2_modified=NO",
            "",
        ]
    )
)

print("============================================================")
print("LOCKED FORCE ANALYSIS RESULTS")
print("============================================================")
print()
print("SNAPSHOT_METRICS")

for row in snapshot_rows:
    print(
        row["run_id"],
        f"all_MAE={row['all_component_mae_eV_per_A']:.6f}",
        f"all_RMSE={row['all_component_rmse_eV_per_A']:.6f}",
        f"Na_MAE={row['na_component_mae_eV_per_A']:.6f}",
        f"Na_RMSE={row['na_component_rmse_eV_per_A']:.6f}",
        f"cosine={row['global_flattened_cosine']:.6f}",
        f"max_atom_err={row['max_atom_vector_error_eV_per_A']:.6f}",
    )

print()
print("SEED_MEANS")

for row in seed_rows:
    print(
        row["candidate"],
        row["seed"],
        f"all_MAE={row['all_component_mae_eV_per_A']:.6f}",
        f"all_RMSE={row['all_component_rmse_eV_per_A']:.6f}",
        f"Na_MAE={row['na_component_mae_eV_per_A']:.6f}",
        f"Na_RMSE={row['na_component_rmse_eV_per_A']:.6f}",
        f"cosine={row['global_flattened_cosine']:.6f}",
        f"max_atom_err={row['max_atom_vector_error_eV_per_A']:.6f}",
    )

print()
print("COMPOSITION_MEAN_PLUS_SAMPLE_SD")

for candidate in ("F2", "F3"):
    print(candidate)

    for row in composition_rows:
        if row["candidate"] != candidate:
            continue

        print(
            f"  {row['metric']}: "
            f"seed20260811={row['seed20260811_mean']:.6f} "
            f"seed20260812={row['seed20260812_mean']:.6f} "
            f"mean={row['composition_mean']:.6f} "
            f"sampleSD={row['sample_sd_across_seed_means']:.6f}"
        )

print()
print("LOCKED_SNAPSHOT_COUNT=12")
print("FORCE_VALUES_ACCESSED=YES")
print("CHGNET_MODEL_RERUN=NO")
print("DFT_RERUN=NO")
print("FORMAL_P_VALUES_COMPUTED=NO")
print("POSTHOC_FORCE_SHIFT_APPLIED=NO")
print("POSTHOC_SNAPSHOT_REPLACEMENT=NO")
print("SCIENTIFIC_ANALYSIS_COMPLETE=YES")
