#!/usr/bin/env python3
"""Run one deterministic shard of the frozen 100-structure CHGNet screen.

Each structure writes one atomic JSON record, one relaxed CIF, and one CHGNet
trajectory pickle. Workers never share a writable summary file, so multiple
processes can safely share one GPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
REGISTRY = ROOT / "structures" / "explicit_100" / "structure_registry.csv"
RESULTS = ROOT / "chgnet" / "static" / "results"
RECORDS = RESULTS / "records"
RELAXED = ROOT / "structures" / "explicit_100" / "chgnet_relaxed" / "cif"
TRAJ = ROOT / "chgnet" / "static" / "trajectories"
STOP_FILE = ROOT / "chgnet" / "static" / "STOP_AFTER_CURRENT"

# Frozen scientific protocol.
MODEL_CHECKPOINT = "0.3.0"
OPTIMIZER = "FIRE"
FMAX_EV_A = 0.05
MAX_STEPS = 1000
RELAX_CELL = True
ASE_FILTER = "FrechetCellFilter"

# Post-relaxation geometry review thresholds. These are QC flags, not a
# substitute for DFT stability or transport calculations.
MIN_PAIR_DISTANCE_A = 1.35
M_O_CUTOFF_A = 2.65
T_O_CUTOFF_A = 2.05
M_SPECIES = {"Zr", "Hf", "Ga", "In", "Ca", "Y", "Sr", "Zn", "Sc", "Al"}
T_SPECIES = {"Si", "P"}

SUCCESS_STATUSES = {
    "CONVERGED_QC_PASS",
    "CONVERGED_QC_REVIEW",
    "MAX_STEPS_QC_PASS",
    "MAX_STEPS_QC_REVIEW",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def finite_or_none(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def min_pair_distance(structure) -> float:
    dm = np.asarray(structure.distance_matrix, dtype=float)
    np.fill_diagonal(dm, np.inf)
    return float(np.min(dm))


def framework_coordination_qc(structure) -> dict:
    m_bad = 0
    t_bad = 0
    m_sites = 0
    t_sites = 0
    m_cn_hist: dict[str, int] = {}
    t_cn_hist: dict[str, int] = {}

    for site in structure:
        symbol = site.specie.symbol
        if symbol in M_SPECIES:
            m_sites += 1
            cn = sum(
                1
                for neighbor in structure.get_neighbors(site, M_O_CUTOFF_A)
                if neighbor.specie.symbol == "O"
            )
            m_cn_hist[str(cn)] = m_cn_hist.get(str(cn), 0) + 1
            if cn < 5 or cn > 7:
                m_bad += 1
        elif symbol in T_SPECIES:
            t_sites += 1
            cn = sum(
                1
                for neighbor in structure.get_neighbors(site, T_O_CUTOFF_A)
                if neighbor.specie.symbol == "O"
            )
            t_cn_hist[str(cn)] = t_cn_hist.get(str(cn), 0) + 1
            if cn != 4:
                t_bad += 1

    return {
        "framework_M_bad_coord": m_bad,
        "tetra_T_bad_coord": t_bad,
        "framework_M_sites": m_sites,
        "tetra_T_sites": t_sites,
        "framework_M_cn_histogram": m_cn_hist,
        "tetra_T_cn_histogram": t_cn_hist,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--shard-count", type=int, required=True)
    p.add_argument("--shard-index", type=int, required=True)
    p.add_argument(
        "--max-structures",
        type=int,
        default=None,
        help="Maximum structures attempted by this worker; benchmark mode uses 1.",
    )
    p.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry records whose previous status is FAILED.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("Invalid shard configuration")

    import torch
    import chgnet
    from chgnet.model.model import CHGNet
    from chgnet.model import StructOptimizer
    from pymatgen.core import Structure

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this production CHGNet screen")

    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(max(1, threads))
    torch.cuda.set_device(0)

    for directory in (RECORDS, RELAXED, TRAJ):
        directory.mkdir(parents=True, exist_ok=True)

    with REGISTRY.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 100:
        raise SystemExit(f"Expected frozen registry with 100 structures, found {len(rows)}")

    assigned = [row for i, row in enumerate(rows) if i % args.shard_count == args.shard_index]
    if args.max_structures is not None:
        assigned = assigned[: args.max_structures]

    model = CHGNet.load(model_name=MODEL_CHECKPOINT, use_device="cuda", verbose=False)
    actual_model_version = getattr(model, "version", None)
    if str(actual_model_version) != MODEL_CHECKPOINT:
        raise SystemExit(
            f"Model checkpoint mismatch: requested {MODEL_CHECKPOINT}, loaded {actual_model_version!r}"
        )
    relaxer = StructOptimizer(
        model=model,
        optimizer_class=OPTIMIZER,
        use_device="cuda",
    )

    package_versions = {
        "chgnet_package": importlib.metadata.version("chgnet"),
        "torch": importlib.metadata.version("torch"),
        "numpy": importlib.metadata.version("numpy"),
        "ase": importlib.metadata.version("ase"),
        "pymatgen": importlib.metadata.version("pymatgen"),
    }
    device_name = torch.cuda.get_device_name(0)

    attempted = 0
    for ordinal, row in enumerate(assigned, 1):
        # Graceful AWS resize/pause support: a pause request is honored only
        # between structures. The currently running relaxation is allowed to
        # finish and write its atomic result record first.
        if STOP_FILE.exists():
            print(
                f"worker {args.shard_index}: pause requested; stopping before next structure",
                flush=True,
            )
            break
        sid = row["structure_id"]
        record_path = RECORDS / f"{sid}.json"
        if record_path.exists():
            try:
                old = json.loads(record_path.read_text(encoding="utf-8"))
                old_status = old.get("relax_status", "")
                if old_status in SUCCESS_STATUSES or (old_status == "FAILED" and not args.retry_failed):
                    print(f"[{ordinal}/{len(assigned)}] resume-skip {sid} ({old_status})", flush=True)
                    continue
            except Exception:
                pass

        attempted += 1
        input_cif = ROOT / row["input_cif"]
        out_cif = RELAXED / f"{sid}_relaxed.cif"
        traj_path = TRAJ / f"{sid}.pkl"
        tmp_traj = TRAJ / f".{sid}.{os.getpid()}.pkl.tmp"
        tmp_cif = RELAXED / f".{sid}.{os.getpid()}.cif.tmp"
        for tmp in (tmp_traj, tmp_cif):
            if tmp.exists():
                tmp.unlink()

        started = time.time()
        structure = Structure.from_file(input_cif)
        initial_volume = float(structure.volume)
        status = "FAILED"
        failure_reason = ""
        traceback_text = ""
        total_energy = None
        energy_per_atom = None
        final_fmax = None
        final_volume = None
        volume_change_pct = None
        min_pair = None
        trajectory_observations = 0
        qc = {
            "framework_M_bad_coord": None,
            "tetra_T_bad_coord": None,
            "framework_M_sites": None,
            "tetra_T_sites": None,
            "framework_M_cn_histogram": {},
            "tetra_T_cn_histogram": {},
        }

        try:
            result = relaxer.relax(
                structure,
                fmax=FMAX_EV_A,
                steps=MAX_STEPS,
                relax_cell=RELAX_CELL,
                ase_filter=ASE_FILTER,
                save_path=str(tmp_traj),
                loginterval=1,
                verbose=False,
            )
            final_structure = result["final_structure"]
            trajectory = result["trajectory"]
            trajectory_observations = len(trajectory.energies)
            if trajectory_observations == 0:
                raise RuntimeError("CHGNet returned an empty relaxation trajectory")

            total_energy = finite_or_none(trajectory.energies[-1])
            if total_energy is not None:
                energy_per_atom = total_energy / len(structure)
            if len(trajectory.forces):
                forces = np.asarray(trajectory.forces[-1], dtype=float)
                final_fmax = float(np.max(np.linalg.norm(forces, axis=1)))

            final_volume = float(final_structure.volume)
            volume_change_pct = 100.0 * (final_volume / initial_volume - 1.0)
            min_pair = min_pair_distance(final_structure)
            qc = framework_coordination_qc(final_structure)
            geometry_pass = (
                min_pair >= MIN_PAIR_DISTANCE_A
                and qc["framework_M_bad_coord"] == 0
                and qc["tetra_T_bad_coord"] == 0
            )
            converged = final_fmax is not None and final_fmax <= FMAX_EV_A + 1e-6
            if converged:
                status = "CONVERGED_QC_PASS" if geometry_pass else "CONVERGED_QC_REVIEW"
            else:
                status = "MAX_STEPS_QC_PASS" if geometry_pass else "MAX_STEPS_QC_REVIEW"

            final_structure.to(filename=str(tmp_cif), fmt="cif")
            os.replace(tmp_cif, out_cif)
            os.replace(tmp_traj, traj_path)
        except Exception as exc:
            failure_reason = f"{type(exc).__name__}: {exc}"
            traceback_text = traceback.format_exc(limit=20)
            for tmp in (tmp_traj, tmp_cif):
                if tmp.exists():
                    tmp.unlink()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        record = {
            **row,
            "input_sha256": sha256_file(input_cif),
            "atom_count": len(structure),
            "chgnet_model_checkpoint": MODEL_CHECKPOINT,
            "chgnet_loaded_model_version": str(actual_model_version),
            "optimizer": OPTIMIZER,
            "ase_filter": ASE_FILTER,
            "fmax_target_eV_A": FMAX_EV_A,
            "max_steps": MAX_STEPS,
            "relax_cell": RELAX_CELL,
            "trajectory_loginterval": 1,
            "trajectory_observations": trajectory_observations,
            "relax_status": status,
            "failure_reason": failure_reason,
            "energy_eV_total": total_energy,
            "energy_eV_atom": energy_per_atom,
            "final_fmax_eV_A": final_fmax,
            "initial_volume_A3": initial_volume,
            "final_volume_A3": final_volume,
            "volume_change_pct": volume_change_pct,
            "min_pair_distance_A": min_pair,
            **qc,
            "qc_thresholds": {
                "min_pair_distance_A": MIN_PAIR_DISTANCE_A,
                "M_O_cutoff_A": M_O_CUTOFF_A,
                "T_O_cutoff_A": T_O_CUTOFF_A,
                "M_coordination_accept": "5-7",
                "T_coordination_accept": "4",
            },
            "relaxed_cif": str(out_cif.relative_to(ROOT)) if out_cif.exists() else "",
            "trajectory_pickle": str(traj_path.relative_to(ROOT)) if traj_path.exists() else "",
            "wall_s": time.time() - started,
            "device": device_name,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "worker_shard_index": args.shard_index,
            "worker_shard_count": args.shard_count,
            "software": package_versions,
            "traceback": traceback_text,
        }
        atomic_json_write(record_path, record)
        print(
            f"[{ordinal}/{len(assigned)}] {sid} {status} "
            f"E/atom={energy_per_atom} fmax={final_fmax} wall_s={record['wall_s']:.1f}",
            flush=True,
        )

    print(f"worker {args.shard_index}: attempted {attempted}, assigned {len(assigned)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
