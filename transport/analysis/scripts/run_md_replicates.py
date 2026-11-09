#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase.io.trajectory import Trajectory
from chgnet.model.dynamics import MolecularDynamics
from chgnet.model.model import CHGNet
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


REPO_ROOT = Path(
    os.environ.get(
        "NASICON_PIPELINE_ROOT",
        str(Path(__file__).resolve().parents[3]),
    )
).resolve()

ROOT = REPO_ROOT
WORK_ROOT = Path(
    os.environ.get(
        "NASICON_TRANSPORT_ROOT",
        str(REPO_ROOT / "transport" / "results" / "replicate_jobs"),
    )
).resolve()

RESULTS = REPO_ROOT / "chgnet" / "static" / "results"

CHECKPOINT = "0.3.0"
TIMESTEP_FS = 2.0
TAUT_FS = 200.0
LOGINTERVAL = 10

DEFAULT_START_T = 300
DEFAULT_EQUIL_PS = 5.0
DEFAULT_PROD_PS = 20.0
DEFAULT_SEED = 20260810


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def resolve_cif(value):
    p = Path(str(value))
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        old = ROOT / "structures" / "chgnet_relaxed" / "cif" / p.name
        if p == old:
            p = ROOT / "structures" / "explicit_100" / "chgnet_relaxed" / "cif" / p.name
    return p


def archive_partial(out):
    if not out.exists():
        return None

    if not any(out.iterdir()):
        out.rmdir()
        return None

    archived = out.with_name(
        out.name + "_partial_" + utc_stamp()
    )

    out.rename(archived)
    return archived


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--candidate-ids",
        nargs="*",
        default=None,
    )

    parser.add_argument(
        "--exclude-candidate-ids",
        nargs="*",
        default=[],
    )

    parser.add_argument(
        "--output-root",
        required=True,
    )

    parser.add_argument(
        "--starting-temperature",
        type=int,
        default=DEFAULT_START_T,
    )

    parser.add_argument(
        "--equil-ps",
        type=float,
        default=DEFAULT_EQUIL_PS,
    )

    parser.add_argument(
        "--production-ps",
        type=float,
        default=DEFAULT_PROD_PS,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    candidates = pd.read_csv(
        RESULTS / "candidate_ordering_summary.csv"
    )

    relax = pd.read_csv(
        RESULTS / "relaxation_summary.csv"
    )

    if args.candidate_ids:
        requested = set(args.candidate_ids)

        missing = requested - set(
            candidates["candidate_id"]
        )

        if missing:
            raise RuntimeError(
                f"Unknown candidate IDs: {sorted(missing)}"
            )

        candidates = candidates[
            candidates["candidate_id"].isin(requested)
        ]

    excluded = set(args.exclude_candidate_ids)

    candidates = candidates[
        ~candidates["candidate_id"].isin(excluded)
    ].copy()

    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = WORK_ROOT / output_root
    output_root = output_root.resolve()

    if output_root != WORK_ROOT and WORK_ROOT not in output_root.parents:
        raise RuntimeError(
            f"Output root must stay under replicate workspace: {WORK_ROOT}"
        )

    output_root.mkdir(parents=True, exist_ok=True)

    total_ps = (
        args.equil_ps
        + args.production_ps
    )

    total_steps = int(
        round(
            total_ps * 1000.0 / TIMESTEP_FS
        )
    )

    jobs = []

    print("=" * 78)
    print("CHGNet-MD CAMPAIGN PREFLIGHT")
    print("=" * 78)

    for _, c in candidates.iterrows():
        cid = str(c["candidate_id"])
        formula = str(c["formula"])
        ordering = str(
            c["best_ordering_id_within_composition"]
        )
        sid = str(
            c["best_structure_id_within_composition"]
        )

        rr = relax[
            relax["structure_id"] == sid
        ]

        if len(rr) != 1:
            raise RuntimeError(
                f"{cid}: expected one relaxation row for "
                f"{sid}; found {len(rr)}"
            )

        r = rr.iloc[0]

        status = str(r["relax_status"])

        if status != "CONVERGED_QC_PASS":
            raise RuntimeError(
                f"{cid}: selected ordering {ordering} is "
                f"{status}, not CONVERGED_QC_PASS"
            )

        cif = resolve_cif(r["relaxed_cif"])

        if not cif.exists():
            raise FileNotFoundError(
                f"{cid}: missing CIF: {cif}"
            )

        for temperature in args.temperatures:
            jobs.append(
                {
                    "candidate_id": cid,
                    "formula": formula,
                    "ordering_id": ordering,
                    "structure_id": sid,
                    "relax_status": status,
                    "relax_fmax":
                        float(r["final_fmax_eV_A"]),
                    "cif": cif,
                    "temperature": int(temperature),
                }
            )

            print(
                f"{cid} | {formula} | "
                f"{ordering} | {temperature} K | "
                f"{status}"
            )

    print()
    print("jobs:", len(jobs))
    print("checkpoint:", CHECKPOINT)
    print("GPU:", torch.cuda.get_device_name(0))
    print("timestep_fs:", TIMESTEP_FS)
    print("equil_ps:", args.equil_ps)
    print("production_ps:", args.production_ps)
    print("total_ps:", total_ps)
    print("steps/job:", total_steps)
    print("seed:", args.seed)
    print("=" * 78)

    batch_status_file = (
        output_root / "batch_status.csv"
    )

    batch_records = []

    print("\nLoading CHGNet checkpoint 0.3.0 once...")
    model = CHGNet.load(
        model_name=CHECKPOINT
    )

    for job_index, job in enumerate(jobs, start=1):
        cid = job["candidate_id"]
        ordering = job["ordering_id"]
        temperature = job["temperature"]

        run_name = (
            f"{cid}_{ordering}_{temperature}K"
        )

        out = output_root / run_name

        complete_file = out / "COMPLETE.json"

        print()
        print("=" * 78)
        print(
            f"JOB {job_index}/{len(jobs)}: "
            f"{cid} {ordering} {temperature} K"
        )
        print("=" * 78)

        if complete_file.exists():
            print("Already COMPLETE -> SKIP")

            info = json.loads(
                complete_file.read_text()
            )

            batch_records.append(
                {
                    "candidate_id": cid,
                    "formula": job["formula"],
                    "ordering_id": ordering,
                    "temperature_K": temperature,
                    "status": "SKIPPED_COMPLETE",
                    "wall_s": info.get(
                        "wall_s",
                        np.nan,
                    ),
                    "output_dir": str(
                        out.relative_to(WORK_ROOT)
                    ),
                }
            )

            pd.DataFrame(
                batch_records
            ).to_csv(
                batch_status_file,
                index=False,
            )

            continue

        if out.exists():
            archived = archive_partial(out)

            if archived:
                print(
                    "Archived previous partial run:",
                    archived,
                )

        out.mkdir(
            parents=True,
            exist_ok=True,
        )

        traj_file = out / "md.traj"
        log_file = out / "md.log"
        final_cif = out / "final_structure.cif"

        try:
            structure = Structure.from_file(
                job["cif"]
            )

            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            metadata = {
                "candidate_id": cid,
                "formula": job["formula"],
                "structure_id": job["structure_id"],
                "ordering_id": ordering,
                "input_relax_status":
                    job["relax_status"],
                "input_final_fmax_eV_A":
                    job["relax_fmax"],
                "input_cif": str(
                    job["cif"].relative_to(ROOT)
                ),
                "input_sha256":
                    sha256(job["cif"]),
                "atom_count": len(structure),

                "protocol": {
                    "chgnet_checkpoint":
                        CHECKPOINT,
                    "ensemble": "NVT",
                    "thermostat": "Berendsen",
                    "starting_temperature_K":
                        args.starting_temperature,
                    "target_temperature_K":
                        temperature,
                    "timestep_fs":
                        TIMESTEP_FS,
                    "taut_fs":
                        TAUT_FS,
                    "equilibration_ps":
                        args.equil_ps,
                    "production_ps":
                        args.production_ps,
                    "total_ps":
                        total_ps,
                    "total_steps":
                        total_steps,
                    "loginterval_steps":
                        LOGINTERVAL,
                    "seed":
                        args.seed,
                },

                "hardware": {
                    "device": "cuda",
                    "gpu":
                        torch.cuda.get_device_name(0),
                },

                "torch": torch.__version__,
                "torch_cuda_runtime":
                    torch.version.cuda,
            }

            write_json(
                out / "metadata.json",
                metadata,
            )

            md = MolecularDynamics(
                atoms=structure,
                model=model,
                ensemble="nvt",
                thermostat="Berendsen",
                temperature=temperature,
                starting_temperature=
                    args.starting_temperature,
                timestep=TIMESTEP_FS,
                taut=TAUT_FS,
                trajectory=str(traj_file),
                logfile=str(log_file),
                loginterval=LOGINTERVAL,
                append_trajectory=False,
                use_device="cuda",
            )

            print(
                f"STARTING {total_steps} steps "
                f"({total_ps} ps)"
            )

            t0 = time.time()

            md.run(total_steps)

            wall_s = time.time() - t0

            traj = Trajectory(
                str(traj_file)
            )

            expected_frames = (
                total_steps
                // LOGINTERVAL
                + 1
            )

            if len(traj) != expected_frames:
                raise RuntimeError(
                    f"Expected {expected_frames} frames, "
                    f"found {len(traj)}"
                )

            final = (
                AseAtomsAdaptor.get_structure(
                    traj[-1]
                )
            )

            final.to(
                filename=str(final_cif)
            )

            complete = {
                "status": "COMPLETE",
                "candidate_id": cid,
                "formula": job["formula"],
                "structure_id":
                    job["structure_id"],
                "ordering_id": ordering,
                "temperature_K": temperature,
                "trajectory_frames":
                    len(traj),
                "total_steps":
                    total_steps,
                "total_ps":
                    total_ps,
                "wall_s":
                    wall_s,
                "finished_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),
            }

            write_json(
                complete_file,
                complete,
            )

            batch_records.append(
                {
                    "candidate_id": cid,
                    "formula": job["formula"],
                    "ordering_id": ordering,
                    "temperature_K": temperature,
                    "status": "COMPLETE",
                    "wall_s": wall_s,
                    "output_dir": str(
                        out.relative_to(WORK_ROOT)
                    ),
                }
            )

            print(
                f"COMPLETE in {wall_s / 60:.1f} min"
            )

        except Exception as exc:
            failure = {
                "status": "FAILED",
                "candidate_id": cid,
                "formula": job["formula"],
                "ordering_id": ordering,
                "temperature_K": temperature,
                "error": repr(exc),
                "traceback":
                    traceback.format_exc(),
                "failed_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),
            }

            write_json(
                out / "FAILED.json",
                failure,
            )

            batch_records.append(
                {
                    "candidate_id": cid,
                    "formula": job["formula"],
                    "ordering_id": ordering,
                    "temperature_K": temperature,
                    "status": "FAILED",
                    "wall_s": np.nan,
                    "output_dir": str(
                        out.relative_to(WORK_ROOT)
                    ),
                }
            )

            print("FAILED:")
            print(traceback.format_exc())

        finally:
            pd.DataFrame(
                batch_records
            ).to_csv(
                batch_status_file,
                index=False,
            )

            if "md" in locals():
                try:
                    del md
                except Exception:
                    pass

            gc.collect()
            torch.cuda.empty_cache()

    n_complete = sum(
        x["status"] in {
            "COMPLETE",
            "SKIPPED_COMPLETE",
        }
        for x in batch_records
    )

    n_failed = sum(
        x["status"] == "FAILED"
        for x in batch_records
    )

    final_summary = {
        "jobs": len(jobs),
        "complete_or_skipped": n_complete,
        "failed": n_failed,
        "status":
            "COMPLETE"
            if n_failed == 0
            else "FINISHED_WITH_FAILURES",
    }

    marker = (
        output_root
        / (
            "BATCH_COMPLETE.json"
            if n_failed == 0
            else "BATCH_FINISHED_WITH_FAILURES.json"
        )
    )

    write_json(
        marker,
        final_summary,
    )

    print()
    print("=" * 78)
    print("CAMPAIGN FINISHED")
    print("=" * 78)
    print(json.dumps(final_summary, indent=2))
    print("status table:", batch_status_file)
    print("marker:", marker)
    print("=" * 78)


if __name__ == "__main__":
    main()
