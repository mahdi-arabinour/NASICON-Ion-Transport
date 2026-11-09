#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


EXPECTED_GENERATOR_SHA = (
    "2e2e953c2d1dad856ff9b57f0c801eec76dc39a2267fbaeba5f96fe7aeef2368"
)

EXPECTED_V2_SEAL = (
    "8c80fe31350bf62a5cb636f7be4c95114c0ab790b7f67c5dcaafc07b62a3e3f5"
)

EXPECTED_HIST15_SHA = (
    "d1a86aaac87582fdcbf38b02a274185ef5b98171657d77db619db05f5d2ec120"
)

EXPECTED_OUTPUTS = {
    "replicate_md_30_run_summary.csv":
        (
            "eca74581b19af827ddccd6b545358d055a1280e8124fb551f33f0e527398a221",
            "BYTE_EXACT",
        ),
    "replicate_md_newseed_condition_stats.csv":
        (
            "6fc1a22145d1c1f5a1a257a222f984015748b7fc200659db2632a58ade7132ae",
            "BYTE_EXACT",
        ),
    "replicate_md_45_run_combined.csv":
        (
            "e34cd3cc001f7d2005d71e158dd19b761031fbacce5bc6ca9faa31f72695dc63",
            "BYTE_EXACT",
        ),
    "replicate_md_3seed_condition_stats.csv":
        (
            "a826d3f9c5c163aacb9705b80ba280af1ce49aea9cc421b8ce44a8106e519aec",
            "BYTE_EXACT",
        ),
    "replicate_md_seed_level_arrhenius.csv":
        (
            "059ce684803637aae69690062dcb5324e1d088b84db2bcb8b4ff66fcccac5645",
            "BYTE_EXACT",
        ),
    "replicate_md_meanD_arrhenius.csv":
        (
            "0d9be2faed658a829bc1874fa5718a9c99c645d39573b4d478a11adb71061142",
            "STRICT_NUMERIC",
        ),
}


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def validate_mean_d(accepted_path, rebuilt_path):
    accepted = pd.read_csv(
        accepted_path,
        float_precision="round_trip",
    )

    rebuilt = pd.read_csv(
        rebuilt_path,
        float_precision="round_trip",
    )

    if list(accepted.columns) != list(rebuilt.columns):
        raise RuntimeError(
            "Mean-D Arrhenius schema mismatch"
        )

    if accepted.shape != rebuilt.shape:
        raise RuntimeError(
            "Mean-D Arrhenius shape mismatch"
        )

    max_abs = 0.0
    max_rel = 0.0

    for col in accepted.columns:
        a = accepted[col]
        b = rebuilt[col]

        if pd.api.types.is_numeric_dtype(a):
            av = a.to_numpy(dtype=float)
            bv = b.to_numpy(dtype=float)

            diff = np.abs(av - bv)

            if diff.size:
                max_abs = max(
                    max_abs,
                    float(np.nanmax(diff)),
                )

            denom = np.maximum(
                np.abs(av),
                1e-300,
            )

            rel = diff / denom

            if rel.size:
                max_rel = max(
                    max_rel,
                    float(np.nanmax(rel)),
                )

            if not np.allclose(
                av,
                bv,
                rtol=1e-12,
                atol=1e-18,
                equal_nan=True,
            ):
                raise RuntimeError(
                    f"Mean-D numeric mismatch: {col}"
                )

        else:
            av = a.astype(str).to_numpy()
            bv = b.astype(str).to_numpy()

            if not np.array_equal(av, bv):
                raise RuntimeError(
                    f"Mean-D text mismatch: {col}"
                )

    return max_abs, max_rel


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
    )
    parser.add_argument(
        "--accepted-dir",
        default=None,
        help=(
            "Directory containing frozen accepted transport "
            "CSV outputs. Defaults to ROOT/results for "
            "backward compatibility."
        ),
    )
    parser.add_argument(
        "--v2",
        required=True,
    )
    parser.add_argument(
        "--generator",
        required=True,
    )

    args = parser.parse_args()

    root = Path(args.root)
    v2 = Path(args.v2)
    generator = Path(args.generator)

    accepted = (
        Path(args.accepted_dir)
        if args.accepted_dir is not None
        else root / "results"
    )

    hist15 = (
        v2
        / "chgnet"
        / "md_multitemp"
        / "processed"
        / "md_finalists_15_summary.csv"
    )

    if sha256(generator) != EXPECTED_GENERATOR_SHA:
        raise RuntimeError(
            "Generator hash mismatch"
        )

    if sha256(
        v2 / "SHA256SUMS.txt"
    ) != EXPECTED_V2_SEAL:
        raise RuntimeError(
            "V2 seal mismatch"
        )

    if sha256(hist15) != EXPECTED_HIST15_SHA:
        raise RuntimeError(
            "Historical 15-run source mismatch"
        )

    summary_paths = sorted(
        root.glob(
            "runs/*/*/analysis/summary.json"
        )
    )

    if len(summary_paths) != 30:
        raise RuntimeError(
            f"Expected 30 new-run summaries, found {len(summary_paths)}"
        )

    seen = []

    for summary_path in summary_paths:
        run_dir = summary_path.parent.parent

        meta_path = run_dir / "metadata.json"
        complete_path = run_dir / "COMPLETE.json"

        if not meta_path.is_file():
            raise RuntimeError(
                f"Missing metadata: {meta_path}"
            )

        if not complete_path.is_file():
            raise RuntimeError(
                f"Missing COMPLETE.json: {complete_path}"
            )

        summary = json.loads(
            summary_path.read_text()
        )

        meta = json.loads(
            meta_path.read_text()
        )

        complete = json.loads(
            complete_path.read_text()
        )

        trajs = sorted(
            run_dir.glob("*.traj")
        )

        if len(trajs) != 1:
            raise RuntimeError(
                f"Expected one trajectory in {run_dir}, found {len(trajs)}"
            )

        traj = trajs[0]

        if sha256(traj) != summary[
            "trajectory_sha256"
        ]:
            raise RuntimeError(
                f"Trajectory hash mismatch: {traj}"
            )

        input_cif = (
            v2
            / meta["input_cif"]
        )

        if not input_cif.is_file():
            raise RuntimeError(
                f"Missing input structure: {input_cif}"
            )

        if sha256(input_cif) != meta[
            "input_sha256"
        ]:
            raise RuntimeError(
                f"Input structure hash mismatch: {input_cif}"
            )

        if summary[
            "sampling_assessment"
        ] != "PRELIMINARY_DIFFUSION_SIGNAL_USABLE":
            raise RuntimeError(
                f"Diffusion QC failure: {run_dir}"
            )

        seed = int(
            meta["protocol"]["seed"]
        )

        temperature = float(
            summary["temperature_K"]
        )

        finalist = (
            run_dir
            .relative_to(root / "runs")
            .parts[0]
            .split("_", 1)[0]
        )

        seen.append(
            (
                finalist,
                temperature,
                seed,
            )
        )

        if complete.get(
            "status"
        ) != "COMPLETE":
            raise RuntimeError(
                f"Run not complete: {run_dir}"
            )

    if set(
        seed for _, _, seed in seen
    ) != {
        20260811,
        20260812,
    }:
        raise RuntimeError(
            "Unexpected new-run seed set"
        )

    expected_conditions = {
        (
            f"F{i}",
            float(temp),
            seed,
        )
        for i in range(1, 6)
        for temp in (
            600,
            800,
            1000,
        )
        for seed in (
            20260811,
            20260812,
        )
    }

    if set(seen) != expected_conditions:
        raise RuntimeError(
            "New-run condition grid incomplete"
        )

    with tempfile.TemporaryDirectory(
        prefix="nasicon_transport_repro_"
    ) as tmp:
        tmp = Path(tmp)

        rebuilt_dir = (
            tmp / "generated"
        )

        subprocess.run(
            [
                sys.executable,
                str(generator),
                "--root",
                str(root),
                "--v2",
                str(v2),
                "--output-dir",
                str(rebuilt_dir),
            ],
            check=True,
        )

        for name, (
            expected_hash,
            policy,
        ) in EXPECTED_OUTPUTS.items():

            accepted_path = (
                accepted / name
            )

            rebuilt_path = (
                rebuilt_dir / name
            )

            if not accepted_path.is_file():
                raise RuntimeError(
                    f"Accepted output missing: {accepted_path}"
                )

            if not rebuilt_path.is_file():
                raise RuntimeError(
                    f"Rebuilt output missing: {rebuilt_path}"
                )

            accepted_hash = sha256(
                accepted_path
            )

            if accepted_hash != expected_hash:
                raise RuntimeError(
                    f"Accepted output hash mismatch: {name}"
                )

            if policy == "BYTE_EXACT":
                rebuilt_hash = sha256(
                    rebuilt_path
                )

                if rebuilt_hash != expected_hash:
                    raise RuntimeError(
                        f"Byte reproduction failed: {name}"
                    )

                if (
                    accepted_path.read_bytes()
                    != rebuilt_path.read_bytes()
                ):
                    raise RuntimeError(
                        f"Byte comparison failed: {name}"
                    )

                print(
                    f"OUTPUT={name} "
                    "VALIDATION=BYTE_EXACT_PASS"
                )

            elif policy == "STRICT_NUMERIC":
                max_abs, max_rel = (
                    validate_mean_d(
                        accepted_path,
                        rebuilt_path,
                    )
                )

                print(
                    f"OUTPUT={name} "
                    "VALIDATION=STRICT_NUMERIC_PASS "
                    f"MAX_ABS_DIFF={max_abs:.18e} "
                    f"MAX_REL_DIFF={max_rel:.18e}"
                )

            else:
                raise RuntimeError(
                    f"Unknown validation policy: {policy}"
                )

        combined = pd.read_csv(
            rebuilt_dir
            / "replicate_md_45_run_combined.csv",
            float_precision="round_trip",
        )

        if len(combined) != 45:
            raise RuntimeError(
                "Combined run count is not 45"
            )

        if set(
            combined["seed"]
        ) != {
            20260810,
            20260811,
            20260812,
        }:
            raise RuntimeError(
                "Combined seed set invalid"
            )

        grouped = combined.groupby(
            [
                "finalist",
                "target_temperature_K",
            ]
        ).size()

        if (
            len(grouped) != 15
            or not (
                grouped == 3
            ).all()
        ):
            raise RuntimeError(
                "Three-seed condition grid invalid"
            )

        seed_arr = pd.read_csv(
            rebuilt_dir
            / "replicate_md_seed_level_arrhenius.csv"
        )

        reportable = int(
            seed_arr[
                "reportable"
            ].sum()
        )

        if reportable != 7:
            raise RuntimeError(
                f"Expected 7/15 seed-level Arrhenius fits to pass; found {reportable}"
            )

        mean_arr = pd.read_csv(
            rebuilt_dir
            / "replicate_md_meanD_arrhenius.csv",
            float_precision="round_trip",
        )

        if (
            mean_arr
            .sort_values(
                "Ea_meanD_eV"
            )
            .iloc[0][
                "finalist"
            ]
            != "F3"
        ):
            raise RuntimeError(
                "Expected F3 to have lowest replicate-mean apparent Ea"
            )

    print("RAW_NEW_TRAJECTORY_COUNT=30")
    print("RAW_TRAJECTORY_HASH_VALIDATION=PASS")
    print("INPUT_STRUCTURE_HASH_VALIDATION=PASS")
    print("NEW_RUN_GRID_VALIDATION=PASS")
    print("NEW_RUN_DIFFUSION_QC=30/30_PASS")
    print("COMBINED_TRANSPORT_ESTIMATES=45")
    print("THREE_SEED_CONDITIONS=15")
    print("SEED_LEVEL_ARRHENIUS_PASS_GATE=7/15")
    print("F3_LOWEST_REPLICATE_MEAN_EA=YES")
    print("TRANSPORT_REPRODUCIBILITY_VALIDATION=PASS")
    print("SCIENTIFIC_SIMULATION_RUN=NO")
    print("GPU_COMPUTE_RUN=NO")
    print("SEALED_V2_MODIFIED=NO")


if __name__ == "__main__":
    main()
