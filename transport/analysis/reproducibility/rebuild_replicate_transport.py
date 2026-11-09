#!/usr/bin/env python3

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


KB_EV_K = 8.617333262145e-5


def condition_stats(df):
    out = (
        df.groupby(
            ["finalist", "target_temperature_K"],
            as_index=False,
            sort=True,
        )
        .agg(
            n=("D_Na_cm2_s", "size"),
            D_mean_cm2_s=("D_Na_cm2_s", "mean"),
            D_sd_cm2_s=("D_Na_cm2_s", "std"),
            D_min_cm2_s=("D_Na_cm2_s", "min"),
            D_max_cm2_s=("D_Na_cm2_s", "max"),
            mean_production_T_K=(
                "production_temperature_mean_K",
                "mean",
            ),
            mean_D_fit_R2=(
                "D_fit_R2",
                "mean",
            ),
            max_within_run_D_window_CV=(
                "D_window_CV",
                "max",
            ),
        )
    )

    out["D_between_seed_CV"] = (
        out["D_sd_cm2_s"]
        / out["D_mean_cm2_s"]
    )

    return out


def seed_level_arrhenius(combined_csv):
    df = pd.read_csv(combined_csv)

    rows = []

    for (finalist, seed), g in df.groupby(
        ["finalist", "seed"],
        sort=True,
    ):
        g = g.sort_values(
            "target_temperature_K"
        )

        if len(g) != 3:
            raise RuntimeError(
                f"{finalist} seed {seed}: "
                f"expected 3 temperatures"
            )

        if set(g["target_temperature_K"]) != {
            600.0,
            800.0,
            1000.0,
        }:
            raise RuntimeError(
                f"{finalist} seed {seed}: "
                "incomplete temperature set"
            )

        T = g[
            "production_temperature_mean_K"
        ].to_numpy(dtype=float)

        D = g[
            "D_Na_cm2_s"
        ].to_numpy(dtype=float)

        x = 1.0 / T
        y = np.log(D)

        slope, intercept = np.polyfit(
            x,
            y,
            1,
        )

        y_fit = slope * x + intercept

        ss_res = float(
            np.sum(
                (y - y_fit) ** 2
            )
        )

        ss_tot = float(
            np.sum(
                (y - np.mean(y)) ** 2
            )
        )

        r2 = (
            1.0 - ss_res / ss_tot
            if ss_tot > 0
            else float("nan")
        )

        ea_ev = float(
            -slope * KB_EV_K
        )

        reportable = bool(
            np.isfinite(ea_ev)
            and ea_ev > 0
            and np.isfinite(r2)
            and r2 >= 0.90
        )

        rows.append(
            {
                "finalist": finalist,
                "seed": int(seed),
                "T600_mean_K": float(T[0]),
                "T800_mean_K": float(T[1]),
                "T1000_mean_K": float(T[2]),
                "D600_cm2_s": float(D[0]),
                "D800_cm2_s": float(D[1]),
                "D1000_cm2_s": float(D[2]),
                "Ea_eV": ea_ev,
                "arrhenius_R2": r2,
                "reportable": reportable,
            }
        )

    out = (
        pd.DataFrame(rows)
        .sort_values(
            ["finalist", "seed"]
        )
    )

    if len(out) != 15:
        raise RuntimeError(
            f"Expected 15 seed-level fits, found {len(out)}"
        )

    return out


def mean_d_arrhenius(stats):
    rows = []

    for finalist, g in stats.groupby(
        "finalist",
        sort=True,
    ):
        g = g.sort_values(
            "target_temperature_K"
        )

        if len(g) != 3:
            raise RuntimeError(
                f"{finalist}: expected 3 temperatures"
            )

        T = g[
            "mean_production_T_K"
        ].to_numpy(dtype=float)

        D = g[
            "D_mean_cm2_s"
        ].to_numpy(dtype=float)

        x = 1.0 / T
        y = np.log(D)

        slope, intercept = np.polyfit(
            x,
            y,
            1,
        )

        y_fit = slope * x + intercept

        ss_res = float(
            np.sum(
                (y - y_fit) ** 2
            )
        )

        ss_tot = float(
            np.sum(
                (y - np.mean(y)) ** 2
            )
        )

        r2 = (
            1.0 - ss_res / ss_tot
            if ss_tot > 0
            else float("nan")
        )

        rows.append(
            {
                "finalist": finalist,
                "Ea_meanD_eV":
                    float(
                        -slope
                        * KB_EV_K
                    ),
                "arrhenius_R2_meanD":
                    r2,
                "D600_mean_cm2_s":
                    float(D[0]),
                "D600_sd_cm2_s":
                    float(
                        g.iloc[0][
                            "D_sd_cm2_s"
                        ]
                    ),
                "D800_mean_cm2_s":
                    float(D[1]),
                "D800_sd_cm2_s":
                    float(
                        g.iloc[1][
                            "D_sd_cm2_s"
                        ]
                    ),
                "D1000_mean_cm2_s":
                    float(D[2]),
                "D1000_sd_cm2_s":
                    float(
                        g.iloc[2][
                            "D_sd_cm2_s"
                        ]
                    ),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "finalist",
            "Ea_meanD_eV",
            "arrhenius_R2_meanD",
            "D600_mean_cm2_s",
            "D600_sd_cm2_s",
            "D800_mean_cm2_s",
            "D800_sd_cm2_s",
            "D1000_mean_cm2_s",
            "D1000_sd_cm2_s",
        ],
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
    )

    parser.add_argument(
        "--v2",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    args = parser.parse_args()

    root = Path(args.root)
    v2 = Path(args.v2)
    outdir = Path(args.output_dir)

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    hist15 = (
        v2
        / "chgnet"
        / "md_multitemp"
        / "processed"
        / "md_finalists_15_summary.csv"
    )

    # --------------------------------------------------------------
    # 1. Reconstruct the 30 newly generated independent MD runs.
    # --------------------------------------------------------------

    summary_paths = sorted(
        root.glob(
            "runs/*/*/analysis/summary.json"
        )
    )

    if len(summary_paths) != 30:
        raise RuntimeError(
            "Expected exactly 30 retained "
            f"new-run summaries, found {len(summary_paths)}"
        )

    cols30 = [
        "finalist",
        "candidate_id",
        "formula",
        "ordering_id",
        "structure_id",
        "seed",
        "target_temperature_K",
        "production_temperature_mean_K",
        "production_temperature_std_K",
        "D_Na_cm2_s",
        "D_fit_R2",
        "D_window_CV",
        "D_window_min_cm2_s",
        "D_window_max_cm2_s",
        "Na_TAMSD_max_lag_A2",
        "Na_final_MSD_A2",
        "framework_final_MSD_A2",
        "maximum_framework_COM_drift_A",
        "max_cell_component_change_A",
        "Na_fraction_net_gt_2A",
        "Na_net_displacement_mean_A",
        "Na_net_displacement_max_A",
        "trajectory_frames",
        "sampling_assessment",
        "trajectory_sha256",
        "input_sha256",
        "run_path",
    ]

    rows = []

    for summary_path in summary_paths:
        run_dir = summary_path.parent.parent
        metadata_path = (
            run_dir
            / "metadata.json"
        )

        if not metadata_path.is_file():
            raise RuntimeError(
                f"Missing metadata: {metadata_path}"
            )

        summary = json.loads(
            summary_path.read_text()
        )

        metadata = json.loads(
            metadata_path.read_text()
        )

        top_name = (
            run_dir
            .relative_to(root / "runs")
            .parts[0]
        )

        finalist = top_name.split(
            "_",
            1,
        )[0]

        rows.append(
            {
                "finalist": finalist,
                "candidate_id":
                    summary["candidate_id"],
                "formula":
                    summary["formula"],
                "ordering_id":
                    summary["ordering_id"],
                "structure_id":
                    summary["structure_id"],
                "seed":
                    int(
                        metadata[
                            "protocol"
                        ][
                            "seed"
                        ]
                    ),
                "target_temperature_K":
                    float(
                        summary[
                            "temperature_K"
                        ]
                    ),
                "production_temperature_mean_K":
                    summary[
                        "production_temperature_mean_K"
                    ],
                "production_temperature_std_K":
                    summary[
                        "production_temperature_std_K"
                    ],
                "D_Na_cm2_s":
                    summary[
                        "D_Na_800K_cm2_s"
                    ],
                "D_fit_R2":
                    summary[
                        "D_fit_R2"
                    ],
                "D_window_CV":
                    summary[
                        "D_window_CV"
                    ],
                "D_window_min_cm2_s":
                    summary[
                        "D_window_min_cm2_s"
                    ],
                "D_window_max_cm2_s":
                    summary[
                        "D_window_max_cm2_s"
                    ],
                "Na_TAMSD_max_lag_A2":
                    summary[
                        "Na_TAMSD_max_lag_A2"
                    ],
                "Na_final_MSD_A2":
                    summary[
                        "Na_final_MSD_A2"
                    ],
                "framework_final_MSD_A2":
                    summary[
                        "framework_final_MSD_A2"
                    ],
                "maximum_framework_COM_drift_A":
                    summary[
                        "maximum_framework_COM_drift_A"
                    ],
                "max_cell_component_change_A":
                    summary[
                        "max_cell_component_change_A"
                    ],
                "Na_fraction_net_gt_2A":
                    summary[
                        "Na_fraction_net_gt_2A"
                    ],
                "Na_net_displacement_mean_A":
                    summary[
                        "Na_net_displacement_mean_A"
                    ],
                "Na_net_displacement_max_A":
                    summary[
                        "Na_net_displacement_max_A"
                    ],
                "trajectory_frames":
                    int(
                        summary[
                            "trajectory_frames"
                        ]
                    ),
                "sampling_assessment":
                    summary[
                        "sampling_assessment"
                    ],
                "trajectory_sha256":
                    summary[
                        "trajectory_sha256"
                    ],
                "input_sha256":
                    metadata[
                        "input_sha256"
                    ],
                "run_path":
                    str(
                        run_dir.relative_to(
                            root
                        )
                    ),
            }
        )

    new30 = (
        pd.DataFrame(
            rows,
            columns=cols30,
        )
        .sort_values(
            [
                "finalist",
                "target_temperature_K",
                "seed",
            ]
        )
        .reset_index(drop=True)
    )

    if set(new30["seed"]) != {
        20260811,
        20260812,
    }:
        raise RuntimeError(
            "Unexpected new replicate seed set"
        )

    if not (
        new30[
            "sampling_assessment"
        ]
        == "PRELIMINARY_DIFFUSION_SIGNAL_USABLE"
    ).all():
        raise RuntimeError(
            "One or more new runs failed diffusion QC"
        )

    p30 = (
        outdir
        / "replicate_md_30_run_summary.csv"
    )

    new30.to_csv(
        p30,
        index=False,
    )

    # --------------------------------------------------------------
    # 2. Two-new-seed descriptive statistics.
    # --------------------------------------------------------------

    new30_for_stats = pd.read_csv(
        p30
    )

    newstats = condition_stats(
        new30_for_stats
    )

    if (
        len(newstats) != 15
        or not (
            newstats["n"] == 2
        ).all()
    ):
        raise RuntimeError(
            "Invalid two-seed condition statistics"
        )

    newstats.to_csv(
        outdir
        / "replicate_md_newseed_condition_stats.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # 3. Historical seed 20260810 + new seeds 20260811/20260812.
    #
    # round_trip is required here to retain the historical V2 float
    # representation exactly.
    # --------------------------------------------------------------

    historical = pd.read_csv(
        hist15,
        float_precision="round_trip",
    )

    new30_for_combined = pd.read_csv(
        p30
    )

    hist = pd.DataFrame(
        {
            "finalist":
                historical[
                    "finalist_label"
                ],
            "candidate_id":
                historical[
                    "candidate_id"
                ],
            "formula":
                historical[
                    "formula"
                ],
            "ordering_id":
                historical[
                    "ordering_id"
                ],
            "structure_id":
                historical[
                    "structure_id"
                ],
            "seed":
                20260810,
            "target_temperature_K":
                historical[
                    "temperature_K"
                ],
            "production_temperature_mean_K":
                historical[
                    "production_temperature_mean_K"
                ],
            "production_temperature_std_K":
                historical[
                    "production_temperature_std_K"
                ],
            "D_Na_cm2_s":
                historical[
                    "D_Na_cm2_s"
                ],
            "D_fit_R2":
                historical[
                    "D_fit_R2"
                ],
            "D_window_CV":
                historical[
                    "D_window_CV"
                ],
            "sampling_assessment":
                historical[
                    "sampling_assessment"
                ],
            "source":
                "historical_v2",
        }
    )

    newpart = new30_for_combined[
        [
            "finalist",
            "candidate_id",
            "formula",
            "ordering_id",
            "structure_id",
            "seed",
            "target_temperature_K",
            "production_temperature_mean_K",
            "production_temperature_std_K",
            "D_Na_cm2_s",
            "D_fit_R2",
            "D_window_CV",
            "sampling_assessment",
        ]
    ].copy()

    newpart[
        "source"
    ] = "new_replicate"

    combined = (
        pd.concat(
            [
                hist,
                newpart,
            ],
            ignore_index=True,
        )
        .sort_values(
            [
                "finalist",
                "target_temperature_K",
                "seed",
            ]
        )
        .reset_index(drop=True)
    )

    if (
        len(combined) != 45
        or set(combined["seed"])
        != {
            20260810,
            20260811,
            20260812,
        }
    ):
        raise RuntimeError(
            "Invalid 45-run combined table"
        )

    p45 = (
        outdir
        / "replicate_md_45_run_combined.csv"
    )

    combined.to_csv(
        p45,
        index=False,
    )

    # --------------------------------------------------------------
    # 4. Three-seed descriptive statistics.
    # --------------------------------------------------------------

    stats3 = condition_stats(
        combined
    )

    if (
        len(stats3) != 15
        or not (
            stats3["n"] == 3
        ).all()
    ):
        raise RuntimeError(
            "Invalid three-seed statistics"
        )

    stats3.to_csv(
        outdir
        / "replicate_md_3seed_condition_stats.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # 5. Seed-specific Arrhenius fits.
    #
    # The accepted historical table was produced after a normal
    # pandas CSV read, so preserve that path.
    # --------------------------------------------------------------

    seed_arr = seed_level_arrhenius(
        p45
    )

    seed_arr.to_csv(
        outdir
        / "replicate_md_seed_level_arrhenius.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # 6. Arrhenius fit to replicate-mean diffusivity.
    #
    # Scientific values are deterministic. The historical accepted
    # CSV differs from current reconstruction only at machine-level
    # floating-point representation, so reproducibility validation
    # uses strict numerical equivalence rather than byte identity.
    # --------------------------------------------------------------

    mean_arr = mean_d_arrhenius(
        stats3
    )

    mean_arr.to_csv(
        outdir
        / "replicate_md_meanD_arrhenius.csv",
        index=False,
    )

    print("REBUILD_STATUS=PASS")
    print("NEW_RUNS=30")
    print("COMBINED_RUNS=45")
    print("THREE_SEED_CONDITIONS=15")
    print("SEED_LEVEL_ARRHENIUS_FITS=15")
    print("MEAN_D_ARRHENIUS_FITS=5")


if __name__ == "__main__":
    main()
