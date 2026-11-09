#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ase.io.trajectory import Trajectory


ROOT = Path(
    os.environ.get(
        "NASICON_PIPELINE_ROOT",
        str(Path(__file__).resolve().parents[2]),
    )
).resolve()

PILOT = ROOT / "chgnet" / "md_800K" / "runs" / "pilot" / "ga_ord04_800K"

SCREEN = ROOT / "chgnet" / "md_800K" / "runs" / "campaign"

STAGE = ROOT / "chgnet" / "md_800K"
OUT = STAGE / "processed"
FIGURES = STAGE / "figures"
METHODS = STAGE / "methods"
PROVENANCE = STAGE / "provenance"
for _path in (OUT, FIGURES, METHODS, PROVENANCE):
    _path.mkdir(parents=True, exist_ok=True)

OUT.mkdir(parents=True, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def linear_fit(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[mask]
    y = y[mask]

    if len(x) < 3:
        return {
            "slope_A2_ps": np.nan,
            "intercept_A2": np.nan,
            "r2": np.nan,
            "D_A2_ps": np.nan,
            "D_cm2_s": np.nan,
        }

    slope, intercept = np.polyfit(
        x,
        y,
        1,
    )

    pred = slope * x + intercept

    ss_res = np.sum(
        (y - pred) ** 2
    )

    ss_tot = np.sum(
        (y - np.mean(y)) ** 2
    )

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    D_A2_ps = slope / 6.0
    D_cm2_s = D_A2_ps * 1.0e-4

    return {
        "slope_A2_ps":
            float(slope),

        "intercept_A2":
            float(intercept),

        "r2":
            float(r2),

        "D_A2_ps":
            float(D_A2_ps),

        "D_cm2_s":
            float(D_cm2_s),
    }


def read_protocol(meta):
    if "protocol" in meta:
        p = meta["protocol"]

        return {
            "timestep_fs":
                float(p["timestep_fs"]),

            "loginterval":
                int(
                    p[
                        "loginterval_steps"
                    ]
                ),

            "equil_ps":
                float(
                    p["equilibration_ps"]
                ),

            "production_ps":
                float(
                    p["production_ps"]
                ),

            "target_T":
                float(
                    p[
                        "target_temperature_K"
                    ]
                ),

            "total_steps":
                int(
                    p["total_steps"]
                ),

            "checkpoint":
                str(
                    p[
                        "chgnet_checkpoint"
                    ]
                ),
        }

    return {
        "timestep_fs":
            float(
                meta["timestep_fs"]
            ),

        "loginterval":
            int(
                meta["loginterval"]
            ),

        "equil_ps":
            float(
                meta["equilibration_ps"]
            ),

        "production_ps":
            float(
                meta["production_ps"]
            ),

        "target_T":
            float(
                meta[
                    "target_temperature_K"
                ]
            ),

        "total_steps":
            int(
                meta["steps"]
            ),

        "checkpoint":
            str(
                meta["checkpoint"]
            ),
    }


def unwrap_positions(frames):
    cells = np.array(
        [
            np.asarray(
                frame.cell.array
            )
            for frame in frames
        ]
    )

    cell0 = cells[0]

    max_cell_change = float(
        np.max(
            np.abs(
                cells - cell0
            )
        )
    )

    inv_cell = np.linalg.inv(
        cell0
    )

    frac = np.array(
        [
            np.asarray(
                frame.positions
            )
            @ inv_cell
            for frame in frames
        ]
    )

    unwrapped = np.empty_like(
        frac
    )

    unwrapped[0] = frac[0]

    for i in range(
        1,
        len(frames),
    ):
        delta = (
            frac[i]
            - frac[i - 1]
        )

        delta -= np.round(
            delta
        )

        unwrapped[i] = (
            unwrapped[i - 1]
            + delta
        )

    return (
        unwrapped @ cell0,
        max_cell_change,
    )


def remove_framework_drift(
    positions,
    frames,
):
    symbols = np.array(
        frames[0]
        .get_chemical_symbols()
    )

    framework = (
        symbols != "Na"
    )

    masses = np.asarray(
        frames[0].get_masses(),
        dtype=float,
    )

    fw_mass = masses[
        framework
    ]

    fw_mass = (
        fw_mass
        / fw_mass.sum()
    )

    fw_com = np.sum(
        positions[
            :,
            framework,
            :
        ]
        * fw_mass[
            None,
            :,
            None,
        ],
        axis=1,
    )

    drift = (
        fw_com
        - fw_com[0]
    )

    corrected = (
        positions
        - drift[:, None, :]
    )

    return (
        corrected,
        symbols,
        drift,
    )


def time_averaged_msd(
    positions,
    atom_mask,
    start_index,
    frame_dt_ps,
):
    prod = positions[
        start_index:,
        atom_mask,
        :
    ]

    n = len(prod)

    max_lag = int(
        0.80 * (n - 1)
    )

    # 0.1 ps spacing because
    # stored frames are 0.02 ps.
    lag_step = max(
        1,
        int(
            round(
                0.1
                / frame_dt_ps
            )
        ),
    )

    rows = []

    for lag in range(
        lag_step,
        max_lag + 1,
        lag_step,
    ):
        dr = (
            prod[lag:]
            - prod[:-lag]
        )

        squared = np.sum(
            dr * dr,
            axis=2,
        )

        origin_msd = np.mean(
            squared,
            axis=1,
        )

        rows.append(
            {
                "lag_frames":
                    lag,

                "lag_ps":
                    lag
                    * frame_dt_ps,

                "msd_A2":
                    float(
                        np.mean(
                            origin_msd
                        )
                    ),

                "msd_std_over_origins_A2":
                    float(
                        np.std(
                            origin_msd
                        )
                    ),

                "n_time_origins":
                    len(origin_msd),
            }
        )

    return pd.DataFrame(rows)


def minimum_pair_event(
    frames,
    time_ps,
    interval_ps=0.20,
):
    dt = (
        time_ps[1]
        - time_ps[0]
    )

    stride = max(
        1,
        int(
            round(
                interval_ps
                / dt
            )
        ),
    )

    symbols = (
        frames[0]
        .get_chemical_symbols()
    )

    best = None

    for i in range(
        0,
        len(frames),
        stride,
    ):
        d = frames[
            i
        ].get_all_distances(
            mic=True
        )

        np.fill_diagonal(
            d,
            np.inf,
        )

        flat = np.argmin(d)

        a, b = np.unravel_index(
            flat,
            d.shape,
        )

        distance = float(
            d[a, b]
        )

        event = {
            "time_ps":
                float(time_ps[i]),

            "distance_A":
                distance,

            "atom_i":
                int(a),

            "atom_j":
                int(b),

            "species_i":
                symbols[a],

            "species_j":
                symbols[b],
        }

        if (
            best is None
            or distance
            < best["distance_A"]
        ):
            best = event

    return best


def analyze_one(
    run_dir,
    traj_name,
    metadata_name,
):
    meta_path = (
        run_dir
        / metadata_name
    )

    traj_path = (
        run_dir
        / traj_name
    )

    meta = json.loads(
        meta_path.read_text()
    )

    p = read_protocol(meta)

    if p["checkpoint"] != "0.3.0":
        raise RuntimeError(
            f"{run_dir}: "
            f"checkpoint="
            f"{p['checkpoint']}"
        )

    traj = Trajectory(
        str(traj_path)
    )

    frames = [
        traj[i]
        for i in range(
            len(traj)
        )
    ]

    frame_dt_ps = (
        p["timestep_fs"]
        * p["loginterval"]
        / 1000.0
    )

    expected_frames = (
        p["total_steps"]
        // p["loginterval"]
        + 1
    )

    if (
        len(frames)
        != expected_frames
    ):
        raise RuntimeError(
            f"{run_dir}: expected "
            f"{expected_frames} frames, "
            f"found {len(frames)}"
        )

    time_ps = (
        np.arange(
            len(frames)
        )
        * frame_dt_ps
    )

    (
        positions,
        cell_change,
    ) = unwrap_positions(
        frames
    )

    (
        positions,
        symbols,
        fw_drift,
    ) = remove_framework_drift(
        positions,
        frames,
    )

    na = (
        symbols == "Na"
    )

    framework = (
        symbols != "Na"
    )

    oxygen = (
        symbols == "O"
    )

    prod_start = int(
        round(
            p["equil_ps"]
            / frame_dt_ps
        )
    )

    ref = positions[
        prod_start
    ]

    disp = (
        positions
        - ref[None, :, :]
    )

    sq = np.sum(
        disp * disp,
        axis=2,
    )

    na_msd = np.mean(
        sq[:, na],
        axis=1,
    )

    fw_msd = np.mean(
        sq[:, framework],
        axis=1,
    )

    o_msd = np.mean(
        sq[:, oxygen],
        axis=1,
    )

    temperatures = np.array(
        [
            f.get_temperature()
            for f in frames
        ],
        dtype=float,
    )

    prod_mask = (
        time_ps
        >= p["equil_ps"]
    )

    tamsd = time_averaged_msd(
        positions,
        na,
        prod_start,
        frame_dt_ps,
    )

    main_mask = (
        (
            tamsd["lag_ps"]
            >= 4.0
        )
        & (
            tamsd["lag_ps"]
            <= 14.0
        )
    )

    main_fit = linear_fit(
        tamsd.loc[
            main_mask,
            "lag_ps",
        ],
        tamsd.loc[
            main_mask,
            "msd_A2",
        ],
    )

    windows = [
        (2.0, 6.0),
        (4.0, 8.0),
        (6.0, 10.0),
        (8.0, 12.0),
        (10.0, 14.0),
    ]

    window_results = {}

    for lo, hi in windows:
        mask = (
            (
                tamsd["lag_ps"]
                >= lo
            )
            & (
                tamsd["lag_ps"]
                <= hi
            )
        )

        fit = linear_fit(
            tamsd.loc[
                mask,
                "lag_ps",
            ],
            tamsd.loc[
                mask,
                "msd_A2",
            ],
        )

        window_results[
            f"{lo:g}-{hi:g}"
        ] = fit

    positive_D = np.array(
        [
            x["D_cm2_s"]
            for x in
            window_results.values()
            if (
                np.isfinite(
                    x["D_cm2_s"]
                )
                and
                x["D_cm2_s"]
                > 0
            )
        ]
    )

    D_cv = (
        float(
            np.std(
                positive_D
            )
            / np.mean(
                positive_D
            )
        )
        if len(positive_D) >= 2
        else np.nan
    )

    pair = minimum_pair_event(
        frames,
        time_ps,
    )

    net = (
        positions[-1, na, :]
        - positions[
            prod_start,
            na,
            :
        ]
    )

    net_r = np.linalg.norm(
        net,
        axis=1,
    )

    fw_final_r = np.linalg.norm(
        positions[
            -1,
            framework,
            :
        ]
        - positions[
            prod_start,
            framework,
            :
        ],
        axis=1,
    )

    reasons = []

    if (
        main_fit[
            "slope_A2_ps"
        ]
        <= 0
    ):
        reasons.append(
            "NONPOSITIVE_SLOPE"
        )

    if (
        main_fit["r2"]
        < 0.80
    ):
        reasons.append(
            "LOW_FIT_R2"
        )

    if (
        np.isfinite(D_cv)
        and D_cv > 0.50
    ):
        reasons.append(
            "HIGH_WINDOW_SENSITIVITY"
        )

    if (
        float(
            tamsd[
                "msd_A2"
            ].iloc[-1]
        )
        < 1.0
    ):
        reasons.append(
            "LOW_NA_MSD"
        )

    assessment = (
        "PRELIMINARY_DIFFUSION_SIGNAL_USABLE"
        if not reasons
        else
        "REVIEW_"
        + ";".join(reasons)
    )

    run_analysis_dir = (
        run_dir
        / "analysis"
    )

    run_analysis_dir.mkdir(
        exist_ok=True
    )

    pd.DataFrame(
        {
            "time_ps":
                time_ps,

            "temperature_K":
                temperatures,

            "Na_MSD_A2":
                na_msd,

            "framework_MSD_A2":
                fw_msd,

            "oxygen_MSD_A2":
                o_msd,

            "production":
                prod_mask,
        }
    ).to_csv(
        run_analysis_dir
        / "timeseries.csv",
        index=False,
    )

    tamsd.to_csv(
        run_analysis_dir
        / "na_tamsd.csv",
        index=False,
    )

    summary = {
        "candidate_id":
            meta["candidate_id"],

        "formula":
            meta["formula"],

        "structure_id":
            meta["structure_id"],

        "ordering_id":
            meta["ordering_id"],

        "temperature_K":
            p["target_T"],

        "trajectory_frames":
            len(frames),

        "atom_count":
            len(symbols),

        "Na_atom_count":
            int(np.sum(na)),

        "production_temperature_mean_K":
            float(
                np.mean(
                    temperatures[
                        prod_mask
                    ]
                )
            ),

        "production_temperature_std_K":
            float(
                np.std(
                    temperatures[
                        prod_mask
                    ]
                )
            ),

        "production_temperature_min_K":
            float(
                np.min(
                    temperatures[
                        prod_mask
                    ]
                )
            ),

        "production_temperature_max_K":
            float(
                np.max(
                    temperatures[
                        prod_mask
                    ]
                )
            ),

        "Na_final_MSD_A2":
            float(
                na_msd[-1]
            ),

        "framework_final_MSD_A2":
            float(
                fw_msd[-1]
            ),

        "oxygen_final_MSD_A2":
            float(
                o_msd[-1]
            ),

        "Na_TAMSD_max_lag_A2":
            float(
                tamsd[
                    "msd_A2"
                ].iloc[-1]
            ),

        "D_Na_800K_cm2_s":
            main_fit[
                "D_cm2_s"
            ],

        "D_fit_R2":
            main_fit[
                "r2"
            ],

        "D_fit_slope_A2_ps":
            main_fit[
                "slope_A2_ps"
            ],

        "D_window_CV":
            D_cv,

        "D_window_min_cm2_s":
            float(
                np.min(
                    positive_D
                )
            )
            if len(positive_D)
            else np.nan,

        "D_window_max_cm2_s":
            float(
                np.max(
                    positive_D
                )
            )
            if len(positive_D)
            else np.nan,

        "Na_net_displacement_mean_A":
            float(
                np.mean(
                    net_r
                )
            ),

        "Na_net_displacement_median_A":
            float(
                np.median(
                    net_r
                )
            ),

        "Na_net_displacement_max_A":
            float(
                np.max(
                    net_r
                )
            ),

        "Na_fraction_net_gt_2A":
            float(
                np.mean(
                    net_r > 2.0
                )
            ),

        "framework_final_displacement_95pct_A":
            float(
                np.percentile(
                    fw_final_r,
                    95,
                )
            ),

        "framework_final_displacement_max_A":
            float(
                np.max(
                    fw_final_r
                )
            ),

        "maximum_framework_COM_drift_A":
            float(
                np.max(
                    np.linalg.norm(
                        fw_drift,
                        axis=1,
                    )
                )
            ),

        "max_cell_component_change_A":
            cell_change,

        "minimum_sampled_pair_distance_A":
            pair[
                "distance_A"
            ],

        "minimum_pair_species":
            (
                pair[
                    "species_i"
                ]
                + "-"
                + pair[
                    "species_j"
                ]
            ),

        "minimum_pair_time_ps":
            pair[
                "time_ps"
            ],

        "sampling_assessment":
            assessment,

        "trajectory_sha256":
            sha256(
                traj_path
            ),
    }

    (
        run_analysis_dir
        / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    return (
        summary,
        tamsd,
    )


def main():
    runs = []

    if not (
        PILOT
        / "PILOT_COMPLETE.json"
    ).exists():
        raise RuntimeError(
            "Ga pilot is not complete"
        )

    runs.append(
        (
            PILOT,
            "md_800K.traj",
            "md_metadata.json",
        )
    )

    campaign_runs = sorted(
        [
            p
            for p in SCREEN.iterdir()
            if (
                p.is_dir()
                and
                (
                    p
                    / "COMPLETE.json"
                ).exists()
            )
        ]
    )

    if len(
        campaign_runs
    ) != 9:
        raise RuntimeError(
            "Expected 9 completed "
            f"campaign runs; "
            f"found {len(campaign_runs)}"
        )

    for run in campaign_runs:
        runs.append(
            (
                run,
                "md.traj",
                "metadata.json",
            )
        )

    print(
        "Analyzing",
        len(runs),
        "completed 800 K runs..."
    )

    summaries = []
    curves = {}

    for i, (
        run_dir,
        traj_name,
        meta_name,
    ) in enumerate(
        runs,
        start=1,
    ):
        print()
        print(
            f"[{i}/10]",
            run_dir.name,
        )

        summary, tamsd = (
            analyze_one(
                run_dir,
                traj_name,
                meta_name,
            )
        )

        summaries.append(
            summary
        )

        curves[
            summary[
                "formula"
            ]
        ] = tamsd

        print(
            "D =",
            f"{summary['D_Na_800K_cm2_s']:.4e}",
            "cm^2/s |",
            "R2 =",
            f"{summary['D_fit_R2']:.4f}",
            "| CV =",
            f"{summary['D_window_CV']:.3f}",
            "| min pair =",
            (
                f"{summary['minimum_sampled_pair_distance_A']:.3f}"
            ),
            summary[
                "minimum_pair_species"
            ],
            "|",
            summary[
                "sampling_assessment"
            ],
        )

    df = pd.DataFrame(
        summaries
    )

    if (
        df["candidate_id"]
        .nunique()
        != 10
    ):
        raise RuntimeError(
            "Expected 10 unique "
            "candidate IDs"
        )

    if not np.allclose(
        df["temperature_K"],
        800.0,
    ):
        raise RuntimeError(
            "Not all runs are 800 K"
        )

    df = df.sort_values(
        "D_Na_800K_cm2_s",
        ascending=False,
    ).reset_index(
        drop=True
    )

    df.insert(
        0,
        "D_800K_rank",
        np.arange(
            1,
            len(df) + 1,
        ),
    )

    csv_path = (
        OUT
        / "md_800K_all10_summary.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
    )

    # ------------------
    # Publication figure
    # ------------------

    fig = plt.figure(
        figsize=(11.5, 10.0)
    )

    ax1 = fig.add_subplot(
        2,
        2,
        1,
    )

    for formula, tamsd in (
        curves.items()
    ):
        ax1.plot(
            tamsd["lag_ps"],
            tamsd["msd_A2"],
            linewidth=1.2,
            label=formula,
        )

    ax1.set_xlabel(
        "Lag time (ps)"
    )

    ax1.set_ylabel(
        r"Na time-averaged MSD ($\AA^2$)"
    )

    ax1.set_title(
        "(a) 800 K Na-ion dynamics"
    )

    ax1.legend(
        fontsize=6,
        frameon=False,
    )

    ax2 = fig.add_subplot(
        2,
        2,
        2,
    )

    y = np.arange(
        len(df)
    )

    D = df[
        "D_Na_800K_cm2_s"
    ].to_numpy()

    D_lo = df[
        "D_window_min_cm2_s"
    ].to_numpy()

    D_hi = df[
        "D_window_max_cm2_s"
    ].to_numpy()

    xerr = np.vstack(
        (
            np.maximum(
                D - D_lo,
                0,
            ),
            np.maximum(
                D_hi - D,
                0,
            ),
        )
    )

    ax2.errorbar(
        D,
        y,
        xerr=xerr,
        fmt="o",
        capsize=3,
    )

    ax2.set_xscale(
        "log"
    )

    ax2.set_yticks(
        y
    )

    ax2.set_yticklabels(
        df["formula"],
        fontsize=7,
    )

    ax2.invert_yaxis()

    ax2.set_xlabel(
        r"$D_{\mathrm{Na}}$ at 800 K "
        r"(cm$^2$ s$^{-1}$)"
    )

    ax2.set_title(
        "(b) Tracer-diffusion screening"
    )

    ax3 = fig.add_subplot(
        2,
        2,
        3,
    )

    ax3.scatter(
        df[
            "framework_final_MSD_A2"
        ],
        df[
            "Na_final_MSD_A2"
        ],
    )

    for _, row in df.iterrows():
        ax3.annotate(
            str(
                int(
                    row[
                        "D_800K_rank"
                    ]
                )
            ),
            (
                row[
                    "framework_final_MSD_A2"
                ],
                row[
                    "Na_final_MSD_A2"
                ],
            ),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )

    ax3.set_xlabel(
        r"Framework final MSD ($\AA^2$)"
    )

    ax3.set_ylabel(
        r"Na final MSD ($\AA^2$)"
    )

    ax3.set_title(
        "(c) Na mobility vs framework motion"
    )

    ax4 = fig.add_subplot(
        2,
        2,
        4,
    )

    ax4.errorbar(
        np.arange(
            len(df)
        ),
        df[
            "production_temperature_mean_K"
        ],
        yerr=df[
            "production_temperature_std_K"
        ],
        fmt="o",
        capsize=3,
    )

    ax4.axhline(
        800,
        linestyle="--",
        linewidth=1,
    )

    ax4.set_xticks(
        np.arange(
            len(df)
        )
    )

    ax4.set_xticklabels(
        df[
            "D_800K_rank"
        ].astype(str)
    )

    ax4.set_xlabel(
        "800 K diffusion rank"
    )

    ax4.set_ylabel(
        "Production temperature (K)"
    )

    ax4.set_title(
        "(d) Thermostat consistency"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "Fig_MD_800K_screen.png",
        dpi=300,
    )

    fig.savefig(
        FIGURES / "Fig_MD_800K_screen.pdf",
    )

    fig.savefig(
        FIGURES / "Fig_MD_800K_screen.tiff",
        dpi=600,
    )

    plt.close(fig)

    # ------------------
    # Methods/results text
    # ------------------

    n_usable = int(
        (
            df[
                "sampling_assessment"
            ]
            ==
            "PRELIMINARY_DIFFUSION_SIGNAL_USABLE"
        ).sum()
    )

    methods = f"""# CHGNet-MD 800 K screening protocol

Ten NASICON candidates were evaluated using the lowest-energy clean
CONVERGED_QC_PASS ordering identified by the preceding CHGNet structural
relaxation stage. Molecular dynamics used the frozen CHGNet 0.3.0 model
checkpoint on an NVIDIA L4 GPU.

Each trajectory used an NVT ensemble with a Berendsen thermostat,
a target temperature of 800 K, a 2 fs integration time step, 5 ps
equilibration, and 20 ps production, for a total of 25 ps (12,500 steps).
Configurations were stored every 10 steps (0.02 ps).

Periodic atomic trajectories were unwrapped before analysis. Na-ion
displacements were referenced to the mass-weighted center of mass of the
non-Na framework to remove rigid drift. Na tracer diffusivity was estimated
from the three-dimensional Einstein relation MSD = 6Dt using a
multiple-time-origin Na MSD. The primary linear fit used lag times from
4 to 14 ps. Fits over 2-6, 4-8, 6-10, 8-12, and 10-14 ps were additionally
evaluated as a fit-window sensitivity diagnostic.

The resulting CHGNet-MD diffusivities are interpreted as comparative
finite-temperature MLIP screening metrics and are not treated as direct
experimental room-temperature ionic conductivities.
"""

    (
        METHODS / "MD_800K_METHODS.md"
    ).write_text(methods)

    results = f"""# CHGNet-MD 800 K screening results

Completed trajectories: 10/10
Failed trajectories: 0
Trajectories passing the preliminary diffusion-sampling diagnostic: {n_usable}/10

Candidate-specific diffusivities, MSD metrics, fit quality, thermostat
statistics, minimum sampled pair distances, and framework-motion metrics
are reported in md_800K_all10_summary.csv.

No finalist selection is encoded in this analysis. Finalist selection must
combine the independent ML prediction/uncertainty/applicability-domain
evidence, novelty assessment, static CHGNet configurational robustness,
and the present finite-temperature MD evidence.
"""

    (
        OUT
        / "MD_800K_RESULTS.md"
    ).write_text(results)

    # SHA256 provenance
    files = sorted(
        [
            p
            for p in OUT.iterdir()
            if p.is_file()
            and p.name
            != "SHA256SUMS.txt"
        ]
    )

    with open(
        PROVENANCE / "SHA256SUMS.txt",
        "w",
    ) as f:
        for p in files:
            f.write(
                f"{sha256(p)}  "
                f"{p.name}\n"
            )

    print()
    print("=" * 78)
    print("ALL-10 800 K MD ANALYSIS COMPLETE")
    print("=" * 78)

    print(
        df[
            [
                "D_800K_rank",
                "formula",
                "ordering_id",
                "D_Na_800K_cm2_s",
                "D_fit_R2",
                "D_window_CV",
                "Na_final_MSD_A2",
                "framework_final_MSD_A2",
                "minimum_sampled_pair_distance_A",
                "minimum_pair_species",
                "sampling_assessment",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("Output:", OUT)
    print("=" * 78)


if __name__ == "__main__":
    main()
