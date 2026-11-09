#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ase.io.trajectory import Trajectory


ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "chgnet" / "md_800K" / "runs" / "pilot" / "ga_ord04_800K"

TRAJ = RUN / "md_800K.traj"
META = RUN / "md_metadata.json"

OUT_CSV = RUN / "md_analysis_timeseries.csv"
OUT_TAMSD = RUN / "md_time_averaged_msd.csv"
OUT_JSON = RUN / "md_analysis_summary.json"
OUT_PNG = RUN / "md_pilot_analysis.png"
OUT_PDF = RUN / "md_pilot_analysis.pdf"

EQUIL_PS = 5.0


def linear_fit(x, y):
    mask = np.isfinite(x) & np.isfinite(y)

    x = np.asarray(x)[mask]
    y = np.asarray(y)[mask]

    if len(x) < 3:
        return {
            "slope_A2_ps": np.nan,
            "intercept_A2": np.nan,
            "r2": np.nan,
            "D_A2_ps": np.nan,
            "D_cm2_s": np.nan,
        }

    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept

    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    # 3D Einstein relation:
    # MSD = 6 D t
    D_A2_ps = slope / 6.0

    # 1 A^2 / ps = 1e-4 cm^2 / s
    D_cm2_s = D_A2_ps * 1.0e-4

    return {
        "slope_A2_ps": float(slope),
        "intercept_A2": float(intercept),
        "r2": float(r2),
        "D_A2_ps": float(D_A2_ps),
        "D_cm2_s": float(D_cm2_s),
    }


def unwrap_positions(frames):
    """
    Unwrap periodic positions using fractional-coordinate
    minimum-image increments.

    This run is NVT, so the simulation cell should remain fixed.
    """
    cells = np.array(
        [np.asarray(frame.cell.array) for frame in frames]
    )

    cell0 = cells[0]
    inv0 = np.linalg.inv(cell0)

    max_cell_delta = float(
        np.max(np.abs(cells - cell0))
    )

    frac = np.array(
        [
            np.asarray(frame.positions) @ inv0
            for frame in frames
        ]
    )

    unwrapped = np.empty_like(frac)
    unwrapped[0] = frac[0]

    for i in range(1, len(frames)):
        delta = frac[i] - frac[i - 1]
        delta -= np.round(delta)
        unwrapped[i] = unwrapped[i - 1] + delta

    cart = unwrapped @ cell0

    return cart, max_cell_delta


def framework_reference(positions, frames):
    symbols = np.array(
        frames[0].get_chemical_symbols()
    )

    framework = symbols != "Na"

    masses = np.asarray(
        frames[0].get_masses(),
        dtype=float,
    )

    fw_mass = masses[framework]
    fw_mass = fw_mass / fw_mass.sum()

    fw_com = np.sum(
        positions[:, framework, :]
        * fw_mass[None, :, None],
        axis=1,
    )

    drift = fw_com - fw_com[0]

    corrected = positions - drift[:, None, :]

    return corrected, symbols, drift


def time_averaged_msd(
    positions,
    atom_mask,
    start_index,
    frame_dt_ps,
    lag_step_frames=5,
):
    """
    Multiple-time-origin tracer MSD over production trajectory.
    """
    prod = positions[start_index:, atom_mask, :]

    n = len(prod)

    # Use at most 80% of production length so long-lag
    # points still contain multiple time origins.
    max_lag = int(0.80 * (n - 1))

    lag_indices = np.arange(
        lag_step_frames,
        max_lag + 1,
        lag_step_frames,
    )

    rows = []

    for lag in lag_indices:
        dr = prod[lag:] - prod[:-lag]

        sq = np.sum(dr * dr, axis=2)

        rows.append(
            {
                "lag_frames": int(lag),
                "lag_ps": float(
                    lag * frame_dt_ps
                ),
                "msd_A2": float(np.mean(sq)),
                "msd_std_over_origins_A2":
                    float(
                        np.std(
                            np.mean(sq, axis=1)
                        )
                    ),
                "n_time_origins":
                    int(len(dr)),
            }
        )

    return pd.DataFrame(rows)


def sampled_min_pair_distances(
    frames,
    time_ps,
    sample_interval_ps=0.20,
):
    dt = time_ps[1] - time_ps[0]

    stride = max(
        1,
        int(
            round(
                sample_interval_ps / dt
            )
        ),
    )

    rows = []

    for i in range(0, len(frames), stride):
        d = frames[i].get_all_distances(
            mic=True
        )

        np.fill_diagonal(d, np.inf)

        rows.append(
            (
                float(time_ps[i]),
                float(np.min(d)),
            )
        )

    return rows


def main():
    if not TRAJ.exists():
        raise FileNotFoundError(TRAJ)

    if not META.exists():
        raise FileNotFoundError(META)

    metadata = json.loads(
        META.read_text()
    )

    timestep_fs = float(
        metadata["timestep_fs"]
    )

    loginterval = int(
        metadata["loginterval"]
    )

    target_T = float(
        metadata["target_temperature_K"]
    )

    frame_dt_ps = (
        timestep_fs
        * loginterval
        / 1000.0
    )

    traj = Trajectory(str(TRAJ))

    frames = [
        traj[i]
        for i in range(len(traj))
    ]

    print("frames:", len(frames))
    print("frame dt:", frame_dt_ps, "ps")

    expected_frames = (
        int(metadata["steps"])
        // loginterval
        + 1
    )

    print(
        "expected frames:",
        expected_frames,
    )

    if len(frames) != expected_frames:
        raise RuntimeError(
            f"Expected {expected_frames} frames, "
            f"found {len(frames)}"
        )

    time_ps = (
        np.arange(len(frames))
        * frame_dt_ps
    )

    positions, cell_change = (
        unwrap_positions(frames)
    )

    (
        positions,
        symbols,
        framework_drift,
    ) = framework_reference(
        positions,
        frames,
    )

    na = symbols == "Na"
    framework = symbols != "Na"
    oxygen = symbols == "O"

    print("Na atoms:", int(na.sum()))
    print(
        "framework atoms:",
        int(framework.sum()),
    )
    print(
        "oxygen atoms:",
        int(oxygen.sum()),
    )

    prod_start = int(
        round(
            EQUIL_PS / frame_dt_ps
        )
    )

    ref = positions[prod_start]

    disp = (
        positions
        - ref[None, :, :]
    )

    na_msd_single = np.mean(
        np.sum(
            disp[:, na, :] ** 2,
            axis=2,
        ),
        axis=1,
    )

    framework_msd_single = np.mean(
        np.sum(
            disp[:, framework, :] ** 2,
            axis=2,
        ),
        axis=1,
    )

    oxygen_msd_single = np.mean(
        np.sum(
            disp[:, oxygen, :] ** 2,
            axis=2,
        ),
        axis=1,
    )

    temperatures = np.array(
        [
            frame.get_temperature()
            for frame in frames
        ],
        dtype=float,
    )

    production = (
        time_ps >= EQUIL_PS
    )

    timeseries = pd.DataFrame(
        {
            "time_ps": time_ps,
            "temperature_K":
                temperatures,
            "production":
                production,
            "Na_MSD_single_origin_A2":
                na_msd_single,
            "framework_MSD_single_origin_A2":
                framework_msd_single,
            "oxygen_MSD_single_origin_A2":
                oxygen_msd_single,
            "framework_drift_A":
                np.linalg.norm(
                    framework_drift,
                    axis=1,
                ),
        }
    )

    timeseries.to_csv(
        OUT_CSV,
        index=False,
    )

    tamsd = time_averaged_msd(
        positions=positions,
        atom_mask=na,
        start_index=prod_start,
        frame_dt_ps=frame_dt_ps,
    )

    tamsd.to_csv(
        OUT_TAMSD,
        index=False,
    )

    # Main diffusion fit:
    # 4-14 ps lag window.
    main_mask = (
        (tamsd["lag_ps"] >= 4.0)
        & (tamsd["lag_ps"] <= 14.0)
    )

    main_fit = linear_fit(
        tamsd.loc[
            main_mask,
            "lag_ps",
        ].to_numpy(),
        tamsd.loc[
            main_mask,
            "msd_A2",
        ].to_numpy(),
    )

    # Sensitivity windows.
    windows = [
        (2.0, 6.0),
        (4.0, 8.0),
        (6.0, 10.0),
        (8.0, 12.0),
        (10.0, 14.0),
    ]

    fit_windows = {}

    for lo, hi in windows:
        m = (
            (tamsd["lag_ps"] >= lo)
            & (tamsd["lag_ps"] <= hi)
        )

        fit_windows[
            f"{lo:g}-{hi:g}_ps"
        ] = linear_fit(
            tamsd.loc[
                m,
                "lag_ps",
            ].to_numpy(),
            tamsd.loc[
                m,
                "msd_A2",
            ].to_numpy(),
        )

    window_D = np.array(
        [
            x["D_cm2_s"]
            for x in fit_windows.values()
            if np.isfinite(
                x["D_cm2_s"]
            )
            and x["D_cm2_s"] > 0
        ]
    )

    if len(window_D) >= 2:
        D_cv = float(
            np.std(window_D)
            / np.mean(window_D)
        )
    else:
        D_cv = np.nan

    pair_rows = (
        sampled_min_pair_distances(
            frames,
            time_ps,
        )
    )

    min_pair_time, min_pair = min(
        pair_rows,
        key=lambda x: x[1],
    )

    prod_temps = temperatures[
        production
    ]

    # Individual Na net displacements over
    # production interval.
    na_net = (
        positions[-1, na, :]
        - positions[
            prod_start,
            na,
            :
        ]
    )

    na_net_r = np.linalg.norm(
        na_net,
        axis=1,
    )

    # Diagnostic sampling label only.
    # This is NOT a physical phase/stability classification.
    reasons = []

    if main_fit["slope_A2_ps"] <= 0:
        reasons.append(
            "nonpositive_MSD_slope"
        )

    if main_fit["r2"] < 0.80:
        reasons.append(
            "MSD_fit_R2_below_0.80"
        )

    if np.isfinite(D_cv) and D_cv > 0.50:
        reasons.append(
            "diffusion_window_CV_above_0.50"
        )

    max_lag_msd = float(
        tamsd["msd_A2"].iloc[-1]
    )

    if max_lag_msd < 1.0:
        reasons.append(
            "low_Na_MSD_over_20ps"
        )

    if reasons:
        sampling_assessment = (
            "REVIEW_" + ";".join(reasons)
        )
    else:
        sampling_assessment = (
            "PRELIMINARY_DIFFUSION_SIGNAL_USABLE"
        )

    summary = {
        "status":
            "ANALYSIS_COMPLETE",

        "candidate_id":
            metadata["candidate_id"],

        "formula":
            metadata["formula"],

        "ordering_id":
            metadata["ordering_id"],

        "trajectory_frames":
            len(frames),

        "expected_frames":
            expected_frames,

        "frame_dt_ps":
            frame_dt_ps,

        "total_time_ps":
            float(time_ps[-1]),

        "equilibration_ps":
            EQUIL_PS,

        "production_ps":
            float(
                time_ps[-1]
                - EQUIL_PS
            ),

        "Na_atom_count":
            int(na.sum()),

        "framework_atom_count":
            int(framework.sum()),

        "temperature_target_K":
            target_T,

        "temperature_production_mean_K":
            float(
                np.mean(prod_temps)
            ),

        "temperature_production_std_K":
            float(
                np.std(prod_temps)
            ),

        "temperature_production_min_K":
            float(
                np.min(prod_temps)
            ),

        "temperature_production_max_K":
            float(
                np.max(prod_temps)
            ),

        "max_cell_component_change_A":
            cell_change,

        "maximum_framework_drift_A":
            float(
                np.max(
                    np.linalg.norm(
                        framework_drift,
                        axis=1,
                    )
                )
            ),

        "Na_single_origin_MSD_final_A2":
            float(
                na_msd_single[-1]
            ),

        "framework_single_origin_MSD_final_A2":
            float(
                framework_msd_single[-1]
            ),

        "oxygen_single_origin_MSD_final_A2":
            float(
                oxygen_msd_single[-1]
            ),

        "Na_time_averaged_MSD_max_lag_A2":
            max_lag_msd,

        "Na_net_displacement_mean_A":
            float(
                np.mean(na_net_r)
            ),

        "Na_net_displacement_median_A":
            float(
                np.median(na_net_r)
            ),

        "Na_net_displacement_max_A":
            float(
                np.max(na_net_r)
            ),

        "Na_fraction_net_displacement_gt_2A":
            float(
                np.mean(
                    na_net_r > 2.0
                )
            ),

        "minimum_sampled_pair_distance_A":
            float(min_pair),

        "minimum_pair_distance_time_ps":
            float(min_pair_time),

        "main_diffusion_fit_window_ps":
            [4.0, 14.0],

        "main_diffusion_fit":
            main_fit,

        "window_sensitivity":
            fit_windows,

        "positive_window_D_CV":
            D_cv,

        "sampling_assessment":
            sampling_assessment,

        "important_interpretation":
            (
                "Diffusivity is a preliminary "
                "CHGNet-MD tracer estimate at 800 K. "
                "Do not interpret as experimental "
                "room-temperature ionic conductivity."
            ),
    }

    OUT_JSON.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    # ---------------------------
    # FIGURE
    # ---------------------------

    fig = plt.figure(
        figsize=(8.2, 10.0)
    )

    ax1 = fig.add_subplot(3, 1, 1)

    ax1.plot(
        time_ps,
        temperatures,
        linewidth=0.8,
    )

    ax1.axvline(
        EQUIL_PS,
        linestyle="--",
        linewidth=1,
    )

    ax1.axhline(
        target_T,
        linestyle=":",
        linewidth=1,
    )

    ax1.set_ylabel(
        "Temperature (K)"
    )

    ax1.set_title(
        "CHGNet-MD pilot: "
        "Ga candidate ORD04"
    )

    ax2 = fig.add_subplot(3, 1, 2)

    ax2.plot(
        time_ps[production],
        na_msd_single[production],
        label="Na",
    )

    ax2.plot(
        time_ps[production],
        framework_msd_single[production],
        label="Framework",
    )

    ax2.plot(
        time_ps[production],
        oxygen_msd_single[production],
        label="O",
    )

    ax2.set_xlabel(
        "Simulation time (ps)"
    )

    ax2.set_ylabel(
        r"Single-origin MSD ($\AA^2$)"
    )

    ax2.legend()

    ax3 = fig.add_subplot(3, 1, 3)

    ax3.plot(
        tamsd["lag_ps"],
        tamsd["msd_A2"],
        label="Na time-averaged MSD",
    )

    fit_x = tamsd.loc[
        main_mask,
        "lag_ps",
    ].to_numpy()

    if len(fit_x):
        fit_y = (
            main_fit["slope_A2_ps"]
            * fit_x
            + main_fit[
                "intercept_A2"
            ]
        )

        ax3.plot(
            fit_x,
            fit_y,
            linestyle="--",
            label=(
                "4-14 ps linear fit; "
                f"R²={main_fit['r2']:.3f}"
            ),
        )

    ax3.set_xlabel(
        "Lag time (ps)"
    )

    ax3.set_ylabel(
        r"Time-averaged Na MSD ($\AA^2$)"
    )

    ax3.legend()

    fig.tight_layout()

    fig.savefig(
        OUT_PNG,
        dpi=300,
    )

    fig.savefig(
        OUT_PDF,
    )

    plt.close(fig)

    print()
    print("=" * 78)
    print("CHGNet-MD PILOT ANALYSIS COMPLETE")
    print("=" * 78)

    print(
        "Production T:",
        f"{summary['temperature_production_mean_K']:.2f}",
        "+/-",
        f"{summary['temperature_production_std_K']:.2f}",
        "K",
    )

    print(
        "Na final MSD:",
        f"{summary['Na_single_origin_MSD_final_A2']:.4f}",
        "A^2",
    )

    print(
        "Framework final MSD:",
        f"{summary['framework_single_origin_MSD_final_A2']:.4f}",
        "A^2",
    )

    print(
        "Na TAMSD max lag:",
        f"{summary['Na_time_averaged_MSD_max_lag_A2']:.4f}",
        "A^2",
    )

    print(
        "D_Na:",
        f"{main_fit['D_cm2_s']:.6e}",
        "cm^2/s",
    )

    print(
        "fit R2:",
        f"{main_fit['r2']:.4f}",
    )

    print(
        "window D CV:",
        f"{D_cv:.4f}",
    )

    print(
        "minimum pair distance:",
        f"{min_pair:.4f}",
        "A",
    )

    print(
        "Na fraction net >2 A:",
        f"{summary['Na_fraction_net_displacement_gt_2A']:.4f}",
    )

    print(
        "assessment:",
        sampling_assessment,
    )

    print()
    print("summary:", OUT_JSON)
    print("timeseries:", OUT_CSV)
    print("TAMSD:", OUT_TAMSD)
    print("figure:", OUT_PNG)
    print("=" * 78)


if __name__ == "__main__":
    main()
