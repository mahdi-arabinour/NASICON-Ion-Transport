#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
CHGNET_DIR = ROOT / "chgnet" / "scripts" / "analysis" / "scripts" / "analysis"

sys.path.insert(
    0,
    str(CHGNET_DIR),
)

import analyze_md_screen_800K as base


PILOT = ROOT / "chgnet" / "md_800K" / "runs" / "pilot" / "ga_ord04_800K"

SCREEN_800 = ROOT / "chgnet" / "md_800K" / "runs" / "campaign"

MULTITEMP = ROOT / "chgnet" / "md_multitemp" / "runs"

FINALISTS = ROOT / "structures" / "finalists_5" / "FINALISTS.csv"

STAGE = ROOT / "chgnet" / "md_multitemp"
OUT = STAGE / "processed"
FIGURES = STAGE / "figures"
METHODS = STAGE / "methods"
PROVENANCE = STAGE / "provenance"
for _path in (OUT, FIGURES, METHODS, PROVENANCE):
    _path.mkdir(parents=True, exist_ok=True)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


TEMPERATURES = (
    600,
    800,
    1000,
)

WINDOWS = [
    (2.0, 6.0),
    (4.0, 8.0),
    (6.0, 10.0),
    (8.0, 12.0),
    (10.0, 14.0),
]

KB_EV_PER_K = 8.617333262145e-5

USABLE = (
    "PRELIMINARY_DIFFUSION_SIGNAL_USABLE"
)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def read_metadata(
    run_dir,
    metadata_name,
):
    path = (
        run_dir
        / metadata_name
    )

    return json.loads(
        path.read_text()
    )


def window_fits(
    tamsd,
):
    results = {}

    for lo, hi in WINDOWS:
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

        fit = base.linear_fit(
            tamsd.loc[
                mask,
                "lag_ps",
            ],
            tamsd.loc[
                mask,
                "msd_A2",
            ],
        )

        results[
            f"{lo:g}-{hi:g}"
        ] = fit

    return results


def arrhenius_fit(
    temperature_K,
    D_cm2_s,
):
    T = np.asarray(
        temperature_K,
        dtype=float,
    )

    D = np.asarray(
        D_cm2_s,
        dtype=float,
    )

    mask = (
        np.isfinite(T)
        & np.isfinite(D)
        & (T > 0)
        & (D > 0)
    )

    T = T[mask]
    D = D[mask]

    if len(T) < 3:
        return {
            "n_points": len(T),
            "slope_K": np.nan,
            "intercept_ln_D": np.nan,
            "r2": np.nan,
            "Ea_eV": np.nan,
            "D0_cm2_s": np.nan,
        }

    x = 1.0 / T
    y = np.log(D)

    slope, intercept = np.polyfit(
        x,
        y,
        1,
    )

    pred = (
        slope * x
        + intercept
    )

    ss_res = np.sum(
        (y - pred) ** 2
    )

    ss_tot = np.sum(
        (
            y
            - np.mean(y)
        )
        ** 2
    )

    r2 = (
        1.0
        - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    Ea_eV = (
        -slope
        * KB_EV_PER_K
    )

    try:
        D0 = float(
            np.exp(intercept)
        )
    except OverflowError:
        D0 = np.inf

    return {
        "n_points":
            int(len(T)),

        "slope_K":
            float(slope),

        "intercept_ln_D":
            float(intercept),

        "r2":
            float(r2),

        "Ea_eV":
            float(Ea_eV),

        "D0_cm2_s":
            D0,
    }


def add_catalog_entry(
    catalog,
    run_dir,
    traj_name,
    metadata_name,
    complete_name,
    source,
):
    complete_path = (
        run_dir
        / complete_name
    )

    traj_path = (
        run_dir
        / traj_name
    )

    metadata_path = (
        run_dir
        / metadata_name
    )

    if not complete_path.exists():
        return

    if not traj_path.exists():
        raise RuntimeError(
            f"Missing trajectory: "
            f"{traj_path}"
        )

    if not metadata_path.exists():
        raise RuntimeError(
            f"Missing metadata: "
            f"{metadata_path}"
        )

    meta = read_metadata(
        run_dir,
        metadata_name,
    )

    protocol = (
        base.read_protocol(meta)
    )

    catalog.append(
        {
            "run_dir":
                run_dir,

            "traj_name":
                traj_name,

            "metadata_name":
                metadata_name,

            "complete_name":
                complete_name,

            "source":
                source,

            "candidate_id":
                meta[
                    "candidate_id"
                ],

            "formula":
                meta[
                    "formula"
                ],

            "ordering_id":
                meta[
                    "ordering_id"
                ],

            "temperature_K":
                int(
                    round(
                        protocol[
                            "target_T"
                        ]
                    )
                ),
        }
    )


def build_catalog():
    catalog = []

    add_catalog_entry(
        catalog,
        PILOT,
        "md_800K.traj",
        "md_metadata.json",
        "PILOT_COMPLETE.json",
        "pilot_800K",
    )

    if not SCREEN_800.exists():
        raise RuntimeError(
            f"Missing {SCREEN_800}"
        )

    for run_dir in sorted(
        SCREEN_800.iterdir()
    ):
        if not run_dir.is_dir():
            continue

        add_catalog_entry(
            catalog,
            run_dir,
            "md.traj",
            "metadata.json",
            "COMPLETE.json",
            "screen_800K",
        )

    if not MULTITEMP.exists():
        raise RuntimeError(
            f"Missing {MULTITEMP}"
        )

    for run_dir in sorted(
        MULTITEMP.iterdir()
    ):
        if not run_dir.is_dir():
            continue

        add_catalog_entry(
            catalog,
            run_dir,
            "md.traj",
            "metadata.json",
            "COMPLETE.json",
            "finalists_multitemp",
        )

    return catalog


def main():
    if not FINALISTS.exists():
        raise RuntimeError(
            "Missing finalist-selection file: "
            f"{FINALISTS}"
        )

    finalists = pd.read_csv(
        FINALISTS
    )

    required = {
        "finalist_label",
        "candidate_id",
        "formula",
        "ordering_id",
    }

    missing = (
        required
        - set(finalists.columns)
    )

    if missing:
        raise RuntimeError(
            "FINALISTS.csv missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    if len(finalists) != 5:
        raise RuntimeError(
            "Expected exactly 5 finalists; "
            f"found {len(finalists)}"
        )

    if (
        finalists[
            "candidate_id"
        ].nunique()
        != 5
    ):
        raise RuntimeError(
            "Expected 5 unique finalist "
            "candidate IDs"
        )

    label_map = dict(
        zip(
            finalists[
                "candidate_id"
            ],
            finalists[
                "finalist_label"
            ],
        )
    )

    ordering_map = dict(
        zip(
            finalists[
                "candidate_id"
            ],
            finalists[
                "ordering_id"
            ],
        )
    )

    candidate_ids = set(
        finalists[
            "candidate_id"
        ]
    )

    catalog = build_catalog()

    selected = [
        x
        for x in catalog
        if (
            x["candidate_id"]
            in candidate_ids
            and x["temperature_K"]
            in TEMPERATURES
        )
    ]

    keys = [
        (
            x["candidate_id"],
            x["temperature_K"],
        )
        for x in selected
    ]

    if len(keys) != len(set(keys)):
        duplicates = pd.Series(
            keys
        ).value_counts()

        duplicates = duplicates[
            duplicates > 1
        ]

        raise RuntimeError(
            "Duplicate candidate-temperature "
            "runs detected:\n"
            f"{duplicates}"
        )

    if len(selected) != 15:
        raise RuntimeError(
            "Expected exactly 15 finalist "
            "temperature datasets; "
            f"found {len(selected)}"
        )

    for candidate_id in sorted(
        candidate_ids
    ):
        temps = sorted(
            x["temperature_K"]
            for x in selected
            if (
                x["candidate_id"]
                == candidate_id
            )
        )

        if temps != [
            600,
            800,
            1000,
        ]:
            raise RuntimeError(
                f"{candidate_id}: "
                f"temperature set = {temps}"
            )

    for x in selected:
        expected_ordering = (
            ordering_map[
                x["candidate_id"]
            ]
        )

        if (
            x["ordering_id"]
            != expected_ordering
        ):
            raise RuntimeError(
                f"{x['candidate_id']} "
                f"{x['temperature_K']} K: "
                f"ordering mismatch: "
                f"{x['ordering_id']} "
                f"!= {expected_ordering}"
            )

    order_rank = {
        label:
            i
        for i, label in enumerate(
            finalists[
                "finalist_label"
            ].tolist()
        )
    }

    selected.sort(
        key=lambda x: (
            order_rank[
                label_map[
                    x["candidate_id"]
                ]
            ],
            x["temperature_K"],
        )
    )

    print(
        "======================================"
    )
    print(
        "MULTI-TEMPERATURE CHGNet-MD ANALYSIS"
    )
    print(
        "======================================"
    )
    print(
        "Validated run matrix: "
        "5 finalists x 3 temperatures "
        "= 15 datasets"
    )
    print()

    summaries = []
    curves = {}
    all_window_fits = {}

    input_hash_rows = []

    for i, x in enumerate(
        selected,
        start=1,
    ):
        run_dir = x[
            "run_dir"
        ]

        traj_name = x[
            "traj_name"
        ]

        metadata_name = x[
            "metadata_name"
        ]

        label = label_map[
            x["candidate_id"]
        ]

        T = x[
            "temperature_K"
        ]

        print(
            f"[{i}/15] "
            f"{label} | "
            f"{x['candidate_id']} | "
            f"{T} K"
        )

        old_800_D = None

        old_summary_path = (
            run_dir
            / "analysis"
            / "summary.json"
        )

        if (
            T == 800
            and old_summary_path.exists()
        ):
            old_summary = json.loads(
                old_summary_path.read_text()
            )

            old_800_D = (
                old_summary.get(
                    "D_Na_800K_cm2_s"
                )
            )

        summary, tamsd = (
            base.analyze_one(
                run_dir,
                traj_name,
                metadata_name,
            )
        )

        D = summary.pop(
            "D_Na_800K_cm2_s"
        )

        summary[
            "D_Na_cm2_s"
        ] = D

        summary[
            "finalist_label"
        ] = label

        summary[
            "run_source"
        ] = x["source"]

        summary[
            "run_directory"
        ] = str(
            run_dir.relative_to(
                ROOT
            )
        )

        metadata_path = (
            run_dir
            / metadata_name
        )

        summary[
            "metadata_sha256"
        ] = sha256(
            metadata_path
        )

        if (
            old_800_D is not None
            and not np.isclose(
                float(old_800_D),
                float(D),
                rtol=1.0e-12,
                atol=0.0,
            )
        ):
            raise RuntimeError(
                f"{x['candidate_id']}: "
                "800 K reanalysis changed "
                f"D from {old_800_D} "
                f"to {D}"
            )

        wf = window_fits(
            tamsd
        )

        all_window_fits[
            (
                x["candidate_id"],
                T,
            )
        ] = wf

        (
            run_dir
            / "analysis"
            / "diffusion_window_fits_multitemp.json"
        ).write_text(
            json.dumps(
                wf,
                indent=2,
            )
        )

        summaries.append(
            summary
        )

        curves[
            (
                label,
                T,
            )
        ] = tamsd

        input_hash_rows.append(
            {
                "finalist_label":
                    label,

                "candidate_id":
                    x[
                        "candidate_id"
                    ],

                "temperature_K":
                    T,

                "trajectory":
                    str(
                        (
                            run_dir
                            / traj_name
                        ).relative_to(
                            ROOT
                        )
                    ),

                "trajectory_sha256":
                    sha256(
                        run_dir
                        / traj_name
                    ),

                "metadata":
                    str(
                        metadata_path.relative_to(
                            ROOT
                        )
                    ),

                "metadata_sha256":
                    sha256(
                        metadata_path
                    ),
            }
        )

        print(
            "    D = "
            f"{D:.4e} cm^2/s"
            " | R2 = "
            f"{summary['D_fit_R2']:.4f}"
            " | CV = "
            f"{summary['D_window_CV']:.3f}"
            " | TAMSD = "
            f"{summary['Na_TAMSD_max_lag_A2']:.3f} A^2"
            " | "
            f"{summary['sampling_assessment']}"
        )

    df = pd.DataFrame(
        summaries
    )

    df["temperature_K"] = (
        df[
            "temperature_K"
        ]
        .round()
        .astype(int)
    )

    cols_first = [
        "finalist_label",
        "candidate_id",
        "formula",
        "ordering_id",
        "temperature_K",
        "D_Na_cm2_s",
        "D_fit_R2",
        "D_window_CV",
        "Na_TAMSD_max_lag_A2",
        "Na_final_MSD_A2",
        "framework_final_MSD_A2",
        "production_temperature_mean_K",
        "production_temperature_std_K",
        "minimum_sampled_pair_distance_A",
        "minimum_pair_species",
        "sampling_assessment",
        "run_source",
        "run_directory",
    ]

    rest = [
        c
        for c in df.columns
        if c not in cols_first
    ]

    df = df[
        cols_first
        + rest
    ]

    df["_label_order"] = (
        df[
            "finalist_label"
        ].map(order_rank)
    )

    df = (
        df.sort_values(
            [
                "_label_order",
                "temperature_K",
            ]
        )
        .drop(
            columns=[
                "_label_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    summary_csv = (
        OUT
        / "md_finalists_15_summary.csv"
    )

    df.to_csv(
        summary_csv,
        index=False,
    )

    pd.DataFrame(
        input_hash_rows
    ).to_csv(
        PROVENANCE / "INPUT_SHA256SUMS.csv",
        index=False,
    )

    # -------------------------
    # Diffusion matrix
    # -------------------------

    matrix = (
        df.pivot(
            index=[
                "finalist_label",
                "candidate_id",
                "formula",
                "ordering_id",
            ],
            columns="temperature_K",
            values="D_Na_cm2_s",
        )
        .reset_index()
    )

    matrix.columns.name = None

    matrix = matrix.rename(
        columns={
            600:
                "D_600K_cm2_s",

            800:
                "D_800K_cm2_s",

            1000:
                "D_1000K_cm2_s",
        }
    )

    matrix.to_csv(
        OUT
        / "md_finalists_diffusion_matrix.csv",
        index=False,
    )

    # -------------------------
    # Arrhenius analysis
    # -------------------------

    arr_rows = []

    for _, frow in finalists.iterrows():
        candidate_id = (
            frow[
                "candidate_id"
            ]
        )

        label = (
            frow[
                "finalist_label"
            ]
        )

        g = (
            df[
                df[
                    "candidate_id"
                ]
                == candidate_id
            ]
            .sort_values(
                "temperature_K"
            )
            .reset_index(
                drop=True
            )
        )

        if len(g) != 3:
            raise RuntimeError(
                f"{candidate_id}: "
                "expected 3 temperature rows"
            )

        target_T = (
            g[
                "temperature_K"
            ]
            .to_numpy(
                dtype=float
            )
        )

        mean_T = (
            g[
                "production_temperature_mean_K"
            ]
            .to_numpy(
                dtype=float
            )
        )

        D_main = (
            g[
                "D_Na_cm2_s"
            ]
            .to_numpy(
                dtype=float
            )
        )

        main_fit = arrhenius_fit(
            mean_T,
            D_main,
        )

        all_three_usable = bool(
            np.all(
                g[
                    "sampling_assessment"
                ]
                == USABLE
            )
        )

        window_Ea = {}

        for lo, hi in WINDOWS:
            window_name = (
                f"{lo:g}-{hi:g}"
            )

            D_window = []

            valid = True

            for _, row in g.iterrows():
                key = (
                    candidate_id,
                    int(
                        row[
                            "temperature_K"
                        ]
                    ),
                )

                fit = (
                    all_window_fits[
                        key
                    ][
                        window_name
                    ]
                )

                d = fit[
                    "D_cm2_s"
                ]

                if (
                    not np.isfinite(d)
                    or d <= 0
                ):
                    valid = False

                D_window.append(
                    d
                )

            if valid:
                fit = arrhenius_fit(
                    mean_T,
                    D_window,
                )

                window_Ea[
                    window_name
                ] = fit[
                    "Ea_eV"
                ]
            else:
                window_Ea[
                    window_name
                ] = np.nan

        positive_window_Ea = np.array(
            [
                v
                for v in
                window_Ea.values()
                if (
                    np.isfinite(v)
                    and v > 0
                )
            ],
            dtype=float,
        )

        if (
            len(
                positive_window_Ea
            )
            >= 2
        ):
            Ea_min = float(
                np.min(
                    positive_window_Ea
                )
            )

            Ea_max = float(
                np.max(
                    positive_window_Ea
                )
            )

            Ea_cv = float(
                np.std(
                    positive_window_Ea
                )
                / np.mean(
                    positive_window_Ea
                )
            )
        else:
            Ea_min = np.nan
            Ea_max = np.nan
            Ea_cv = np.nan

        reasons = []

        if not all_three_usable:
            reasons.append(
                "TEMPERATURE_POINT_REVIEW"
            )

        if (
            not np.isfinite(
                main_fit[
                    "Ea_eV"
                ]
            )
        ):
            reasons.append(
                "INVALID_EA"
            )
        elif (
            main_fit[
                "Ea_eV"
            ]
            <= 0
        ):
            reasons.append(
                "NONPOSITIVE_EA"
            )

        if (
            not np.isfinite(
                main_fit[
                    "r2"
                ]
            )
        ):
            reasons.append(
                "INVALID_ARRHENIUS_R2"
            )
        elif (
            main_fit[
                "r2"
            ]
            < 0.90
        ):
            reasons.append(
                "ARRHENIUS_R2_LT_0.90"
            )

        if reasons:
            arr_assessment = (
                "REVIEW_"
                + ";".join(
                    reasons
                )
            )

            Ea_reportable = np.nan
        else:
            arr_assessment = (
                "APPARENT_EA_USABLE"
            )

            Ea_reportable = (
                main_fit[
                    "Ea_eV"
                ]
            )

        row_by_T = {
            int(
                row[
                    "temperature_K"
                ]
            ):
                row
            for _, row in
            g.iterrows()
        }

        arr_rows.append(
            {
                "finalist_label":
                    label,

                "candidate_id":
                    candidate_id,

                "formula":
                    frow[
                        "formula"
                    ],

                "ordering_id":
                    frow[
                        "ordering_id"
                    ],

                "D_600K_cm2_s":
                    float(
                        row_by_T[
                            600
                        ][
                            "D_Na_cm2_s"
                        ]
                    ),

                "D_800K_cm2_s":
                    float(
                        row_by_T[
                            800
                        ][
                            "D_Na_cm2_s"
                        ]
                    ),

                "D_1000K_cm2_s":
                    float(
                        row_by_T[
                            1000
                        ][
                            "D_Na_cm2_s"
                        ]
                    ),

                "assessment_600K":
                    row_by_T[
                        600
                    ][
                        "sampling_assessment"
                    ],

                "assessment_800K":
                    row_by_T[
                        800
                    ][
                        "sampling_assessment"
                    ],

                "assessment_1000K":
                    row_by_T[
                        1000
                    ][
                        "sampling_assessment"
                    ],

                "mean_T_600K":
                    float(
                        row_by_T[
                            600
                        ][
                            "production_temperature_mean_K"
                        ]
                    ),

                "mean_T_800K":
                    float(
                        row_by_T[
                            800
                        ][
                            "production_temperature_mean_K"
                        ]
                    ),

                "mean_T_1000K":
                    float(
                        row_by_T[
                            1000
                        ][
                            "production_temperature_mean_K"
                        ]
                    ),

                "arrhenius_n_points":
                    main_fit[
                        "n_points"
                    ],

                "Ea_fit_eV":
                    main_fit[
                        "Ea_eV"
                    ],

                "Ea_reportable_eV":
                    Ea_reportable,

                "arrhenius_R2":
                    main_fit[
                        "r2"
                    ],

                "D0_cm2_s":
                    main_fit[
                        "D0_cm2_s"
                    ],

                "Ea_window_min_eV":
                    Ea_min,

                "Ea_window_max_eV":
                    Ea_max,

                "Ea_window_CV":
                    Ea_cv,

                "Ea_window_values_eV":
                    json.dumps(
                        window_Ea,
                        sort_keys=True,
                    ),

                "arrhenius_assessment":
                    arr_assessment,
            }
        )

    arr = pd.DataFrame(
        arr_rows
    )

    arr["_label_order"] = (
        arr[
            "finalist_label"
        ].map(order_rank)
    )

    arr = (
        arr.sort_values(
            "_label_order"
        )
        .drop(
            columns=[
                "_label_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    arr_csv = (
        OUT
        / "arrhenius_finalists_summary.csv"
    )

    arr.to_csv(
        arr_csv,
        index=False,
    )

    # -------------------------
    # Publication figure
    # -------------------------

    fig = plt.figure(
        figsize=(12.5, 9.5)
    )

    ax1 = fig.add_subplot(
        2,
        2,
        1,
    )

    for _, frow in finalists.iterrows():
        label = frow[
            "finalist_label"
        ]

        candidate_id = (
            frow[
                "candidate_id"
            ]
        )

        g = (
            df[
                df[
                    "candidate_id"
                ]
                == candidate_id
            ]
            .sort_values(
                "temperature_K"
            )
        )

        ax1.plot(
            g[
                "temperature_K"
            ],
            g[
                "D_Na_cm2_s"
            ],
            marker="o",
            label=label,
        )

    ax1.set_yscale(
        "log"
    )

    ax1.set_xlabel(
        "Temperature (K)"
    )

    ax1.set_ylabel(
        r"$D_{\mathrm{Na}}$ "
        r"(cm$^2$ s$^{-1}$)"
    )

    ax1.set_title(
        "(a) Temperature-dependent "
        "Na tracer diffusion"
    )

    ax1.legend(
        frameon=False,
        fontsize=8,
    )

    ax2 = fig.add_subplot(
        2,
        2,
        2,
    )

    for _, frow in finalists.iterrows():
        label = frow[
            "finalist_label"
        ]

        candidate_id = (
            frow[
                "candidate_id"
            ]
        )

        g = (
            df[
                df[
                    "candidate_id"
                ]
                == candidate_id
            ]
            .sort_values(
                "production_temperature_mean_K"
            )
        )

        T = (
            g[
                "production_temperature_mean_K"
            ]
            .to_numpy(
                dtype=float
            )
        )

        D = (
            g[
                "D_Na_cm2_s"
            ]
            .to_numpy(
                dtype=float
            )
        )

        x = 1000.0 / T
        y = np.log(D)

        line = ax2.plot(
            x,
            y,
            marker="o",
            linestyle="none",
            label=label,
        )[0]

        fit = arrhenius_fit(
            T,
            D,
        )

        if np.isfinite(
            fit["slope_K"]
        ):
            xx = np.linspace(
                np.min(x),
                np.max(x),
                100,
            )

            yy = (
                fit[
                    "intercept_ln_D"
                ]
                + fit[
                    "slope_K"
                ]
                * (
                    xx
                    / 1000.0
                )
            )

            ax2.plot(
                xx,
                yy,
                linewidth=1.0,
                color=line.get_color(),
            )

    ax2.set_xlabel(
        r"$1000/T$ (K$^{-1}$)"
    )

    ax2.set_ylabel(
        r"$\ln D_{\mathrm{Na}}$"
    )

    ax2.set_title(
        "(b) Three-temperature "
        "Arrhenius representation"
    )

    ax2.legend(
        frameon=False,
        fontsize=8,
    )

    ax3 = fig.add_subplot(
        2,
        2,
        3,
    )

    x = np.arange(
        len(arr)
    )

    Ea = (
        arr[
            "Ea_fit_eV"
        ]
        .to_numpy(
            dtype=float
        )
    )

    Ea_lo = (
        arr[
            "Ea_window_min_eV"
        ]
        .to_numpy(
            dtype=float
        )
    )

    Ea_hi = (
        arr[
            "Ea_window_max_eV"
        ]
        .to_numpy(
            dtype=float
        )
    )

    low_err = np.where(
        np.isfinite(Ea_lo),
        np.maximum(
            Ea - Ea_lo,
            0,
        ),
        0,
    )

    high_err = np.where(
        np.isfinite(Ea_hi),
        np.maximum(
            Ea_hi - Ea,
            0,
        ),
        0,
    )

    ax3.errorbar(
        x,
        Ea,
        yerr=np.vstack(
            (
                low_err,
                high_err,
            )
        ),
        fmt="o",
        capsize=3,
    )

    ax3.set_xticks(
        x
    )

    ax3.set_xticklabels(
        arr[
            "finalist_label"
        ]
    )

    ax3.set_ylabel(
        "Apparent activation "
        "energy (eV)"
    )

    ax3.set_title(
        "(c) Apparent activation "
        "energy and fit-window sensitivity"
    )

    ax4 = fig.add_subplot(
        2,
        2,
        4,
    )

    for _, frow in finalists.iterrows():
        label = frow[
            "finalist_label"
        ]

        candidate_id = (
            frow[
                "candidate_id"
            ]
        )

        g = (
            df[
                df[
                    "candidate_id"
                ]
                == candidate_id
            ]
            .sort_values(
                "temperature_K"
            )
        )

        ax4.plot(
            g[
                "temperature_K"
            ],
            g[
                "framework_final_MSD_A2"
            ],
            marker="o",
            label=label,
        )

    ax4.set_xlabel(
        "Temperature (K)"
    )

    ax4.set_ylabel(
        r"Framework final MSD "
        r"($\AA^2$)"
    )

    ax4.set_title(
        "(d) Framework-motion "
        "diagnostic"
    )

    ax4.legend(
        frameon=False,
        fontsize=8,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "Fig_MD_finalists_multitemp.png",
        dpi=300,
    )

    fig.savefig(
        FIGURES / "Fig_MD_finalists_multitemp.pdf",
    )

    try:
        fig.savefig(
            FIGURES / "Fig_MD_finalists_multitemp.tiff",
            dpi=600,
            pil_kwargs={
                "compression":
                    "tiff_lzw"
            },
        )
    except Exception:
        fig.savefig(
            FIGURES / "Fig_MD_finalists_multitemp.tiff",
            dpi=300,
        )

    plt.close(fig)

    # -------------------------
    # Methods text
    # -------------------------

    n_temp_usable = int(
        (
            df[
                "sampling_assessment"
            ]
            == USABLE
        ).sum()
    )

    n_ea_usable = int(
        (
            arr[
                "arrhenius_assessment"
            ]
            == "APPARENT_EA_USABLE"
        ).sum()
    )

    methods = f"""# CHGNet-MD multi-temperature finalist protocol

Five finalists were characterized at 600, 800, and 1000 K.
The previously completed 800 K trajectories were reused without
rerunning them, while new 600 and 1000 K trajectories were generated
using the same frozen CHGNet-MD protocol.

All trajectories used the CHGNet 0.3.0 scientific checkpoint, an
NVT ensemble with a Berendsen thermostat, a 2 fs integration time
step, 5 ps equilibration, and 20 ps production, for a total of 25 ps
(12,500 steps). Configurations were stored every 10 steps (0.02 ps).

Periodic trajectories were unwrapped before analysis. Na-ion
displacements were referenced to the mass-weighted center of mass
of the non-Na framework to remove rigid translational drift.
Na tracer diffusivity was estimated from the three-dimensional
Einstein relation MSD = 6Dt using a multiple-time-origin Na MSD.

The frozen primary diffusion fit used lag times from 4 to 14 ps.
Fits over 2-6, 4-8, 6-10, 8-12, and 10-14 ps were retained as
fit-window sensitivity diagnostics.

The same pre-existing diffusion-sampling quality rules used for
the 800 K screen were retained without modification. A temperature
point was marked for review for a nonpositive diffusion slope,
primary-fit R2 below 0.80, diffusion-window coefficient of variation
above 0.50, or maximum-lag Na time-averaged MSD below 1.0 A^2.

For temperature-dependent analysis, ln(D) was fitted against 1/T
using the measured mean production temperature of each trajectory.
Because only three temperatures were sampled, resulting activation
energies are described as apparent CHGNet-MD activation energies,
not definitive experimental activation energies. An apparent
activation energy was designated reportable only when all three
temperature-specific diffusion estimates passed the frozen sampling
quality criteria, the fitted activation energy was positive, and
the three-point Arrhenius fit had R2 >= 0.90. Fit-window-derived
activation energies were retained as a sensitivity diagnostic.

CHGNet-MD diffusivities are interpreted as comparative finite-
temperature machine-learned interatomic-potential transport metrics
and not as direct experimental room-temperature ionic conductivities.

Temperature-specific usable datasets: {n_temp_usable}/15.
Apparent activation energies passing the reporting gate:
{n_ea_usable}/5.
"""

    (
        METHODS / "MD_MULTITEMP_METHODS.md"
    ).write_text(
        methods
    )

    # -------------------------
    # Results text
    # -------------------------

    result_lines = [
        "# CHGNet-MD multi-temperature finalist results",
        "",
        (
            f"{n_temp_usable} of 15 temperature-specific "
            "finalist trajectories passed the frozen "
            "diffusion-sampling quality criteria."
        ),
        (
            f"{n_ea_usable} of 5 finalists passed the "
            "pre-specified apparent-activation-energy "
            "reporting gate."
        ),
        "",
        "| Finalist | D600 (cm2/s) | D800 (cm2/s) | "
        "D1000 (cm2/s) | Ea fit (eV) | Arrhenius R2 | Assessment |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for _, row in arr.iterrows():
        result_lines.append(
            "| "
            f"{row['finalist_label']} | "
            f"{row['D_600K_cm2_s']:.4e} | "
            f"{row['D_800K_cm2_s']:.4e} | "
            f"{row['D_1000K_cm2_s']:.4e} | "
            f"{row['Ea_fit_eV']:.4f} | "
            f"{row['arrhenius_R2']:.4f} | "
            f"{row['arrhenius_assessment']} |"
        )

    result_lines.extend(
        [
            "",
            (
                "Activation-energy values are screening-level "
                "CHGNet-MD estimates based on three temperatures "
                "and should be interpreted together with the "
                "temperature-specific sampling assessments and "
                "fit-window sensitivity."
            ),
            "",
        ]
    )

    (
        OUT
        / "MD_MULTITEMP_RESULTS.md"
    ).write_text(
        "\n".join(
            result_lines
        )
    )

    # -------------------------
    # Output hashes
    # -------------------------

    output_files = sorted(
        [
            p
            for p in OUT.iterdir()
            if (
                p.is_file()
                and p.name
                != "SHA256SUMS.txt"
            )
        ]
    )

    hash_lines = []

    for path in output_files:
        hash_lines.append(
            f"{sha256(path)}  "
            f"{path.name}"
        )

    (
        PROVENANCE / "SHA256SUMS.txt"
    ).write_text(
        "\n".join(
            hash_lines
        )
        + "\n"
    )

    print()
    print(
        "======================================"
    )
    print(
        "ANALYSIS COMPLETE"
    )
    print(
        "======================================"
    )
    print(
        f"Temperature-specific usable: "
        f"{n_temp_usable}/15"
    )
    print(
        f"Apparent Ea usable: "
        f"{n_ea_usable}/5"
    )
    print()
    print(
        arr[
            [
                "finalist_label",
                "D_600K_cm2_s",
                "D_800K_cm2_s",
                "D_1000K_cm2_s",
                "Ea_fit_eV",
                "arrhenius_R2",
                "Ea_window_CV",
                "arrhenius_assessment",
            ]
        ].to_string(
            index=False
        )
    )
    print()
    print(
        "Outputs:"
    )
    print(
        OUT
    )


if __name__ == "__main__":
    main()
