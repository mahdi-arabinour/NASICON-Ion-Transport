from pathlib import Path
import csv
import hashlib
import itertools
import math
import sys

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(sys.argv[1])
cifdir = Path(sys.argv[2])
fig5_csv = Path(sys.argv[3])
outdir = Path(sys.argv[4])

records = {
    "F1": {
        "cif": cifdir / "F1_QE_final_authoritative.cif",
        "modifier": "In",
    },
    "F2": {
        "cif": cifdir / "F2_QE_final_authoritative.cif",
        "modifier": "Ga",
    },
    "F3": {
        "cif": cifdir / "F3_QE_final_authoritative.cif",
        "modifier": "Ca",
    },
    "F5": {
        "cif": cifdir / "F5_QE_final_authoritative.cif",
        "modifier": "Zn",
    },
}

expected = ["F1", "F2", "F3", "F5"]

translations = np.array(
    list(
        itertools.product(
            [-1, 0, 1],
            repeat=3,
        )
    ),
    dtype=float,
)


def parse_cif(path):
    lines = path.read_text().splitlines()

    fields = {
        "_cell_length_a": None,
        "_cell_length_b": None,
        "_cell_length_c": None,
        "_cell_angle_alpha": None,
        "_cell_angle_beta": None,
        "_cell_angle_gamma": None,
    }

    for line in lines:
        p = line.split()

        if p and p[0] in fields:
            fields[p[0]] = float(p[1])

    if any(
        value is None
        for value in fields.values()
    ):
        raise RuntimeError(
            f"Incomplete cell: {path}"
        )

    a = fields["_cell_length_a"]
    b = fields["_cell_length_b"]
    c = fields["_cell_length_c"]

    alpha = math.radians(
        fields["_cell_angle_alpha"]
    )
    beta = math.radians(
        fields["_cell_angle_beta"]
    )
    gamma = math.radians(
        fields["_cell_angle_gamma"]
    )

    va = np.array([
        a, 0.0, 0.0
    ])

    vb = np.array([
        b * math.cos(gamma),
        b * math.sin(gamma),
        0.0,
    ])

    cx = c * math.cos(beta)

    cy = (
        c
        * (
            math.cos(alpha)
            - math.cos(beta)
            * math.cos(gamma)
        )
        / math.sin(gamma)
    )

    cz = math.sqrt(
        max(
            0.0,
            c*c - cx*cx - cy*cy,
        )
    )

    lattice = np.vstack([
        va,
        vb,
        np.array([cx, cy, cz]),
    ])

    start = None

    for i, line in enumerate(lines):
        if (
            line.strip()
            == "_atom_site_occupancy"
        ):
            start = i + 1
            break

    if start is None:
        raise RuntimeError(
            f"Atom table not found: {path}"
        )

    species = []
    labels = []
    frac = []

    for line in lines[start:]:
        p = line.split()

        if len(p) < 7:
            continue

        try:
            xyz = np.array([
                float(p[3]),
                float(p[4]),
                float(p[5]),
            ])
        except ValueError:
            continue

        species.append(p[0])
        labels.append(p[1])
        frac.append(xyz)

    return (
        lattice,
        species,
        labels,
        np.array(frac, dtype=float),
    )


def shortest_vector(df, lattice):
    trial_frac = (
        df[None, :]
        + translations
    )

    trial_cart = (
        trial_frac @ lattice
    )

    norm2 = np.sum(
        trial_cart * trial_cart,
        axis=1,
    )

    return trial_cart[
        int(np.argmin(norm2))
    ]


def nearest_neighbors(
    center,
    targets,
    frac,
    lattice,
    n,
):
    rows = []

    for j in targets:
        if j == center:
            continue

        vec = shortest_vector(
            frac[j] - frac[center],
            lattice,
        )

        rows.append(
            (
                float(
                    np.linalg.norm(vec)
                ),
                j,
                vec,
            )
        )

    rows.sort(
        key=lambda x: x[0]
    )

    return rows[:n]


def baur_index(d):
    d = np.asarray(
        d,
        dtype=float,
    )

    mean = float(
        np.mean(d)
    )

    return float(
        np.mean(
            np.abs(d - mean)
            / mean
        )
    )


def hull_volume(vectors):
    try:
        return float(
            ConvexHull(
                np.asarray(
                    vectors,
                    dtype=float,
                )
            ).volume
        )
    except QhullError:
        return float("nan")


summary = []
modifier_rows = []
na_rows = []


for finalist in expected:
    rec = records[finalist]

    (
        lattice,
        species,
        labels,
        frac,
    ) = parse_cif(
        rec["cif"]
    )

    oxygen = [
        i
        for i, s in enumerate(species)
        if s == "O"
    ]

    sodium = [
        i
        for i, s in enumerate(species)
        if s == "Na"
    ]

    modifiers = [
        i
        for i, s in enumerate(species)
        if s == rec["modifier"]
    ]

    volume = abs(
        float(
            np.linalg.det(lattice)
        )
    )

    n_O12 = (
        len(oxygen)
        / 12.0
    )

    volume_per_O12 = (
        volume / n_O12
    )

    # --------------------------------------------------------
    # Modifier local descriptors
    # --------------------------------------------------------

    mod_mean6 = []
    mod_min6 = []
    mod_max6 = []
    mod_baur = []
    mod_variance = []
    mod_hull = []
    mod_count_265 = []
    mod_seventh_O = []
    mod_nearest_Na = []

    for mi in modifiers:
        shell7 = nearest_neighbors(
            mi,
            oxygen,
            frac,
            lattice,
            n=7,
        )

        if len(shell7) != 7:
            raise RuntimeError(
                f"{finalist}: incomplete modifier O shell"
            )

        d7 = np.array([
            x[0]
            for x in shell7
        ])

        d6 = d7[:6]

        vec6 = np.array([
            x[2]
            for x in shell7[:6]
        ])

        mean6 = float(
            np.mean(d6)
        )

        nearest_na = nearest_neighbors(
            mi,
            sodium,
            frac,
            lattice,
            n=1,
        )

        if len(nearest_na) != 1:
            raise RuntimeError(
                f"{finalist}: modifier has no Na neighbor"
            )

        row = {
            "finalist":
                finalist,
            "modifier":
                rec["modifier"],
            "modifier_atom_label":
                labels[mi],

            "mean_nearest6_O_A":
                mean6,
            "min_nearest6_O_A":
                float(np.min(d6)),
            "max_nearest6_O_A":
                float(np.max(d6)),

            "Baur_index":
                baur_index(d6),

            "bond_length_variance_A2":
                float(
                    np.mean(
                        (
                            d6
                            - mean6
                        ) ** 2
                    )
                ),

            "O6_hull_A3":
                hull_volume(vec6),

            "O_count_within_2p65A":
                int(
                    np.sum(
                        d7 <= 2.65
                    )
                ),

            "seventh_O_distance_A":
                float(d7[6]),

            "nearest_Na_distance_A":
                float(
                    nearest_na[0][0]
                ),
        }

        modifier_rows.append(row)

        mod_mean6.append(
            row["mean_nearest6_O_A"]
        )
        mod_min6.append(
            row["min_nearest6_O_A"]
        )
        mod_max6.append(
            row["max_nearest6_O_A"]
        )
        mod_baur.append(
            row["Baur_index"]
        )
        mod_variance.append(
            row["bond_length_variance_A2"]
        )
        mod_hull.append(
            row["O6_hull_A3"]
        )
        mod_count_265.append(
            row["O_count_within_2p65A"]
        )
        mod_seventh_O.append(
            row["seventh_O_distance_A"]
        )
        mod_nearest_Na.append(
            row["nearest_Na_distance_A"]
        )


    # --------------------------------------------------------
    # Na descriptors
    #
    # IMPORTANT:
    # Retained SI method defines the cage hull from the
    # EIGHT nearest oxygen atoms.
    # --------------------------------------------------------

    na_nearest_O = []
    na_mean8_O = []
    na_cage8 = []
    na_nearest_Na = []

    for ni in sodium:
        shell8 = nearest_neighbors(
            ni,
            oxygen,
            frac,
            lattice,
            n=8,
        )

        if len(shell8) != 8:
            raise RuntimeError(
                f"{finalist}: incomplete Na O8 shell"
            )

        d8 = np.array([
            x[0]
            for x in shell8
        ])

        vec8 = np.array([
            x[2]
            for x in shell8
        ])

        nna = nearest_neighbors(
            ni,
            sodium,
            frac,
            lattice,
            n=1,
        )

        if len(nna) != 1:
            raise RuntimeError(
                f"{finalist}: no Na neighbor"
            )

        cage8 = hull_volume(
            vec8
        )

        row = {
            "finalist":
                finalist,
            "Na_atom_label":
                labels[ni],

            "nearest_O_A":
                float(d8[0]),

            "mean_nearest8_O_A":
                float(
                    np.mean(d8)
                ),

            "O8_cage_hull_A3":
                cage8,

            "nearest_other_Na_A":
                float(
                    nna[0][0]
                ),
        }

        na_rows.append(row)

        na_nearest_O.append(
            row["nearest_O_A"]
        )
        na_mean8_O.append(
            row["mean_nearest8_O_A"]
        )
        na_cage8.append(
            row["O8_cage_hull_A3"]
        )
        na_nearest_Na.append(
            row["nearest_other_Na_A"]
        )


    mod_mean6 = np.asarray(
        mod_mean6,
        dtype=float,
    )

    mod_min6 = np.asarray(
        mod_min6,
        dtype=float,
    )

    mod_max6 = np.asarray(
        mod_max6,
        dtype=float,
    )

    mod_baur = np.asarray(
        mod_baur,
        dtype=float,
    )

    mod_hull = np.asarray(
        mod_hull,
        dtype=float,
    )

    na_nearest_O = np.asarray(
        na_nearest_O,
        dtype=float,
    )

    na_mean8_O = np.asarray(
        na_mean8_O,
        dtype=float,
    )

    na_cage8 = np.asarray(
        na_cage8,
        dtype=float,
    )

    na_nearest_Na = np.asarray(
        na_nearest_Na,
        dtype=float,
    )


    summary.append({
        "finalist":
            finalist,
        "modifier":
            rec["modifier"],

        "atom_count":
            len(species),
        "O_count":
            len(oxygen),
        "Na_count":
            len(sodium),
        "modifier_count":
            len(modifiers),

        "cell_volume_A3":
            volume,
        "volume_per_O12_A3":
            volume_per_O12,

        "modifier_mean6_O_A":
            float(
                np.mean(
                    mod_mean6
                )
            ),

        "modifier_min6_O_A":
            float(
                np.min(
                    mod_min6
                )
            ),

        "modifier_max6_O_A":
            float(
                np.max(
                    mod_max6
                )
            ),

        "modifier_Baur_mean":
            float(
                np.mean(
                    mod_baur
                )
            ),

        "modifier_O6_hull_mean_A3":
            float(
                np.mean(
                    mod_hull
                )
            ),

        "Na_nearest_O_mean_A":
            float(
                np.mean(
                    na_nearest_O
                )
            ),

        "Na_mean8_O_mean_A":
            float(
                np.mean(
                    na_mean8_O
                )
            ),

        "Na_O8_cage_hull_mean_A3":
            float(
                np.mean(
                    na_cage8
                )
            ),

        "Na_O8_cage_hull_sd_A3":
            float(
                np.std(
                    na_cage8,
                    ddof=0,
                )
            ),

        "Na_nearest_Na_mean_A":
            float(
                np.mean(
                    na_nearest_Na
                )
            ),

        "Na_nearest_Na_sd_A":
            float(
                np.std(
                    na_nearest_Na,
                    ddof=0,
                )
            ),

        "Na_nearest_Na_min_A":
            float(
                np.min(
                    na_nearest_Na
                )
            ),
    })


# ------------------------------------------------------------
# Write source data
# ------------------------------------------------------------

summary_csv = (
    outdir
    / "FigureS23_v2_authoritative_summary.csv"
)

pd.DataFrame(
    summary
).to_csv(
    summary_csv,
    index=False,
)


modifier_csv = (
    outdir
    / "FigureS23_v2_modifier_site_details.csv"
)

pd.DataFrame(
    modifier_rows
).to_csv(
    modifier_csv,
    index=False,
)


na_csv = (
    outdir
    / "FigureS23_v2_Na_site_details.csv"
)

pd.DataFrame(
    na_rows
).to_csv(
    na_csv,
    index=False,
)


# ------------------------------------------------------------
# Cross-check F1/F2 against corrected main-text Figure 5
# ------------------------------------------------------------

if not fig5_csv.is_file():
    raise FileNotFoundError(
        fig5_csv
    )

fig5 = (
    pd.read_csv(fig5_csv)
      .set_index("finalist")
)

summary_df = (
    pd.DataFrame(summary)
      .set_index("finalist")
)

crosscheck = {}

for finalist in ["F1", "F2"]:
    crosscheck[
        f"{finalist}_mean"
    ] = (
        abs(
            summary_df.loc[
                finalist,
                "modifier_mean6_O_A",
            ]
            - fig5.loc[
                finalist,
                "mean_nearest6_MO_A",
            ]
        )
        < 1e-8
    )

    crosscheck[
        f"{finalist}_baur"
    ] = (
        abs(
            summary_df.loc[
                finalist,
                "modifier_Baur_mean",
            ]
            - fig5.loc[
                finalist,
                "baur_distortion_index",
            ]
        )
        < 1e-8
    )

    crosscheck[
        f"{finalist}_hull"
    ] = (
        abs(
            summary_df.loc[
                finalist,
                "modifier_O6_hull_mean_A3",
            ]
            - fig5.loc[
                finalist,
                "O6_convex_hull_A3",
            ]
        )
        < 1e-8
    )


# ------------------------------------------------------------
# Figure S23 v2
# ------------------------------------------------------------

labels = [
    row["finalist"]
    for row in summary
]

x = np.arange(
    len(labels)
)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(9.2, 7.0),
)


# (a) volume / O12
ax = axes[0, 0]

vals = np.array([
    row["volume_per_O12_A3"]
    for row in summary
])

ax.bar(
    x,
    vals,
)

ax.set_xticks(
    x,
    labels,
)

ax.set_ylabel(
    "Volume per O$_{12}$ formula (Å$^3$)"
)

ax.set_title(
    "(a) Relaxed cell volume"
)


# (b) modifier shell mean with min/max
ax = axes[0, 1]

means = np.array([
    row["modifier_mean6_O_A"]
    for row in summary
])

mins = np.array([
    row["modifier_min6_O_A"]
    for row in summary
])

maxs = np.array([
    row["modifier_max6_O_A"]
    for row in summary
])

lower = means - mins
upper = maxs - means

ax.errorbar(
    x,
    means,
    yerr=np.vstack([
        lower,
        upper,
    ]),
    fmt="o",
    capsize=4,
)

ax.set_xticks(
    x,
    [
        f"{row['finalist']}\n{row['modifier']}"
        for row in summary
    ],
)

ax.set_ylabel(
    "Six-nearest modifier-O distance (Å)"
)

ax.set_title(
    "(b) Local modifier O shell"
)

for i, row in enumerate(summary):
    ax.text(
        i,
        maxs[i] + 0.025,
        f"B={row['modifier_Baur_mean']:.3f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )


# (c) eight-nearest-O Na cage hull
ax = axes[1, 0]

vals = np.array([
    row[
        "Na_O8_cage_hull_mean_A3"
    ]
    for row in summary
])

errs = np.array([
    row[
        "Na_O8_cage_hull_sd_A3"
    ]
    for row in summary
])

ax.bar(
    x,
    vals,
    yerr=errs,
    capsize=3,
)

ax.set_xticks(
    x,
    labels,
)

ax.set_ylabel(
    "Na O$_8$ cage hull (Å$^3$)"
)

ax.set_title(
    "(c) Na-site cage geometry"
)


# (d) nearest-other-Na separation
ax = axes[1, 1]

vals = np.array([
    row[
        "Na_nearest_Na_mean_A"
    ]
    for row in summary
])

errs = np.array([
    row[
        "Na_nearest_Na_sd_A"
    ]
    for row in summary
])

ax.bar(
    x,
    vals,
    yerr=errs,
    capsize=3,
)

ax.set_xticks(
    x,
    labels,
)

ax.set_ylabel(
    "Nearest-other-Na distance (Å)"
)

ax.set_title(
    "(d) Na-Na local separation"
)

for i, row in enumerate(summary):
    ax.text(
        i,
        vals[i] + errs[i] + 0.025,
        f"min {row['Na_nearest_Na_min_A']:.2f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )


fig.tight_layout()

pdf = (
    outdir
    / "FigureS23_v2_authoritative_structural_descriptors.pdf"
)

png = (
    outdir
    / "FigureS23_v2_authoritative_structural_descriptors.png"
)

fig.savefig(
    pdf,
    bbox_inches="tight",
)

fig.savefig(
    png,
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)


caption = (
    outdir
    / "FigureS23_v2_caption.txt"
)

caption.write_text(
    "Figure S23. DFT-derived structural descriptors for the "
    "accepted F1, F2, F3, and F5 Quantum ESPRESSO-relaxed "
    "geometries. (a) Relaxed cell volume normalized per O12 "
    "formula unit. (b) Six-nearest-O shell around the dilute "
    "modifier species (In in F1, Ga in F2, Ca in F3, and Zn "
    "in F5); symbols give the mean, error bars span the minimum "
    "to maximum of the six distances, and B labels give the "
    "Baur bond-distortion index. (c) Mean convex-hull volume "
    "formed by the eight nearest O vectors around each Na site, "
    "with population-standard-deviation error bars. (d) Mean "
    "nearest-other-Na separation with population-standard-"
    "deviation error bars; labels give the minimum separation "
    "in each supercell. These quantities are geometric "
    "descriptors of the accepted DFT structures and are not "
    "migration barriers or direct transport observables. "
    "No migration-path descriptors are included.\n"
)


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

sdf = pd.DataFrame(summary)

checks = {
    "exact_finalists":
        labels == expected,

    "all_modifier_values_finite":
        bool(
            np.isfinite(
                sdf[
                    [
                        "modifier_mean6_O_A",
                        "modifier_Baur_mean",
                        "modifier_O6_hull_mean_A3",
                    ]
                ].to_numpy(
                    dtype=float
                )
            ).all()
        ),

    "all_Na_O8_cages_finite":
        bool(
            np.isfinite(
                sdf[
                    "Na_O8_cage_hull_mean_A3"
                ].to_numpy(
                    dtype=float
                )
            ).all()
        ),

    "all_Na_Na_positive":
        bool(
            (
                sdf[
                    "Na_nearest_Na_min_A"
                ].to_numpy(
                    dtype=float
                )
                > 0
            ).all()
        ),

    "F1_F2_matches_Figure5":
        all(
            crosscheck.values()
        ),
}

passed = all(
    checks.values()
)


report = (
    outdir
    / "FigureS23_v2_generation_report.txt"
)

with report.open("w") as f:
    f.write(
        "AUTHORITATIVE FIGURE S23 V2\n"
    )
    f.write(
        "===========================\n"
    )
    f.write(
        "Na cage definition: convex hull of EIGHT nearest O vectors.\n\n"
    )

    for _, row in sdf.iterrows():
        f.write(
            f"{row['finalist']} ({row['modifier']})\n"
        )
        f.write(
            f"  volume/O12 = "
            f"{row['volume_per_O12_A3']:.6f} A3\n"
        )
        f.write(
            f"  modifier mean6 O = "
            f"{row['modifier_mean6_O_A']:.6f} A\n"
        )
        f.write(
            f"  modifier Baur = "
            f"{row['modifier_Baur_mean']:.6f}\n"
        )
        f.write(
            f"  modifier O6 hull = "
            f"{row['modifier_O6_hull_mean_A3']:.6f} A3\n"
        )
        f.write(
            f"  Na O8 cage hull = "
            f"{row['Na_O8_cage_hull_mean_A3']:.6f} "
            f"+/- {row['Na_O8_cage_hull_sd_A3']:.6f} A3\n"
        )
        f.write(
            f"  nearest Na-Na = "
            f"{row['Na_nearest_Na_mean_A']:.6f} "
            f"+/- {row['Na_nearest_Na_sd_A']:.6f} A\n"
        )
        f.write(
            f"  minimum Na-Na = "
            f"{row['Na_nearest_Na_min_A']:.6f} A\n\n"
        )

    f.write(
        "SCIENTIFIC_SIMULATION_RUN=NO\n"
        "CPU_POSTPROCESSING_ONLY=YES\n"
        "SEALED_V2_MODIFIED=NO\n"
    )


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=" * 88)
print("AUTHORITATIVE FIGURE S23 V2")
print("=" * 88)
print(
    "NA_CAGE_DEFINITION=EIGHT_NEAREST_O_CONVEX_HULL"
)

for _, row in sdf.iterrows():
    print()
    print(
        row["finalist"],
        row["modifier"],
    )

    print(
        "  VOLUME_PER_O12_A3="
        f"{row['volume_per_O12_A3']:.6f}"
    )

    print(
        "  MODIFIER_MEAN6_O_A="
        f"{row['modifier_mean6_O_A']:.6f}"
    )

    print(
        "  MODIFIER_BAUR="
        f"{row['modifier_Baur_mean']:.6f}"
    )

    print(
        "  MODIFIER_O6_HULL_A3="
        f"{row['modifier_O6_hull_mean_A3']:.6f}"
    )

    print(
        "  NA_O8_CAGE_HULL_A3="
        f"{row['Na_O8_cage_hull_mean_A3']:.6f}"
    )

    print(
        "  NA_NEAREST_NA_MEAN_A="
        f"{row['Na_nearest_Na_mean_A']:.6f}"
    )

    print(
        "  NA_NEAREST_NA_MIN_A="
        f"{row['Na_nearest_Na_min_A']:.6f}"
    )


print()
print("FIGURE5_CROSSCHECKS")

for key, value in crosscheck.items():
    print(
        key,
        "=",
        "PASS" if value else "FAIL",
    )


print()
print("VALIDATION_GATES")

for key, value in checks.items():
    print(
        key,
        "=",
        "PASS" if value else "FAIL",
    )


print()
print("OUTPUTS")

for path in [
    summary_csv,
    modifier_csv,
    na_csv,
    pdf,
    png,
    caption,
    report,
]:
    print(
        path.name,
        sha(path),
    )


print()
print(
    "ROOT_SEAL_SHA256="
    + hashlib.sha256(
        (
            root
            / "SHA256SUMS.txt"
        ).read_bytes()
    ).hexdigest()
)

print(
    "V2_FILES="
    + str(
        sum(
            1
            for p in root.rglob("*")
            if p.is_file()
        )
    )
)

print("SCIENTIFIC_SIMULATION_RUN=NO")
print("CPU_POSTPROCESSING_ONLY=YES")
print("SEALED_V2_MODIFIED=NO")

print(
    "FIGURES23_V2_REGENERATION="
    + (
        "PASS"
        if passed
        else "FAIL"
    )
)

print("=" * 88)

if not passed:
    raise SystemExit(1)
