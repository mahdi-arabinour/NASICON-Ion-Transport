from pathlib import Path
import csv
import hashlib
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(sys.argv[1])
csv_path = Path(sys.argv[2])
outdir = Path(sys.argv[3])

if not csv_path.is_file():
    raise FileNotFoundError(csv_path)

df = pd.read_csv(csv_path)

required = [
    "finalist",
    "chgnet_volume_A3",
    "dft_volume_A3",
    "volume_change_pct",
    "rms_principal_strain_pct",
    "max_abs_principal_strain_pct",
    "all_atom_rms_nonaffine_A",
    "na_rms_nonaffine_A",
    "framework_rms_nonaffine_A",
    "oxygen_rms_nonaffine_A",
    "si_p_rms_nonaffine_A",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise RuntimeError(
        "Missing required columns: "
        + ", ".join(missing)
    )

expected = ["F1", "F2", "F3", "F5"]

df = (
    df.set_index("finalist")
      .loc[expected]
      .reset_index()
)

if list(df["finalist"]) != expected:
    raise RuntimeError(
        "Unexpected finalist order"
    )

if df[required[1:]].isna().any().any():
    raise RuntimeError(
        "NaN detected in Figure 6 source metrics"
    )


# ------------------------------------------------------------
# Publication source table
# ------------------------------------------------------------

source_cols = [
    "finalist",
    "chgnet_volume_A3",
    "dft_volume_A3",
    "volume_change_pct",
    "rms_principal_strain_pct",
    "max_abs_principal_strain_pct",
    "all_atom_rms_nonaffine_A",
    "na_rms_nonaffine_A",
    "framework_rms_nonaffine_A",
    "oxygen_rms_nonaffine_A",
    "si_p_rms_nonaffine_A",
]

source_table = (
    outdir
    / "Figure6_authoritative_source_metrics.csv"
)

df[source_cols].to_csv(
    source_table,
    index=False,
)


# ------------------------------------------------------------
# Figure 6
# ------------------------------------------------------------

labels = df["finalist"].tolist()
x = np.arange(len(labels))

fig, axes = plt.subplots(
    1,
    3,
    figsize=(12.0, 3.9),
)


# Panel a: signed volume change
ax = axes[0]

bars = ax.bar(
    x,
    df["volume_change_pct"],
)

ax.axhline(
    0.0,
    linewidth=0.8,
)

ax.set_xticks(
    x,
    labels,
)

ax.set_ylabel(
    "DFT vs CHGNet volume change (%)"
)

ax.set_title(
    "(a) Cell-volume response"
)

for bar, value in zip(
    bars,
    df["volume_change_pct"],
):
    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        value
        + (0.035 if value >= 0 else -0.035),
        f"{value:+.2f}%",
        ha="center",
        va="bottom"
        if value >= 0
        else "top",
        fontsize=8,
    )


# Panel b: cell strain
ax = axes[1]

width = 0.35

ax.bar(
    x - width / 2,
    df["rms_principal_strain_pct"],
    width,
    label="RMS principal strain",
)

ax.bar(
    x + width / 2,
    df["max_abs_principal_strain_pct"],
    width,
    label="Max |principal strain|",
)

ax.set_xticks(
    x,
    labels,
)

ax.set_ylabel(
    "Strain (%)"
)

ax.set_title(
    "(b) Lattice deformation"
)

ax.legend(
    fontsize=7,
    frameon=False,
)


# Panel c: non-affine internal displacement
ax = axes[2]

width = 0.24

ax.bar(
    x - width,
    df["all_atom_rms_nonaffine_A"],
    width,
    label="All atoms",
)

ax.bar(
    x,
    df["na_rms_nonaffine_A"],
    width,
    label="Na",
)

ax.bar(
    x + width,
    df["framework_rms_nonaffine_A"],
    width,
    label="Framework",
)

ax.set_xticks(
    x,
    labels,
)

ax.set_ylabel(
    "Non-affine RMS displacement (Å)"
)

ax.set_title(
    "(c) Internal relaxation"
)

ax.legend(
    fontsize=7,
    frameon=False,
)


fig.tight_layout()

pdf = (
    outdir
    / "Figure6_CHGNet_to_DFT_structural_validation.pdf"
)

png = (
    outdir
    / "Figure6_CHGNet_to_DFT_structural_validation.png"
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


# ------------------------------------------------------------
# Quantitative summary
# ------------------------------------------------------------

max_abs_dv = float(
    np.max(
        np.abs(
            df["volume_change_pct"]
        )
    )
)

max_rms_strain = float(
    np.max(
        df[
            "rms_principal_strain_pct"
        ]
    )
)

max_all_rms = float(
    np.max(
        df[
            "all_atom_rms_nonaffine_A"
        ]
    )
)

max_framework_rms = float(
    np.max(
        df[
            "framework_rms_nonaffine_A"
        ]
    )
)

max_na_row = df.loc[
    df[
        "na_rms_nonaffine_A"
    ].idxmax()
]

max_na_label = (
    max_na_row["finalist"]
)

max_na_rms = float(
    max_na_row[
        "na_rms_nonaffine_A"
    ]
)


caption = (
    outdir
    / "Figure6_caption.txt"
)

caption.write_text(
    "Figure 6. Cross-fidelity structural validation of the "
    "CHGNet-relaxed geometries against the accepted final "
    "Quantum ESPRESSO structures for the four DFT-converged "
    "finalists (F1, F2, F3, and F5). "
    "(a) Signed cell-volume change on going from CHGNet to DFT. "
    "(b) RMS and maximum absolute principal lattice strain. "
    "(c) Periodic, index-matched non-affine RMS atomic "
    "displacements after accounting for homogeneous cell "
    "deformation and removing the common framework translation. "
    "All four accepted structures show sub-percent cell-volume "
    "changes and small internal displacements, supporting the use "
    "of CHGNet relaxation as a structural pre-relaxation and "
    "screening stage in the present workflow. These comparisons "
    "validate structural agreement only and should not be "
    "interpreted as validation of CHGNet energies against DFT.\n"
)


report = (
    outdir
    / "Figure6_generation_report.txt"
)

with report.open("w") as f:
    f.write(
        "FIGURE 6 - CHGNET -> DFT STRUCTURAL VALIDATION\n"
    )
    f.write(
        "============================================\n\n"
    )

    for _, row in df.iterrows():
        f.write(
            f"{row['finalist']}\n"
        )
        f.write(
            f"  CHGNet volume = "
            f"{row['chgnet_volume_A3']:.9f} A3\n"
        )
        f.write(
            f"  DFT volume = "
            f"{row['dft_volume_A3']:.9f} A3\n"
        )
        f.write(
            f"  Delta V/V = "
            f"{row['volume_change_pct']:+.6f}%\n"
        )
        f.write(
            f"  RMS principal strain = "
            f"{row['rms_principal_strain_pct']:.6f}%\n"
        )
        f.write(
            f"  Max abs principal strain = "
            f"{row['max_abs_principal_strain_pct']:.6f}%\n"
        )
        f.write(
            f"  All-atom RMS = "
            f"{row['all_atom_rms_nonaffine_A']:.9f} A\n"
        )
        f.write(
            f"  Na RMS = "
            f"{row['na_rms_nonaffine_A']:.9f} A\n"
        )
        f.write(
            f"  Framework RMS = "
            f"{row['framework_rms_nonaffine_A']:.9f} A\n\n"
        )

    f.write(
        f"MAX_ABS_VOLUME_CHANGE_PCT="
        f"{max_abs_dv:.6f}\n"
    )

    f.write(
        f"MAX_RMS_PRINCIPAL_STRAIN_PCT="
        f"{max_rms_strain:.6f}\n"
    )

    f.write(
        f"MAX_ALL_ATOM_RMS_A="
        f"{max_all_rms:.9f}\n"
    )

    f.write(
        f"MAX_FRAMEWORK_RMS_A="
        f"{max_framework_rms:.9f}\n"
    )

    f.write(
        f"MAX_NA_RMS_FINALIST="
        f"{max_na_label}\n"
    )

    f.write(
        f"MAX_NA_RMS_A="
        f"{max_na_rms:.9f}\n"
    )

    f.write(
        "\nSCIENTIFIC_SIMULATION_RUN=NO\n"
    )

    f.write(
        "CPU_POSTPROCESSING_ONLY=YES\n"
    )

    f.write(
        "SEALED_V2_MODIFIED=NO\n"
    )


# ------------------------------------------------------------
# Final validation
# ------------------------------------------------------------

checks = {
    "exact_finalists":
        labels == expected,

    "all_abs_volume_change_below_1pct":
        bool(
            (
                np.abs(
                    df["volume_change_pct"]
                )
                < 1.0
            ).all()
        ),

    "all_rms_principal_strain_below_1pct":
        bool(
            (
                df[
                    "rms_principal_strain_pct"
                ]
                < 1.0
            ).all()
        ),

    "all_all_atom_rms_below_0p1A":
        bool(
            (
                df[
                    "all_atom_rms_nonaffine_A"
                ]
                < 0.1
            ).all()
        ),

    "all_framework_rms_below_0p1A":
        bool(
            (
                df[
                    "framework_rms_nonaffine_A"
                ]
                < 0.1
            ).all()
        ),
}

passed = all(
    checks.values()
)


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=" * 86)
print("FIGURE 6 - CHGNET -> DFT STRUCTURAL VALIDATION")
print("=" * 86)

for _, row in df.iterrows():
    print()
    print(row["finalist"])

    print(
        "  DELTA_VOLUME_PCT="
        f"{row['volume_change_pct']:+.6f}"
    )

    print(
        "  RMS_PRINCIPAL_STRAIN_PCT="
        f"{row['rms_principal_strain_pct']:.6f}"
    )

    print(
        "  ALL_ATOM_RMS_A="
        f"{row['all_atom_rms_nonaffine_A']:.9f}"
    )

    print(
        "  NA_RMS_A="
        f"{row['na_rms_nonaffine_A']:.9f}"
    )

    print(
        "  FRAMEWORK_RMS_A="
        f"{row['framework_rms_nonaffine_A']:.9f}"
    )


print()
print("SUMMARY")
print(
    f"MAX_ABS_VOLUME_CHANGE_PCT="
    f"{max_abs_dv:.6f}"
)

print(
    f"MAX_RMS_PRINCIPAL_STRAIN_PCT="
    f"{max_rms_strain:.6f}"
)

print(
    f"MAX_ALL_ATOM_RMS_A="
    f"{max_all_rms:.9f}"
)

print(
    f"MAX_FRAMEWORK_RMS_A="
    f"{max_framework_rms:.9f}"
)

print(
    f"MAX_NA_RMS="
    f"{max_na_label}:"
    f"{max_na_rms:.9f}"
)


print()
print("VALIDATION_GATES")

for name, value in checks.items():
    print(
        name,
        "=",
        "PASS" if value else "FAIL",
    )


print()
print("OUTPUTS")

for path in [
    source_table,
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
    "FIGURE6_REGENERATION="
    + ("PASS" if passed else "FAIL")
)

print("=" * 86)

if not passed:
    raise SystemExit(1)
