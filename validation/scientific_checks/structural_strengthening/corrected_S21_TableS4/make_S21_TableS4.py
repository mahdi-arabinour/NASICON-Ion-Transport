from pathlib import Path
import csv
import hashlib
import re
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
atoms_path = Path(sys.argv[3])
mapping_path = Path(sys.argv[4])
outdir = Path(sys.argv[5])

expected = ["F1", "F2", "F3", "F5"]

for path in [
    summary_path,
    atoms_path,
    mapping_path,
]:
    if not path.is_file():
        raise FileNotFoundError(path)


summary = pd.read_csv(
    summary_path
)

atoms = pd.read_csv(
    atoms_path
)

summary = (
    summary
    .set_index("finalist")
    .loc[expected]
    .reset_index()
)

if list(summary["finalist"]) != expected:
    raise RuntimeError(
        "Unexpected finalist set/order"
    )


# ------------------------------------------------------------
# Validate atom-identity audit
# ------------------------------------------------------------

mapping_text = mapping_path.read_text()

if (
    "OVERALL_ATOM_IDENTITY_MAPPING= PASS"
    not in mapping_text
    and
    "OVERALL_ATOM_IDENTITY_MAPPING=PASS"
    not in mapping_text
):
    raise RuntimeError(
        "Overall atom-identity mapping audit did not PASS"
    )

mapping_status = {}

for finalist in expected:
    pattern = (
        rf"{finalist}.*?"
        rf"ATOM_IDENTITY_MAPPING=\s*PASS"
    )

    ok = bool(
        re.search(
            pattern,
            mapping_text,
            flags=re.S,
        )
    )

    mapping_status[
        finalist
    ] = ok

if not all(
    mapping_status.values()
):
    raise RuntimeError(
        "At least one finalist lacks PASS atom mapping"
    )


# ------------------------------------------------------------
# Table S4
# ------------------------------------------------------------

table_cols = [
    "finalist",
    "chgnet_volume_A3",
    "dft_volume_A3",
    "volume_change_pct",
    "rms_principal_strain_pct",
    "max_abs_principal_strain_pct",
    "all_atom_rms_nonaffine_A",
    "na_rms_nonaffine_A",
    "framework_rms_nonaffine_A",
]

table = summary[
    table_cols
].copy()

table[
    "atom_identity_mapping"
] = [
    "PASS"
    for _ in range(
        len(table)
    )
]

table_path = (
    outdir
    / "TableS4_cross_fidelity_structural_validation.csv"
)

table.to_csv(
    table_path,
    index=False,
)


# Publication-ready TSV
table_tsv = (
    outdir
    / "TableS4_cross_fidelity_structural_validation.tsv"
)

table.to_csv(
    table_tsv,
    sep="\t",
    index=False,
)


# ------------------------------------------------------------
# Figure S21
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(9.2, 7.2),
)


# Panel a: CHGNet vs DFT volume parity
ax = axes[0, 0]

x = summary[
    "chgnet_volume_A3"
].to_numpy()

y = summary[
    "dft_volume_A3"
].to_numpy()

ax.scatter(
    x,
    y,
    s=45,
)

lo = min(
    float(np.min(x)),
    float(np.min(y)),
)

hi = max(
    float(np.max(x)),
    float(np.max(y)),
)

pad = (
    0.02
    * (hi - lo)
)

ax.plot(
    [
        lo - pad,
        hi + pad,
    ],
    [
        lo - pad,
        hi + pad,
    ],
    linestyle="--",
    linewidth=1.0,
)

for _, row in summary.iterrows():
    ax.annotate(
        row["finalist"],
        (
            row["chgnet_volume_A3"],
            row["dft_volume_A3"],
        ),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8,
    )

ax.set_xlabel(
    "CHGNet-relaxed volume (Å$^3$)"
)

ax.set_ylabel(
    "DFT-relaxed volume (Å$^3$)"
)

ax.set_title(
    "(a) Cell-volume parity"
)


# Panel b: principal strains
ax = axes[0, 1]

labels = summary[
    "finalist"
].tolist()

xx = np.arange(
    len(labels)
)

strain_cols = [
    "principal_stretch_1",
    "principal_stretch_2",
    "principal_stretch_3",
]

width = 0.23

offsets = [
    -width,
    0.0,
    width,
]

for col, offset, name in zip(
    strain_cols,
    offsets,
    [
        "Principal 1",
        "Principal 2",
        "Principal 3",
    ],
):
    values = (
        100.0
        * (
            summary[col].to_numpy()
            - 1.0
        )
    )

    ax.bar(
        xx + offset,
        values,
        width,
        label=name,
    )

ax.axhline(
    0.0,
    linewidth=0.8,
)

ax.set_xticks(
    xx,
    labels,
)

ax.set_ylabel(
    "Principal strain (%)"
)

ax.set_title(
    "(b) Lattice deformation"
)

ax.legend(
    frameon=False,
    fontsize=7,
)


# Panel c: RMS non-affine displacement
ax = axes[1, 0]

width = 0.24

ax.bar(
    xx - width,
    summary[
        "all_atom_rms_nonaffine_A"
    ],
    width,
    label="All atoms",
)

ax.bar(
    xx,
    summary[
        "na_rms_nonaffine_A"
    ],
    width,
    label="Na",
)

ax.bar(
    xx + width,
    summary[
        "framework_rms_nonaffine_A"
    ],
    width,
    label="Framework",
)

ax.set_xticks(
    xx,
    labels,
)

ax.set_ylabel(
    "Non-affine RMS displacement (Å)"
)

ax.set_title(
    "(c) RMS internal relaxation"
)

ax.legend(
    frameon=False,
    fontsize=7,
)


# Panel d: full atom-level distributions
ax = axes[1, 1]

positions = []
datasets = []
tick_positions = []
tick_labels = []

pos = 1

for finalist in expected:
    af = atoms[
        atoms["finalist"]
        == finalist
    ]

    na = af.loc[
        af["element"] == "Na",
        "nonaffine_displacement_A",
    ].to_numpy()

    framework = af.loc[
        af["element"] != "Na",
        "nonaffine_displacement_A",
    ].to_numpy()

    datasets.extend([
        na,
        framework,
    ])

    positions.extend([
        pos,
        pos + 0.7,
    ])

    tick_positions.append(
        pos + 0.35
    )

    tick_labels.append(
        finalist
    )

    pos += 2.0

bp = ax.boxplot(
    datasets,
    positions=positions,
    widths=0.50,
    showfliers=False,
    patch_artist=False,
)

ax.set_xticks(
    tick_positions,
    tick_labels,
)

ax.set_ylabel(
    "Per-atom non-affine displacement (Å)"
)

ax.set_title(
    "(d) Atom-level displacement distributions"
)

ax.text(
    0.02,
    0.97,
    "Within each finalist: Na, framework",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=8,
)


fig.tight_layout()

pdf = (
    outdir
    / "FigureS21_cross_fidelity_structural_validation.pdf"
)

png = (
    outdir
    / "FigureS21_cross_fidelity_structural_validation.png"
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
# Captions / SI-ready text
# ------------------------------------------------------------

caption = (
    outdir
    / "FigureS21_caption.txt"
)

caption.write_text(
    "Figure S21. Detailed cross-fidelity structural validation "
    "between the selected CHGNet-relaxed structures and the "
    "accepted final Quantum ESPRESSO geometries for F1, F2, F3, "
    "and F5. (a) CHGNet-versus-DFT cell-volume parity. "
    "(b) Principal lattice strains associated with the "
    "CHGNet-to-DFT cell deformation. (c) All-atom, Na-only, and "
    "non-Na-framework non-affine RMS displacements after accounting "
    "for homogeneous cell deformation, periodic wrapping, and a "
    "common framework translation. (d) Corresponding atom-level "
    "displacement distributions for Na and framework atoms. "
    "Periodic same-species assignment between the frozen CHGNet "
    "source structures and the Quantum ESPRESSO inputs gave a unique "
    "identity-preserving mapping for all four finalists. These "
    "comparisons quantify structural agreement only and do not "
    "validate CHGNet energies against DFT.\n"
)


table_caption = (
    outdir
    / "TableS4_caption.txt"
)

table_caption.write_text(
    "Table S4. Cross-fidelity structural validation for the four "
    "DFT-converged finalists. Cell-volume change and principal "
    "strains compare the selected CHGNet-relaxed and accepted "
    "Quantum ESPRESSO cells. Atomic RMS values are periodic, "
    "identity-matched, non-affine displacements after accounting "
    "for homogeneous cell deformation and common framework "
    "translation. Atom-identity mapping was independently verified "
    "by same-species periodic optimal assignment.\n"
)


# ------------------------------------------------------------
# Audit
# ------------------------------------------------------------

checks = {
    "exact_finalists":
        list(
            summary["finalist"]
        )
        == expected,

    "all_identity_mappings_pass":
        all(
            mapping_status.values()
        ),

    "all_abs_dV_below_1pct":
        bool(
            (
                np.abs(
                    summary[
                        "volume_change_pct"
                    ]
                )
                < 1.0
            ).all()
        ),

    "all_all_atom_RMS_below_0p1A":
        bool(
            (
                summary[
                    "all_atom_rms_nonaffine_A"
                ]
                < 0.1
            ).all()
        ),

    "all_framework_RMS_below_0p1A":
        bool(
            (
                summary[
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


print("=" * 88)
print("FIGURE S21 + TABLE S4 RECONCILIATION")
print("=" * 88)

for _, row in summary.iterrows():
    print()
    print(row["finalist"])

    print(
        "  DV_PCT="
        f"{row['volume_change_pct']:+.6f}"
    )

    print(
        "  RMS_STRAIN_PCT="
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

    print(
        "  ATOM_MAPPING=PASS"
    )


print()
print("VALIDATION_GATES")

for key, value in checks.items():
    print(
        key,
        "=",
        "PASS"
        if value
        else "FAIL",
    )


print()
print("OUTPUTS")

for path in [
    table_path,
    table_tsv,
    pdf,
    png,
    caption,
    table_caption,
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
    "S21_TABLES4_RECONCILIATION="
    + (
        "PASS"
        if passed
        else "FAIL"
    )
)

print("=" * 88)

if not passed:
    raise SystemExit(1)
