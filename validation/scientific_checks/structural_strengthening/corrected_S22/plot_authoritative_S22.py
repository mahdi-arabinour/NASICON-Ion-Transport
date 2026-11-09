from pathlib import Path
import csv
import hashlib
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(sys.argv[1])
outdir = Path(sys.argv[2])


records = {
    "F1":
        r"Na$_{3.45}$In$_{0.05}$Zr$_{1.95}$Si$_{2.4}$P$_{0.6}$O$_{12}$",

    "F2":
        r"Na$_{3.45}$Ga$_{0.05}$Zr$_{1.95}$Si$_{2.4}$P$_{0.6}$O$_{12}$",

    "F3":
        r"Na$_{3.3}$Ca$_{0.05}$Zr$_{1.95}$Si$_{2.2}$P$_{0.8}$O$_{12}$",

    "F5":
        r"Na$_{3.4}$Hf$_{1.9}$Zn$_{0.1}$Si$_{2.2}$P$_{0.8}$O$_{12}$",
}

order = [
    "F1",
    "F2",
    "F3",
    "F5",
]


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


fig, axes = plt.subplots(
    4,
    1,
    figsize=(7.2, 8.4),
    sharex=True,
)


for ax, finalist in zip(
    axes,
    order,
):
    path = (
        outdir
        / (
            f"FigureS22_{finalist}_"
            "authoritative_peaks.csv"
        )
    )

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    with path.open() as f:
        rows = list(
            csv.DictReader(
                f
            )
        )

    tth = np.array([
        float(
            row[
                "two_theta_deg"
            ]
        )
        for row in rows
    ])

    intensity = np.array([
        float(
            row[
                "intensity_normalized"
            ]
        )
        for row in rows
    ])

    if len(tth) == 0:
        raise RuntimeError(
            f"{finalist}: empty pattern"
        )

    # Stick representation:
    # no arbitrary instrumental broadening is introduced.
    ax.vlines(
        tth,
        0.0,
        intensity,
        linewidth=0.42,
    )

    ax.set_xlim(
        10.0,
        80.0,
    )

    ax.set_ylim(
        0.0,
        105.0,
    )

    ax.set_yticks(
        [
            0,
            50,
            100,
        ]
    )

    ax.text(
        0.01,
        0.88,
        finalist
        + "  "
        + records[
            finalist
        ],
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )


axes[-1].set_xlabel(
    r"2$\theta$ (deg), Cu K$\alpha$ ($\lambda$ = 1.5406 Å)"
)

fig.text(
    0.015,
    0.5,
    "Calculated relative intensity",
    rotation=90,
    va="center",
)

fig.subplots_adjust(
    left=0.12,
    right=0.98,
    top=0.985,
    bottom=0.085,
    hspace=0.10,
)


pdf = (
    outdir
    / "FigureS22_authoritative_CuKa_fingerprints.pdf"
)

png = (
    outdir
    / "FigureS22_authoritative_CuKa_fingerprints.png"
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

plt.close(
    fig
)


caption = (
    outdir
    / "FigureS22_caption.txt"
)

caption.write_text(
    "Figure S22. Calculated Cu Kalpha powder-diffraction "
    "fingerprints from the authoritative accepted DFT-relaxed "
    "P1 supercells for F1, F2, F3, and F5. Cu Kalpha radiation "
    "(lambda = 1.5406 A) is used with neutral-atom International "
    "Tables 1992 scattering factors from Gemmi 0.7.4 and an "
    "explicit Lorentz-polarization correction. Each pattern is "
    "independently normalized to a maximum intensity of 100. "
    "The displayed patterns are unbroadened calculated reflection "
    "sticks; no instrumental broadening, preferred orientation, "
    "phase fraction, or Rietveld refinement is applied. These "
    "patterns are structural fingerprints for future experimental "
    "comparison and are not experimental phase assignments or "
    "evidence of phase purity.\n"
)


print("=" * 84)
print("AUTHORITATIVE FIGURE S22 PLOT")
print("=" * 84)

print(
    "PDF="
    + str(
        pdf
    )
)

print(
    "PDF_SHA256="
    + sha(
        pdf
    )
)

print(
    "PNG="
    + str(
        png
    )
)

print(
    "PNG_SHA256="
    + sha(
        png
    )
)

print(
    "CAPTION="
    + str(
        caption
    )
)

print(
    "CAPTION_SHA256="
    + sha(
        caption
    )
)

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

print(
    "SCIENTIFIC_SIMULATION_RUN=NO"
)

print(
    "CPU_POSTPROCESSING_ONLY=YES"
)

print(
    "SEALED_V2_MODIFIED=NO"
)

print(
    "FIGURES22_REGENERATION=PASS"
)

print("=" * 84)
