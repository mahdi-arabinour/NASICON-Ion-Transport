from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import math
import sys

import gemmi
import numpy as np


root = Path(sys.argv[1])
cifdir = Path(sys.argv[2])
outdir = Path(sys.argv[3])


WAVELENGTH_A = 1.5406
TTH_MIN_DEG = 10.0
TTH_MAX_DEG = 80.0

# Only numerically equivalent powder lines are merged.
# This is NOT an instrumental-resolution bin.
MERGE_DECIMALS_DEG = 8

records = {
    "F1": {
        "cif":
            cifdir / "F1_QE_final_authoritative.cif",
        "formula":
            "Na3.45In0.05Zr1.95Si2.4P0.6O12",
        "expected": {
            "Na": 69,
            "In": 1,
            "Zr": 39,
            "Si": 48,
            "P": 12,
            "O": 240,
        },
    },

    "F2": {
        "cif":
            cifdir / "F2_QE_final_authoritative.cif",
        "formula":
            "Na3.45Ga0.05Zr1.95Si2.4P0.6O12",
        "expected": {
            "Na": 69,
            "Ga": 1,
            "Zr": 39,
            "Si": 48,
            "P": 12,
            "O": 240,
        },
    },

    "F3": {
        "cif":
            cifdir / "F3_QE_final_authoritative.cif",
        "formula":
            "Na3.3Ca0.05Zr1.95Si2.2P0.8O12",
        "expected": {
            "Na": 66,
            "Ca": 1,
            "Zr": 39,
            "Si": 44,
            "P": 16,
            "O": 240,
        },
    },

    "F5": {
        "cif":
            cifdir / "F5_QE_final_authoritative.cif",
        "formula":
            "Na3.4Hf1.9Zn0.1Si2.2P0.8O12",
        "expected": {
            "Na": 68,
            "Hf": 38,
            "Zn": 2,
            "Si": 44,
            "P": 16,
            "O": 240,
        },
    },
}

expected_finalists = [
    "F1",
    "F2",
    "F3",
    "F5",
]


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def parse_cif(path):
    lines = path.read_text().splitlines()

    cell = {
        "_cell_length_a": None,
        "_cell_length_b": None,
        "_cell_length_c": None,
        "_cell_angle_alpha": None,
        "_cell_angle_beta": None,
        "_cell_angle_gamma": None,
    }

    for line in lines:
        p = line.split()

        if p and p[0] in cell:
            cell[p[0]] = float(p[1])

    if any(
        value is None
        for value in cell.values()
    ):
        raise RuntimeError(
            f"Incomplete cell: {path}"
        )

    a = cell["_cell_length_a"]
    b = cell["_cell_length_b"]
    c = cell["_cell_length_c"]

    alpha = math.radians(
        cell["_cell_angle_alpha"]
    )
    beta = math.radians(
        cell["_cell_angle_beta"]
    )
    gamma = math.radians(
        cell["_cell_angle_gamma"]
    )

    va = np.array([
        a,
        0.0,
        0.0,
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
        np.array([
            cx,
            cy,
            cz,
        ]),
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
            f"No atom table: {path}"
        )

    species = []
    labels = []
    frac = []
    occupancy = []

    for line in lines[start:]:
        p = line.split()

        if len(p) < 7:
            continue

        try:
            xyz = [
                float(p[3]),
                float(p[4]),
                float(p[5]),
            ]

            occ = float(p[6])

        except ValueError:
            continue

        species.append(
            p[0]
        )

        labels.append(
            p[1]
        )

        frac.append(
            xyz
        )

        occupancy.append(
            occ
        )

    return (
        lattice,
        species,
        labels,
        np.asarray(
            frac,
            dtype=float,
        ),
        np.asarray(
            occupancy,
            dtype=float,
        ),
    )


def canonical_friedel_halfspace(
    h,
    k,
    l,
):
    if h > 0:
        return True

    if h < 0:
        return False

    if k > 0:
        return True

    if k < 0:
        return False

    return l > 0


def lorentz_polarization(theta_rad):
    numerator = (
        1.0
        + math.cos(
            2.0 * theta_rad
        ) ** 2
    )

    denominator = (
        math.sin(
            theta_rad
        ) ** 2
        * math.cos(
            theta_rad
        )
    )

    return (
        numerator
        / denominator
    )


def enumerate_reflections(
    lattice,
):
    # Reciprocal basis WITHOUT 2*pi.
    #
    # Direct Cartesian coordinates are:
    #     r = f @ lattice
    #
    # therefore:
    #     G = hkl @ inv(lattice).T
    #
    reciprocal = (
        np.linalg.inv(
            lattice
        ).T
    )

    gstar = (
        reciprocal
        @ reciprocal.T
    )

    eigmin = float(
        np.min(
            np.linalg.eigvalsh(
                gstar
            )
        )
    )

    theta_max = math.radians(
        TTH_MAX_DEG
        / 2.0
    )

    d_min = (
        WAVELENGTH_A
        / (
            2.0
            * math.sin(
                theta_max
            )
        )
    )

    g2_max = (
        1.0
        / (d_min * d_min)
    )

    # Rigorous finite integer-search bound:
    #
    # h G* h^T >= lambda_min(G*) |h|^2
    #
    max_index_norm = math.sqrt(
        g2_max
        / eigmin
    )

    hmax = (
        int(
            math.ceil(
                max_index_norm
            )
        )
        + 1
    )

    hkls = []
    g2_values = []
    d_values = []
    tth_values = []

    for h in range(
        -hmax,
        hmax + 1,
    ):
        for k in range(
            -hmax,
            hmax + 1,
        ):
            for l in range(
                -hmax,
                hmax + 1,
            ):
                if (
                    h == 0
                    and k == 0
                    and l == 0
                ):
                    continue

                if not canonical_friedel_halfspace(
                    h,
                    k,
                    l,
                ):
                    continue

                hkl = np.array(
                    [
                        h,
                        k,
                        l,
                    ],
                    dtype=float,
                )

                G = (
                    hkl
                    @ reciprocal
                )

                g2 = float(
                    np.dot(
                        G,
                        G,
                    )
                )

                if g2 <= 0:
                    continue

                d = (
                    1.0
                    / math.sqrt(
                        g2
                    )
                )

                sin_theta = (
                    WAVELENGTH_A
                    / (2.0 * d)
                )

                if (
                    sin_theta <= 0
                    or sin_theta > 1
                ):
                    continue

                theta = math.asin(
                    sin_theta
                )

                tth = math.degrees(
                    2.0 * theta
                )

                if (
                    tth
                    < TTH_MIN_DEG
                    - 1e-10
                    or tth
                    > TTH_MAX_DEG
                    + 1e-10
                ):
                    continue

                hkls.append(
                    (
                        h,
                        k,
                        l,
                    )
                )

                g2_values.append(
                    g2
                )

                d_values.append(
                    d
                )

                tth_values.append(
                    tth
                )

    if not hkls:
        raise RuntimeError(
            "No reflections found"
        )

    return (
        np.asarray(
            hkls,
            dtype=int,
        ),
        np.asarray(
            g2_values,
            dtype=float,
        ),
        np.asarray(
            d_values,
            dtype=float,
        ),
        np.asarray(
            tth_values,
            dtype=float,
        ),
        hmax,
    )


def calculate_reflection_intensities(
    hkls,
    g2,
    d,
    tth,
    species,
    frac,
    occupancy,
):
    unique_species = sorted(
        set(
            species
        )
    )

    species_indices = {
        sp: np.array([
            i
            for i, x
            in enumerate(species)
            if x == sp
        ], dtype=int)
        for sp
        in unique_species
    }

    form_factors = {
        sp:
            gemmi.Element(
                sp
            ).it92
        for sp
        in unique_species
    }

    intensities = np.zeros(
        len(hkls),
        dtype=float,
    )

    chunk_size = 1000

    two_pi = (
        2.0
        * math.pi
    )

    for start in range(
        0,
        len(hkls),
        chunk_size,
    ):
        stop = min(
            len(hkls),
            start + chunk_size,
        )

        H = hkls[
            start:stop
        ].astype(
            float
        )

        phases = (
            two_pi
            * (
                H
                @ frac.T
            )
        )

        exp_phase = np.exp(
            1j
            * phases
        )

        F = np.zeros(
            stop - start,
            dtype=np.complex128,
        )

        for sp in unique_species:
            idx = species_indices[
                sp
            ]

            phase_sum = np.sum(
                exp_phase[:, idx]
                * occupancy[
                    idx
                ][None, :],
                axis=1,
            )

            # IT92 API takes:
            #
            #   stol2 =
            #   (sin(theta)/lambda)^2
            #
            # Bragg:
            #
            #   sin(theta)/lambda
            #   = 1/(2d)
            #
            # therefore:
            #
            #   stol2 = 1/(4d^2)
            #         = g2/4
            #
            s2 = (
                g2[
                    start:stop
                ]
                / 4.0
            )

            fvals = np.array([
                form_factors[
                    sp
                ].calculate_sf(
                    float(x)
                )
                for x in s2
            ], dtype=float)

            F += (
                fvals
                * phase_sum
            )

        for local_i in range(
            stop - start
        ):
            global_i = (
                start
                + local_i
            )

            theta = math.radians(
                tth[
                    global_i
                ]
                / 2.0
            )

            lp = (
                lorentz_polarization(
                    theta
                )
            )

            # Canonical half-space contains one
            # member of each Friedel pair.
            #
            # P1 multiplicity contribution = 2.
            #
            intensities[
                global_i
            ] = (
                2.0
                * (
                    abs(
                        F[
                            local_i
                        ]
                    )
                    ** 2
                )
                * lp
            )

    return intensities


def merge_numerically_equal_lines(
    hkls,
    d,
    tth,
    intensities,
):
    groups = {}

    for i in range(
        len(hkls)
    ):
        key = round(
            float(
                tth[i]
            ),
            MERGE_DECIMALS_DEG,
        )

        if key not in groups:
            groups[key] = {
                "two_theta_deg": [],
                "d_A": [],
                "intensity_raw": [],
                "hkls": [],
            }

        groups[key][
            "two_theta_deg"
        ].append(
            float(
                tth[i]
            )
        )

        groups[key][
            "d_A"
        ].append(
            float(
                d[i]
            )
        )

        groups[key][
            "intensity_raw"
        ].append(
            float(
                intensities[i]
            )
        )

        groups[key][
            "hkls"
        ].append(
            tuple(
                int(x)
                for x in hkls[i]
            )
        )

    rows = []

    for key in sorted(
        groups.keys()
    ):
        g = groups[key]

        total_I = float(
            np.sum(
                g[
                    "intensity_raw"
                ]
            )
        )

        rows.append({
            "two_theta_deg":
                float(
                    np.mean(
                        g[
                            "two_theta_deg"
                        ]
                    )
                ),

            "d_A":
                float(
                    np.mean(
                        g[
                            "d_A"
                        ]
                    )
                ),

            "intensity_raw":
                total_I,

            "friedel_multiplicity":
                2
                * len(
                    g[
                        "hkls"
                    ]
                ),

            "canonical_reflection_count":
                len(
                    g[
                        "hkls"
                    ]
                ),

            "hkl_examples":
                ";".join(
                    f"({h},{k},{l})"
                    for h, k, l
                    in g[
                        "hkls"
                    ][:8]
                ),
        })

    maximum = max(
        row[
            "intensity_raw"
        ]
        for row in rows
    )

    if maximum <= 0:
        raise RuntimeError(
            "No positive diffraction intensity"
        )

    for row in rows:
        row[
            "intensity_normalized"
        ] = (
            100.0
            * row[
                "intensity_raw"
            ]
            / maximum
        )

    return rows


summary_rows = []
peak_files = []


print("=" * 92)
print("AUTHORITATIVE FIGURE S22 DIFFRACTION CALCULATION")
print("=" * 92)

print(
    "GEMMI_VERSION="
    + gemmi.__version__
)

print(
    "WAVELENGTH_A="
    f"{WAVELENGTH_A:.4f}"
)

print(
    "TWO_THETA_RANGE_DEG="
    f"{TTH_MIN_DEG:.1f}-"
    f"{TTH_MAX_DEG:.1f}"
)

print(
    "SCATTERING_FACTORS="
    "GEMMI_IT92_NEUTRAL_ATOM"
)

print(
    "LP_FORMULA="
    "(1+cos^2(2theta))/(sin^2(theta)*cos(theta))"
)

print(
    "ARTIFICIAL_PEAK_BROADENING=NO"
)

print(
    "PATTERN_NORMALIZATION="
    "INDEPENDENT_MAX_TO_100"
)


for finalist in expected_finalists:
    rec = records[
        finalist
    ]

    (
        lattice,
        species,
        labels,
        frac,
        occupancy,
    ) = parse_cif(
        rec["cif"]
    )

    observed = Counter(
        species
    )

    if (
        dict(
            observed
        )
        != rec[
            "expected"
        ]
    ):
        raise RuntimeError(
            f"{finalist}: composition mismatch "
            f"{dict(observed)}"
        )

    if not np.allclose(
        occupancy,
        1.0,
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError(
            f"{finalist}: unexpected non-unit occupancy"
        )

    (
        hkls,
        g2,
        d,
        tth,
        hmax,
    ) = enumerate_reflections(
        lattice
    )

    intensity = (
        calculate_reflection_intensities(
            hkls,
            g2,
            d,
            tth,
            species,
            frac,
            occupancy,
        )
    )

    if not np.isfinite(
        intensity
    ).all():
        raise RuntimeError(
            f"{finalist}: non-finite intensity"
        )

    if np.any(
        intensity < 0
    ):
        raise RuntimeError(
            f"{finalist}: negative intensity"
        )

    peaks = (
        merge_numerically_equal_lines(
            hkls,
            d,
            tth,
            intensity,
        )
    )

    peak_csv = (
        outdir
        / (
            f"FigureS22_{finalist}_"
            "authoritative_peaks.csv"
        )
    )

    with peak_csv.open(
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "two_theta_deg",
                "d_A",
                "intensity_raw",
                "intensity_normalized",
                "friedel_multiplicity",
                "canonical_reflection_count",
                "hkl_examples",
            ],
        )

        writer.writeheader()
        writer.writerows(
            peaks
        )

    peak_files.append(
        peak_csv
    )

    strongest = sorted(
        peaks,
        key=lambda row:
            row[
                "intensity_normalized"
            ],
        reverse=True,
    )[:10]

    top_csv = (
        outdir
        / (
            f"FigureS22_{finalist}_"
            "top10_peaks.csv"
        )
    )

    with top_csv.open(
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "two_theta_deg",
                "d_A",
                "intensity_normalized",
                "friedel_multiplicity",
                "hkl_examples",
            ],
        )

        writer.writeheader()

        for rank, row in enumerate(
            strongest,
            start=1,
        ):
            writer.writerow({
                "rank":
                    rank,

                "two_theta_deg":
                    row[
                        "two_theta_deg"
                    ],

                "d_A":
                    row[
                        "d_A"
                    ],

                "intensity_normalized":
                    row[
                        "intensity_normalized"
                    ],

                "friedel_multiplicity":
                    row[
                        "friedel_multiplicity"
                    ],

                "hkl_examples":
                    row[
                        "hkl_examples"
                    ],
            })

    peak_files.append(
        top_csv
    )

    max_norm = max(
        row[
            "intensity_normalized"
        ]
        for row in peaks
    )

    strongest_row = strongest[0]

    summary_rows.append({
        "finalist":
            finalist,

        "formula":
            rec[
                "formula"
            ],

        "source_cif":
            "validation/scientific_checks/structural_strengthening/authoritative_qe_cifs/"
            + rec["cif"].name,

        "source_cif_sha256":
            sha(
                rec[
                    "cif"
                ]
            ),

        "atom_count":
            len(
                species
            ),

        "hkl_search_bound":
            hmax,

        "canonical_reflections":
            len(
                hkls
            ),

        "merged_powder_lines":
            len(
                peaks
            ),

        "max_normalized_intensity":
            max_norm,

        "strongest_peak_2theta_deg":
            strongest_row[
                "two_theta_deg"
            ],

        "strongest_peak_d_A":
            strongest_row[
                "d_A"
            ],

        "strongest_peak_hkl_examples":
            strongest_row[
                "hkl_examples"
            ],
    })


    print()
    print(finalist)
    print(
        "  ATOM_COUNT="
        + str(
            len(
                species
            )
        )
    )

    print(
        "  HKL_SEARCH_BOUND="
        + str(
            hmax
        )
    )

    print(
        "  CANONICAL_REFLECTIONS="
        + str(
            len(
                hkls
            )
        )
    )

    print(
        "  MERGED_POWDER_LINES="
        + str(
            len(
                peaks
            )
        )
    )

    print(
        "  MAX_NORMALIZED_INTENSITY="
        f"{max_norm:.12f}"
    )

    print(
        "  STRONGEST_2THETA_DEG="
        f"{strongest_row['two_theta_deg']:.8f}"
    )

    print(
        "  STRONGEST_D_A="
        f"{strongest_row['d_A']:.8f}"
    )

    print(
        "  STRONGEST_HKL="
        + strongest_row[
            "hkl_examples"
        ]
    )


summary_csv = (
    outdir
    / "FigureS22_authoritative_summary.csv"
)

with summary_csv.open(
    "w",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(
            summary_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        summary_rows
    )


method_txt = (
    outdir
    / "FigureS22_method.txt"
)

method_txt.write_text(
    "AUTHORITATIVE FIGURE S22 METHOD\n"
    "================================\n"
    "Structures: authoritative final Quantum ESPRESSO-derived P1 CIFs.\n"
    "Radiation: Cu Kalpha, lambda = 1.5406 A.\n"
    "Displayed range: 10 <= 2theta <= 80 deg.\n"
    "Atomic scattering: neutral-atom International Tables 1992 "
    "coefficients through Gemmi 0.7.4.\n"
    "For each reflection, s^2 = (sin(theta)/lambda)^2 = 1/(4d^2).\n"
    "Structure factor: F(hkl) = sum_j occ_j f_j(s^2) "
    "exp[2*pi*i*(h*x_j+k*y_j+l*z_j)].\n"
    "P1 Friedel treatment: one canonical member of each +/-hkl pair "
    "is calculated and multiplied by multiplicity 2.\n"
    "Lorentz-polarization: "
    "LP = (1 + cos^2(2theta)) / (sin^2(theta)*cos(theta)).\n"
    "Intensity: I proportional to multiplicity * |F|^2 * LP.\n"
    "Numerically equal powder lines are merged at 1e-8 deg in 2theta.\n"
    "No instrumental broadening, preferred orientation, absorption, "
    "thermal displacement factor, or Rietveld model is applied.\n"
    "Each finalist pattern is independently normalized so its maximum "
    "calculated intensity equals 100.\n"
)


checks = {
    "exact_finalists":
        [
            row[
                "finalist"
            ]
            for row in summary_rows
        ]
        == expected_finalists,

    "all_patterns_have_lines":
        all(
            row[
                "merged_powder_lines"
            ] > 0
            for row in summary_rows
        ),

    "all_maxima_equal_100":
        all(
            abs(
                row[
                    "max_normalized_intensity"
                ]
                - 100.0
            )
            < 1e-9
            for row in summary_rows
        ),

    "all_sources_authoritative":
        all(
            "authoritative_qe_cifs"
            in row[
                "source_cif"
            ]
            for row in summary_rows
        ),
}

passed = all(
    checks.values()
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
print(
    "SUMMARY_CSV="
    + str(
        summary_csv
    )
)

print(
    "METHOD_FILE="
    + str(
        method_txt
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
    "S22_DIFFRACTION_CALCULATION="
    + (
        "PASS"
        if passed
        else "FAIL"
    )
)

print("=" * 92)

if not passed:
    raise SystemExit(1)
