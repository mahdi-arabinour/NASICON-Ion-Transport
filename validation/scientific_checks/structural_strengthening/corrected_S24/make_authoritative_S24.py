from pathlib import Path
from collections import Counter
import csv
import hashlib
import itertools
import math
import sys

import numpy as np
from scipy.spatial import ConvexHull, QhullError

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


root = Path(sys.argv[1])
cifdir = Path(sys.argv[2])
outdir = Path(sys.argv[3])


records = {
    "F1": {
        "cif":
            cifdir / "F1_QE_final_authoritative.cif",
        "formula":
            r"Na$_{3.45}$In$_{0.05}$Zr$_{1.95}$Si$_{2.4}$P$_{0.6}$O$_{12}$",
        "modifier":
            "In",
        "framework":
            {"Zr"},
        "expected":
            {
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
            r"Na$_{3.45}$Ga$_{0.05}$Zr$_{1.95}$Si$_{2.4}$P$_{0.6}$O$_{12}$",
        "modifier":
            "Ga",
        "framework":
            {"Zr"},
        "expected":
            {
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
            r"Na$_{3.3}$Ca$_{0.05}$Zr$_{1.95}$Si$_{2.2}$P$_{0.8}$O$_{12}$",
        "modifier":
            "Ca",
        "framework":
            {"Zr"},
        "expected":
            {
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
            r"Na$_{3.4}$Hf$_{1.9}$Zn$_{0.1}$Si$_{2.2}$P$_{0.8}$O$_{12}$",
        "modifier":
            "Zn",
        "framework":
            {"Hf"},
        "expected":
            {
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

translations = np.array(
    list(
        itertools.product(
            [-1, 0, 1],
            repeat=3,
        )
    ),
    dtype=float,
)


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

    cx = (
        c
        * math.cos(beta)
    )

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

    for line in lines[start:]:
        p = line.split()

        if len(p) < 7:
            continue

        try:
            f = np.array([
                float(p[3]),
                float(p[4]),
                float(p[5]),
            ])
        except ValueError:
            continue

        species.append(
            p[0]
        )

        labels.append(
            p[1]
        )

        frac.append(
            f
        )

    return (
        lattice,
        species,
        labels,
        np.asarray(
            frac,
            dtype=float,
        ),
    )


def shortest_vector(
    delta_frac,
    lattice,
):
    candidate_frac = (
        delta_frac[None, :]
        + translations
    )

    candidate_cart = (
        candidate_frac
        @ lattice
    )

    norm2 = np.sum(
        candidate_cart
        * candidate_cart,
        axis=1,
    )

    return candidate_cart[
        int(
            np.argmin(
                norm2
            )
        )
    ]


def nearest_oxygen_vectors(
    center_index,
    oxygen_indices,
    frac,
    lattice,
    n,
):
    rows = []

    for oi in oxygen_indices:
        vec = shortest_vector(
            frac[oi]
            - frac[center_index],
            lattice,
        )

        rows.append(
            (
                float(
                    np.linalg.norm(
                        vec
                    )
                ),
                oi,
                vec,
            )
        )

    rows.sort(
        key=lambda x: x[0]
    )

    return rows[:n]


def cell_edges(lattice):
    coeffs = np.array(
        list(
            itertools.product(
                [0, 1],
                repeat=3,
            )
        ),
        dtype=float,
    )

    corners = (
        coeffs @ lattice
    )

    edges = []

    for i in range(
        len(coeffs)
    ):
        for j in range(
            i + 1,
            len(coeffs),
        ):
            if (
                np.sum(
                    np.abs(
                        coeffs[i]
                        - coeffs[j]
                    )
                )
                == 1
            ):
                edges.append(
                    (
                        corners[i],
                        corners[j],
                    )
                )

    return (
        corners,
        edges,
    )


def add_polyhedron(
    ax,
    vertices,
    facecolor,
    alpha,
):
    vertices = np.asarray(
        vertices,
        dtype=float,
    )

    hull = ConvexHull(
        vertices
    )

    faces = [
        vertices[simplex]
        for simplex
        in hull.simplices
    ]

    poly = Poly3DCollection(
        faces,
        facecolors=facecolor,
        edgecolors=(
            0.1,
            0.1,
            0.1,
            0.20,
        ),
        linewidths=0.20,
        alpha=alpha,
    )

    ax.add_collection3d(
        poly
    )

    return float(
        hull.volume
    )


audit_rows = []
panel_data = {}


for finalist in expected_finalists:
    rec = records[
        finalist
    ]

    if not rec["cif"].is_file():
        raise FileNotFoundError(
            rec["cif"]
        )

    (
        lattice,
        species,
        labels,
        frac,
    ) = parse_cif(
        rec["cif"]
    )

    counts = Counter(
        species
    )

    if dict(counts) != rec["expected"]:
        raise RuntimeError(
            f"{finalist}: composition mismatch. "
            f"Observed={dict(counts)} "
            f"Expected={rec['expected']}"
        )

    cart = (
        frac @ lattice
    )

    oxygen = [
        i
        for i, s
        in enumerate(species)
        if s == "O"
    ]

    tetra_centers = [
        i
        for i, s
        in enumerate(species)
        if s in {
            "Si",
            "P",
        }
    ]

    framework_centers = [
        i
        for i, s
        in enumerate(species)
        if s in rec["framework"]
    ]

    modifier_centers = [
        i
        for i, s
        in enumerate(species)
        if s == rec["modifier"]
    ]

    sodium = [
        i
        for i, s
        in enumerate(species)
        if s == "Na"
    ]

    polyhedra = []
    all_plot_points = [
        cart
    ]

    # --------------------------------------------------------
    # SiO4 and PO4 tetrahedra
    # --------------------------------------------------------

    for ci in tetra_centers:
        shell = (
            nearest_oxygen_vectors(
                ci,
                oxygen,
                frac,
                lattice,
                n=4,
            )
        )

        if len(shell) != 4:
            raise RuntimeError(
                f"{finalist}: incomplete tetrahedron"
            )

        center = cart[ci]

        vertices = np.array([
            center + row[2]
            for row in shell
        ])

        try:
            hv = float(
                ConvexHull(
                    vertices
                ).volume
            )
        except QhullError:
            hv = float("nan")

        if (
            not np.isfinite(hv)
            or hv <= 0
        ):
            raise RuntimeError(
                f"{finalist}: degenerate "
                f"{species[ci]} tetrahedron "
                f"at {labels[ci]}"
            )

        family = (
            "SiO4"
            if species[ci] == "Si"
            else "PO4"
        )

        polyhedra.append(
            {
                "center_index":
                    ci,
                "center_label":
                    labels[ci],
                "family":
                    family,
                "n_O":
                    4,
                "vertices":
                    vertices,
                "min_MO_A":
                    min(
                        row[0]
                        for row in shell
                    ),
                "max_MO_A":
                    max(
                        row[0]
                        for row in shell
                    ),
                "hull_A3":
                    hv,
            }
        )

        all_plot_points.append(
            vertices
        )


    # --------------------------------------------------------
    # Zr/Hf O6 framework polyhedra
    # --------------------------------------------------------

    for ci in framework_centers:
        shell = (
            nearest_oxygen_vectors(
                ci,
                oxygen,
                frac,
                lattice,
                n=6,
            )
        )

        if len(shell) != 6:
            raise RuntimeError(
                f"{finalist}: incomplete framework O6 shell"
            )

        center = cart[ci]

        vertices = np.array([
            center + row[2]
            for row in shell
        ])

        try:
            hv = float(
                ConvexHull(
                    vertices
                ).volume
            )
        except QhullError:
            hv = float("nan")

        if (
            not np.isfinite(hv)
            or hv <= 0
        ):
            raise RuntimeError(
                f"{finalist}: degenerate "
                f"{species[ci]} O6 polyhedron "
                f"at {labels[ci]}"
            )

        polyhedra.append(
            {
                "center_index":
                    ci,
                "center_label":
                    labels[ci],
                "family":
                    f"{species[ci]}O6",
                "n_O":
                    6,
                "vertices":
                    vertices,
                "min_MO_A":
                    min(
                        row[0]
                        for row in shell
                    ),
                "max_MO_A":
                    max(
                        row[0]
                        for row in shell
                    ),
                "hull_A3":
                    hv,
            }
        )

        all_plot_points.append(
            vertices
        )


    # --------------------------------------------------------
    # Modifier nearest-six-O visualization
    # --------------------------------------------------------

    for ci in modifier_centers:
        shell = (
            nearest_oxygen_vectors(
                ci,
                oxygen,
                frac,
                lattice,
                n=6,
            )
        )

        if len(shell) != 6:
            raise RuntimeError(
                f"{finalist}: incomplete modifier O6 shell"
            )

        center = cart[ci]

        vertices = np.array([
            center + row[2]
            for row in shell
        ])

        try:
            hv = float(
                ConvexHull(
                    vertices
                ).volume
            )
        except QhullError:
            hv = float("nan")

        if (
            not np.isfinite(hv)
            or hv <= 0
        ):
            raise RuntimeError(
                f"{finalist}: degenerate modifier shell "
                f"at {labels[ci]}"
            )

        polyhedra.append(
            {
                "center_index":
                    ci,
                "center_label":
                    labels[ci],
                "family":
                    f"{rec['modifier']}O6",
                "n_O":
                    6,
                "vertices":
                    vertices,
                "min_MO_A":
                    min(
                        row[0]
                        for row in shell
                    ),
                "max_MO_A":
                    max(
                        row[0]
                        for row in shell
                    ),
                "hull_A3":
                    hv,
            }
        )

        all_plot_points.append(
            vertices
        )


    (
        corners,
        edges,
    ) = cell_edges(
        lattice
    )

    all_plot_points.append(
        corners
    )

    combined = np.vstack(
        all_plot_points
    )

    panel_data[
        finalist
    ] = {
        "lattice":
            lattice,
        "species":
            species,
        "labels":
            labels,
        "frac":
            frac,
        "cart":
            cart,
        "oxygen":
            oxygen,
        "sodium":
            sodium,
        "modifier_centers":
            modifier_centers,
        "polyhedra":
            polyhedra,
        "corners":
            corners,
        "edges":
            edges,
        "bounds_min":
            np.min(
                combined,
                axis=0,
            ),
        "bounds_max":
            np.max(
                combined,
                axis=0,
            ),
    }


    for item in polyhedra:
        audit_rows.append({
            "finalist":
                finalist,

            "center_label":
                item[
                    "center_label"
                ],

            "family":
                item[
                    "family"
                ],

            "n_O":
                item[
                    "n_O"
                ],

            "min_center_O_A":
                item[
                    "min_MO_A"
                ],

            "max_center_O_A":
                item[
                    "max_MO_A"
                ],

            "polyhedron_hull_A3":
                item[
                    "hull_A3"
                ],
        })


audit_csv = (
    outdir
    / "FigureS24_polyhedron_audit.csv"
)

with audit_csv.open(
    "w",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(
            audit_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        audit_rows
    )


# ------------------------------------------------------------
# Rendering
# ------------------------------------------------------------

framework_color = "#7aa6c2"
si_color = "#8f79c6"
p_color = "#e6a44f"
modifier_color = "#cf4c72"
na_color = "#4aa99b"
o_color = "#d45a54"
cell_color = "#444444"


fig = plt.figure(
    figsize=(10.5, 9.2)
)


for panel_index, finalist in enumerate(
    expected_finalists,
    start=1,
):
    rec = records[
        finalist
    ]

    data = panel_data[
        finalist
    ]

    ax = fig.add_subplot(
        2,
        2,
        panel_index,
        projection="3d",
    )

    ax.set_proj_type(
        "ortho"
    )

    ax.view_init(
        elev=20,
        azim=-58,
    )

    # Polyhedra
    for item in data[
        "polyhedra"
    ]:
        family = item[
            "family"
        ]

        if family == "SiO4":
            color = si_color
            alpha = 0.30

        elif family == "PO4":
            color = p_color
            alpha = 0.36

        elif (
            family.startswith("Zr")
            or family.startswith("Hf")
        ):
            color = framework_color
            alpha = 0.22

        else:
            color = modifier_color
            alpha = 0.55

        add_polyhedron(
            ax,
            item["vertices"],
            color,
            alpha,
        )


    cart = data[
        "cart"
    ]

    oxygen = data[
        "oxygen"
    ]

    sodium = data[
        "sodium"
    ]

    modifiers = data[
        "modifier_centers"
    ]


    # Oxygen points
    Oxyz = cart[
        oxygen
    ]

    ax.scatter(
        Oxyz[:, 0],
        Oxyz[:, 1],
        Oxyz[:, 2],
        s=2,
        c=o_color,
        alpha=0.20,
        depthshade=False,
    )


    # Sodium points
    Naxyz = cart[
        sodium
    ]

    ax.scatter(
        Naxyz[:, 0],
        Naxyz[:, 1],
        Naxyz[:, 2],
        s=8,
        c=na_color,
        alpha=0.75,
        depthshade=False,
    )


    # Modifier point(s)
    Mxyz = cart[
        modifiers
    ]

    ax.scatter(
        Mxyz[:, 0],
        Mxyz[:, 1],
        Mxyz[:, 2],
        s=42,
        c=modifier_color,
        edgecolors="black",
        linewidths=0.45,
        alpha=1.0,
        depthshade=False,
    )


    # Cell edges
    for p0, p1 in data[
        "edges"
    ]:
        ax.plot(
            [
                p0[0],
                p1[0],
            ],
            [
                p0[1],
                p1[1],
            ],
            [
                p0[2],
                p1[2],
            ],
            linewidth=0.70,
            c=cell_color,
            alpha=0.75,
        )


    lower = data[
        "bounds_min"
    ]

    upper = data[
        "bounds_max"
    ]

    span = (
        upper - lower
    )

    pad = (
        0.025
        * np.max(span)
    )

    ax.set_xlim(
        lower[0] - pad,
        upper[0] + pad,
    )

    ax.set_ylim(
        lower[1] - pad,
        upper[1] + pad,
    )

    ax.set_zlim(
        lower[2] - pad,
        upper[2] + pad,
    )

    ax.set_box_aspect(
        np.maximum(
            span,
            1e-6,
        )
    )

    panel_letter = (
        "abcd"[
            panel_index - 1
        ]
    )

    ax.set_title(
        f"({panel_letter}) {finalist}  "
        + rec["formula"],
        fontsize=9,
        pad=5,
    )

    ax.set_axis_off()


legend_handles = [
    Patch(
        facecolor=framework_color,
        alpha=0.35,
        label="Zr/Hf–O$_6$ framework",
    ),

    Patch(
        facecolor=si_color,
        alpha=0.45,
        label="SiO$_4$",
    ),

    Patch(
        facecolor=p_color,
        alpha=0.50,
        label="PO$_4$",
    ),

    Patch(
        facecolor=modifier_color,
        alpha=0.65,
        label="Dilute modifier–O$_6$",
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="None",
        markerfacecolor=na_color,
        markeredgecolor=na_color,
        markersize=5,
        label="Na",
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="None",
        markerfacecolor=o_color,
        markeredgecolor=o_color,
        markersize=4,
        label="O",
    ),
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=6,
    frameon=False,
    fontsize=8,
    bbox_to_anchor=(
        0.5,
        0.018,
    ),
)

fig.subplots_adjust(
    left=0.02,
    right=0.98,
    top=0.96,
    bottom=0.10,
    wspace=0.02,
    hspace=0.08,
)


pdf = (
    outdir
    / "FigureS24_authoritative_polyhedral_structures.pdf"
)

png = (
    outdir
    / "FigureS24_authoritative_polyhedral_structures.png"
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


# ------------------------------------------------------------
# Individual panels for inspection/reuse
# ------------------------------------------------------------

individual_paths = []

for finalist in expected_finalists:
    rec = records[
        finalist
    ]

    data = panel_data[
        finalist
    ]

    fig = plt.figure(
        figsize=(5.0, 4.7)
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    ax.set_proj_type(
        "ortho"
    )

    ax.view_init(
        elev=20,
        azim=-58,
    )

    for item in data[
        "polyhedra"
    ]:
        family = item[
            "family"
        ]

        if family == "SiO4":
            color = si_color
            alpha = 0.30

        elif family == "PO4":
            color = p_color
            alpha = 0.36

        elif (
            family.startswith("Zr")
            or family.startswith("Hf")
        ):
            color = framework_color
            alpha = 0.22

        else:
            color = modifier_color
            alpha = 0.55

        add_polyhedron(
            ax,
            item["vertices"],
            color,
            alpha,
        )

    cart = data[
        "cart"
    ]

    oxygen = data[
        "oxygen"
    ]

    sodium = data[
        "sodium"
    ]

    modifiers = data[
        "modifier_centers"
    ]

    Oxyz = cart[
        oxygen
    ]

    Naxyz = cart[
        sodium
    ]

    Mxyz = cart[
        modifiers
    ]

    ax.scatter(
        Oxyz[:, 0],
        Oxyz[:, 1],
        Oxyz[:, 2],
        s=2,
        c=o_color,
        alpha=0.20,
        depthshade=False,
    )

    ax.scatter(
        Naxyz[:, 0],
        Naxyz[:, 1],
        Naxyz[:, 2],
        s=8,
        c=na_color,
        alpha=0.75,
        depthshade=False,
    )

    ax.scatter(
        Mxyz[:, 0],
        Mxyz[:, 1],
        Mxyz[:, 2],
        s=45,
        c=modifier_color,
        edgecolors="black",
        linewidths=0.45,
        depthshade=False,
    )

    for p0, p1 in data[
        "edges"
    ]:
        ax.plot(
            [
                p0[0],
                p1[0],
            ],
            [
                p0[1],
                p1[1],
            ],
            [
                p0[2],
                p1[2],
            ],
            linewidth=0.70,
            c=cell_color,
            alpha=0.75,
        )

    lower = data[
        "bounds_min"
    ]

    upper = data[
        "bounds_max"
    ]

    span = (
        upper - lower
    )

    pad = (
        0.025
        * np.max(span)
    )

    ax.set_xlim(
        lower[0] - pad,
        upper[0] + pad,
    )

    ax.set_ylim(
        lower[1] - pad,
        upper[1] + pad,
    )

    ax.set_zlim(
        lower[2] - pad,
        upper[2] + pad,
    )

    ax.set_box_aspect(
        np.maximum(
            span,
            1e-6,
        )
    )

    ax.set_title(
        f"{finalist}  "
        + rec["formula"],
        fontsize=10,
    )

    ax.set_axis_off()

    fig.tight_layout()

    panel_path = (
        outdir
        / f"FigureS24_{finalist}_authoritative.png"
    )

    fig.savefig(
        panel_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    individual_paths.append(
        panel_path
    )


caption = (
    outdir
    / "FigureS24_caption.txt"
)

caption.write_text(
    "Figure S24. Accepted DFT-relaxed explicit supercells of "
    "F1, F2, F3, and F5 reconstructed from the authoritative "
    "final Quantum ESPRESSO geometries; F4 is omitted because "
    "no accepted converged DFT geometry exists. For visualization, "
    "Si/P polyhedra are constructed from the four nearest O atoms, "
    "whereas Zr/Hf and dilute-modifier polyhedra are constructed "
    "from the six nearest O atoms. Na and O positions and the P1 "
    "supercell edges are also shown. The polyhedral rendering is a "
    "geometric visualization of the retained structures rather than "
    "an independent coordination analysis. The quantitative matched "
    "F1/F2 local-environment comparison is reported in main-text "
    "Figure 5.\n"
)


# ------------------------------------------------------------
# Validation report
# ------------------------------------------------------------

audit_df = audit_rows

family_counts = {}

for row in audit_rows:
    key = (
        row["finalist"],
        row["family"],
    )

    family_counts[key] = (
        family_counts.get(
            key,
            0,
        )
        + 1
    )


checks = {
    "exact_finalists":
        list(
            panel_data.keys()
        )
        == expected_finalists,

    "all_compositions_match":
        True,

    "all_polyhedra_non_degenerate":
        all(
            np.isfinite(
                row[
                    "polyhedron_hull_A3"
                ]
            )
            and row[
                "polyhedron_hull_A3"
            ] > 0
            for row in audit_rows
        ),

    "all_shell_distances_positive":
        all(
            row[
                "min_center_O_A"
            ] > 0
            and row[
                "max_center_O_A"
            ] > 0
            for row in audit_rows
        ),

    "F4_absent":
        "F4"
        not in panel_data,
}


# Expected polyhedron count:
# 60 Si/P tetrahedra + 40 M-site O6 polyhedra
# for every accepted finalist.
poly_counts = {
    finalist:
        sum(
            1
            for row in audit_rows
            if row[
                "finalist"
            ]
            == finalist
        )
    for finalist
    in expected_finalists
}

checks[
    "100_polyhedra_per_finalist"
] = all(
    poly_counts[
        finalist
    ] == 100
    for finalist
    in expected_finalists
)

passed = all(
    checks.values()
)


report = (
    outdir
    / "FigureS24_generation_report.txt"
)

with report.open(
    "w"
) as f:
    f.write(
        "AUTHORITATIVE FIGURE S24\n"
    )

    f.write(
        "========================\n\n"
    )

    f.write(
        "Visualization only; no scientific simulation executed.\n"
    )

    f.write(
        "Si/P rendering: four nearest O.\n"
    )

    f.write(
        "Zr/Hf/modifier rendering: six nearest O.\n\n"
    )

    for finalist in expected_finalists:
        rec = records[
            finalist
        ]

        rows = [
            row
            for row in audit_rows
            if row[
                "finalist"
            ]
            == finalist
        ]

        f.write(
            f"{finalist}\n"
        )

        f.write(
            f"  CIF={rec['cif']}\n"
        )

        f.write(
            f"  CIF_SHA256={sha(rec['cif'])}\n"
        )

        f.write(
            f"  POLYHEDRA={len(rows)}\n"
        )

        f.write(
            f"  MIN_CENTER_O_A="
            f"{min(row['min_center_O_A'] for row in rows):.6f}\n"
        )

        f.write(
            f"  MAX_CENTER_O_A="
            f"{max(row['max_center_O_A'] for row in rows):.6f}\n\n"
        )

    f.write(
        "SCIENTIFIC_SIMULATION_RUN=NO\n"
    )

    f.write(
        "CPU_POSTPROCESSING_ONLY=YES\n"
    )

    f.write(
        "SEALED_V2_MODIFIED=NO\n"
    )


print("=" * 90)
print("AUTHORITATIVE FIGURE S24")
print("=" * 90)

for finalist in expected_finalists:
    rec = records[
        finalist
    ]

    rows = [
        row
        for row in audit_rows
        if row[
            "finalist"
        ]
        == finalist
    ]

    print()
    print(finalist)

    print(
        "  SOURCE_CIF="
        + str(
            rec[
                "cif"
            ]
        )
    )

    print(
        "  SOURCE_CIF_SHA256="
        + sha(
            rec[
                "cif"
            ]
        )
    )

    print(
        "  POLYHEDRON_COUNT="
        + str(
            len(rows)
        )
    )

    print(
        "  MIN_CENTER_O_A="
        f"{min(row['min_center_O_A'] for row in rows):.6f}"
    )

    print(
        "  MAX_CENTER_O_A="
        f"{max(row['max_center_O_A'] for row in rows):.6f}"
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

all_outputs = [
    audit_csv,
    pdf,
    png,
    caption,
    report,
] + individual_paths

for path in all_outputs:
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
    "FIGURES24_REGENERATION="
    + (
        "PASS"
        if passed
        else "FAIL"
    )
)

print("=" * 90)

if not passed:
    raise SystemExit(1)
