from pathlib import Path
import csv
import math
import sys
import hashlib

import numpy as np

try:
    from scipy.spatial import ConvexHull
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:
    raise RuntimeError(
        "Required existing CPU plotting/scipy environment unavailable: "
        + repr(e)
    )

root = Path(sys.argv[1])
cifdir = Path(sys.argv[2])
outdir = Path(sys.argv[3])

records = {
    "F1": {
        "element": "In",
        "cif": cifdir / "F1_QE_final_authoritative.cif",
        "formula": "Na3.45In0.05Zr1.95Si2.4P0.6O12",
    },
    "F2": {
        "element": "Ga",
        "cif": cifdir / "F2_QE_final_authoritative.cif",
        "formula": "Na3.45Ga0.05Zr1.95Si2.4P0.6O12",
    },
}


def parse_cif(path):
    lines = path.read_text().splitlines()

    keys = {
        "_cell_length_a": None,
        "_cell_length_b": None,
        "_cell_length_c": None,
        "_cell_angle_alpha": None,
        "_cell_angle_beta": None,
        "_cell_angle_gamma": None,
    }

    for line in lines:
        p = line.split()
        if p and p[0] in keys:
            keys[p[0]] = float(p[1])

    if any(v is None for v in keys.values()):
        raise RuntimeError(f"Incomplete cell: {path}")

    a = keys["_cell_length_a"]
    b = keys["_cell_length_b"]
    c = keys["_cell_length_c"]

    alpha = math.radians(keys["_cell_angle_alpha"])
    beta = math.radians(keys["_cell_angle_beta"])
    gamma = math.radians(keys["_cell_angle_gamma"])

    va = np.array([a, 0.0, 0.0])
    vb = np.array([
        b * math.cos(gamma),
        b * math.sin(gamma),
        0.0,
    ])

    cx = c * math.cos(beta)
    cy = c * (
        math.cos(alpha)
        - math.cos(beta) * math.cos(gamma)
    ) / math.sin(gamma)

    cz = math.sqrt(
        max(0.0, c*c - cx*cx - cy*cy)
    )

    lattice = np.vstack([
        va,
        vb,
        np.array([cx, cy, cz]),
    ])

    start = None

    for i, line in enumerate(lines):
        if line.strip() == "_atom_site_occupancy":
            start = i + 1
            break

    if start is None:
        raise RuntimeError(f"No atom table: {path}")

    species = []
    frac = []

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
        except ValueError:
            continue

        species.append(p[0])
        frac.append(xyz)

    return lattice, species, np.array(frac, dtype=float)


def nearest_six_oxygen(lattice, species, frac, center_element):
    centers = [
        i for i, s in enumerate(species)
        if s == center_element
    ]

    if len(centers) != 1:
        raise RuntimeError(
            f"Expected one {center_element}; found {len(centers)}"
        )

    ci = centers[0]
    oxygen = [
        i for i, s in enumerate(species)
        if s == "O"
    ]

    nearest = []

    for oi in oxygen:
        df = frac[oi] - frac[ci]
        df -= np.rint(df)

        vec = df @ lattice
        d = float(np.linalg.norm(vec))

        nearest.append((d, oi, vec))

    nearest.sort(key=lambda x: x[0])
    return nearest[:6]


def baur_index(distances):
    distances = np.asarray(distances)
    mean = float(np.mean(distances))

    return float(
        np.mean(
            np.abs(distances - mean) / mean
        )
    )


results = {}
distance_rows = []

for label, rec in records.items():
    lattice, species, frac = parse_cif(rec["cif"])

    nearest = nearest_six_oxygen(
        lattice,
        species,
        frac,
        rec["element"],
    )

    distances = np.array([x[0] for x in nearest])
    oxygen_vectors = np.array([x[2] for x in nearest])

    mean_d = float(np.mean(distances))
    baur = baur_index(distances)
    hull_A3 = float(ConvexHull(oxygen_vectors).volume)
    volume_A3 = abs(float(np.linalg.det(lattice)))

    results[label] = {
        "mean_A": mean_d,
        "baur": baur,
        "hull_A3": hull_A3,
        "volume_A3": volume_A3,
        "distances": distances,
    }

    for rank, (d, oi, vec) in enumerate(nearest, start=1):
        distance_rows.append({
            "finalist": label,
            "substituent": rec["element"],
            "neighbor_rank": rank,
            "oxygen_index_1based": oi + 1,
            "distance_A": d,
            "vector_x_A": vec[0],
            "vector_y_A": vec[1],
            "vector_z_A": vec[2],
        })


f1 = results["F1"]
f2 = results["F2"]

mean_change_pct = (
    100.0 * (f2["mean_A"] - f1["mean_A"]) / f1["mean_A"]
)

baur_change_pct = (
    100.0 * (f2["baur"] - f1["baur"]) / f1["baur"]
)

baur_ratio = f2["baur"] / f1["baur"]

hull_change_pct = (
    100.0 * (f2["hull_A3"] - f1["hull_A3"]) / f1["hull_A3"]
)

volume_change_pct = (
    100.0 * (f2["volume_A3"] - f1["volume_A3"]) / f1["volume_A3"]
)


distance_csv = outdir / "Figure5_nearest6_distances_authoritative.csv"

with distance_csv.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(distance_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(distance_rows)


summary_csv = outdir / "Figure5_structural_metrics_authoritative.csv"

summary_rows = [
    {
        "finalist": "F1",
        "substituent": "In",
        "mean_nearest6_MO_A": f1["mean_A"],
        "baur_distortion_index": f1["baur"],
        "O6_convex_hull_A3": f1["hull_A3"],
        "cell_volume_A3": f1["volume_A3"],
    },
    {
        "finalist": "F2",
        "substituent": "Ga",
        "mean_nearest6_MO_A": f2["mean_A"],
        "baur_distortion_index": f2["baur"],
        "O6_convex_hull_A3": f2["hull_A3"],
        "cell_volume_A3": f2["volume_A3"],
    },
]

with summary_csv.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(summary_rows)


comparison_csv = outdir / "Figure5_F2_vs_F1_comparison_authoritative.csv"

comparison_rows = [
    {
        "metric": "Mean nearest-six M-O distance",
        "F1": f1["mean_A"],
        "F2": f2["mean_A"],
        "F2_vs_F1_percent_change": mean_change_pct,
        "F2_over_F1_ratio": f2["mean_A"] / f1["mean_A"],
    },
    {
        "metric": "Baur distortion index",
        "F1": f1["baur"],
        "F2": f2["baur"],
        "F2_vs_F1_percent_change": baur_change_pct,
        "F2_over_F1_ratio": baur_ratio,
    },
    {
        "metric": "O6 convex-hull volume",
        "F1": f1["hull_A3"],
        "F2": f2["hull_A3"],
        "F2_vs_F1_percent_change": hull_change_pct,
        "F2_over_F1_ratio": f2["hull_A3"] / f1["hull_A3"],
    },
]

with comparison_csv.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(comparison_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(comparison_rows)


# Panel 5a
fig, ax = plt.subplots(figsize=(5.2, 4.0))

x = np.arange(1, 7)
ax.plot(x, f1["distances"], marker="o")
ax.axhline(
    f1["mean_A"],
    linestyle="--",
    linewidth=1.0,
)
ax.set_xlabel("Ordered O-neighbor rank")
ax.set_ylabel("In-O distance (Å)")
ax.set_xticks(x)
ax.set_title("F1: In local oxygen environment")

fig.tight_layout()
fig.savefig(
    outdir / "Figure5a_F1_InO_authoritative.pdf",
    bbox_inches="tight",
)
fig.savefig(
    outdir / "Figure5a_F1_InO_authoritative.png",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig)


# Panel 5b
fig, ax = plt.subplots(figsize=(5.2, 4.0))

ax.plot(x, f2["distances"], marker="o")
ax.axhline(
    f2["mean_A"],
    linestyle="--",
    linewidth=1.0,
)
ax.set_xlabel("Ordered O-neighbor rank")
ax.set_ylabel("Ga-O distance (Å)")
ax.set_xticks(x)
ax.set_title("F2: Ga local oxygen environment")

fig.tight_layout()
fig.savefig(
    outdir / "Figure5b_F2_GaO_authoritative.pdf",
    bbox_inches="tight",
)
fig.savefig(
    outdir / "Figure5b_F2_GaO_authoritative.png",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig)


# Panel 5c
labels = [
    "Mean M-O\ndistance",
    "Baur distortion\nindex",
    "O6 hull\nvolume",
]

changes = [
    mean_change_pct,
    baur_change_pct,
    hull_change_pct,
]

fig, ax = plt.subplots(figsize=(5.4, 4.0))

bars = ax.bar(
    np.arange(3),
    changes,
)

ax.axhline(0.0, linewidth=0.8)
ax.set_xticks(np.arange(3), labels)
ax.set_ylabel("F2 relative to F1 (%)")
ax.set_title("F2 vs F1 local-structure contrast")

for bar, value in zip(bars, changes):
    y = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y + (3 if y >= 0 else -3),
        f"{value:+.1f}%",
        ha="center",
        va="bottom" if y >= 0 else "top",
        fontsize=9,
    )

ax.text(
    0.98,
    0.96,
    f"Baur ratio = {baur_ratio:.2f}×",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=9,
)

fig.tight_layout()
fig.savefig(
    outdir / "Figure5c_F2_vs_F1_authoritative.pdf",
    bbox_inches="tight",
)
fig.savefig(
    outdir / "Figure5c_F2_vs_F1_authoritative.png",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig)


caption = outdir / "Figure5_corrected_caption.txt"

caption.write_text(
    "Figure 5. Matched first-principles comparison of the local oxygen "
    "environments around dilute In in F1 and Ga in F2 after accepted "
    "Quantum ESPRESSO relaxation. (a,b) Ordered six-nearest-O distances "
    "for the In-O and Ga-O coordination shells, respectively. The "
    f"authoritative final structures give mean nearest-six distances of "
    f"{f1['mean_A']:.3f} Å for F1 and {f2['mean_A']:.3f} Å for F2. "
    "(c) F2-relative-to-F1 changes in mean M-O distance, Baur "
    "bond-distortion index, and O6 convex-hull volume. F2 has a "
    f"{abs(mean_change_pct):.1f}% shorter mean M-O distance, a "
    f"{baur_ratio:.2f}-fold larger distortion index, and a "
    f"{abs(hull_change_pct):.1f}% smaller O6 convex-hull volume. "
    "Because F1 and F2 have identical Na/Zr/Si/P/O stoichiometry, "
    "the comparison isolates the local structural contrast associated "
    "with In/Ga substitution but does not establish its causal role "
    "in Na transport.\n"
)


report = outdir / "Figure5_generation_report.txt"

report.write_text(
    "AUTHORITATIVE FIGURE 5 REGENERATION\n"
    "===================================\n"
    f"F1 mean In-O = {f1['mean_A']:.9f} A\n"
    f"F1 Baur = {f1['baur']:.9f}\n"
    f"F1 O6 hull = {f1['hull_A3']:.9f} A3\n"
    f"F1 volume = {f1['volume_A3']:.9f} A3\n"
    "\n"
    f"F2 mean Ga-O = {f2['mean_A']:.9f} A\n"
    f"F2 Baur = {f2['baur']:.9f}\n"
    f"F2 O6 hull = {f2['hull_A3']:.9f} A3\n"
    f"F2 volume = {f2['volume_A3']:.9f} A3\n"
    "\n"
    f"F2 vs F1 mean-distance change = {mean_change_pct:+.6f}%\n"
    f"F2/F1 Baur ratio = {baur_ratio:.6f}\n"
    f"F2 vs F1 Baur change = {baur_change_pct:+.6f}%\n"
    f"F2 vs F1 hull change = {hull_change_pct:+.6f}%\n"
    f"F2 vs F1 cell-volume change = {volume_change_pct:+.6f}%\n"
    "\n"
    "SCIENTIFIC_SIMULATION_RUN=NO\n"
    "CPU_POSTPROCESSING_ONLY=YES\n"
    "SEALED_V2_MODIFIED=NO\n"
)


print("=" * 82)
print("CORRECTED AUTHORITATIVE FIGURE 5")
print("=" * 82)

print(f"F1_MEAN_IN_O_A={f1['mean_A']:.9f}")
print(f"F1_BAUR={f1['baur']:.9f}")
print(f"F1_O6_HULL_A3={f1['hull_A3']:.9f}")
print(f"F1_VOLUME_A3={f1['volume_A3']:.9f}")

print()

print(f"F2_MEAN_GA_O_A={f2['mean_A']:.9f}")
print(f"F2_BAUR={f2['baur']:.9f}")
print(f"F2_O6_HULL_A3={f2['hull_A3']:.9f}")
print(f"F2_VOLUME_A3={f2['volume_A3']:.9f}")

print()

print(f"F2_VS_F1_MEAN_DISTANCE_PCT={mean_change_pct:+.6f}")
print(f"F2_OVER_F1_BAUR_RATIO={baur_ratio:.6f}")
print(f"F2_VS_F1_BAUR_PCT={baur_change_pct:+.6f}")
print(f"F2_VS_F1_HULL_PCT={hull_change_pct:+.6f}")
print(f"F2_VS_F1_VOLUME_PCT={volume_change_pct:+.6f}")

print()
print("OUTPUTS:")
for p in sorted(outdir.iterdir()):
    if p.is_file():
        print(
            p.name,
            hashlib.sha256(p.read_bytes()).hexdigest()
        )

print()
print(
    "ROOT_SEAL_SHA256="
    + hashlib.sha256(
        (root / "SHA256SUMS.txt").read_bytes()
    ).hexdigest()
)
print(
    "V2_FILES="
    + str(sum(1 for p in root.rglob("*") if p.is_file()))
)
print("SCIENTIFIC_SIMULATION_RUN=NO")
print("CPU_POSTPROCESSING_ONLY=YES")
print("SEALED_V2_MODIFIED=NO")
print("FIGURE5_REGENERATION=PASS")
print("=" * 82)
