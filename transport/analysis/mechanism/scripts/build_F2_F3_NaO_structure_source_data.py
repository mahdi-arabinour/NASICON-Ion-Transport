import os
from pathlib import Path
import csv
import hashlib

import numpy as np
from ase.io.trajectory import Trajectory

REPO_ROOT = Path(
    os.environ.get(
        "NASICON_PIPELINE_ROOT",
        str(Path(__file__).resolve().parents[2]),
    )
).expanduser().resolve()

RAW_MD_ROOT = os.environ.get(
    "NASICON_MD_RUN_ROOT"
)

if not RAW_MD_ROOT:
    raise RuntimeError(
        "NASICON_MD_RUN_ROOT is required and must point "
        "to the external MD runs directory."
    )

RUN_ROOT = Path(
    RAW_MD_ROOT
).expanduser().resolve()

MECHANISM_ROOT = Path(
    os.environ.get(
        "NASICON_MECHANISM_OUTPUT_ROOT",
        str(REPO_ROOT / "mechanism" / "reproduced"),
    )
).expanduser().resolve()

OUT_ROOT = (
    MECHANISM_ROOT
    / "source_data"
)

PROD_START = 250

R_MAX_A = 6.0
DR_A = 0.02
RDF_EDGES = np.arange(
    0.0,
    R_MAX_A + 1e-12,
    DR_A,
)
RDF_CENTERS = 0.5 * (
    RDF_EDGES[:-1]
    + RDF_EDGES[1:]
)

SHELL_VOLUME = (
    4.0
    * np.pi
    / 3.0
    * (
        RDF_EDGES[1:] ** 3
        - RDF_EDGES[:-1] ** 3
    )
)

CUTOFFS_A = (
    3.85,
    3.95,
    4.05,
)

LOCKED_PRIMARY_CN = {
    ("F2", "20260811"): 11.136863,
    ("F2", "20260812"): 11.141207,
    ("F3", "20260811"): 11.111449,
    ("F3", "20260812"): 11.111101,
}

rdf_rows = []
summary_rows = []
distribution_rows = []

print("=" * 110)
print("F2/F3 800 K Na-O RDF AND COORDINATION ANALYSIS")
print("=" * 110)

for candidate in (
    "F2",
    "F3",
):

    paths = sorted(
        RUN_ROOT.glob(
            f"{candidate}_800K_seed2026081[12]/*/md.traj"
        )
    )

    if len(paths) != 2:
        raise RuntimeError(
            f"{candidate}: expected 2 trajectories, found {len(paths)}"
        )

    for path in paths:

        seed = path.parent.parent.name.split("seed")[-1]

        traj = Trajectory(
            str(path)
        )

        if len(traj) != 1251:
            raise RuntimeError(
                f"{path}: expected 1251 frames, found {len(traj)}"
            )

        ref = traj[0]

        symbols = np.array(
            ref.get_chemical_symbols()
        )

        na_idx = np.where(
            symbols == "Na"
        )[0]

        o_idx = np.where(
            symbols == "O"
        )[0]

        if len(o_idx) != 240:
            raise RuntimeError(
                f"{candidate} seed {seed}: "
                f"expected 240 O atoms, found {len(o_idx)}"
            )

        rdf_counts = np.zeros(
            len(RDF_CENTERS),
            dtype=np.int64,
        )

        rdf_expected = np.zeros(
            len(RDF_CENTERS),
            dtype=float,
        )

        cn_values = {
            cutoff: []
            for cutoff in CUTOFFS_A
        }

        production_frames = 0

        reference_cell = np.asarray(
            traj[PROD_START].cell.array,
            dtype=float,
        )

        max_cell_change = 0.0

        for frame_index in range(
            PROD_START,
            len(traj),
        ):

            atoms = traj[frame_index]

            current_symbols = np.array(
                atoms.get_chemical_symbols()
            )

            if not np.array_equal(
                current_symbols,
                symbols,
            ):
                raise RuntimeError(
                    f"{candidate} seed {seed}: "
                    f"atomic ordering changed at frame {frame_index}"
                )

            cell = np.asarray(
                atoms.cell.array,
                dtype=float,
            )

            max_cell_change = max(
                max_cell_change,
                float(
                    np.max(
                        np.abs(
                            cell
                            - reference_cell
                        )
                    )
                ),
            )

            inv_cell = np.linalg.inv(
                cell
            )

            pos = np.asarray(
                atoms.positions,
                dtype=float,
            )

            na = pos[
                na_idx
            ]

            oxygen = pos[
                o_idx
            ]

            delta = (
                oxygen[None, :, :]
                - na[:, None, :]
            )

            frac = (
                delta
                @ inv_cell
            )

            frac -= np.rint(
                frac
            )

            mic = (
                frac
                @ cell
            )

            distances = np.linalg.norm(
                mic,
                axis=2,
            )

            flat = distances.ravel()

            hist, _ = np.histogram(
                flat,
                bins=RDF_EDGES,
            )

            rdf_counts += hist

            volume = abs(
                np.linalg.det(
                    cell
                )
            )

            oxygen_density = (
                len(o_idx)
                / volume
            )

            rdf_expected += (
                len(na_idx)
                * oxygen_density
                * SHELL_VOLUME
            )

            for cutoff in CUTOFFS_A:

                cn = np.sum(
                    distances < cutoff,
                    axis=1,
                )

                cn_values[
                    cutoff
                ].extend(
                    cn.astype(int).tolist()
                )

            production_frames += 1

        if production_frames != 1001:
            raise RuntimeError(
                f"{candidate} seed {seed}: "
                f"expected 1001 production frames, "
                f"found {production_frames}"
            )

        g_r = (
            rdf_counts
            / rdf_expected
        )

        for center, count, expected, g in zip(
            RDF_CENTERS,
            rdf_counts,
            rdf_expected,
            g_r,
        ):

            rdf_rows.append(
                {
                    "candidate": candidate,
                    "seed": seed,
                    "temperature_K": 800,
                    "r_A": float(center),
                    "bin_width_A": DR_A,
                    "pair_count": int(count),
                    "ideal_pair_count": float(expected),
                    "g_NaO": float(g),
                    "production_frames": production_frames,
                    "n_Na": int(len(na_idx)),
                    "n_O": int(len(o_idx)),
                    "max_cell_change_A": float(max_cell_change),
                }
            )

        print()
        print(
            f"{candidate} seed {seed}: "
            f"Na={len(na_idx)} "
            f"O={len(o_idx)} "
            f"frames={production_frames} "
            f"max_cell_change={max_cell_change:.3e} A"
        )

        for cutoff in CUTOFFS_A:

            values = np.asarray(
                cn_values[cutoff],
                dtype=int,
            )

            mean = float(
                np.mean(values)
            )

            std = float(
                np.std(
                    values,
                    ddof=0,
                )
            )

            median = float(
                np.median(values)
            )

            summary_rows.append(
                {
                    "candidate": candidate,
                    "seed": seed,
                    "temperature_K": 800,
                    "cutoff_A": float(cutoff),
                    "observation_count": int(values.size),
                    "mean_CN": mean,
                    "std_CN": std,
                    "median_CN": median,
                    "min_CN": int(np.min(values)),
                    "max_CN": int(np.max(values)),
                }
            )

            unique, counts = np.unique(
                values,
                return_counts=True,
            )

            for cn, count in zip(
                unique,
                counts,
            ):

                distribution_rows.append(
                    {
                        "candidate": candidate,
                        "seed": seed,
                        "temperature_K": 800,
                        "cutoff_A": float(cutoff),
                        "coordination_number": int(cn),
                        "count": int(count),
                        "fraction": float(
                            count
                            / values.size
                        ),
                    }
                )

            print(
                f"  cutoff={cutoff:.2f} A  "
                f"mean_CN={mean:.6f}  "
                f"std_CN={std:.6f}"
            )

            if np.isclose(
                cutoff,
                3.95,
            ):

                locked = LOCKED_PRIMARY_CN[
                    (
                        candidate,
                        seed,
                    )
                ]

                print(
                    f"    locked_mean={locked:.6f}"
                )

                if not np.isclose(
                    mean,
                    locked,
                    atol=5e-7,
                ):
                    raise RuntimeError(
                        f"{candidate} seed {seed}: "
                        f"3.95 A mean CN mismatch: "
                        f"{mean:.9f} vs {locked:.9f}"
                    )

rdf_path = (
    OUT_ROOT
    / "F2_F3_800K_NaO_RDF_by_seed.csv"
)

summary_path = (
    OUT_ROOT
    / "F2_F3_800K_NaO_coordination_summary_by_seed.csv"
)

distribution_path = (
    OUT_ROOT
    / "F2_F3_800K_NaO_coordination_distribution_by_seed.csv"
)

with rdf_path.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            rdf_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        rdf_rows
    )

with summary_path.open(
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

with distribution_path.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            distribution_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        distribution_rows
    )

print()
print("=" * 110)

for path in (
    rdf_path,
    summary_path,
    distribution_path,
):

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    print(
        f"WROTE {path}"
    )

    print(
        f"SHA256 {digest}  {path}"
    )

print()
print("PRIMARY_3P95A_COORDINATION_LOCKED_VALUES_MATCH=YES")
print("NAO_STRUCTURE_SOURCE_DATA_GENERATION=PASS")
print("=" * 110)
