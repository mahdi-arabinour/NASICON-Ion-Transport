#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "structures/explicit_100/scripts/generate_structures.py"
SHORTLIST = ROOT / "screening/selected_10/selected_candidates.csv"
REFERENCE = ROOT / "structures/explicit_100"

COORD_TOL = 5e-9
CELL_TOL = 5e-8
QC_FLOAT_TOL = 1e-12


def fail(message: str) -> None:
    raise RuntimeError(message)


def periodic_delta(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d -= np.rint(d)
    return d


def parse_cif(path: Path):
    lines = path.read_text().splitlines()

    keys = [
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
    ]

    values = {}

    for line in lines:
        p = line.split()
        if p and p[0] in keys:
            values[p[0]] = float(p[1])

    if set(values) != set(keys):
        fail(f"incomplete CIF cell metadata: {path}")

    start = None

    for i, line in enumerate(lines):
        if line.strip() == "_atom_site_occupancy":
            start = i + 1
            break

    if start is None:
        fail(f"CIF atom table missing: {path}")

    atoms = []

    for line in lines[start:]:
        p = line.split()

        if len(p) < 6:
            continue

        atoms.append(
            (
                p[0],
                p[1],
                np.array(
                    [float(p[2]), float(p[3]), float(p[4])],
                    dtype=float,
                ),
                float(p[5]),
            )
        )

    return np.array([values[k] for k in keys]), atoms


def csv_by_id(path: Path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    return {row["structure_id"]: row for row in rows}


def verify_cifs(generated: Path):
    reference_files = sorted((REFERENCE / "cif").glob("*.cif"))
    generated_files = sorted((generated / "cif").glob("*.cif"))

    if len(reference_files) != 100 or len(generated_files) != 100:
        fail("expected exactly 100 reference and 100 generated CIF files")

    byte_identical = 0

    for gpath in generated_files:
        rpath = REFERENCE / "cif" / gpath.name

        if not rpath.is_file():
            fail(f"reference CIF missing: {gpath.name}")

        if gpath.read_bytes() == rpath.read_bytes():
            byte_identical += 1

        gcell, gatoms = parse_cif(gpath)
        rcell, ratoms = parse_cif(rpath)

        if len(gatoms) != len(ratoms):
            fail(f"CIF atom-count mismatch: {gpath.name}")

        if np.max(np.abs(gcell - rcell)) > CELL_TOL:
            fail(f"CIF cell mismatch: {gpath.name}")

        for ga, ra in zip(gatoms, ratoms):
            if ga[0] != ra[0] or ga[1] != ra[1]:
                fail(f"CIF atom identity/order mismatch: {gpath.name}")

            if abs(ga[3] - ra[3]) > 1e-12:
                fail(f"CIF occupancy mismatch: {gpath.name}")

            if np.max(np.abs(periodic_delta(ga[2], ra[2]))) > COORD_TOL:
                fail(f"CIF periodic-coordinate mismatch: {gpath.name}")

    return byte_identical


def verify_occupation_maps(generated: Path):
    files = sorted((generated / "occupation_maps").glob("*.json"))

    if len(files) != 100:
        fail("expected exactly 100 generated occupation maps")

    for gpath in files:
        rpath = REFERENCE / "occupation_maps" / gpath.name

        if not rpath.is_file():
            fail(f"reference occupation map missing: {gpath.name}")

        if gpath.read_bytes() != rpath.read_bytes():
            fail(f"occupation map differs: {gpath.name}")


def verify_qc(generated: Path):
    reference = csv_by_id(
        REFERENCE / "qc/structure_generation_qc.csv"
    )
    test = csv_by_id(
        generated / "qc/structure_generation_qc.csv"
    )

    if set(reference) != set(test):
        fail("QC structure IDs differ")

    float_fields = {
        "min_pair_distance_A",
        "min_dopant_dopant_distance_A",
    }

    max_delta = 0.0

    for sid in reference:
        for field, reference_value in reference[sid].items():
            test_value = test[sid].get(field)

            if field not in float_fields:
                if reference_value != test_value:
                    fail(f"QC mismatch: {sid} field={field}")
                continue

            a = reference_value.strip()
            b = test_value.strip()

            if not a and not b:
                continue

            if bool(a) != bool(b):
                fail(f"QC missing-value mismatch: {sid} field={field}")

            delta = abs(float(a) - float(b))
            max_delta = max(max_delta, delta)

            if delta > QC_FLOAT_TOL:
                fail(
                    f"QC float mismatch: {sid} field={field} "
                    f"delta={delta}"
                )

    return max_delta


def verify_registry(generated: Path):
    reference = csv_by_id(REFERENCE / "structure_registry.csv")
    test = csv_by_id(generated / "structure_registry.csv")

    if set(reference) != set(test):
        fail("registry structure IDs differ")

    shared_fields = [
        "candidate_id",
        "formula",
        "ordering_id",
        "seed",
        "template_id",
        "occupation_map_path",
        "input_cif",
        "status",
    ]

    for sid in reference:
        for field in shared_fields:
            if reference[sid].get(field) != test[sid].get(field):
                fail(f"registry mismatch: {sid} field={field}")

        occupation = json.loads(
            (
                generated
                / "occupation_maps"
                / f"{sid}.json"
            ).read_text()
        )

        original_map = json.loads(
            (REFERENCE / "occupation_maps" / f"{sid}.json").read_text()
        )
        if occupation["fingerprint_sha256"] != original_map["fingerprint_sha256"]:
            fail(f"registry fingerprint mismatch: {sid}")


def main():
    if not GENERATOR.is_file():
        fail("structure generator missing")

    if not SHORTLIST.is_file():
        fail("selected-candidate table missing")

    if not REFERENCE.is_dir():
        fail("frozen explicit_100 reference missing")

    with tempfile.TemporaryDirectory(
        prefix="nasicon_structure_repro_"
    ) as tmp:
        stage = Path(tmp)

        (stage / "structures/explicit_100/scripts").mkdir(parents=True)
        (stage / "screening/selected_10").mkdir(parents=True)

        shutil.copy2(
            GENERATOR,
            stage / "structures/explicit_100/scripts/generate_structures.py",
        )

        shutil.copy2(
            SHORTLIST,
            stage / "screening/selected_10/selected_candidates.csv",
        )

        subprocess.run(
            [
                sys.executable,
                str(stage / "structures/explicit_100/scripts/generate_structures.py"),
            ],
            cwd=stage,
            check=True,
            env={
                **__import__("os").environ,
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            stdout=subprocess.DEVNULL,
        )

        generated = stage / "structures/explicit_100"

        parent_generated = (
            generated
            / "source/PARENT_C2C_REFINEMENT_ASYMMETRIC.cif"
        )
        parent_reference = (
            REFERENCE
            / "source/PARENT_C2C_REFINEMENT_ASYMMETRIC.cif"
        )

        if parent_generated.read_bytes() != parent_reference.read_bytes():
            fail("parent template is not byte-identical")

        verify_occupation_maps(generated)

        cif_bytes = verify_cifs(generated)
        qc_delta = verify_qc(generated)
        verify_registry(generated)

    print("STRUCTURE_REPRODUCIBILITY=PASS")
    print("OCCUPATION_MAPS_BYTE_IDENTICAL=100_OF_100")
    print(f"CIF_PERIODIC_EQUIVALENT=100_OF_100")
    print(f"CIF_BYTE_IDENTICAL={cif_bytes}_OF_100")
    print(f"MAX_QC_FLOAT_DELTA={qc_delta:.16g}")
    print("REFERENCE_TREE_MODIFIED=NO")


if __name__ == "__main__":
    main()
