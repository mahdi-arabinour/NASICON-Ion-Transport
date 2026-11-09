#!/usr/bin/env python3
"""Aggregate per-structure CHGNet records without cross-composition energy ranking."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REGISTRY = ROOT / "structures" / "explicit_100" / "structure_registry.csv"
RESULTS = ROOT / "chgnet" / "static" / "results"
RECORDS = RESULTS / "records"
SUMMARY = RESULTS / "relaxation_summary.csv"
CANDIDATES = RESULTS / "candidate_ordering_summary.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--allow-incomplete", action="store_true")
    return p.parse_args()


def flatten_record(record: dict) -> dict:
    out = {}
    for key, value in record.items():
        if key in {"software", "qc_thresholds", "traceback"}:
            continue
        if isinstance(value, (dict, list)):
            out[key] = json.dumps(value, sort_keys=True)
        else:
            out[key] = value
    out["failure_traceback_present"] = bool(record.get("traceback"))
    software = record.get("software", {})
    for key, value in software.items():
        out[f"software_{key}"] = value
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SystemExit(f"Refusing to write empty table: {path}")
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_results_manifest() -> None:
    manifest = RESULTS / "SHA256SUMS.txt"
    lines = []
    for path in sorted(RESULTS.rglob("*")):
        if not path.is_file() or path == manifest or path.name.endswith(".tmp"):
            continue
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {path.relative_to(RESULTS).as_posix()}")
    tmp = manifest.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(manifest)


def main() -> int:
    args = parse_args()
    with REGISTRY.open(newline="", encoding="utf-8") as fh:
        registry = list(csv.DictReader(fh))
    if len(registry) != 100:
        raise SystemExit(f"Expected 100 registry rows, found {len(registry)}")

    records = {}
    for path in sorted(RECORDS.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        # Normalize only repository-relocation aliases; original per-run JSON is immutable.
        aliases = (
            ("structures/initial_cif/", "structures/explicit_100/cif/"),
            ("structures/occupation_maps/", "structures/explicit_100/occupation_maps/"),
            ("chgnet/results/relaxed_cif/", "structures/explicit_100/chgnet_relaxed/cif/"),
            ("structures/chgnet_relaxed/cif/", "structures/explicit_100/chgnet_relaxed/cif/"),
            ("chgnet/results/trajectories/", "chgnet/static/trajectories/"),
        )
        for field in ("input_cif", "generated_cif", "occupation_map_path", "relaxed_cif", "trajectory_pickle"):
            value = record.get(field)
            if value:
                for prefix, target in aliases:
                    if value.startswith(prefix):
                        record[field] = target + value[len(prefix):]
                        break
        sid = record["structure_id"]
        if sid in records:
            raise SystemExit(f"Duplicate structure record: {sid}")
        records[sid] = record

    missing = [row["structure_id"] for row in registry if row["structure_id"] not in records]
    if missing and not args.allow_incomplete:
        raise SystemExit(
            f"Incomplete screen: {len(records)}/100 records. Missing {len(missing)}. "
            "Use --allow-incomplete only for benchmark aggregation."
        )

    ordered_records = [records[row["structure_id"]] for row in registry if row["structure_id"] in records]
    write_csv(SUMMARY, [flatten_record(record) for record in ordered_records])

    candidate_order = []
    by_candidate = {}
    for row in registry:
        cid = row["candidate_id"]
        if cid not in by_candidate:
            candidate_order.append(cid)
            by_candidate[cid] = []
        if row["structure_id"] in records:
            by_candidate[cid].append(records[row["structure_id"]])

    candidate_rows = []
    for cid in candidate_order:
        rs = by_candidate[cid]
        formula = next(row["formula"] for row in registry if row["candidate_id"] == cid)
        converged = [r for r in rs if str(r.get("relax_status", "")).startswith("CONVERGED_")]
        qc_pass = [r for r in converged if r.get("relax_status") == "CONVERGED_QC_PASS"]
        valid_energy = [r for r in qc_pass if r.get("energy_eV_atom") is not None]

        best = min(valid_energy, key=lambda r: float(r["energy_eV_atom"])) if valid_energy else None
        best_e = float(best["energy_eV_atom"]) if best else None
        energies = [float(r["energy_eV_atom"]) for r in valid_energy]
        spread = (max(energies) - min(energies)) * 1000.0 if len(energies) >= 2 else (0.0 if energies else None)
        near_10 = sum((e - best_e) * 1000.0 <= 10.0 + 1e-12 for e in energies) if best else 0

        candidate_rows.append(
            {
                "candidate_id": cid,
                "formula": formula,
                "n_expected_orderings": 10,
                "n_records": len(rs),
                "n_converged": len(converged),
                "n_converged_qc_pass": len(qc_pass),
                "best_structure_id_within_composition": best["structure_id"] if best else "",
                "best_ordering_id_within_composition": best["ordering_id"] if best else "",
                "best_energy_eV_atom_within_composition": best_e if best else "",
                "ordering_spread_meV_atom_within_composition": spread if spread is not None else "",
                "n_within_10meV_atom_of_best_within_composition": near_10,
                "best_final_fmax_eV_A": best.get("final_fmax_eV_A", "") if best else "",
                "best_volume_change_pct": best.get("volume_change_pct", "") if best else "",
                "best_min_pair_distance_A": best.get("min_pair_distance_A", "") if best else "",
                "interpretation_note": "CHGNet energy used only for ordering comparison within this composition; no cross-composition thermodynamic ranking.",
            }
        )

    # Preserve frozen candidate order. Do not sort compositions by CHGNet energy,
    # pass count, distortion, or any other surrogate for thermodynamic stability.
    write_csv(CANDIDATES, candidate_rows)
    print(f"Wrote {SUMMARY} ({len(ordered_records)}/100 structures)")
    print(f"Wrote {CANDIDATES} ({len(candidate_rows)} compositions represented)")
    write_results_manifest()
    print(f"Wrote {RESULTS / 'SHA256SUMS.txt'}")
    if missing:
        print(f"Benchmark/incomplete aggregation: {len(missing)} structures not yet recorded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
