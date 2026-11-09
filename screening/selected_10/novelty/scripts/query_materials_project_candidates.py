#!/usr/bin/env python3
"""Materials Project novelty audit for selected NASICON candidates.

Credential safety
-----------------
Reads MP_API_KEY only from the environment. The key is never printed or written.

Outputs (written in-place in the repository)
--------------------------------------------
screening/novelty/databases/materials_project/
  candidate_summary.csv
  exact_formula_hits.csv
  chemical_system_neighbors.csv
  nearest_neighbors.csv
  structure_match_hits.csv
  raw_query_metadata.json

The script intentionally reports database observations, not absolute novelty claims.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CAND = ROOT / "screening" / "selected_10" / "selected_candidates.csv"
STRUCT_REG = ROOT / "structures" / "explicit_100" / "structure_registry.csv"
OUT = ROOT / "screening" / "novelty" / "databases" / "materials_project"

FIELDS = [
    "material_id", "formula_pretty", "chemsys", "symmetry",
    "energy_above_hull", "formation_energy_per_atom", "is_stable",
    "theoretical", "database_IDs", "nsites", "volume", "density",
]


def atom_fraction_dict(formula: str) -> dict[str, float]:
    from pymatgen.core import Composition
    comp = Composition(formula)
    total = float(comp.num_atoms)
    return {str(el): float(amount) / total for el, amount in comp.get_el_amt_dict().items()}


def comp_distance(a: str, b: str) -> tuple[float, float]:
    fa, fb = atom_fraction_dict(a), atom_fraction_dict(b)
    els = sorted(set(fa) | set(fb))
    diffs = [fa.get(e, 0.0) - fb.get(e, 0.0) for e in els]
    l1 = sum(abs(x) for x in diffs)
    l2 = math.sqrt(sum(x * x for x in diffs))
    return l1, l2


def normalize_doc(doc: Any) -> dict[str, Any]:
    sym = getattr(doc, "symmetry", None)
    dbids = getattr(doc, "database_IDs", None)
    return {
        "material_id": str(getattr(doc, "material_id", "")),
        "formula_pretty": getattr(doc, "formula_pretty", None),
        "chemsys": getattr(doc, "chemsys", None),
        "spacegroup_symbol": getattr(sym, "symbol", None) if sym else None,
        "spacegroup_number": getattr(sym, "number", None) if sym else None,
        "crystal_system": str(getattr(sym, "crystal_system", "")) if sym else None,
        "energy_above_hull_eV_atom": getattr(doc, "energy_above_hull", None),
        "formation_energy_eV_atom": getattr(doc, "formation_energy_per_atom", None),
        "is_stable": getattr(doc, "is_stable", None),
        "theoretical": getattr(doc, "theoretical", None),
        "nsites": getattr(doc, "nsites", None),
        "volume_A3": getattr(doc, "volume", None),
        "density_g_cm3": getattr(doc, "density", None),
        "database_IDs": json.dumps(dbids, sort_keys=True, default=str) if dbids is not None else "",
    }


def first_structure_by_candidate() -> dict[str, Path]:
    if not STRUCT_REG.exists():
        return {}
    reg = pd.read_csv(STRUCT_REG)
    # Accept supported structure-registry column variants.
    comp_col = next((c for c in ["composition", "target_composition", "formula"] if c in reg.columns), None)
    path_col = next((c for c in ["cif_path", "structure_cif", "generated_cif", "input_cif", "path"] if c in reg.columns), None)
    if not comp_col or not path_col:
        return {}
    out = {}
    for comp, grp in reg.groupby(comp_col, sort=False):
        p = ROOT / str(grp.iloc[0][path_col])
        if p.exists():
            out[str(comp)] = p
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=20, help="Nearest MP compositions retained per candidate")
    args = ap.parse_args()

    key = os.environ.get("MP_API_KEY", "").strip()
    if not key:
        raise SystemExit("MP_API_KEY is not set. Export it in your shell; do not commit it to the repository.")
    try:
        from mp_api.client import MPRester
        import mp_api
        from pymatgen.core import Structure
    except ImportError as exc:
        raise SystemExit("Install dependencies: python -m pip install --upgrade mp-api pymatgen pandas") from exc

    OUT.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(CAND)
    structures = first_structure_by_candidate()

    exact_rows: list[dict[str, Any]] = []
    chemsys_rows: list[dict[str, Any]] = []
    nearest_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    raw_meta: dict[str, Any] = {
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "mp_api_version": getattr(mp_api, "__version__", "unknown"),
        "credential_source": "MP_API_KEY environment variable",
        "credential_stored": False,
        "top_n_neighbors": args.top_n,
        "candidate_count": int(len(candidates)),
        "notes": "Database observations are not absolute proof of novelty or absence.",
    }

    with MPRester(key) as mpr:
        for _, crow in candidates.iterrows():
            cid = str(crow.get("candidate_id", ""))
            formula = str(crow["composition"])
            from pymatgen.core import Composition
            comp = Composition(formula)
            chemsys = "-".join(sorted(str(e) for e in comp.elements))

            exact_docs = mpr.materials.summary.search(formula=formula, fields=FIELDS)
            for d in exact_docs:
                exact_rows.append({"candidate_id": cid, "candidate": formula, **normalize_doc(d)})

            system_docs = mpr.materials.summary.search(chemsys=chemsys, fields=FIELDS)
            scored = []
            for d in system_docs:
                rec = {"candidate_id": cid, "candidate": formula, **normalize_doc(d)}
                try:
                    l1, l2 = comp_distance(formula, str(d.formula_pretty))
                except Exception:
                    l1, l2 = math.nan, math.nan
                rec.update({"atomic_fraction_L1": l1, "atomic_fraction_L2": l2})
                chemsys_rows.append(rec)
                scored.append(rec)
            scored = sorted(scored, key=lambda r: (math.inf if pd.isna(r["atomic_fraction_L2"]) else r["atomic_fraction_L2"]))
            for rank, rec in enumerate(scored[: args.top_n], start=1):
                nearest_rows.append({"neighbor_rank": rank, **rec})

            # Structure matching is an additional database-similarity test; it is not used to alter inputs.
            structure_status = "not_attempted"
            structure_hit_count = 0
            cif_path = structures.get(formula)
            if cif_path:
                try:
                    s = Structure.from_file(cif_path)
                    hits = mpr.find_structure(s)
                    structure_status = "ok"
                    structure_hit_count = len(hits)
                    for h in hits:
                        match_rows.append({
                            "candidate_id": cid,
                            "candidate": formula,
                            "query_structure": str(cif_path.relative_to(ROOT)),
                            "matched_material_id": str(h),
                        })
                except Exception as exc:  # keep audit moving while recording failure type only
                    structure_status = f"error:{type(exc).__name__}"

            stable_neighbors = sum(bool(r.get("is_stable")) for r in scored)
            nearest = scored[0] if scored else {}
            summary_rows.append({
                "candidate_id": cid,
                "candidate": formula,
                "chemical_system": chemsys,
                "exact_formula_hit_count": len(exact_docs),
                "chemical_system_entry_count": len(system_docs),
                "stable_entry_count_in_system": stable_neighbors,
                "nearest_material_id": nearest.get("material_id", ""),
                "nearest_formula": nearest.get("formula_pretty", ""),
                "nearest_atomic_fraction_L2": nearest.get("atomic_fraction_L2", ""),
                "nearest_energy_above_hull_eV_atom": nearest.get("energy_above_hull_eV_atom", ""),
                "nearest_is_stable": nearest.get("is_stable", ""),
                "structure_match_status": structure_status,
                "structure_match_hit_count": structure_hit_count,
            })

    pd.DataFrame(summary_rows).to_csv(OUT / "candidate_summary.csv", index=False)
    pd.DataFrame(exact_rows, columns=["candidate_id", "candidate"] + list(normalize_doc(type("D", (), {})()).keys())).to_csv(OUT / "exact_formula_hits.csv", index=False)
    pd.DataFrame(chemsys_rows).to_csv(OUT / "chemical_system_neighbors.csv", index=False)
    pd.DataFrame(nearest_rows).to_csv(OUT / "nearest_neighbors.csv", index=False)
    pd.DataFrame(match_rows, columns=["candidate_id", "candidate", "query_structure", "matched_material_id"]).to_csv(OUT / "structure_match_hits.csv", index=False)
    (OUT / "raw_query_metadata.json").write_text(json.dumps(raw_meta, indent=2, sort_keys=True) + "\n")
    print(f"Materials Project audit complete: {len(candidates)} candidates -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
