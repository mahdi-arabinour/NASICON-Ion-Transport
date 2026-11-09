#!/usr/bin/env python3
"""Public OPTIMADE novelty audit for selected NASICON candidates.

No API key is required. Provider availability can change; all failures are recorded
rather than silently interpreted as zero hits.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CAND = ROOT / "screening" / "selected_10" / "selected_candidates.csv"
OUT = ROOT / "screening" / "novelty" / "databases" / "optimade"

# Public endpoints known to expose OPTIMADE. A failure means unavailable/unverified, never zero novelty.
PROVIDERS = {
    "oqmd": "https://oqmd.org/optimade/v1/structures",
    "jarvis": "https://jarvis.nist.gov/optimade/jarvisdft/v1/structures",
    "nomad": "https://nomad-lab.eu/prod/v1/optimade/v1/structures",
    "materials_project": "https://optimade.materialsproject.org/v1/structures",
}


def fetch(url: str, timeout: int) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "nasicon-novelty-audit/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def formula_parts(formula: str):
    from pymatgen.core import Composition
    comp = Composition(formula)
    reduced = comp.reduced_formula
    elements = sorted(str(e) for e in comp.elements)
    return reduced, elements


def query(base: str, filt: str, timeout: int, limit: int) -> tuple[str, dict | None, str]:
    q = urllib.parse.urlencode({"filter": filt, "page_limit": limit})
    url = base.rstrip("/") + "?" + q
    try:
        return url, fetch(url, timeout), "ok"
    except Exception as exc:
        return url, None, f"error:{type(exc).__name__}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=45)
    ap.add_argument("--page-limit", type=int, default=100)
    args = ap.parse_args()
    try:
        import pymatgen  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Install dependencies: python -m pip install pymatgen pandas") from exc

    OUT.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(CAND)
    rows = []
    raw = {"queried_at_utc": datetime.now(timezone.utc).isoformat(), "providers": {}}

    for provider, base in PROVIDERS.items():
        raw["providers"][provider] = {}
        for _, crow in candidates.iterrows():
            cid = str(crow.get("candidate_id", ""))
            formula = str(crow["composition"])
            reduced, elements = formula_parts(formula)
            # exact/reduced formula query
            exact_filter = f'chemical_formula_reduced="{reduced}"'
            exact_url, exact_payload, exact_status = query(base, exact_filter, args.timeout, args.page_limit)
            exact_hits = len((exact_payload or {}).get("data", [])) if exact_status == "ok" else ""
            # element-set query. This asks for entries containing exactly the candidate element set.
            element_literal = ",".join(f'"{e}"' for e in elements)
            system_filter = f'elements HAS ALL {element_literal} AND nelements={len(elements)}'
            sys_url, sys_payload, sys_status = query(base, system_filter, args.timeout, args.page_limit)
            sys_hits = len((sys_payload or {}).get("data", [])) if sys_status == "ok" else ""
            rows.append({
                "provider": provider,
                "candidate_id": cid,
                "candidate": formula,
                "reduced_formula": reduced,
                "exact_query_status": exact_status,
                "exact_hit_count_returned": exact_hits,
                "chemical_system_query_status": sys_status,
                "chemical_system_hits_returned": sys_hits,
                "page_limit": args.page_limit,
                "exact_query_url": exact_url,
                "chemical_system_query_url": sys_url,
            })
            raw["providers"][provider][formula] = {
                "exact": exact_payload if exact_payload is not None else {"status": exact_status},
                "chemical_system": sys_payload if sys_payload is not None else {"status": sys_status},
            }

    pd.DataFrame(rows).to_csv(OUT / "query_summary.csv", index=False)
    (OUT / "raw_queries.json").write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    print(f"OPTIMADE audit complete -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
