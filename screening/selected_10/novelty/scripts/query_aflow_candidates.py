#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ROOT / "screening" / "selected_10" / "selected_candidates.csv"
OUT = ROOT / "screening" / "novelty" / "databases" / "aflow"

BASE_URL = "https://aflow.org/API/aflux/"
TIMEOUT = 90
MAX_RETRIES = 3
TOP_N = 20


def composition_distance(a, b):
    ca = Composition(a).fractional_composition
    cb = Composition(b).fractional_composition
    elements = set(ca.as_dict()) | set(cb.as_dict())

    return math.sqrt(
        sum(
            (
                ca.get_atomic_fraction(e)
                - cb.get_atomic_fraction(e)
            ) ** 2
            for e in elements
        )
    )


def same_composition(a, b):
    try:
        return (
            Composition(a).fractional_composition
            .almost_equals(
                Composition(b).fractional_composition,
                rtol=1e-6,
                atol=1e-8,
            )
        )
    except Exception:
        return False


def aflux(summons):
    url = BASE_URL + "?" + quote(
        summons,
        safe="(),:*'$=-",
    )

    last = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                timeout=TIMEOUT,
                headers={
                    "User-Agent": "nasicon-novelty-audit/1.0"
                },
            )

            if response.status_code in {429, 502, 503, 504}:
                raise requests.HTTPError(
                    f"HTTP {response.status_code}"
                )

            response.raise_for_status()
            return response.json()

        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.HTTPError,
            ValueError,
        ) as exc:
            last = exc

            if attempt == MAX_RETRIES:
                break

            time.sleep(3 * attempt)

    raise RuntimeError(
        f"AFLOW request failed after {MAX_RETRIES} attempts: {last}"
    )


def query_system(elements):
    species_expr = ",".join(elements)

    summons = (
        f"species({species_expr}),"
        f"$nspecies({len(elements)}),"
        "compound,"
        "species,"
        "composition,"
        "spacegroup_relax,"
        "catalog,"
        "auid,"
        "aurl,"
        "paging(1,500)"
    )

    payload = aflux(summons)

    if isinstance(payload, dict):
        return list(payload.values())

    if isinstance(payload, list):
        return payload

    return []


def find_formula_column(df):
    for col in [
        "formula",
        "composition",
        "candidate_formula",
    ]:
        if col in df.columns:
            return col
    raise RuntimeError(
        f"No formula column found: {list(df.columns)}"
    )


def find_id_column(df):
    for col in ["candidate_id", "id", "rank"]:
        if col in df.columns:
            return col
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CANDIDATES)
    formula_col = find_formula_column(df)
    id_col = find_id_column(df)

    summaries = []
    exact_rows = []
    neighbor_rows = []

    metadata = {
        "database": "AFLOW",
        "endpoint": BASE_URL,
        "query_timestamp_utc":
            pd.Timestamp.now("UTC").isoformat(),
        "queries": [],
    }

    for i, row in df.iterrows():
        formula = str(row[formula_col]).strip()
        cid = (
            str(row[id_col])
            if id_col is not None
            else str(i + 1)
        )

        comp = Composition(formula)
        elements = sorted(str(e) for e in comp.elements)

        print(f"[{i+1}/{len(df)}] {formula}")

        status = "complete"
        error = ""
        entries = []

        try:
            entries = query_system(elements)
            print("  same-element-system entries:", len(entries))
        except Exception as exc:
            status = "error"
            error = str(exc)
            print("  ERROR:", error)

        exact = []

        for entry in entries:
            f = str(entry.get("compound", "")).strip()

            if f and same_composition(formula, f):
                exact.append(entry)

        for entry in exact:
            exact_rows.append(
                {
                    "candidate_id": cid,
                    "candidate_formula": formula,
                    "aflow_formula":
                        entry.get("compound", ""),
                    "auid": entry.get("auid", ""),
                    "aurl": entry.get("aurl", ""),
                    "catalog": entry.get("catalog", ""),
                    "species":
                        entry.get("species", ""),
                    "composition":
                        entry.get("composition", ""),
                    "spacegroup_relax":
                        entry.get(
                            "spacegroup_relax", ""
                        ),
                }
            )

        neighbors = []

        for entry in entries:
            f = str(entry.get("compound", "")).strip()

            if not f:
                continue

            try:
                d = composition_distance(formula, f)
            except Exception:
                continue

            neighbors.append((d, f, entry))

        neighbors.sort(key=lambda x: x[0])
        neighbors = neighbors[:TOP_N]

        for rank, (dist, f, entry) in enumerate(
            neighbors,
            start=1,
        ):
            neighbor_rows.append(
                {
                    "candidate_id": cid,
                    "candidate_formula": formula,
                    "rank": rank,
                    "aflow_formula": f,
                    "composition_distance": dist,
                    "auid": entry.get("auid", ""),
                    "aurl": entry.get("aurl", ""),
                    "catalog": entry.get("catalog", ""),
                    "spacegroup_relax":
                        entry.get(
                            "spacegroup_relax", ""
                        ),
                }
            )

        nearest = neighbors[0] if neighbors else None

        summaries.append(
            {
                "candidate_id": cid,
                "formula": formula,
                "query_status": status,
                "exact_formula_hits": len(exact),
                "same_element_system_entries":
                    len(entries),
                "nearest_formula":
                    nearest[1] if nearest else "",
                "nearest_composition_distance":
                    nearest[0] if nearest else "",
                "nearest_auid":
                    nearest[2].get("auid", "")
                    if nearest
                    else "",
                "query_error": error,
            }
        )

        metadata["queries"].append(
            {
                "candidate_id": cid,
                "formula": formula,
                "elements": elements,
                "status": status,
                "returned": len(entries),
                "exact_hits": len(exact),
                "error": error,
            }
        )

        time.sleep(0.5)

    pd.DataFrame(summaries).to_csv(
        OUT / "candidate_summary.csv",
        index=False,
    )

    pd.DataFrame(exact_rows).to_csv(
        OUT / "exact_formula_hits.csv",
        index=False,
    )

    pd.DataFrame(neighbor_rows).to_csv(
        OUT / "nearest_neighbors.csv",
        index=False,
    )

    with open(
        OUT / "raw_query_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)

    print()
    print("AFLOW audit complete ->", OUT)


if __name__ == "__main__":
    main()
