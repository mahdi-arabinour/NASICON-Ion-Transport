#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pandas as pd
import requests
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ROOT / "screening" / "selected_10" / "selected_candidates.csv"
OUT = ROOT / "screening" / "novelty" / "databases" / "nomad"

BASE_URL = "https://nomad-lab.eu/prod/v1/api/v1/entries/query"
TIMEOUT = 90
MAX_RETRIES = 3
PAGE_SIZE = 100
MAX_PAGES = 10
TOP_N = 20


def same_composition(a, b):
    try:
        return Composition(a).fractional_composition.almost_equals(
            Composition(b).fractional_composition,
            rtol=1e-6,
            atol=1e-8,
        )
    except Exception:
        return False


def composition_distance(a, b):
    ca = Composition(a).fractional_composition
    cb = Composition(b).fractional_composition

    els = set(ca.as_dict()) | set(cb.as_dict())

    return math.sqrt(
        sum(
            (
                ca.get_atomic_fraction(e)
                - cb.get_atomic_fraction(e)
            ) ** 2
            for e in els
        )
    )


def nomad_post(body):
    last = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(
                BASE_URL,
                json=body,
                timeout=TIMEOUT,
                headers={
                    "User-Agent": "nasicon-novelty-audit/1.0"
                },
            )

            if r.status_code == 422:
                raise RuntimeError(
                    "NOMAD validation error (HTTP 422): "
                    + r.text[:2000]
                )

            if r.status_code in {429, 502, 503, 504}:
                raise requests.HTTPError(
                    f"HTTP {r.status_code}"
                )

            r.raise_for_status()
            return r.json()

        except RuntimeError:
            raise

        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.HTTPError,
        ) as exc:
            last = exc

            if attempt == MAX_RETRIES:
                break

            time.sleep(3 * attempt)

    raise RuntimeError(
        f"NOMAD request failed after "
        f"{MAX_RETRIES} attempts: {last}"
    )


def query_element_system(elements):
    body = {
        "owner": "public",
        "query": {
            "results.material.elements": {
                "all": elements
            }
        },
        "pagination": {
            "page_size": PAGE_SIZE
        },
        "required": {
            "include": [
                "entry_id",
                "upload_id",
                "results.material.chemical_formula_hill",
                "results.material.chemical_formula_reduced",
                "results.material.elements",
                "results.material.n_elements",
            ]
        },
    }

    all_entries = []
    page_after = None

    for _ in range(MAX_PAGES):
        if page_after:
            body["pagination"]["page_after_value"] = page_after
        else:
            body["pagination"].pop(
                "page_after_value",
                None,
            )

        payload = nomad_post(body)
        entries = payload.get("data", []) or []

        all_entries.extend(entries)

        page_after = (
            payload.get("pagination", {})
            .get("next_page_after_value")
        )

        if not page_after:
            break

    return all_entries


def material_record(entry):
    return (
        entry.get("results", {})
        .get("material", {})
    )


def entry_formula(entry):
    mat = material_record(entry)

    return (
        mat.get("chemical_formula_reduced")
        or mat.get("chemical_formula_hill")
        or ""
    )


def find_formula_column(df):
    for c in [
        "formula",
        "composition",
        "candidate_formula",
    ]:
        if c in df.columns:
            return c

    raise RuntimeError(
        f"No formula column found: {list(df.columns)}"
    )


def find_id_column(df):
    for c in ["candidate_id", "id", "rank"]:
        if c in df.columns:
            return c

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
        "database": "NOMAD",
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
        elements = sorted(
            str(e) for e in comp.elements
        )
        n_elements = len(elements)

        print(f"[{i+1}/{len(df)}] {formula}")

        status = "complete"
        error = ""
        raw_entries = []

        try:
            raw_entries = query_element_system(
                elements
            )

            print(
                "  entries containing all elements:",
                len(raw_entries),
            )

        except Exception as exc:
            status = "error"
            error = str(exc)

            print("  ERROR:")
            print("   ", error[:1500])

        # Enforce exact element-system locally.
        entries = []

        for entry in raw_entries:
            mat = material_record(entry)

            returned_elements = sorted(
                mat.get("elements", []) or []
            )

            returned_n = mat.get("n_elements")

            if (
                returned_elements == elements
                and returned_n == n_elements
            ):
                entries.append(entry)

        print(
            "  exact element-system entries:",
            len(entries),
        )

        exact = []

        for entry in entries:
            f = entry_formula(entry)

            if f and same_composition(
                formula,
                f,
            ):
                exact.append(entry)

        for entry in exact:
            mat = material_record(entry)

            exact_rows.append({
                "candidate_id": cid,
                "candidate_formula": formula,
                "nomad_formula":
                    entry_formula(entry),
                "entry_id":
                    entry.get("entry_id", ""),
                "upload_id":
                    entry.get("upload_id", ""),
                "elements":
                    "-".join(
                        mat.get("elements", []) or []
                    ),
                "n_elements":
                    mat.get("n_elements", ""),
            })

        neighbors = []

        for entry in entries:
            f = entry_formula(entry)

            if not f:
                continue

            try:
                d = composition_distance(
                    formula,
                    f,
                )
            except Exception:
                continue

            neighbors.append(
                (d, f, entry)
            )

        neighbors.sort(
            key=lambda x: x[0]
        )
        neighbors = neighbors[:TOP_N]

        for rank, (
            dist,
            f,
            entry,
        ) in enumerate(
            neighbors,
            start=1,
        ):
            neighbor_rows.append({
                "candidate_id": cid,
                "candidate_formula": formula,
                "rank": rank,
                "nomad_formula": f,
                "composition_distance": dist,
                "entry_id":
                    entry.get("entry_id", ""),
                "upload_id":
                    entry.get("upload_id", ""),
            })

        nearest = (
            neighbors[0]
            if neighbors
            else None
        )

        summaries.append({
            "candidate_id": cid,
            "formula": formula,
            "query_status": status,
            "raw_entries_containing_all_elements":
                len(raw_entries),
            "same_element_system_entries":
                len(entries),
            "exact_formula_hits":
                len(exact),
            "nearest_formula":
                nearest[1]
                if nearest
                else "",
            "nearest_composition_distance":
                nearest[0]
                if nearest
                else "",
            "nearest_entry_id":
                nearest[2].get(
                    "entry_id",
                    "",
                )
                if nearest
                else "",
            "query_error": error,
        })

        metadata["queries"].append({
            "candidate_id": cid,
            "formula": formula,
            "elements": elements,
            "status": status,
            "raw_entries":
                len(raw_entries),
            "same_element_system_entries":
                len(entries),
            "exact_hits":
                len(exact),
            "error": error,
        })

        time.sleep(0.25)

    pd.DataFrame(
        summaries
    ).to_csv(
        OUT / "candidate_summary.csv",
        index=False,
    )

    pd.DataFrame(
        exact_rows
    ).to_csv(
        OUT / "exact_formula_hits.csv",
        index=False,
    )

    pd.DataFrame(
        neighbor_rows
    ).to_csv(
        OUT / "nearest_neighbors.csv",
        index=False,
    )

    with open(
        OUT / "raw_query_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print()
    print(
        "NOMAD audit complete ->",
        OUT,
    )


if __name__ == "__main__":
    main()
