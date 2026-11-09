#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import pandas as pd
import pymysql
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ROOT / "screening" / "selected_10" / "selected_candidates.csv"
OUT = ROOT / "screening" / "novelty" / "databases" / "cod"

HOSTS = [
    "sql.crystallography.net",
    "www.crystallography.net",
]

USER = "cod_reader"
DATABASE = "cod"
PORT = 3306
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
                rtol=1e-5,
                atol=1e-7,
            )
        )
    except Exception:
        return False


def formula_elements(text):
    try:
        return sorted(
            str(e)
            for e in Composition(text).elements
        )
    except Exception:
        return []


def connect():
    errors = []

    for host in HOSTS:
        try:
            conn = pymysql.connect(
                host=host,
                user=USER,
                password="",
                database=DATABASE,
                port=PORT,
                connect_timeout=20,
                read_timeout=60,
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor,
            )
            return host, conn
        except Exception as exc:
            errors.append(f"{host}: {exc}")

    raise RuntimeError(
        "Could not connect to COD public MySQL service: "
        + " | ".join(errors)
    )


def get_candidate_pool(cursor, elements):
    clauses = []

    for e in elements:
        # COD formula fields generally store tokens such as
        # "Na3 Zr2 Si2 P O12". We use both formula fields
        # and later verify the element set with pymatgen.
        clauses.append(
            "(formula REGEXP %s OR calcformula REGEXP %s)"
        )

    params = []

    for e in elements:
        pattern = rf"(^|[[:space:]]){re.escape(e)}([0-9.]|[[:space:]]|$)"
        params.extend([pattern, pattern])

    sql = f"""
        SELECT
            file,
            formula,
            calcformula,
            sg,
            title,
            authors,
            journal,
            year,
            doi,
            duplicateof
        FROM data
        WHERE {" AND ".join(clauses)}
          AND (duplicateof IS NULL OR duplicateof = '')
        LIMIT 5000
    """

    cursor.execute(sql, params)
    return cursor.fetchall()


def best_formula(row):
    return (
        str(row.get("calcformula") or "").strip()
        or str(row.get("formula") or "").strip()
    )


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

    host, conn = connect()
    print("Connected to COD:", host)

    df = pd.read_csv(CANDIDATES)
    formula_col = find_formula_column(df)
    id_col = find_id_column(df)

    summaries = []
    exact_rows = []
    neighbor_rows = []

    metadata = {
        "database": "Crystallography Open Database",
        "host": host,
        "query_timestamp_utc":
            pd.Timestamp.now("UTC").isoformat(),
        "queries": [],
    }

    try:
        with conn.cursor() as cursor:
            for i, row in df.iterrows():
                formula = str(row[formula_col]).strip()
                cid = (
                    str(row[id_col])
                    if id_col is not None
                    else str(i + 1)
                )

                elements = sorted(
                    str(e)
                    for e in Composition(formula).elements
                )

                print(f"[{i+1}/{len(df)}] {formula}")

                status = "complete"
                error = ""
                raw_rows = []

                try:
                    raw_rows = get_candidate_pool(
                        cursor,
                        elements,
                    )
                except Exception as exc:
                    status = "error"
                    error = str(exc)
                    print("  ERROR:", error)

                # Strict same-element-system verification.
                entries = []

                for r in raw_rows:
                    f = best_formula(r)
                    if not f:
                        continue

                    if formula_elements(f) == elements:
                        entries.append(r)

                print(
                    "  same-element-system entries:",
                    len(entries),
                )

                exact = []

                for r in entries:
                    f = best_formula(r)
                    if same_composition(formula, f):
                        exact.append(r)

                for r in exact:
                    exact_rows.append(
                        {
                            "candidate_id": cid,
                            "candidate_formula": formula,
                            "cod_id": r.get("file", ""),
                            "cod_formula":
                                best_formula(r),
                            "space_group":
                                r.get("sg", ""),
                            "title":
                                r.get("title", ""),
                            "authors":
                                r.get("authors", ""),
                            "journal":
                                r.get("journal", ""),
                            "year":
                                r.get("year", ""),
                            "doi":
                                r.get("doi", ""),
                        }
                    )

                neighbors = []

                for r in entries:
                    f = best_formula(r)

                    try:
                        d = composition_distance(
                            formula,
                            f,
                        )
                    except Exception:
                        continue

                    neighbors.append((d, f, r))

                neighbors.sort(key=lambda x: x[0])
                neighbors = neighbors[:TOP_N]

                for rank, (dist, f, r) in enumerate(
                    neighbors,
                    start=1,
                ):
                    neighbor_rows.append(
                        {
                            "candidate_id": cid,
                            "candidate_formula": formula,
                            "rank": rank,
                            "cod_formula": f,
                            "composition_distance": dist,
                            "cod_id": r.get("file", ""),
                            "space_group":
                                r.get("sg", ""),
                            "title":
                                r.get("title", ""),
                            "journal":
                                r.get("journal", ""),
                            "year":
                                r.get("year", ""),
                            "doi":
                                r.get("doi", ""),
                        }
                    )

                nearest = (
                    neighbors[0]
                    if neighbors
                    else None
                )

                summaries.append(
                    {
                        "candidate_id": cid,
                        "formula": formula,
                        "query_status": status,
                        "exact_formula_hits":
                            len(exact),
                        "same_element_system_entries":
                            len(entries),
                        "nearest_formula":
                            nearest[1]
                            if nearest
                            else "",
                        "nearest_composition_distance":
                            nearest[0]
                            if nearest
                            else "",
                        "nearest_cod_id":
                            nearest[2].get("file", "")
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
                        "candidate_pool":
                            len(raw_rows),
                        "same_system_entries":
                            len(entries),
                        "exact_hits":
                            len(exact),
                        "error": error,
                    }
                )

                time.sleep(0.2)

    finally:
        conn.close()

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
    print("COD audit complete ->", OUT)


if __name__ == "__main__":
    main()
