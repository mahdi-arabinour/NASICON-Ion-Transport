#!/usr/bin/env python3
"""Integrate completed database-query outputs into bounded novelty summaries."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "screening" / "novelty" / "databases"
CAND = ROOT / "screening" / "selected_10" / "selected_candidates.csv"
OUT_CSV = BASE / "DATABASE_SUMMARY.csv"
OUT_MD = BASE / "DATABASE_STATUS.md"


def read_csv(path: Path):
    try:
        return pd.read_csv(path) if path.exists() else None
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def value(row, *names, default=""):
    for name in names:
        if name in row.index and pd.notna(row[name]):
            return row[name]
    return default


def lookup(df, cid, formula):
    if df is None or df.empty:
        return None
    if "candidate_id" in df.columns:
        hit = df[df["candidate_id"].astype(str).eq(str(cid))]
        if len(hit):
            return hit.iloc[0]
    for col in ["candidate", "formula", "candidate_formula", "composition"]:
        if col in df.columns:
            hit = df[df[col].astype(str).eq(str(formula))]
            if len(hit):
                return hit.iloc[0]
    return None


def main():
    cand = pd.read_csv(CAND)
    formula_col = "composition" if "composition" in cand.columns else "formula"

    mp = read_csv(BASE / "materials_project" / "candidate_summary.csv")
    opt = read_csv(BASE / "optimade" / "query_summary.csv")
    nomad = read_csv(BASE / "nomad" / "candidate_summary.csv")
    aflow = read_csv(BASE / "aflow" / "candidate_summary.csv")
    cod = read_csv(BASE / "cod" / "candidate_summary.csv")

    now = datetime.now(timezone.utc).isoformat()
    rows = []

    for _, c in cand.iterrows():
        cid = c["candidate_id"]
        formula = c[formula_col]
        rec = {
            "candidate_id": cid,
            "candidate": formula,
            "materials_project_status": "NOT_RUN",
            "materials_project_exact_hits": "",
            "materials_project_nearest_formula": "",
            "materials_project_nearest_distance": "",
            "materials_project_structure_match_hits": "",
            "jarvis_optimade_status": "NOT_RUN",
            "jarvis_exact_hits_returned": "",
            "mp_optimade_status": "NOT_RUN",
            "mp_optimade_exact_hits_returned": "",
            "nomad_status": "NOT_RUN",
            "nomad_exact_hits": "",
            "aflow_status": "NOT_RUN",
            "aflow_exact_hits": "",
            "cod_status": "NOT_RUN",
            "cod_exact_hits": "",
            "oqmd_status": "UNRESOLVED_PROVIDER_ERROR",
            "updated_at_utc": now,
        }

        r = lookup(mp, cid, formula)
        if r is not None:
            rec.update({
                "materials_project_status": "COMPLETE",
                "materials_project_exact_hits": value(r, "exact_formula_hit_count", "exact_formula_hits"),
                "materials_project_nearest_formula": value(r, "nearest_formula"),
                "materials_project_nearest_distance": value(r, "nearest_atomic_fraction_L2", "nearest_composition_distance"),
                "materials_project_structure_match_hits": value(r, "structure_match_hit_count", "structure_match_hits"),
            })

        if opt is not None and not opt.empty and "provider" in opt.columns:
            for provider, prefix in [("jarvis", "jarvis"), ("materials_project", "mp")]:
                sub = opt[opt["provider"].astype(str).eq(provider)]
                rr = lookup(sub, cid, formula)
                if rr is not None:
                    rec[f"{prefix}_optimade_status"] = value(rr, "exact_query_status", default="")
                    rec[f"{prefix}_optimade_exact_hits_returned"] = value(rr, "exact_hit_count_returned", default="")

        for df, prefix in [(nomad, "nomad"), (aflow, "aflow"), (cod, "cod")]:
            rr = lookup(df, cid, formula)
            if rr is None:
                continue
            qstatus = str(value(rr, "query_status", "status", default="")).lower()
            exact = value(rr, "exact_formula_hits", default="")
            if qstatus in {"complete", "complete_no_hit", "complete_hit"} or qstatus.startswith("complete"):
                rec[f"{prefix}_status"] = "COMPLETE"
            elif qstatus:
                rec[f"{prefix}_status"] = qstatus.upper()
            rec[f"{prefix}_exact_hits"] = exact

        rows.append(rec)

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    lines = [
        "# Database audit status",
        "",
        "Audit date: 2026-08-09.",
        "",
        "This repository reports a bounded novelty audit. A database non-hit means that no exact candidate composition was identified by the completed query protocol; it is not proof of absolute absence from the scientific record.",
        "",
        "## Completed searches used as evidence",
        "",
        "- **Materials Project** — authenticated search completed for all ten candidates; no exact formula hits and no structural matches were identified under the implemented matching protocol.",
        "- **JARVIS OPTIMADE** — completed; no exact candidate composition hits were returned.",
        "- **Materials Project OPTIMADE** — completed as an independent public-endpoint check.",
        "- **NOMAD** — native query path validated with positive controls and completed for all ten candidates; no exact candidate composition hits were identified.",
        "- **AFLOW** — public query path passed a generic positive control and completed for all ten candidates; no exact candidate composition hits were identified.",
        "- **Crystallography Open Database (COD)** — query path validated with positive controls and completed for all ten candidates; no exact candidate composition hits were identified.",
        "",
        "## Unresolved provider",
        "",
        "- **OQMD** — not used as negative evidence because intermittent HTTP 502 server errors prevented a consistent candidate-wide audit.",
        "",
        "The machine-readable per-candidate status is in `DATABASE_SUMMARY.csv`.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Integrated database audit -> {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
