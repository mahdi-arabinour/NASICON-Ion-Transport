# Database-audit reproduction guide

This release includes the dated outputs from the completed 2026-08-09 bounded database audit. Rerunning the live services is optional and may produce different results as databases evolve.

## Environment

From the repository root:

```bash
python -m venv .venv-novelty
source .venv-novelty/bin/activate
python -m pip install --upgrade pip
python -m pip install --upgrade mp-api pymatgen pandas requests pymysql
```

Materials Project requires a reproducer-provided API key:

```bash
export MP_API_KEY="YOUR_KEY"
```

No API key is stored in this repository.

## Canonical live-audit command

```bash
bash scripts/run_novelty_database_audit.sh
```

The runner attempts the supported live providers and then regenerates the integrated summary. Provider errors are preserved as errors rather than converted into non-hits.

## Included outputs

Materials Project:
- `materials_project/candidate_summary.csv`
- `materials_project/exact_formula_hits.csv`
- `materials_project/chemical_system_neighbors.csv`
- `materials_project/nearest_neighbors.csv`
- `materials_project/structure_match_hits.csv`
- `materials_project/raw_query_metadata.json`

Public/provider outputs:
- `optimade/query_summary.csv`
- `optimade/raw_queries.json`
- `nomad/`
- `aflow/`
- `cod/`

Integrated outputs:
- `DATABASE_SUMMARY.csv`
- `DATABASE_STATUS.md`
- `DATABASE_COVERAGE.csv`

## Interpretation

A zero-hit result means only that the queried database returned no matching entry under the recorded protocol and date. It is not proof that a composition has never been reported. OQMD is explicitly unresolved in this release because intermittent HTTP 502 errors prevented a consistent candidate-wide audit.
