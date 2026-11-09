#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPTS="$ROOT/screening/novelty/scripts"

cd "$ROOT"

mkdir -p   screening/novelty/databases/materials_project   screening/novelty/databases/optimade   screening/novelty/databases/nomad   screening/novelty/databases/aflow   screening/novelty/databases/cod   screening/novelty/databases/validation

if [[ -n "${MP_API_KEY:-}" ]]; then
    python "$SCRIPTS/query_materials_project_candidates.py" --top-n 20
else
    echo "MP_API_KEY not set; skipping Materials Project live query."
fi

python "$SCRIPTS/query_optimade_candidates.py" || true
python "$SCRIPTS/query_nomad_candidates.py" || true
python "$SCRIPTS/query_aflow_candidates.py" || true
python "$SCRIPTS/query_cod_candidates.py" || true
python "$SCRIPTS/integrate_database_audits.py"
python "$SCRIPTS/build_novelty_figure.py" || true

python "$ROOT/scripts/validation/make_manifest.py"
python "$ROOT/scripts/validation/verify_repository.py"
