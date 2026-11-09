#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-verify}" in
  verify) python3 -B validation/verify_release.py . ;;
  test) python3 -B -m unittest discover -s tests -v ;;
  preflight)
    python3 -B -m unittest discover -s tests -v
    python3 -B validation/verify_release.py .
    ;;
  supplementary) python3 -B validation/verify_supplementary_reconciliation.py ;;
  *) echo "Usage: ./reproduce.sh [verify|test|preflight|supplementary]" >&2; exit 2 ;;
esac
