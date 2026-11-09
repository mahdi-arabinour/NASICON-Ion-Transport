#!/usr/bin/env bash
set -euo pipefail

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &&
    pwd
)"

TRANSPORT_ROOT="${NASICON_TRANSPORT_ROOT:-$(
    cd "$SCRIPT_DIR/.." &&
    pwd
)}"

RAW_MD_ROOT="${NASICON_RAW_MD_ROOT:-}"
PYTHON="${NASICON_PYTHON:-python3}"
V2_ROOT="${NASICON_V2_ROOT:-}"

VALIDATOR="$SCRIPT_DIR/validate_replicate_transport.py"
GENERATOR="$SCRIPT_DIR/rebuild_replicate_transport.py"
ACCEPTED_DIR="$TRANSPORT_ROOT/results"

[[ -f "$VALIDATOR" ]] ||
    fail "validator not found: $VALIDATOR"

[[ -f "$GENERATOR" ]] ||
    fail "generator not found: $GENERATOR"

if [[ "$PYTHON" == */* ]]; then
    [[ -x "$PYTHON" ]] ||
        fail "Python interpreter is not executable: $PYTHON"
else
    command -v "$PYTHON" >/dev/null 2>&1 ||
        fail "Python interpreter not found: $PYTHON"
fi

[[ -n "$RAW_MD_ROOT" ]] || {
    cat >&2 <<'MSG'
ERROR: NASICON_RAW_MD_ROOT is required for full transport validation.

Point NASICON_RAW_MD_ROOT to the external raw replicate-MD workspace
containing the 30 new runs under:

  runs/*/*/analysis/summary.json
  runs/*/*/metadata.json
  runs/*/*/COMPLETE.json
  runs/*/*/*.traj

The clean transport package intentionally contains frozen accepted CSV
results but does not bundle the raw trajectories.
MSG
    exit 2
}

[[ -d "$RAW_MD_ROOT" ]] ||
    fail "NASICON_RAW_MD_ROOT is not a directory: $RAW_MD_ROOT"

[[ -d "$TRANSPORT_ROOT" ]] ||
    fail "NASICON_TRANSPORT_ROOT is not a directory: $TRANSPORT_ROOT"

[[ -d "$ACCEPTED_DIR" ]] ||
    fail "accepted transport result directory missing: $ACCEPTED_DIR"

[[ -n "$V2_ROOT" ]] || {
    cat >&2 <<'MSG'
ERROR: NASICON_V2_ROOT is required for full transport validation.

Point NASICON_V2_ROOT to the sealed V2 source tree containing:

  SHA256SUMS.txt
  chgnet/md_multitemp/processed/md_finalists_15_summary.csv

The clean pipeline intentionally does not reproduce or impersonate the
sealed historical V2 tree.
MSG
    exit 2
}

[[ -d "$V2_ROOT" ]] ||
    fail "NASICON_V2_ROOT is not a directory: $V2_ROOT"

exec "$PYTHON" \
    "$VALIDATOR" \
    --root "$RAW_MD_ROOT" \
    --accepted-dir "$ACCEPTED_DIR" \
    --v2 "$V2_ROOT" \
    --generator "$GENERATOR"
