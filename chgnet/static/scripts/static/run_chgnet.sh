#!/usr/bin/env bash
# One maintained CHGNet static relaxation launcher. Run only in a prepared CUDA environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
SCRIPTS="$ROOT/chgnet/static/scripts"
RESULTS="$ROOT/chgnet/static/results"
LOGS="$ROOT/chgnet/static/provenance/logs"
RUNTIME="$ROOT/chgnet/static/provenance/runtime"
STOP="$ROOT/chgnet/static/STOP_AFTER_CURRENT"
PY="${NASICON_CHGNET_PYTHON:-python3}"
MODE="${1:-status}"
WORKERS="${CHGNET_WORKERS:-4}"
THREADS_PER_WORKER="${CHGNET_THREADS_PER_WORKER:-4}"
BENCH_PER_WORKER="${CHGNET_BENCH_PER_WORKER:-1}"

usage() {
  echo 'Usage: bash chgnet/static/scripts/static/run_chgnet.sh {status|aggregate|benchmark|full|resume|pause|clear-pause}' >&2
}
case "$MODE" in
  status)
    ROOT="$ROOT" python3 - <<'PYCODE'
import json,os,pathlib,collections
r=pathlib.Path(os.environ['ROOT'])/'chgnet/static/results/records'
counts=collections.Counter()
for p in r.glob('*.json'):
    try: counts[json.loads(p.read_text()).get('relax_status','UNKNOWN')]+=1
    except (ValueError,OSError):counts['UNREADABLE']+=1
print('records=',sum(counts.values()),'/100',sep='')
for key in sorted(counts): print(f'{key}={counts[key]}')
PYCODE
    exit 0
    ;;
  aggregate)
    exec "$PY" "$SCRIPTS/analysis/aggregate_chgnet.py"
    ;;
  pause)
    touch "$STOP"
    echo 'Pause requested; workers will finish their current structure.'
    exit 0
    ;;
  clear-pause)
    rm -f "$STOP"
    echo 'Pause marker cleared.'
    exit 0
    ;;
  benchmark|full|resume) ;;
  *) usage; exit 2 ;;
esac

# Scientific settings remain inside chgnet_worker.py. No automatic package installs
# and no network access: require an explicitly prepared, separate GPU environment.
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'CHGNET_WORKERS must be a positive integer' >&2; exit 2; }
[[ "$THREADS_PER_WORKER" =~ ^[1-9][0-9]*$ ]] || { echo 'CHGNET_THREADS_PER_WORKER must be a positive integer' >&2; exit 2; }
if [[ "$MODE" == 'resume' ]]; then MODE='full'; fi
if [[ -f "$STOP" ]]; then
    echo 'Pause marker exists. Run clear-pause before starting another batch.' >&2
    exit 3
fi
"$PY" - <<'PYCODE'
import torch
from chgnet.model.model import CHGNet
if not torch.cuda.is_available(): raise SystemExit('CHGNet production requires CUDA')
model=CHGNet.load(model_name='0.3.0',use_device='cuda',verbose=False)
if str(getattr(model,'version',None))!='0.3.0':
    raise SystemExit('CHGNet checkpoint mismatch (required 0.3.0)')
PYCODE
mkdir -p "$LOGS" "$RUNTIME"
"$PY" -m pip freeze > "$RUNTIME/pip_freeze.txt"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi > "$RUNTIME/nvidia_smi.txt"
else
    echo 'nvidia-smi unavailable' >&2; exit 1
fi
export OMP_NUM_THREADS="$THREADS_PER_WORKER"
export MKL_NUM_THREADS="$THREADS_PER_WORKER"
export OPENBLAS_NUM_THREADS="$THREADS_PER_WORKER"
export NUMEXPR_NUM_THREADS="$THREADS_PER_WORKER"

PIDS=()
for ((i=0;i<WORKERS;i++)); do
    EXTRA=()
    if [[ "$MODE" == 'benchmark' ]]; then
        EXTRA=(--max-structures "$BENCH_PER_WORKER")
    else
        EXTRA=(--retry-failed)
    fi
    "$PY" "$SCRIPTS/static/chgnet_worker.py" --shard-count "$WORKERS" \
        --shard-index "$i" "${EXTRA[@]}" \
        > "$LOGS/worker_$(printf '%02d' "$i").log" 2>&1 &
    PIDS+=("$!")
done
FAILED=0
for p in "${PIDS[@]}"; do
    wait "$p" || FAILED=1
done
if ((FAILED != 0)); then
    echo 'One or more CHGNet worker shards failed; inspect their logs.' >&2
    exit 1
fi
if [[ "$MODE" == 'benchmark' || -f "$STOP" ]]; then
    "$PY" "$SCRIPTS/analysis/aggregate_chgnet.py" --allow-incomplete
else
    "$PY" "$SCRIPTS/analysis/aggregate_chgnet.py"
fi
