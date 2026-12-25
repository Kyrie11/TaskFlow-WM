#!/usr/bin/env bash
# Independent CPU analyses overlap the v15 replication. One GPU queue at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
o="$TF_HOME/runs/round16"
mkdir -p "$o"
exec 9>"$o/start16.lock"
flock -n 9 || { echo "A start16 queue is already running"; exit 1; }
python scripts/flow16.py doctor
if [[ ! -s "$o/score.json" || -s "$TF_HOME/runs/graph15/labels.ndjson" ]]; then python scripts/flow16.py labels; fi
python scripts/flow16.py prepare
python scripts/flow16.py diagnose >"$o/diagnose.log" 2>&1 &
diag=$!
status=0
if [[ ${CONFIRM15:-1} == 1 ]]; then
    python scripts/flow16.py run confirm15 --jobs "${JOBS_PER_GPU:-3}" || status=1
fi
if ! wait "$diag"; then
    echo "See $o/diagnose.log. Running independent v16 models without the discovery queue."
    status=1
    python scripts/flow16.py run core gate event --name without_filter --jobs "${JOBS_PER_GPU:-3}" || status=1
else
    python scripts/flow16.py run core gate discovery event --name screen --jobs "${JOBS_PER_GPU:-3}" || status=1
fi
python scripts/flow16.py pack
exit "$status"
