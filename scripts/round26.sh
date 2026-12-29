#!/usr/bin/env bash
# One orchestrator. CPU audit, R25 reports and R26 GPU queue write separate directories.
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export GPUS="${GPUS:-0,1}" JOBS="${JOBS:-3}" WORKERS="${WORKERS:-1}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
r="$TF_HOME/runs"
mkdir -p "$r/round26"
exec 9>"$r/round26/driver.lock"
flock -n 9 || { echo "A round26 driver is already running"; exit 2; }
bash scripts/start26.sh doctor
python scripts/graph_report.py --candidates "$r/graph15/local_candidates.ndjson" --out "$r/round26/graph_status.json" --k 8
status=0
python -u scripts/recover25.py >"$r/round26/repair.log" 2>&1 &
repair=$!
bash scripts/audit26.sh all >"$r/round26/audits.log" 2>&1 &
audit=$!
bash scripts/start26.sh all || status=1
if [[ "$status" == 0 && "${REPLICATE:-1}" == 1 ]]; then
    bash scripts/start26.sh replicate || status=1
fi
wait "$repair" || { echo "R25 report incomplete, see repair.log"; status=1; }
wait "$audit" || { echo "Optional CPU audit incomplete, see audits.log"; status=1; }
bash scripts/start26.sh pack || status=1
exit "$status"
