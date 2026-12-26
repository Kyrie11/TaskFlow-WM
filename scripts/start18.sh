#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R="$TF_HOME/runs/round18"
mkdir -p "$R"
exec 9>"$R/.start.lock"
flock -n 9 || { echo "Already running"; exit 1; }
flow(){ python -u scripts/flow18.py "$@"; }
flow doctor
flow graph --records 2000 >"$R/graph.log" 2>&1 &
g=$!
flow latent >"$R/latent.log" 2>&1 &
l=$!
flow sweep --records "${RECORDS:-10000}" --workers "${CPU_JOBS:-3}" >"$R/sweep.log" 2>&1 &
s=$!
rc=0
flow run core goal response --name screen --horizon 20 --seeds 17 --gpus 0 1 --jobs "${JOBS_PER_GPU:-2}" --workers 1 --eval-batch 16 || rc=1
for x in "$g" "$l" "$s"; do wait "$x" || rc=1; done
flow pack
if [[ "$rc" != 0 ]]; then echo "One or more jobs failed. Check round18 logs and bundle.";fi
exit "$rc"
