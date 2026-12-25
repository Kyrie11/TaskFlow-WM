#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
R="$TF_HOME/runs/round17"
mkdir -p "$R"
exec 9>"$R/.start.lock"
flock -n 9 || { echo "round17 already running"; exit 1; }
flow() { python -u scripts/flow17.py "$@"; }
flow doctor
flow plan change axis pointer --name screen --horizon 20
if [[ "${BENCH:-1}" == 1 ]]; then
  flow bench --profile "${BENCH_PROFILE:-wide}" --gpus 0 2>&1 | tee "$R/bench.log"
fi
flow graph --records "${RECORDS:-2000}" >"$R/graph.log" 2>&1 &
geo=$!
flow latent >"$R/latent.log" 2>&1 &
lat=$!
rc=0
flow run change axis pointer --name screen --horizon 20 --seeds 17 --gpus 0 1 --jobs "${JOBS_PER_GPU:-2}" --workers 1 --eval-batch "${EVAL_BATCH:-16}" || rc=1
wait "$geo" || { echo "Check $R/graph.log"; rc=1; }
wait "$lat" || { echo "Check $R/latent.log"; rc=1; }
flow pack
exit "$rc"
