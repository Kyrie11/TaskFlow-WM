#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R="$TF_HOME/runs/round19"
mkdir -p "$R"
exec 9>"$R/.start.lock"
flock -n 9 || { echo "Already running"; exit 1; }
flow(){ python -u scripts/flow19.py "$@"; }
flow doctor
flow latent >"$R/latent.log" 2>&1 &
l=$!
flow sweep --records "${RECORDS:-10000}" --workers "${CPU_JOBS:-3}" >"$R/sweep.log" 2>&1 &
s=$!
rc=0
flow run rep task response --name screen --horizon 20 --seeds 17 --gpus 0 1 --jobs "${JOBS_PER_GPU:-2}" --workers 1 --eval-batch 16 || rc=1
Q="$R/matched/jobs/screen"
if [[ "${TF_REINDEX:-0}" == 1 ]]; then Q="$R/matched_reindex/jobs/screen"; fi
if [[ "$rc" == 0 ]]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m tf19.calibrate --queue "$Q" > "$R/calibration.log" 2>&1 || rc=1
fi
if [[ "${REPEAT:-1}" == 1 && -e "$Q/status.json" ]]; then
  flow run repeat --name gradients --horizon 20 --seeds 29 43 --gpus 0 1 --jobs "${JOBS_PER_GPU:-2}" --workers 1 --eval-batch 16 || rc=1
  flow pool || rc=1
fi
if [[ "${SMALL:-1}" == 1 && -e "$Q/status.json" ]]; then
  flow run efficiency --budget 25 --name quarter --seeds 17 --gpus 0 1 --jobs "${JOBS_PER_GPU:-2}" --workers 1 --eval-batch 16 || rc=1
fi
for x in "$l" "$s"; do wait "$x" || rc=1; done
flow pack
if [[ "$rc" != 0 ]]; then echo "Partial run. Check training, sweep, latent and calibration logs.";fi
exit "$rc"
