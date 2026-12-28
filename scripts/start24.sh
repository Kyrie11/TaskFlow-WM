#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export GPUS="${GPUS:-0,1}" JOBS="${JOBS:-3}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset TF_REINDEX
mkdir -p "$TF_HOME/runs/round24"
python -u scripts/flow24.py "${1:-all}" 2>&1 | tee -a "$TF_HOME/runs/round24/start.log"
