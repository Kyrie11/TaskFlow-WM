#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export GPUS="${GPUS:-0,1}" WORKERS="${WORKERS:-1}" JOBS="${JOBS:-8}"
export PROBE_BATCH="${PROBE_BATCH:-12}" TRAIN_BATCH="${TRAIN_BATCH:-32}"
export BATCH=32 EVAL_BATCH=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset TF_REINDEX TF_ROUTES
exec python -u scripts/flow32.py "${1:-plan}"
