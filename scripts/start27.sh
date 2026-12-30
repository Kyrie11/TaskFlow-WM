#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export GPUS="${GPUS:-0,1}" JOBS="${JOBS:-2}" WORKERS="${WORKERS:-1}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset TF_REINDEX
if [[ "${1:-all}" == routes ]]; then exec python -u -m tf27.routes; fi
round=round27
if [[ "${TF_ROUTES:-0}" == 1 ]]; then round=round27_linked; fi
case "${1:-all}" in plan|support|pilot|doctor|all|smoke|resume|replicate|pack) ;; *) echo "Unknown command" >&2; exit 2;; esac
if [[ "${1:-all}" == plan ]]; then exec python -u scripts/flow27.py plan; fi
mkdir -p "$TF_HOME/runs/$round"
python -u scripts/flow27.py "${1:-all}" 2>&1 | tee -a "$TF_HOME/runs/$round/${1:-all}.log"
