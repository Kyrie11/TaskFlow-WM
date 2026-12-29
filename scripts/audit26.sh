#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$TF_HOME/runs/round26"
case "${1:-all}" in
  all) audits=(support discovery conflict);;
  support|discovery|conflict) audits=("$1");;
  *) exit 2;;
esac
status=0
for audit in "${audits[@]}"; do
  python -u -m tf26.audit "$audit" 2>&1 | tee -a "$TF_HOME/runs/round26/$audit.log" || status=1
done
exit "$status"
