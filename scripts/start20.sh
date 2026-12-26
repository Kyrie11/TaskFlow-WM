#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset TF_REINDEX
R="$TF_HOME/runs/round20"
mkdir -p "$R/matched"
exec 7>"$R/.start.lock"
flock -n 7 || { echo "Already running"; exit 1; }
D="$TF_HOME/data/womd_v11_matched"
I="$TF_HOME/runs/index15"
RAW="${WOMD_ROOT:-/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario}"
gpu=(--gpus 0 1 --jobs "${JOBS_PER_GPU:-2}" --workers 1 --samples 8 --eval-batch 16)
stages=(core task response)
python scripts/flow20.py doctor
python -u scripts/flow20.py latent >"$R/states.log" 2>&1 & l=$!
python -u -m tf20.release --data "$D" --index "$I" --out "$R/matched" >"$R/release.log" 2>&1 & u=$!
python -u -m tf20.negative --root "$RAW" --out "$R/geometry" --records "${NEG_RECORDS:-2000}" >"$R/negative.log" 2>&1 & g=$!
status=0
warn(){ echo "Incomplete $1"; status=1; }
if [[ ${OLD:-1} == 1 ]]; then
  CUDA_VISIBLE_DEVICES=0 python -u -m tf20.factor --old >"$R/old.log" 2>&1 && python -m tf20.aggregate "$R/old" || warn old
fi
if python -u scripts/flow20.py run "${stages[@]}" --name main --seeds 17 "${gpu[@]}"; then
  CUDA_VISIBLE_DEVICES=0 python -u -m tf20.factor --name main --seeds 17 >"$R/focus.log" 2>&1 && python -m tf20.aggregate "$R/focus_main" || warn focus
  if [[ ${WIDE:-1} == 1 ]]; then
    python -u scripts/flow20.py run types --profile wide --name roles --seeds 17 "${gpu[@]}" || warn roles
  fi
  if [[ ${REPEAT:-0} == 1 ]]; then
    python -u scripts/flow20.py run "${stages[@]}" --name rep --seeds 29 43 "${gpu[@]}" && python scripts/flow20.py pool || warn rep
    CUDA_VISIBLE_DEVICES=0 python -u -m tf20.factor --name rep --seeds 29 43 >"$R/rep_factor.log" 2>&1 && python -m tf20.aggregate "$R/focus_rep" || warn rep_factor
  fi
else
  warn main
fi
wait "$l" || warn states
wait "$u" || warn release
wait "$g" || warn negative
python scripts/flow20.py pack
exit "$status"
