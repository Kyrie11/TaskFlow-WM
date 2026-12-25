#!/usr/bin/env bash
# WOMD only. Shared GPUs. Launch once per index/base.
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA=${DATA:-/data0/senzeyu2/TaskFlow-WM/data/womd_v11_matched}
export ROOT=${ROOT:-/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario}
R=/data0/senzeyu2/TaskFlow-WM/runs
export INDEX=${INDEX:-$R/index15} LATENT=${LATENT:-$R/filter15} BASE=${BASE:-$R/v15_screen}
export GPUS=${GPUS:-"0 1"} SEEDS=${SEEDS:-17} JOBS_PER_GPU=${JOBS_PER_GPU:-2}
export BATCH=${BATCH:-32} EVAL_BATCH=${EVAL_BATCH:-8} WORKERS=${WORKERS:-2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
OBS=${OBS:-$R/obs15.json};GRAPH=${GRAPH:-$R/graph15}
mkdir -p "$R"
test -f "$DATA/manifest.json"
python tests/test_v15.py
python -c 'import torch,pandas;assert torch.cuda.is_available(),"CUDA unavailable"'
bg=()
if [[ ${MAP:-1} == 1 && ! -e "$GRAPH/graph.json" ]]; then
    python scripts/probe_graph.py --root "$ROOT" --records "${RECORDS:-500}" --seed 17 --out "$GRAPH" --export > "${GRAPH}.log" 2>&1 &
    bg+=($!)
fi
if [[ ! -e "$INDEX/cohort.json" ]]; then
    CUDA_VISIBLE_DEVICES="${GPUS%% *}" python -m taskflow.episodes15 --data "$DATA" --out "$INDEX" --device cuda --batch 16 --workers "$WORKERS"
fi
python scripts/check15.py --data "$DATA" --index "$INDEX"
if [[ ! -e "$LATENT/discovery.json" ]]; then
    python -m taskflow.filter15 --data "$DATA" --index "$INDEX" --out "$LATENT" > "${LATENT}.log" 2>&1 &
    bg+=($!)
fi
if [[ ! -e "$OBS" ]]; then
    python -m taskflow.observable15 --data "$DATA" --index "$INDEX" --out "$OBS" > "${OBS}.log" 2>&1 &
    bg+=($!)
fi
status=0
python scripts/next15.py oracle identity --replay --splits val || status=1
for pid in "${bg[@]}"; do wait "$pid" || status=1; done
if [[ "$status" != 0 ]]; then echo 'Check individual logs. A successful job can be reused.' >&2; fi
python scripts/report15.py --base "$BASE" --latent "$LATENT" --graph "$GRAPH" --obs "$OBS"
exit "$status"
