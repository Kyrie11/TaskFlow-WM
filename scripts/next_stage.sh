#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?Choose free_binding, control, mechanism or residual}
case "$stage" in
  free_binding|control|mechanism|residual) ;;
  *) echo "Unknown stage $stage" >&2; exit 2;;
esac
base=${BASE:-runs/v13_$stage}
data=${DATA:-data/womd_v11_matched}
per=${JOBS_PER_GPU:-4}
read -r -a devices <<< "${GPUS:-0 1}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs
if [[ -e "$base" || -e "${base}_results.zip" ]]; then
    echo "Use a fresh BASE" >&2; exit 2
fi
args=(--stage "$stage" --data "$data" --base "$base" --gpus "${devices[@]}"
      --jobs-per-gpu "$per" --workers "${WORKERS:-2}" --batch 8
      --seeds "${SEEDS:-17 29 43}" --eval-seed 17 --horizon 10 --eval-horizon 20 --samples 4 --matched)
if [[ -n "${MODES:-}" ]]; then args+=(--modes "$MODES"); fi
if [[ -n "${OBJECTIVE:-}" ]]; then args+=(--objective "$OBJECTIVE"); fi
python -u scripts/run_stage.py "${args[@]}"
python scripts/collect_results.py --run "$base" --out "${base}_results.zip" --require-complete
