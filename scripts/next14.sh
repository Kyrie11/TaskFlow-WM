#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
stage=${1:?components | recipient | structure | surface | lag}
case "$stage" in
  lag) ref=v14_front_linear ;;
  components) ref=v13_velocity_init ;;
  recipient) ref=v13_velocity_init ;;
  structure) ref=v13_velocity_init ;;
  surface) ref=v14_surface_off ;;
  *) echo "Unknown stage $stage" >&2; exit 2;;
esac
data=${DATA:-data/womd_v11_matched}
bs=${BATCH:-32}
base=${BASE:-runs/v14_${stage}_b${bs}}
read -r -a gpu <<< "${GPUS:-0 1}"
# Queue independently launched V14 stages that use overlapping device IDs.
# Sort first, so inverted GPU order cannot deadlock. Optional for managed clusters.
if [[ "${TFWM_QUEUE:-0}" == 1 ]] && command -v flock >/dev/null; then
    lockdir="${XDG_CACHE_HOME:-$HOME/.cache}/taskflow-wm"
    mkdir -p "$lockdir"
    while read -r g; do
        [[ "$g" =~ ^([0-9]+|GPU-[A-Za-z0-9-]+)$ ]] || exit 2
        exec {lockfd}>"$lockdir/gpu_$g.lock"
        echo "Waiting for GPU $g V14 queue"
        flock "$lockfd"
    done < <(printf '%s\n' "${gpu[@]}" | sort -u)
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
[[ ! -e "$base" && ! -e "${base}_results.zip" ]] || { echo "Choose a fresh BASE" >&2; exit 2; }
args=(--stage "$stage" --data "$data" --base "$base" --gpus "${gpu[@]}" --jobs-per-gpu "${JOBS_PER_GPU:-2}"
 --workers "${WORKERS:-2}" --batch "$bs" --eval-batch "${EVAL_BATCH:-8}" --scene-batch "${SCENE_BATCH:-8}"
 --epochs "${EPOCHS:-12}" --seeds "${SEEDS:-17 29 43}" --eval-seed 17 --horizon 10 --eval-horizon 20 --samples 4 --matched)
if [[ "${BATCH_SAMPLES:-1}" == 1 ]]; then args+=(--batch-samples); fi
if [[ -n "${MODES:-}" ]]; then args+=(--modes "$MODES"); fi
python -u scripts/run_stage.py "${args[@]}"
python scripts/report14.py --base "$base" --baseline "$ref"
python scripts/collect_results.py --run "$base" --out "${base}_results.zip" --require-complete
