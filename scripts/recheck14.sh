#!/usr/bin/env bash
# Fixed-weight counterfactual INPUT ablations. No parameter updates.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
old=${1:?path to prior runs directory}
dest=${2:-runs/frozen14}
[[ ! -e "$dest" && ! -e "${dest}_results.zip" ]] || { echo 'Choose a fresh destination' >&2; exit 2; }
mkdir -p "$dest"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for group in ${GROUPS14:-mechanism free_binding}; do
  case $group in
    mechanism) mode=v11_exposure; ablations="native no_exp broadcast local front reverse permuted" ;;
    free_binding) mode=v2b_feature_persistent; ablations="native anchor bind refresh" ;;
    *) exit 2 ;;
  esac
  base="$old/v13_$group"
  for seed in ${SEEDS:-17 29 43}; do
    ckpt="$base/seed_$seed/$mode/train/best.pt"
    test -f "$ckpt" && test -f "$base/toy/manifest.json" || { echo "Missing $ckpt or its toy dataset" >&2; exit 2; }
    for name in $ablations; do
      root="$dest/seed_$seed/${group}_$name"
      common=(--toy-data "$base/toy" --ckpt "$ckpt" --device "${DEVICE:-cuda}" --seed 17 --horizon 20 --samples 4 --max-scenes 64 --scene-batch "${SCENE_BATCH:-8}" --ablate "$name")
      python -m taskflow.reactive "${common[@]}" --out "$root/reactive_toy"
      python -m taskflow.reactive "${common[@]}" --out "$root/matched" --matched
    done
  done
done
python scripts/collect_results.py --run "$dest" --out "${dest}_results.zip"
