#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source_run=${1:-runs/v12_exposure}
dst=${2:-runs/v13_matched_existing}
if [[ -e "$dst" || -e "${dst}_results.zip" ]]; then echo 'Choose a new output path' >&2; exit 2; fi
test -f "$source_run/toy/manifest.json" || { echo 'Missing original toy data' >&2; exit 1; }
modes=(v11_resource v11_raw v11_exposure v11_hybrid v12_exposure_pair v12_exposure_temporal v12_hybrid_temporal)
for m in "${modes[@]}"; do
    test -f "$source_run/seed_17/$m/train/best.pt" || { echo "Missing checkpoint $m" >&2; exit 1; }
done
mkdir -p "$dst"
for m in "${modes[@]}"; do
    python -m taskflow.reactive --toy-data "$source_run/toy" --ckpt "$source_run/seed_17/$m/train/best.pt" \
        --out "$dst/$m" --seed 17 --device cuda --horizon 20 --samples 4 --max-scenes 64 --matched
done
for m in "${modes[@]}"; do
    if [[ "$m" != v11_exposure ]]; then
        python -m taskflow.compare --baseline "$dst/v11_exposure/shape_contrast/scenes.csv" \
            --candidate "$dst/$m/shape_contrast/scenes.csv" --out "$dst/${m}_minus_exposure.json"
    fi
done
python scripts/collect_results.py --run "$dst" --out "${dst}_results.zip"
