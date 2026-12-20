#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${1:-runs/smoke_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$BASE"
python -m unittest discover -s tests -v 2>&1 | tee "$BASE/tests.log"
python -m taskflow.synthetic --out "$BASE/toy" --train 24 --val 8 --test 8
for MODE in global relative map_raw resource raw exposure hybrid; do
  python -m taskflow.train --data "$BASE/toy" --out "$BASE/$MODE/train" --mode "$MODE" --device cpu --epochs 2 --warmup 1 --horizon 5 --batch-size 8 --workers 0 --hidden 32
  python -m taskflow.evaluate --data "$BASE/toy" --ckpt "$BASE/$MODE/train/best.pt" --out "$BASE/$MODE/test_id" --device cpu --horizon 10 --samples 2 --batch-size 4 --workers 0
  python -m taskflow.reactive --toy-data "$BASE/toy" --ckpt "$BASE/$MODE/train/best.pt" --out "$BASE/$MODE/reactive" --device cpu --horizon 10 --samples 2 --max-scenes 8
done
python -m taskflow.pilot --data "$BASE/toy" --out "$BASE/observational" --device cpu --workers 0 --horizon 5 --batch-size 8
python -m taskflow.compare --baseline "$BASE/relative/test_id/scenes.csv" --candidate "$BASE/hybrid/test_id/scenes.csv" --out "$BASE/compare_factual.json"
python -m taskflow.compare --baseline "$BASE/relative/reactive/scenes.csv" --candidate "$BASE/hybrid/reactive/scenes.csv" --out "$BASE/compare_reactive.json"
echo "Smoke completed: $BASE"
