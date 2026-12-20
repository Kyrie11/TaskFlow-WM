#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${1:-runs/smoke_v11}
mkdir -p "$BASE"
python -m unittest discover -s tests -v 2>&1 | tee "$BASE/tests.log"
python -m taskflow.synthetic --out "$BASE/toy" --train 12 --val 4 --test 4
python -m taskflow.audit_v11 --data "$BASE/toy" --out "$BASE/audit.json" --device cpu --workers 0 --batch-size 4 --horizon 10
for MODE in v11_relative v11_resource v11_exposure v11_hybrid v2a_refresh v2a_persistent; do
  python -m taskflow.train --data "$BASE/toy" --out "$BASE/$MODE/train" --mode "$MODE" --device cpu --epochs 2 --warmup 1 --horizon 3 --batch-size 4 --workers 0 --hidden 32
  python -m taskflow.evaluate --data "$BASE/toy" --ckpt "$BASE/$MODE/train/best.pt" --out "$BASE/$MODE/test_id" --device cpu --horizon 5 --samples 2 --batch-size 4 --workers 0
  python -m taskflow.reactive --toy-data "$BASE/toy" --ckpt "$BASE/$MODE/train/best.pt" --out "$BASE/$MODE/reactive_toy" --device cpu --horizon 5 --samples 2 --max-scenes 4
 done
python -m taskflow.pilot --data "$BASE/toy" --out "$BASE/support_long" --device cpu --workers 0 --batch-size 4 --horizon 5 --modes 'v11_relative v11_resource v11_exposure v11_hybrid' --longitudinal-only
python -m taskflow.binding_diagnostic --data "$BASE/toy" --ckpt "$BASE/v2a_persistent/train/best.pt" --out "$BASE/binding" --device cpu --horizon 5 --workers 0
python -m taskflow.compare --baseline "$BASE/v2a_refresh/test_id/scenes.csv" --candidate "$BASE/v2a_persistent/test_id/scenes.csv" --out "$BASE/compare_binding.json"
