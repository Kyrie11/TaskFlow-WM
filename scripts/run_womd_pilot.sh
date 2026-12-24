#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${DATA:-data/womd_pilot}"
BASE="${BASE:-runs/womd_pilot}"
DEVICE="${DEVICE:-cuda}"
SEEDS="${SEEDS:-17}"
MODES="${MODES:-global relative map_raw resource raw exposure hybrid}"
EPOCHS="${EPOCHS:-12}"
BATCH="${BATCH:-16}"
EVAL_BATCH="${EVAL_BATCH:-$BATCH}"
EVAL_EXTRA=()
if [[ "${BATCH_SAMPLES:-0}" == 1 ]]; then EVAL_EXTRA+=(--batch-samples); fi
WORKERS="${WORKERS:-4}"
HORIZON="${HORIZON:-10}"
EVAL_HORIZON="${EVAL_HORIZON:-20}"
SAMPLES="${SAMPLES:-4}"
MAX_SCENES="${MAX_SCENES:-0}"
OBJECTIVE="${OBJECTIVE:-auto}"
RANDOM_ANCHOR="${RANDOM_ANCHOR:-0}"
EXTRA=(); [[ "$RANDOM_ANCHOR" == 1 ]] && EXTRA+=(--random-anchor)
TOY_SCENES="${TOY_SCENES:-64}"
RUN_OBS="${RUN_OBS:-1}"
RUN_PHASE="${RUN_PHASE:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"
case "$RUN_PHASE" in all|prepare|models|compare) ;; *) echo "Invalid RUN_PHASE: $RUN_PHASE" >&2; exit 2;; esac
printf 'Effective config: DATA=%s BASE=%s MODES=%s SEEDS=%s OBJECTIVE=%s PHASE=%s GPU=%s\n' "$DATA" "$BASE" "$MODES" "$SEEDS" "$OBJECTIVE" "$RUN_PHASE" "${CUDA_VISIBLE_DEVICES:-unrestricted}"
mkdir -p "$BASE"
if [[ "$RUN_PHASE" == all || "$RUN_PHASE" == prepare ]]; then
"$PYTHON_BIN" - <<'PY' > "$BASE/environment.txt"
import platform,sys,torch,numpy
print(platform.platform(),sys.version)
print("torch",torch.__version__,"numpy",numpy.__version__,"cuda",torch.version.cuda)
print("cuda available",torch.cuda.is_available())
if torch.cuda.is_available():print("GPU",torch.cuda.get_device_name())
PY
git rev-parse HEAD >> "$BASE/environment.txt" 2>/dev/null || true
cp "$DATA/manifest.json" "$BASE/data_manifest.json"
"$PYTHON_BIN" -m taskflow.audit --data "$DATA" --out "$BASE/data_audit.json" --device "$DEVICE" --batch-size "$BATCH" --workers "$WORKERS"
if [[ "${TFWM_V14_AUDIT:-0}" == 1 ]]; then
  "$PYTHON_BIN" -m taskflow.resource_probe --data "$DATA" --out "$BASE/resource_roles.json" --device "$DEVICE" --batch-size "$BATCH" --workers "$WORKERS"
fi
if [[ ! -f "$BASE/toy/manifest.json" ]]; then
  "$PYTHON_BIN" -m taskflow.synthetic --out "$BASE/toy" --train 16 --val 8 --test "$TOY_SCENES"
fi
fi
SPLITS=$("$PYTHON_BIN" - "$DATA" <<'PY'
import json,sys
from pathlib import Path
d=json.loads((Path(sys.argv[1])/'manifest.json').read_text())['splits']
print(' '.join(s for s in ['test_id','test_ood'] if d.get(s)))
PY
)
if [[ -z "$SPLITS" ]]; then echo "No test splits, prepare more raw records"; exit 1; fi
if [[ "$RUN_PHASE" == prepare ]]; then exit 0; fi
if [[ "$RUN_PHASE" == models && ! -f "$BASE/toy/manifest.json" ]]; then
  echo "Missing shared toy data; run prepare first" >&2; exit 1
fi
for SEED in $SEEDS; do
  if [[ "$RUN_PHASE" == all || "$RUN_PHASE" == models ]]; then
  for MODE in $MODES; do
    DST="$BASE/seed_$SEED/$MODE"
    if [[ ! -f "$DST/train/best.pt" ]]; then
      "$PYTHON_BIN" -m taskflow.train --data "$DATA" --out "$DST/train" --mode "$MODE" --device "$DEVICE" --seed "$SEED" --epochs "$EPOCHS" --horizon "$HORIZON" --batch-size "$BATCH" --workers "$WORKERS" --objective "$OBJECTIVE" "${EXTRA[@]}"
    else
      if [[ "${STRICT_RUN:-0}" == 1 ]]; then
        "$PYTHON_BIN" - "$DST" "$DATA" "$MODE" "$SEED" "$EPOCHS" "$BATCH" "$HORIZON" "$OBJECTIVE" <<'CHECK'
import json,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1])/'train'; data,mode,seed,epochs,batch,horizon,obj=sys.argv[2:]
c=json.loads((p/'config.json').read_text()); rows=[json.loads(l) for l in (p/'history.jsonl').read_text().splitlines()]
expected=dict(mode=mode,seed=int(seed),epochs=int(epochs),batch_size=int(batch),horizon=int(horizon),objective=obj,manifest_sha256=hashlib.sha256((Path(data)/'manifest.json').read_bytes()).hexdigest())
if any(c.get(k)!=v for k,v in expected.items()) or not rows or rows[-1]['epoch']!=int(epochs) or not (p/'latest.pt').is_file():raise RuntimeError('Incomplete or mismatched checkpoint; use fresh --base')
CHECK
      fi
      echo "Existing checkpoint $DST/train/best.pt (not retraining; use a fresh BASE for changed config)"
    fi
    for SPLIT in $SPLITS; do
      "$PYTHON_BIN" -m taskflow.evaluate --data "$DATA" --ckpt "$DST/train/best.pt" --out "$DST/$SPLIT" --split "$SPLIT" --device "$DEVICE" --seed "${EVAL_SEED:-$SEED}" --horizon "$EVAL_HORIZON" --samples "$SAMPLES" --batch-size "$EVAL_BATCH" "${EVAL_EXTRA[@]}" --workers "$WORKERS" --max-scenes "$MAX_SCENES"
    done
    "$PYTHON_BIN" -m taskflow.reactive --scene-batch "${SCENE_BATCH:-0}" --toy-data "$BASE/toy" --ckpt "$DST/train/best.pt" --out "$DST/reactive_toy" --device "$DEVICE" --seed "${EVAL_SEED:-$SEED}" --horizon "$EVAL_HORIZON" --samples "$SAMPLES" --max-scenes "$TOY_SCENES"
    if [[ "${RUN_MATCHED:-0}" == 1 ]]; then
      "$PYTHON_BIN" -m taskflow.reactive --scene-batch "${SCENE_BATCH:-0}" --toy-data "$BASE/toy" --ckpt "$DST/train/best.pt" --out "$DST/matched" --device "$DEVICE" --seed "${EVAL_SEED:-$SEED}" --horizon 20 --samples "$SAMPLES" --max-scenes "$TOY_SCENES" --matched
    fi
  done
  fi
  if [[ "$RUN_PHASE" == all || "$RUN_PHASE" == compare ]]; then
  EXTRA_SPLITS=""; if [[ "${RUN_MATCHED:-0}" == 1 ]]; then EXTRA_SPLITS="matched/shape_contrast"; fi
  for SPLIT in $SPLITS reactive_toy $EXTRA_SPLITS; do
    if [[ -f "$BASE/seed_$SEED/relative/$SPLIT/scenes.csv" ]]; then
      for MODE in $MODES; do
        [[ "$MODE" == relative ]] && continue
        "$PYTHON_BIN" -m taskflow.compare --baseline "$BASE/seed_$SEED/relative/$SPLIT/scenes.csv" --candidate "$BASE/seed_$SEED/$MODE/$SPLIT/scenes.csv" --out "$BASE/seed_$SEED/paired/${MODE}_vs_relative_${SPLIT//\//_}.json"
      done
    fi
  done
  EXTRA_SPLITS=""; if [[ "${RUN_MATCHED:-0}" == 1 ]]; then EXTRA_SPLITS="matched/shape_contrast"; fi
  for SPLIT in $SPLITS reactive_toy $EXTRA_SPLITS; do
    for PAIR in v11_resource:v13_velocity_init v11_resource:v13_ego_only v11_resource:v13_no_self v11_exposure:v13_no_self v13_mask:v13_generic v13_mask:v13_typed v13_generic:v13_no_self v13_typed:v13_no_self v13_no_self:v13_residual v2b_feature_refresh:v2c_feature_bind_only v2b_feature_refresh:v2c_feature_anchor_only v2c_feature_anchor_only:v2b_feature_persistent v2c_feature_bind_only:v2b_feature_persistent map_raw:resource resource:raw resource:exposure raw:hybrid exposure:hybrid raw:exposure v11_relative:v11_resource v11_global:v11_resource v11_map_raw:v11_resource v11_resource:v11_raw v11_resource:v11_exposure v11_raw:v11_exposure v11_raw:v11_hybrid v11_exposure:v11_hybrid v11_resource:v2a_persistent v11_resource:v2a_refresh v2a_refresh:v2a_persistent v11_exposure:v12_exposure_pair v12_exposure_pair:v12_exposure_temporal v12_exposure_temporal:v12_hybrid_temporal v11_resource:v2b_feature_refresh v2b_feature_refresh:v2b_feature_persistent v2b_feature_persistent:v2a_persistent v2a_refresh:v2b_bind_only v2a_refresh:v2b_anchor_only v2b_bind_only:v2a_persistent v2b_anchor_only:v2a_persistent; do
      A="${PAIR%:*}"; B="${PAIR#*:}"
      if [[ -f "$BASE/seed_$SEED/$A/$SPLIT/scenes.csv" && -f "$BASE/seed_$SEED/$B/$SPLIT/scenes.csv" ]]; then
        "$PYTHON_BIN" -m taskflow.compare --baseline "$BASE/seed_$SEED/$A/$SPLIT/scenes.csv" --candidate "$BASE/seed_$SEED/$B/$SPLIT/scenes.csv" --out "$BASE/seed_$SEED/paired/${B}_vs_${A}_${SPLIT//\//_}.json"
      fi
    done
  done
  fi
done
if [[ ( "$RUN_PHASE" == all || "$RUN_PHASE" == compare ) && "$RUN_OBS" == 1 ]]; then
  "$PYTHON_BIN" -m taskflow.pilot --data "$DATA" --out "$BASE/observational" --device "$DEVICE" --workers "$WORKERS" --batch-size "$BATCH" --horizon 10
fi
echo "Completed phase $RUN_PHASE: $BASE"
