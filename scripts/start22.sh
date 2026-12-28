#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TF_REINDEX
R="$TF_HOME/runs/round22"

mkdir -p "$R"
exec 7>"$R/.start.lock"
flock -n 7 || exit 2
RAW="${WOMD_ROOT:-/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario}"
status=0
warn(){ echo "Incomplete $1"; status=1; }
pick(){
    local free
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',' | sort -k2nr)
    mapfile -t cards < <(echo "$free" | awk -v j="$1" -v allow="${GPU_IDS:-0 1}" 'index(" "allow" "," "$1" ") && $2>=1024+4096*j {print $1}')
    echo "free MiB at stage entry: $free GPUs: ${cards[*]}"
    [[ ${#cards[@]} -gt 0 ]]
}
gpuqueue(){
    local jobs="${JOBS_PER_GPU:-2}"
    if ! pick "$jobs"; then jobs=1; pick 1 || return 1; fi
    if "$@" --gpus "${cards[@]}" --jobs "$jobs"; then return 0; fi
    if [[ "$jobs" -gt 1 ]]; then
        echo "Retry once with one job per eligible GPU, same batch and plan"
        pick 1 && "$@" --gpus "${cards[@]}" --jobs 1
    else return 1; fi
}
python scripts/flow22.py doctor
python scripts/parents22.py
(
    rc=0
    python -u -m tf22.support >"$R/support.log" 2>&1 || rc=1
    python -u -m tf22.noise >"$R/noise.log" 2>&1 || rc=1
    exit "$rc"
) & l=$!
python -u -m tf22.geometry --root "$RAW" --out "$R/geometry" --records "${RECORDS:-4000}" >"$R/geometry.log" 2>&1 & g=$!
if gpuqueue python -u scripts/flow22.py run core event pulse --name main --seeds 17 29 43; then
    if pick 1; then
        CUDA_VISIBLE_DEVICES="${cards[0]}" python -u -m tf22.focal >"$R/focal.log" 2>&1 & f=$!
        # No extra oversubscription on a single eligible GPU.
        if [[ ${#cards[@]} == 1 ]]; then wait "$f" || warn focal; f=; fi
        for seed in 17 29 43; do
            CUDA_VISIBLE_DEVICES="${cards[-1]}" python -u -m tf22.risk --queue "$R/matched/jobs/main" --seed "$seed" >"$R/risk_$seed.log" 2>&1 || warn risk_$seed
        done
        python -m tf22.risk pool || warn risk_pool
        if [[ -n "$f" ]]; then wait "$f" || warn focal; fi
    else warn diagnostics;fi
else warn main;fi
if [[ ${SCALE:-1} == 1 ]]; then
    pick 1 && CUDA_VISIBLE_DEVICES="${cards[0]}" python -u -m tf22.scale >"$R/scale.log" 2>&1 || warn scale
fi
wait "$l" || warn support_or_noise
wait "$g" || warn geometry
echo "final_status=$status"
python scripts/pack22.py
exit "$status"
