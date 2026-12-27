#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TF_REINDEX
R="$TF_HOME/runs/round21"
V="$TF_HOME/runs/round20"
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
python scripts/flow21.py doctor
python -u -m tf21.innovation >"$R/innovation.log" 2>&1 & l=$!
python -u -m tf21.geometry --root "$RAW" --out "$R/geometry" --records "${RECORDS:-2000}" >"$R/geometry.log" 2>&1 & g=$!
for t in old focus_main;do
    mkdir -p "$R/$t"
    if [[ -e "$V/$t/focal20.csv" ]];then
        cp "$V/$t/focal20.csv" "$R/$t/"
        if [[ -e "$V/$t/curvature20.csv" ]];then cp "$V/$t/curvature20.csv" "$R/$t/";fi
        python -m tf21.aggregate "$R/$t" || warn "$t"
    else warn "$t";fi
done
if [[ ${RECOVER:-1} == 1 ]];then
    pick 1 && python scripts/recheck21.py recover --gpus "${cards[0]}" --jobs 1 || warn recovery
fi
gpuqueue python -u scripts/flow21.py run core event --name main --seeds 17 || warn main
pick 1 && CUDA_VISIBLE_DEVICES="${cards[0]}" python -m tf21.risk --queue "$R/matched/jobs/main" >"$R/risk.log" 2>&1 || warn risk
if [[ ${FROZEN:-1} == 1 ]];then
    pick 1 && CUDA_VISIBLE_DEVICES="${cards[0]}" python -u -m tf21.frozen >"$R/frozen.log" 2>&1 || warn frozen
fi
if [[ ${REPEAT:-1} == 1 ]];then
    if gpuqueue python -u scripts/recheck21.py repeat && python scripts/recheck21.py pool; then
        pick 1 && CUDA_VISIBLE_DEVICES="${cards[0]}" python -u -m tf21.replicate_focus >"$R/replicate_focus.log" 2>&1 || warn replicate_focus
    else warn replication;fi
fi
wait "$l" || warn innovation
wait "$g" || warn geometry
python scripts/pack21.py
exit "$status"
