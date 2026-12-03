#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${INFINITEDANCE_PYTHON:-python}
if [[ $# -eq 0 || ${1:-} == --help || ${1:-} == -h ]]; then
    exec "$py" "$root/inference/audio_to_dance.py" --help
fi
export INFINITEDANCE_GPU=${INFINITEDANCE_GPU:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$INFINITEDANCE_GPU" --query-gpu=uuid --format=csv,noheader)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export SAFE_REP_PENALTY=1.20 SAFE_MAX_REP_S0=8 SAFE_MAX_REP_OTHER=16 SAFE_NGRAM_S0=5 SAFE_TEMP_BOOST=1.8
export MPLCONFIGDIR="$root/.runtime/matplotlib"
export XDG_CACHE_HOME="$root/.runtime/cache"
export NUMBA_CACHE_DIR="$root/.runtime/numba"
mkdir -p "$root/.runtime"

exec 9>"$root/.runtime/gpu-${INFINITEDANCE_GPU}.lock"
flock -n 9 || { echo "An InfiniteDance process is already using GPU $INFINITEDANCE_GPU" >&2; exit 1; }
if [[ ${INFINITEDANCE_ALLOW_SHARED_GPU:-0} != 1 && -n $(nvidia-smi -i "$INFINITEDANCE_GPU" --query-compute-apps=pid --format=csv,noheader) ]]; then
    echo "GPU $INFINITEDANCE_GPU already has a CUDA compute process." >&2
    exit 1
fi

if [[ $# -eq 1 ]]; then
    name=$(basename -- "$1")
    set -- "$1" --output "$root/outputs/${name%.*}_$(date +%Y%m%d_%H%M%S_%N)"
fi
destination=
stage=full
previous=
for argument in "$@"; do
    if [[ $previous == --output ]]; then destination=$argument; fi
    case "$argument" in
        --prepare-only) stage=prepare ;;
        --continue-prepared) stage=generate ;;
    esac
    previous=$argument
done
# Device-wide NVML readings mix unrelated processes on a shared GPU.
if [[ -z $destination || ${INFINITEDANCE_ALLOW_SHARED_GPU:-0} == 1 ]]; then
    exec "$py" -u "$root/inference/audio_to_dance.py" "$@"
fi
usage=$(mktemp "$root/.runtime/gpu.XXXXXXXX")
nvidia-smi -i "$INFINITEDANCE_GPU" --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$usage" &
monitor=$!
cleanup() {
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    rm -f -- "$usage"
}
trap cleanup EXIT
set +e
"$py" -u "$root/inference/audio_to_dance.py" "$@"
status=$?
set -e
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
if [[ -f "$destination/metrics.json" ]]; then
    "$py" - "$destination/metrics.json" "$usage" "$stage" <<'PY'
import json
from pathlib import Path
import sys
path, samples = map(Path, sys.argv[1:3])
metrics = json.loads(path.read_text())
values = [int(x.strip()) for x in samples.read_text().splitlines() if x.strip().isdigit()]
if values:
    phases = metrics.setdefault("gpu_memory_by_process", {})
    phases[sys.argv[3]] = {"peak_mib": max(values), "baseline_mib": values[0], "samples": len(values)}
    metrics["peak_gpu_used_mib"] = max(x["peak_mib"] for x in phases.values())
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
PY
fi
exit "$status"
