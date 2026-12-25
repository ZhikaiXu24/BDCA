#!/usr/bin/env bash
# Source in bash. Never send commands to a real robot.
export G1_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export G1_ENV="${G1_ENV:-$G1_ROOT/.venv}"
export GMR_DIR="$G1_ROOT/third_party/gmr"
export GRIT_DIR="$G1_ROOT/third_party/grit"
export PYTHONUTF8=1
if [[ ! -x "$G1_ENV/bin/python" ]]; then
    echo "Missing Python environment. Run bash scripts/setup.sh first or set G1_ENV." >&2
    return 1
fi
export PATH="$G1_ENV/bin:$PATH" PYTHONPATH="$G1_ROOT/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
