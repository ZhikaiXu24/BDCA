#!/usr/bin/env bash
# Linux x86-64, CPython 3.10. Project isolated. No robot interface required.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export G1_ENV=${G1_ENV:-"$root/.venv"}
if [[ ! -x "$G1_ENV/bin/python" ]]; then
    if [[ -d "$G1_ENV" ]]; then echo "Existing non-environment directory $G1_ENV" >&2; exit 1; fi
    "${PYTHON_BIN:-python3.10}" -m venv "$G1_ENV"
fi
source scripts/env.sh
python -c 'import sys; assert sys.version_info[:2]==(3,10), sys.version'
mkdir -p third_party weights inputs outputs
fetch_exact() {
    local dest="third_party/$1" url="$2" rev="$3"
    if [[ ! -d "$dest/.git" ]]; then
        [[ ! -e "$dest" ]] || { echo "Refusing to replace $dest" >&2; return 1; }
        git init --quiet "$dest"
        git -C "$dest" remote add origin "$url"
    fi
    if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
        test "$(git -C "$dest" remote get-url origin)" = "$url"
        if [[ "$1" == gmr ]]; then
            git -C "$dest" sparse-checkout init --cone
            git -C "$dest" sparse-checkout set general_motion_retargeting scripts assets/unitree_g1
            git -C "$dest" fetch --filter=blob:none --no-tags --depth 1 origin "$rev"
        else
            git -C "$dest" fetch --no-tags --depth 1 origin "$rev"
        fi
        git -C "$dest" checkout --quiet --detach "$rev"
    fi
    if [[ "$(git -C "$dest" rev-parse HEAD)" != "$rev" ]] || ! git -C "$dest" diff --quiet HEAD; then
        echo "Existing checkout $dest differs. Provide a clean project directory." >&2
        return 1
    fi
}
fetch_exact grit https://github.com/mrzuang/GRIT_teleop_deploy.git 5660177cf63f72803367d1e24eb7385a8cdc877c
fetch_exact gmr https://github.com/YanjieZe/GMR.git 25f56db79ac411258b377b6d4ccba0c8ff3372ac
if [[ ! -e weights/grit-5660177 ]]; then ln -s ../third_party/grit/sim2real/checkpoints weights/grit-5660177; fi
echo '39d573e970b7088275ed68ec8a9597fa9c402d98d5ad211991db7d8d0f5a82b9  weights/grit-5660177/policy.onnx' | sha256sum --check
python -m pip install --no-cache-dir --disable-pip-version-check pip==26.2.1 setuptools==84.0.0 wheel==0.48.0
python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.lock
python -m pip check
python scripts/doctor.py
echo "Setup complete. Run bash scripts/run.sh --help."
