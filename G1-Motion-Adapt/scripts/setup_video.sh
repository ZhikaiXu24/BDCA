#!/usr/bin/env bash
# Optional video dependencies, inside this project only.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
command -v ffmpeg >/dev/null || { echo "An ffmpeg build with libx264 is required" >&2; exit 1; }
base=https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans
mkdir -p third_party/fonts
cd third_party/fonts
get() (
    local target=${1##*/}
    if [[ ! -f "$target" ]]; then
        local staged
        staged=$(mktemp -p . .font-XXXXXX)
        trap 'rm -f -- "$staged"' EXIT
        curl -fLsS --retry 3 --max-time 150 "$base/$1" -o "$staged"
        echo "$2  $staged" | sha256sum --check
        mv -n -- "$staged" "$target"
    fi
    echo "$2  $target" | sha256sum --check
)
get LICENSE 6a73f9541c2de74158c0e7cf6b0a58ef774f5a780bf191f2d7ec9cc53efe2bf2
get OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf 2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b
get OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf b5f0d1a190a7f9b43c310a8850630af12553df32c4c050543f9059732d9b4c0a
cd ../..
python scripts/mesa.py
