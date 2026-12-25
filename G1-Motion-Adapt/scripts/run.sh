#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd)
source "$base/scripts/env.sh"
exec python -m g1adapt "$@"
