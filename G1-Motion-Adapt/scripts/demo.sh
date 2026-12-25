#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
job="outputs/demo_$(date +%Y%m%d_%H%M%S)_$$"
bash scripts/run.sh third_party/grit/sim2real/config/g1/motions/walk_turn.npz "$job"
python - "$job" <<'PY'
from pathlib import Path
import json, hashlib, sys
root=Path(sys.argv[1])
index=json.loads((root/'index.json').read_text())
for key in ('raw', 'medium'):
    row=index[key]
    trace=root/row['trace']
    ref=root/row['path']
    digest=hashlib.sha256(ref.read_bytes()).hexdigest()
    assert trace.is_file() and digest == json.loads((trace.parent/'summary.json').read_text())['input_sha256']
    print(key,ref,trace)
assert (root/'review/summary.md').is_file()
print("Verified",root/'review/summary.md')
PY
