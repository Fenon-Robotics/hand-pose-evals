#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source activate.sh
# The fixed local pilot should not silently shrink on an unavailable download.
python - <<'PY'
from pathlib import Path
for group,ds,n in [('train','HOT3D',3),('train','EgoDex',20),('test','EgoDex',10),('test','HOT3D',6),('test','InterHand2.6M',3),('test','GigaHands',5)]:
    d=Path('runs/pilot')/group/ds
    if len(list(d.glob("*.ref.npz")))!=n or len(list(d.glob("*.npz")))!=2*n:
        raise SystemExit(f"incomplete or unexpected pilot {d}")
PY
python model.py runs/pilot residual.npz
python score.py runs/pilot residual.npz runs/comparison
if [[ -f runs/events.json ]]; then python report.py; fi
