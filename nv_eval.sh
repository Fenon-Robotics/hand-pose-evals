#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source activate.sh
if [[ -e runs/nv_comparison ]]; then
    echo "runs/nv_comparison already exists. Use python nv_report.py to check the completed run." >&2
    exit 1
fi
for split in train test; do
    until ./nv_run.sh nv_pilot.py "$split"; do
        status=$?
        if [ "$status" != 75 ]; then exit "$status"; fi
    done
done
python model.py runs/nv_pilot nv_residual.npz
python score.py runs/nv_pilot nv_residual.npz runs/nv_comparison
