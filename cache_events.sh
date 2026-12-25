#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source activate.sh
python extra_tracking.py
./fusion_cache.sh data/events runs/events
../gpu.sh python reverse_pass.py events
python evaluate_fusion.py runs/events runs/events/fusion --scale external_scale.npz
python evaluate_fusion.py runs/events runs/v2/events --v2
