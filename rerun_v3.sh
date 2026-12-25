#!/usr/bin/env bash
# Rebuild from frozen model outputs without overwriting previous predictions.
set -eo pipefail
cd "$(dirname "$0")"
source activate.sh
out=${1:-"runs/v3_replay_$(date -u +%Y%m%dT%H%M%SZ)"}
for manifest in fusion_weights.sha256 tracking_weights.sha256 depth_guard.sha256 v3_weights.sha256; do
    sha256sum --check "$manifest"
done
python -m unittest test_v3 test_tracking test_model test_nv test_fusion
python benchmark_v3.py --out "$out"
python validate_v3.py "$out"
python report_v3.py "$out" --output "$out"
printf 'Results saved in %s\n' "$out"
