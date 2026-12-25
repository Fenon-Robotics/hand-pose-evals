#!/usr/bin/env bash
# Re-score all complete caches without loading the image backbones.
set -eo pipefail
cd "$(dirname "$0")"
source activate.sh
sha256sum -c fusion_weights.sha256
sha256sum -c tracking_weights.sha256
sha256sum -c depth_guard.sha256
python -m unittest test_tracking test_model test_nv test_fusion
python benchmark_v2.py
python paired_ehle.py
python pool_v2.py
python replay_depth.py
python pool_v2.py --out runs/forward_depth
python reference_table.py
test_args=()
if [[ -f runs/v2_example.npz ]]; then test_args=(--example runs/v2_example.npz); fi
python verify_v2.py "${test_args[@]}"
python report_v2.py
