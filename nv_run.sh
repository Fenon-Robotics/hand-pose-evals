#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ../env/activate.sh
export PYTHONPATH="$PWD/IsaacCapture/src/python/isaaccapture_egopost:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH="$(printf '%s:' "$PWD"/nv_env/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH}"
exec ../gpu.sh nv_env/bin/python -u "$@"
