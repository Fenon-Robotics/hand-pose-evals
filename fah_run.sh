#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ../env/activate.sh
export PYTHONPATH="$PWD/fah_lib:$PWD/FAH:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
export TORCH_COMPILE_DISABLE=1
export MANO_DIR="$HAMER_ROOT/_DATA/data/mano" FAH_WEIGHTS="$PWD/data/fah" FAH_SAM3D="$PWD/data/fah_runtime"
export LD_LIBRARY_PATH="$(printf '%s:' "$PWD"/nv_env/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH}"
exec ../gpu.sh nv_env/bin/python -u "$@"
