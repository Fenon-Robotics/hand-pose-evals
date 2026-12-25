#!/usr/bin/env bash
# Usage from repo root: bash tools/run_ensemble.sh runs/vidi_gallery
set -eo pipefail
cd "$(dirname "$0")/.."
source activate.sh
root=${1:?Pass a gallery directory containing inputs/*.mp4 and camera NPZs}
shift
if [ "$#" = 0 ]; then set -- "$root"/inputs/*.mp4; fi
../gpu.sh python -u tools/ensemble_pass.py vidi "$root" "$@"
./nv_run.sh tools/ensemble_pass.py ego "$root" "$@"
./fah_run.sh tools/ensemble_pass.py fah "$root" "$@"
./nv_run.sh tools/ensemble_pass.py observations "$root" "$@"
python tools/ensemble_pass.py fenhands "$root" "$@"
