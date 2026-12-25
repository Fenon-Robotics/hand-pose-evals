#!/usr/bin/env bash
# Input paths may be relative to the caller. Temporary files hold predictions only.
set -eo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 input.mp4 camera.npz output.npz" >&2
    exit 2
fi
video=$(realpath -e "$1")
camera=$(realpath -e "$2")
output=$(realpath -m "$3")
[[ ! -e "$output" ]] || { echo "Output exists" >&2; exit 1; }
cd "$(dirname "$0")"
source activate.sh
mkdir -p "$(dirname "$output")"
work=$(mktemp -d)
trap 'rm -f "$work/vidi.npz" "$work/egohand.npz" "$work/fah.npz"; rmdir "$work"' EXIT
../gpu.sh python infer.py "$video" "$camera" "$work/vidi.npz"
./nv_run.sh nv_hand.py "$video" "$camera" "$work/egohand.npz" --weights nv_residual.npz
./fah_run.sh fah_hand.py "$video" "$camera" "$work/fah.npz"
python fusion.py "$work/vidi.npz" "$work/egohand.npz" "$work/fah.npz" "$output" --scale external_scale.npz
