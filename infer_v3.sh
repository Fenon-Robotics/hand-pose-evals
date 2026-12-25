#!/usr/bin/env bash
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
trap 'rm -f "$work"/{vidi,ego,fah,reverse,base,extra,extra.partial}.npz; rmdir "$work"' EXIT
../gpu.sh python infer.py "$video" "$camera" "$work/vidi.npz" --reverse "$work/reverse.npz"
./nv_run.sh nv_hand.py "$video" "$camera" "$work/ego.npz" --weights nv_residual.npz
./fah_run.sh fah_hand.py "$video" "$camera" "$work/fah.npz"
mode=$(python tracking_v3.py "$work")
case "$mode" in
    contact) ./nv_run.sh observed_boxes.py "$video" "$work/fah.npz" "$work/extra.npz" ;;
    views) ./fah_run.sh view_ensemble.py "$video" "$work/fah.npz" "$work/extra.npz" ;;
    standard) ;;
    *) echo "Unknown camera route $mode" >&2; exit 1 ;;
esac
python tracking_v3.py "$work" --output "$output"
