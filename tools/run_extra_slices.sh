#!/usr/bin/env bash
# Use the same frozen components as fenhands.sh, loading each once per dataset.
set -eo pipefail
cd "$(dirname "$0")/.."
source activate.sh
case "${1:-}" in
  hot) videos=data/extra_slices/hot; cache=pilot; expected=13 ;;
  inter) videos=runs/extra_slices/inter/videos; cache=vidi; expected=120 ;;
  *) echo "Usage: $0 hot|inter" >&2; exit 2 ;;
esac
base=runs/extra_slices/$1
test "$(find "$videos" -name '*.mp4' | wc -l)" -eq "$expected"
../gpu.sh python extract.py --data "$videos" --out "$base/$cache"
if [[ $1 == hot ]]; then
  ../gpu.sh python reverse_pass.py extra_slices/hot
fi
./nv_run.sh nv_pilot.py test --source "$base/$cache" --out "$base/ego" --videos "$videos" --seconds 7200
./fah_run.sh fah_hand.py --split test --source "$base/$cache" --out "$base/fah" --videos "$videos" --seconds 7200
if [[ $1 == hot ]]; then
  ./nv_run.sh -c 'from pathlib import Path
import observed_boxes
base=Path("runs/extra_slices/hot")
observed_boxes.run((Path("data/extra_slices/hot/HOT3D")/p.with_suffix(".mp4").name,p,base/"observations"/p.name)
                   for p in sorted((base/"fah/test/HOT3D").glob("*.npz")) if not p.name.endswith(".ref.npz"))'
fi
python tools/score_extra_slices.py "$1"
