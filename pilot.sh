#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source activate.sh
while true; do
  rc=0
  ../gpu.sh python -u extract.py --out runs/pilot --frames 81 --seconds 225 || rc=$?
  [[ $rc == 75 ]] || exit "$rc"
done
