#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source activate.sh
../gpu.sh python fresh.py hot
./fusion_cache.sh data/fresh runs/fresh --frames 41
