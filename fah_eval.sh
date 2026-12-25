#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
for split in train test;do
    until ./fah_run.sh fah_hand.py --split "$split"; do
        rc=$?
        if [[ $rc != 75 ]]; then exit "$rc";fi
    done
done
