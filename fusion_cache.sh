#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source activate.sh
input=$1
base=$2
shift 2
../gpu.sh python extract.py --data "$input" --out "$base/pilot" "$@"
for model in nv fah;do
    command=(./nv_run.sh nv_pilot.py test)
    if [[ $model == fah ]];then command=(./fah_run.sh fah_hand.py --split test);fi
    until "${command[@]}" --videos "$input" --source "$base/pilot" --out "$base/${model}_pilot";do
        rc=$?
        if [[ $rc != 75 ]];then exit "$rc";fi
    done
done
