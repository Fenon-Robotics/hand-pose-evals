#!/usr/bin/env bash
# Rebuild the isolated NVIDIA runtime on the shared Fenon host.
set -eo pipefail
cd "$(dirname "$0")"
source ../env/activate.sh
export PYTHONPATH="$PWD"
mkdir -p runs data/egohand
rev=81c25273b6144a3df34190a48f75860937765be2
if [[ ! -d IsaacCapture ]]; then
    git init -q IsaacCapture
    git -C IsaacCapture fetch --depth=1 https://github.com/NVIDIA/IsaacCapture.git "$rev"
    git -C IsaacCapture checkout --detach FETCH_HEAD
fi
[[ $(git -C IsaacCapture rev-parse HEAD) == "$rev" ]]
if [[ ! -x nv_env/bin/python ]]; then
    uv venv --python 3.12.16 nv_env
fi
# DINOv3 is used only as a backbone. The upstream inference setup omits
# training and language extras. Install the recorded runtime without resolving them.
uv pip install --python nv_env/bin/python --no-deps \
    --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
    -r nv_requirements.txt
fetch_model() {
    local target="data/egohand/$3"
    if [[ ! -e $target ]]; then
        curl -fsSL --retry 3 "https://huggingface.co/nvidia/$1/resolve/$2/$3" -o "$target.partial"
        mv "$target.partial" "$target"
    fi
}
fetch_model EgoHand-v1 a153616c5192e6a8b09dbd302f682093080c5b83 egohand_s060000.ckpt
fetch_model RT-DETR-Hand-Detector-v1 55572ddc93a5916c3e486811dc6e62bb2b7bdb9d hand_detector.onnx
sha256sum -c nv_weights.sha256
nv_env/bin/python -c 'from huggingface_hub import snapshot_download
from pathlib import Path
path = snapshot_download("nvidia/soma-x", revision="v0.3.0")
assert Path(path).name == "32f0ab41a0db0f2710d6542a435f90ad452c3b73"'
