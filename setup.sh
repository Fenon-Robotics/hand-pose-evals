#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source activate.sh
mkdir -p runs data
uv pip install --target lib --no-deps h5py==3.16.0 imageio-ffmpeg==0.8.2 remotezip==0.12.6 mediapipe==0.10.21 flatbuffers==26.12.11 'protobuf==4.25.9' sounddevice==0.5.6
checkout() {
    local target=$1 url=$2 revision=$3
    if [[ ! -d $target ]]; then
        git init -q "$target"
        git -C "$target" fetch --depth=1 "$url" "$revision"
        git -C "$target" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$target" rev-parse HEAD) == "$revision" ]]
}
checkout vidi https://github.com/Fenon-Robotics/ViDiHand-fenon.git 27e4eda6b485eb8395a354e5e9d16cf129e5dae1
checkout EHLE https://github.com/Ropedia/EHLE.git ecf623647101d5fc694c3fa4895da0f781d83fea
mkdir -p vidi/checkpoints/{vidihand_v2,mano}
mano=$HAMER_ROOT/_DATA/data/mano/MANO_RIGHT.pkl
test -r "$mano"
[[ -e vidi/checkpoints/mano/MANO_RIGHT.pkl ]] || ln -s "$mano" vidi/checkpoints/mano/
for part in vdm projector; do
    file=vidi/checkpoints/vidihand_v2/$part.safetensors
    if [[ ! -f $file ]]; then
        curl -fsSL --retry 3 "https://huggingface.co/WANG-XIXI/ViDiHand/resolve/main/vidihand_v2/$part.safetensors" -o "$file.partial"
        mv "$file.partial" "$file"
    fi
done
sha256sum -c weights.sha256
python turing.py
