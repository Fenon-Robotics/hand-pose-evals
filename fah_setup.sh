#!/usr/bin/env bash
# Host-specific research runtime. Requires the installed nv_env and existing MANO.
set -eo pipefail
cd "$(dirname "$0")"
source ../env/activate.sh
test -x nv_env/bin/python
test -r "$HAMER_ROOT/_DATA/data/mano/MANO_RIGHT.pkl"
rev=4c0902aab99edc3d2d20f0faa95b255783dd3913
if [[ ! -d FAH ]];then
    git init -q FAH
    git -C FAH fetch --depth 1 https://github.com/noahcao/FAH.git "$rev"
    git -C FAH checkout -q --detach FETCH_HEAD
fi
[[ $(git -C FAH rev-parse HEAD) == "$rev" ]]
if ! git -C FAH apply --reverse --check ../fah_opencv.patch 2>/dev/null;then
    git -C FAH apply ../fah_opencv.patch
fi
uv pip install --python nv_env/bin/python --target fah_lib --no-deps roma==1.8.1 smplx==0.1.28 dill==0.4.1 yacs==0.1.8
ref=351b27d1c181c0fe12a7986034b1f3510837a271
while read -r digest file;do
    mkdir -p "$(dirname "$file")"
    if [[ ! -e "$file" ]];then
        curl -fsSL --retry 3 "https://huggingface.co/noahcao/FAH/resolve/$ref/${file#data/fah/}" -o "$file.partial"
        echo "$digest  $file.partial" | sha256sum -c -
        mv "$file.partial" "$file"
    fi
done < fah_weights.sha256
sha256sum -c fah_weights.sha256
mkdir -p data/fah_runtime/assets
if [[ ! -f data/fah_runtime/assets/mhr_model.pt ]];then
    curl -fsSL --retry 3 https://github.com/facebookresearch/MHR/releases/download/v1.0.1/assets.zip -o data/fah_runtime/mhr.zip
    unzip -qn data/fah_runtime/mhr.zip assets/mhr_model.pt -d data/fah_runtime
fi
echo '352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc  data/fah_runtime/assets/mhr_model.pt' | sha256sum -c -
[[ -e data/fah_runtime/model_config.yaml ]] || ln -s ../../fah_config.yaml data/fah_runtime/model_config.yaml
cmp fah_config.yaml data/fah_runtime/model_config.yaml
