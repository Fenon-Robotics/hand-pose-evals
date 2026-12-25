# NVIDIA EgoHand-v1 and ViDiHand2 comparison

This implementation uses [IsaacCapture EgoPost](https://github.com/NVIDIA/IsaacCapture/tree/81c25273b6144a3df34190a48f75860937765be2/src/python/isaaccapture_egopost), [RT-DETR Hand Detector v1](https://huggingface.co/nvidia/RT-DETR-Hand-Detector-v1) and [EgoHand-v1](https://huggingface.co/nvidia/EgoHand-v1). The NVIDIA model cards list OpenMDW 1.1. Third-party dependencies and data have separate terms. No MANO file or ViDiHand2 checkout is needed to run the standalone NVIDIA model. The optional combined model also uses the Fenon stack described in the [README](README.md). See [measurements](NV_RESULTS.md).

## Run here

Use a short, rectified, constant-rate MP4 and the [camera NPZ format](README.md#run-on-this-machine). The camera file must contain K, size, fps and frame_ids. The runtime holds the entire decoded clip in RAM. The local GPU wrapper runs the two models sequentially. Commands assume the project directory.

```bash
cd /home/ubuntu/fenon-handpose/humyn
f=data/external/InterHand2.6M/ROM01_No_Interaction_2_Hand_400263
./nv_run.sh nv_hand.py "$f.mp4" "$f.npz" runs/ego_raw.npz
./nv_run.sh nv_hand.py "$f.mp4" "$f.npz" runs/ego_calibrated.npz --weights nv_residual.npz
./infer_blend.sh "$f.mp4" "$f.npz" runs/both.npz
```

Output is in the same left/right, 21-joint, metric camera convention as infer.py. The NVIDIA adapter uses RT-DETR detections, tracking, offline box smoothing, calibrated perspective crops, FP16 inference and NVIDIA pose smoothing. Times come from source frame IDs divided by FPS. It adds translation once to wrist-relative SOMA joints, dropping indices 5, 10, 15 and 20. The result approximates the requested anatomy. It has no MANO fitting step. Missing or invalid hands have valid=false and zero coordinates. Mean predicted 2D keypoint presence in the crop ranks detections for local AP. It does not determine eligibility. The [EgoHand paper](https://arxiv.org/abs/2610.30293) uses a different evaluation with reference boxes.

The two residual checkpoints are backbone-specific. The additional blend model estimates translation and local shape weights separately from predictions on held-out training clips. Every fold refits the residuals and reselects their shrinkage. Each training clip contributes equal weight to its camera's loss. The mixing weights fade with distance from known normalized focal lengths. ViDiHand2 determines track support and confidence. The second model may adjust an existing track when both predictions are present, the wrists project within half a hand span and wrist depth differs by less than 150 mm. Supplemental detector tracks are excluded. The combined output includes a Boolean fused mask. It cannot recover a missing wearer track.

## Rebuild and evaluate

The installed NVIDIA stack uses an isolated Python 3.12 environment. To recreate it on this host with the shared cache and GPU wrapper, run bash nv_setup.sh. It pins the source, weights, SOMA assets and environment. The DINOv3 install follows the upstream inference-only dependency subset. The frozen checkpoints are large. The new implementation has no credential or service requirement for local inference.

The following commands use the original [pilot cache](README.md#reproduce-the-experiments). Start with an unused runs/nv_comparison directory name. The extraction resumes at clip boundaries. Training keeps a hash for every input clip, including clips with no eligible observations. The model sees camera and RGB only. Ground truth is attached separately for calibration and evaluation.

```bash
source activate.sh
python -m unittest -v test_model test_nv
nv_env/bin/python nv_pilot.py train --check
nv_env/bin/python nv_pilot.py test --check
bash nv_eval.sh
python blend.py train
python blend.py evaluate
python nv_report.py
```

For a different prepared directory, first run extract.py as described in the README to establish the paired reference windows. Use --videos to point to the same MP4 root. An exit status of 75 indicates a partial cache. Repeat extraction until complete before scoring. The optional --hart21 argument to score.py accepts paired predictions on the same frames. The diagnostic scorer cannot reproduce private scoring rules.

```bash
./nv_run.sh nv_pilot.py test --videos /path/to/prepared --source runs/new_cache --out runs/new_nv
python score.py runs/new_nv nv_residual.npz runs/new_nv_scores --hart21 /path/to/exports
```

For the separate public EHLE comparison, start with the EHLE labels and ViDiHand2 baseline prepared in the README. These commands replay released predictions. The local residual and blend weights never enter this evaluation.

```bash
source activate.sh
curl -fsSL https://huggingface.co/datasets/ropedia-ai/EHLE/resolve/main/baselines/egohand.zip -o data/egohand.zip
unzip -qn data/egohand.zip -d runs
python -m ehle.validate --data data/ehle --pred runs/egohand
python -m ehle.evaluate --data data/ehle --pred runs/egohand --workers 6 --out runs/nv_ehle.json
python evaluate_ehle.py --other egohand
```

## Independent CLI check

The two example outputs already exist on this machine. Run python nv_verify.py to compare them to the cached evaluation. On a fresh installation with the pilot cache, recreate the examples with the following commands. The check allows 1 mm per coordinate for GPU numerical variation and requires identical masks, frame hashes, timestamps and intrinsics.

```bash
source activate.sh
f=data/external/InterHand2.6M/ROM01_No_Interaction_2_Hand_400263
./nv_run.sh nv_hand.py "$f.mp4" "$f.npz" runs/nv_example.npz --weights nv_residual.npz
clip=assemble_disassemble_furniture_bench_lamp__20
python - <<'PY'
import numpy as np
clip = "assemble_disassemble_furniture_bench_lamp__20"
with np.load(f"runs/pilot/test/EgoDex/{clip}.ref.npz") as camera:
    np.savez(f"runs/{clip}.camera.npz",
             **{k: camera[k] for k in ("K", "size", "frame_ids", "fps")})
PY
./infer_blend.sh "vidi/egodex_trial/data/$clip.mp4" "runs/$clip.camera.npz" runs/combo_example.npz
python nv_verify.py
```
