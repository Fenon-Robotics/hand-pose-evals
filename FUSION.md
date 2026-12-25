# Three-model hand pose estimator

[Measured results](FUSION_RESULTS.md) · [Published HART-21 reference values](published.json) · [Model](fusion.py) · [Training](train_fusion.py) · [Evaluation](evaluate_fusion.py)

Use this offline research model for the next paired comparison. It combines [ViDiHand2](https://fenon-robotics.github.io/ViDiHand-fenon/), [NVIDIA EgoHand-v1](https://huggingface.co/nvidia/EgoHand-v1) and [FAH-H](https://github.com/noahcao/FAH). It takes one rectified video and camera intrinsics. It needs no annotations, provided boxes, subject ID or dataset name at inference.

## Run the installed model

The environments, checkpoints and licensed MANO template are already present on this host. Use Bash. Run this example with an unused output name.

```bash
cd /home/ubuntu/fenon-handpose/humyn
name=assemble_disassemble_furniture_bench_lamp__20
./infer_fusion.sh "vidi/egodex_trial/data/$name.mp4" "runs/$name.camera.npz" runs/new_prediction.npz
```

Run `sha256sum -c fusion_weights.sha256` to verify the local learned checkpoints. After the example, `source activate.sh` and run `python verify_fusion.py --example runs/new_prediction.npz` to compare the standalone prediction with the cached result on this host.

For your own clip use `./infer_fusion.sh input.mp4 camera.npz output.npz`. The three jobs share the host's GPU lock and load sequentially. They hold whole clips in memory and use future frames. Use short, constant-rate windows with at least two frames. Measure deployment speed separately from the cached scoring pass.

For a rectified video with known calibration, create a camera file in the project Python environment. Use the actual intrinsics after any resize or crop. The following function assumes one video frame per source frame.

```python
import numpy as np

def save_camera(path, width, height, fx, fy, cx, cy, fps, frames):
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    np.savez(path, K=K, size=(width, height), fps=float(fps),
             frame_ids=np.arange(frames, dtype=np.int64))
```

Read the result with `numpy.load`. Use `valid[t, side]` before reading a hand. Slots 0 and 1 are anatomical left and right. `xyz` has shape [frames, 2, 21, 3] in metres, x right, y down, z forward. Index 0 is the wrist, then four joints per finger from thumb through little finger, base to tip. The file includes projected `xy`, tight `box` in xyxy pixels, ranking `score`, the calibration, frame IDs, FPS and a decoded RGB hash. `fused` flags cross-model combinations on wide views, `recovered` marks gap proposals, `narrow` identifies the external route and `metric_scale` records any scale correction. Track slots can follow a bystander. No biometric identity is inferred.

## What was trained

- The three image networks stay frozen. Separate robust regressions learn translations and relative finger poses on 23 training windows. Each has its own checkpoint. [Cross-fitting](crossfit.py) holds out each training window in turn, including during shrinkage selection.
- [The fusion checkpoint](fusion.npz) learns three mixtures for each calibrated camera family, one each for depth, image ray and articulation. Each training clip has equal weight. Each mixture searches 66 nonnegative weight triples summing to one with a 100 mm cap on each loss. The model interpolates using focal lengths normalized by resolution. It downweights low confidence and rejects disagreement in wrist projection, projected joint locations or depth.
- On wide views ViDiHand2 supplies the track slots. For narrow views outside the fitted focal range, FAH-H supplies tracks. EgoHand may fill a missing slot with spatial or temporal support. A motion-dependent second-difference penalty regularizes each continuous track. Jumps and gaps break the filter.
- [External depth calibration](external_depth.py) estimates a single scale from additional GigaHands subjects. It only applies on the narrow route within a small range of normalized focal lengths. This multiplies all camera coordinates, including bone lengths. Projection is unchanged. A different rig can have similar intrinsics and require a different scale. Check the output scale before relying on metric size. To ablate this prior omit `--scale external_scale.npz` in the fusion or evaluation command.
- The external route and depth experiment were motivated by earlier pilot failures. Keep the original pilot separate from subsequent recordings. The model has no guarantee of generalization to new optics, environments or users.

## Reproduce the training and experiments

This host uses [the existing ViDiHand2 environment and pilot](README.md#reproduce-the-experiments), [the NVIDIA stack and two-model baseline](NVIDIA.md#rebuild-and-evaluate) and a local FAH adapter. On a rebuild, establish those two caches and the blend checkpoint first. `bash fah_setup.sh` pins the FAH source, verifies the checkpoint hashes and uses a public MHR asset. The local [configuration](fah_config.yaml) was reconstructed from public code and checkpoint shapes. The [OpenCV patch](fah_opencv.patch) handles both translation vector layouts. The adapter loads the existing licensed right-hand MANO template in memory. The FP16 port and reconstructed configuration have not been verified against an official FAH runtime.

The following sequence recreates learned checkpoints in place and expects unused output directories. For the installed system, skip retraining and use the next section to evaluate additional data.

```bash
source activate.sh
./fah_eval.sh
python model.py runs/fah_pilot fah_residual.npz
python crossfit.py 0 1 2
python train_fusion.py
python giga_fit.py
./fah_run.sh external_depth.py extract
python external_depth.py fit
python external_depth.py evaluate
python evaluate_fusion.py runs runs/fusion
python evaluate_fusion.py runs runs/fusion_scaled --scale external_scale.npz
python fresh.py
./fresh_eval.sh
python evaluate_fusion.py runs/fresh runs/fresh/fusion --scale external_scale.npz
```

For EHLE first prepare the public metadata, labels and reference system file with `python fetch.py ehle` and `unzip -qn data/vidihand2.zip -d runs`. These runs execute the three networks on the full left videos. Both cohorts are evaluated with the [EHLE evaluator](https://github.com/Ropedia/EHLE) at IoU 0.5 using the release's reviewed keypoints, 15% box padding on each side and a 0.05 score threshold.

```bash
python ehle_fusion.py prepare
./fusion_cache.sh data/challenge runs/challenge
python evaluate_fusion.py runs/challenge runs/challenge/fusion --scale external_scale.npz
python ehle_fusion.py
python ehle_fusion.py prepare --panel
./fusion_cache.sh data/panel runs/panel
python evaluate_fusion.py runs/panel runs/panel/fusion --scale external_scale.npz
python ehle_fusion.py --panel
python ehle_recovery.py
python combined_ehle.py
python -m unittest -v test_fusion test_model test_nv
python verify_fusion.py
python fusion_report.py
```

## Evaluate on matched inputs

Prepare each dataset with the [camera and reference format](README.md#fresh-prepared-data-and-paired-hart-21-outputs). The extraction stage keeps reference labels separate from the predictions. It can reuse a complete cache. Use a new root if weights or inputs change.

```bash
source activate.sh
./fusion_cache.sh /path/to/prepared runs/paired_cache
python evaluate_fusion.py runs/paired_cache runs/paired_eval/fusion \
    --scale external_scale.npz --hart21 /path/to/paired_exports
```

Omit `--hart21` for standalone evaluation. With that option, supply one matching `dataset/clip.npz` per clip. Required fields are `xyz`, `score`, `valid`, `K`, `size`, `frame_ids`, `fps` and `video_sha256` over decoded uint8 RGB in frame order. Include empty predictions for misses. Mismatched timelines, camera parameters, clip lists or hashes stop scoring. The output summary includes per-method metrics, errors restricted to common matches and clip-bootstrap differences. The generic 2D diagnostic uses projected wrists. Use EHLE's own evaluator for official box-based metrics.

Pass `--slices slices.json` to aggregate named subsets from each dataset. Use a JSON object such as `{"fast_motion": ["EgoDex/clip01.npz", "EgoDex/clip02.npz"]}`. Paths must correspond to the prepared windows. A clip can appear in multiple groups. The evaluator recomputes each metric from the underlying observations for every slice, including global AP within that slice. Frame-specific events need separate prepared windows.

Matching the [Humyn study](https://humynlabs.ai/humyn-hart-21) requires the selected IDs and windows, native labels and cameras, slice membership, exact scoring settings and paired outputs or a run by Humyn. The local diagnostic uses the [documented approximations](README.md#fresh-prepared-data-and-paired-hart-21-outputs). No HART-21 predictions are bundled.

## Use restrictions

The [FAH weights](https://huggingface.co/noahcao/FAH) specify research and non-commercial use only. Built with DINOv3. The model card also describes uncertainty about training exclusions on EgoDex. Follow the separate component and dataset terms, including MANO, SAM, DINOv3 and [EHLE](https://huggingface.co/datasets/ropedia-ai/EHLE). The local setup does not grant commercial deployment rights.
