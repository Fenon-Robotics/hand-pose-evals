# FenHands

[Read the FenHands research note](https://fenon-robotics.github.io/hand-pose-evals/) · [Single-model results](docs/replay/results/scores.csv) · [Video manifest](docs/replay/replays.csv) · [Frame outputs](docs/replay/frames.csv)

The homepage compares one selectively fine-tuned FenHands checkpoint with the original ViDiHand2 video panels. It includes 14 paired clips and 14 additional camera replays. The 69-clip EHLE evaluation and the 27 published HART-21 targets use the samples and scoring described on the page. The videos alone do not measure model accuracy.

Build the homepage from the checked-in results and media with Python 3.10 or later.

```sh
python3 tools/study/build.py
python3 -m http.server 8000 --directory docs
```

The new checkpoint and upstream weights are outside this web release. The inference commands and benchmark reports below describe the earlier ensemble.

## Earlier ensemble

[Ensemble vs HART-21](https://fenon-robotics.github.io/hand-pose-evals/ensemble.html) · [EHLE systems](docs/ehle-systems.csv) · [Hand shape by slice](docs/shape-slices.csv) · [All 56 targets](docs/fenhands.csv) · [Tracking and calibration](FENHANDS.md)

FenHands takes one calibrated RGB video and predicts 21 joints for each hand. It uses ViDiHand2, NVIDIA EgoHand-v1 and FAH-H together, then tracks left and right hands across the clip. A single inference command selects the processing path from camera calibration. The model uses future frames and processes the video offline.

We evaluated FenHands on 78 windows and 5,603 frames across five datasets. Humyn’s published HART-21 results use different clips and scoring. We have no paired ranking or local measurements for EgoStandard and Ego-Exo4D.

[Watch the FenHands ensemble](https://fenon-robotics.github.io/hand-pose-evals/ensemble.html#ensemble) on all 14 clips from the ViDiHand2 study, or [reproduce the overlays](ENSEMBLE.md).

## Compare the results

The [supplemental evaluation](SLICES.md) covers HOT3D hard cases, HOT3D Quest 3 and two nested InterHand2.6M samples at 1 Hz. It adds four local shape measurements without changing the original dataset averages.

The [published HART-21 benchmark](https://humynlabs.ai/humyn-hart-21) supplies the comparison systems, 20 shape estimates and available 95% intervals. [Local slice assignments](tools/shape_groups.py) group explicit tasks and verified Aria recordings. We weight each local shape error by the number of matched hands. Empty comparisons have no corresponding local measure. The GigaHands estimate pools five demo windows and ten studio windows.

Two extra EgoDex measurements use the central 41 frames of test clip 0 for cloth folding and piano. They appear only in the shape table. To reproduce them from the public EgoDex test archive, run the following in the configured GPU environment. Use a fresh directory under `runs/egodex_slices` to avoid reusing cached predictions.

```bash
source activate.sh
python tools/egodex_slices.py
python tools/build_evals.py
```

## Run FenHands

Use the [configured GPU environment](FENHANDS.md#run-on-this-host) with the required model weights, MANO template and GPU lock. The repository includes the local calibration parameters. Upstream assets and datasets require separate access. FAH limits use to noncommercial research.

```bash
./fenhands.sh input.mp4 camera.npz output.npz
```

Supply a short, rectified clip with constant calibration. The camera file contains the 3×3 intrinsic matrix `K` in decoded pixels, `size` in width–height order, increasing `frame_ids` and `fps`. Choose a new output filename. Check `valid` before using `xyz` in camera metres or `xy` in pixels. The first slot is the anatomical left hand, the second is the right. Joint zero is the wrist.

## Preview the ensemble evaluation

The article builds from the checked-in metrics, timings and predicted joint replays. Python 3.10 or later is sufficient for the static build.

```sh
python3 tools/build_evals.py
python3 -m http.server 8000 --directory docs
```

Open [the ensemble preview](http://localhost:8000/ensemble.html). GitHub Pages serves `docs` from the main branch. After [reproducing the measurements](FENHANDS.md#reproduce-the-measurements) in the GPU environment, pass the completed run directory to rebuild the measurements and replays. The two full-process timings are recorded separately in [tools/timings.json](tools/timings.json).

```bash
source activate.sh
python tools/build_evals.py --refresh runs/fenhands
python tools/render_hand_replay.py runs/fenhands docs/assets
```

<details>
<summary>Earlier experiments, environment setup and dataset preparation</summary>

The following instructions document the component experiments. Use [fenhands.sh](fenhands.sh) for the full model. The [paired research report](V3_RESULTS.md), [tracking experiments](TRACKING.md), [fusion experiments](FUSION.md) and [NVIDIA setup](NVIDIA.md) record how the components were evaluated.

Research prototype for the [HART-21 comparison](https://humynlabs.ai/humyn-hart-21). The model takes one rectified RGB video and a pinhole camera and returns two anatomical hand slots, 21 metric camera-space joints, projections, confidence and validity for each frame. The frozen video backbone comes from [ViDiHand2 via Fenon](https://github.com/Fenon-Robotics/ViDiHand-fenon/tree/27e4eda6b485eb8395a354e5e9d16cf129e5dae1). The local residual checkpoint is trained separately. See [measured results](RESULTS.md) and [published targets](published.json).

## Run on this machine

Start from the project directory in Bash. The local environment and weights are already installed. The GPU wrapper queues behind existing jobs. For rebuilding the project files with the existing Fenon Python 3.10 environment and licensed MANO installation, run `bash setup.sh`. The script checks the backbone revision and both weight digests. This runtime uses a generated FP16 copy in lib for the Quadro RTX 6000. The original checkout is untouched. No numerical equivalence to the upstream BF16 runtime is assumed.

```bash
cd /home/ubuntu/fenon-handpose/humyn
source activate.sh
python -m unittest -v test_model
../gpu.sh python infer.py input.mp4 camera.npz output.npz
```

For a camera file supply K (3×3 intrinsic matrix in decoded pixels), size (width then height), frame_ids (one increasing integer per frame), and fps (source rate). Start with short, consecutive, constant-rate clips. The loader holds decoded frames in memory. Correct the calibration for any preprocessing, including crop and resize. There is no fisheye correction in the generic loader. Use this example with the in-place research sample for a smoke test.

```bash
f=data/external/InterHand2.6M/ROM01_No_Interaction_2_Hand_400263
../gpu.sh python infer.py "$f.mp4" "$f.npz" runs/example.npz
```

Only the camera fields of the NPZ are read during inference. The output includes xyz [T,2,21,3] in metres (x right, y down, z forward), xy in pixels, tight xyxy box, valid and score [T,2], recovered for supplemental proposals, raw_xyz and raw_valid for the backbone, camera metadata and a hash of the decoded RGB frames. Invalid coordinates are zero. Always consult valid. Slot 0 is left. Slot 1 is right. Joint 0 is the wrist, followed by four joints per finger in thumb, index, middle, ring, little order, base to tip. Confidence is a ranking signal, not a calibrated probability.

## Model

1. Frozen ViDiHand2 predicts pose from the full frame with a 480-pixel short side and autoregressive context. The code preserves the principal point when resizing, scores 3D in the input camera and skips the optional mesh fit.
2. When the backbone detects fewer than 0.7 hands per frame averaged over a clip, run full-frame MediaPipe Hands. Mirror the reported side convention for unmirrored video. Fit metric translation from local 3D joints and 2D rays using robust weighted least squares. Require adjacent support and reject near-duplicates. These proposals only fill vacant slots and may still follow a bystander. No label or dataset name controls this branch.
3. The learned residual has separate translation and articulation heads. They use a shared left/right representation, pose, velocity, palm dimensions and Gaussian features of normalized focal length. Fit robust ridge regression by iteratively reweighted least squares. Leave each training clip out in turn to estimate how much to shrink each correction. Distant cameras receive very little correction. This can learn conventions specific to a capture rig. It cannot resolve monocular depth ambiguity for arbitrary cameras.
4. A symmetric, motion-dependent filter reduces high-frequency noise on continuous tracks. It uses the next frame and the fallback uses whole-clip coverage, so this pipeline is offline. The two-sided interpolation and confidence reranking in tracks.py are a separate rejected experiment, disabled in the delivered model.

## Reproduce the experiments

Use a fresh output directory for each experiment. The local pilot is also resumable from matching cached files. The extraction jobs cache predictions separately from labels and check the decoded image hash, timing, calibration and references on reuse.

```bash
source activate.sh
python fetch.py ego
python fetch.py hot
# Only required in a new checkout. Downloads the fixed 10 EgoDex test clips.
python vidi/egodex_trial/fetch.py 10 0
python external.py
bash pilot.sh
../gpu.sh python extract.py --data data/external --out runs/pilot
bash finish.sh
# After the smoke test above, check the standalone output against this run.
python verify.py
```

The pilot uses up to 81 frames from the start of each clip. EgoDex uses seed 513 for 20 Part 1 training clips and Fenon's seed 0 test sample for ten test clips. HOT3D uses the first available [EgoHandBench](https://huggingface.co/datasets/WANG-XIXI/EgoHandBench) clip per participant, excluding test participants from residual training. The baseline may have seen other recordings of a participant. HOT3D uses fitted MANO references. EgoDex uses headset estimates transformed to camera coordinates. Neither reproduces Humyn's native HOT3D labels or hard EgoDex sample.

External views are separate sanity checks. InterHand2.6M reads contiguous runs of public 30 FPS test images from three archive ranges and requires all joints annotated. GigaHands uses the five demo sequences with camera 014_cam1 chosen for projected field of view. It uses triangulated world points with positive confidence and reconstruction flags, converts to camera coordinates, and undistorts the video. Both external loaders re-encode to MP4. GigaHands reprojection discrepancies are recorded in runs/giga_reprojection_px.json. Large discrepancies can reflect labeling, synchronization or conversion problems. Do not rely on those errors as ground truth quality estimates.

### Fresh prepared data and paired HART-21 outputs

Put each MP4 and matching NPZ in a dataset directory under a new root. Supported directory names are HOT3D, EgoStandard, EgoDex, Ego-Exo4D, EHLE, InterHand2.6M and GigaHands. In addition to camera fields, supply xyz [T,2,21,3] and Boolean mask [T,2]. For the separate EHLE diagnostic supply xy [T,2,21,2] and joint visibility mask [T,2,21]. Never feed target crops to the backbone.

```bash
../gpu.sh python extract.py --data /path/to/prepared --out runs/new_cache
python score.py runs/new_cache residual.npz runs/new_scores
python score.py runs/new_cache residual.npz runs/paired --hart21 /path/to/exports
```

The optional paired root must contain exactly matching dataset/clip.npz files, including misses. Each export needs xyz, valid, score, frame_ids, K, size, fps and video_sha256 computed over consecutive uint8 RGB frames in C order. The comparison rejects different clip sets, timeline, calibration and frame hashes. Supply independently verified session splits. Hash checks cannot detect every overlapping window or alternate encode.

3D scoring requires the same side and a projected wrist within 0.8 times the longer side of the reference joint box. Score indices 2–20. MPJPE and similarity-aligned PA-MPJPE average over matches only. Recall and 2D and 3D PCK include misses. Tolerances are 10% of the longer reference box dimension and 20 mm. Diagnostic AP50 uses tight projected boxes, greedy side-agnostic matching, grouped confidence ties and interpolated precision. Jitter is mean joint second-difference magnitude over matched equally spaced triples. These conventions approximate the public report. Scores on a subset cannot establish superiority on the 28 Humyn slices.

### EHLE

The isolated recovery experiment uses released ViDiHand2 predictions across all 3,600 clips with the left-view full-clip official scorer, IoU 0.5 and reviewed keypoints. It evaluates the 2D track change alone. No EHLE labels enter fitting. Do not tune on this test set. The release omits HART-21.

```bash
python fetch.py ehle
unzip -qn data/vidihand2.zip -d runs
python replay.py
python -m ehle.validate --data data/ehle --pred runs/vidihand2
python -m ehle.validate --data data/ehle --pred runs/recovered
python -m ehle.evaluate --data data/ehle --pred runs/vidihand2 --workers 6 --out runs/baseline_ehle.json
python -m ehle.evaluate --data data/ehle --pred runs/recovered --workers 5 --out runs/candidate_ehle.json
python evaluate_ehle.py
# Regenerate the combined report after both the 3D and EHLE runs.
python report.py
```

The [Fenon event protocol](https://fenon-robotics.github.io/ViDiHand-fenon/) considers events when a coworker's box covers at least 10% of the wearer's. A takeover occurs if the same side is claimed on the other person while the wearer is unmatched from event start through the next half second. Otherwise keeping the wearer requires correct matches in at least half the visible post-event frames. On-screen speed bins use 0.5, 1.5 and 3 box diagonals per second.

## Source and usage limits

The project uses [EgoDex](https://github.com/apple/ml-egodex), [HOT3D](https://facebookresearch.github.io/hot3d/), [EHLE](https://github.com/Ropedia/EHLE), [InterHand2.6M](https://mks0601.github.io/InterHand2.6M/), [GigaHands](https://huggingface.co/datasets/freddie007/GigaHands), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [ViDiHand](https://huggingface.co/WANG-XIXI/ViDiHand) and [MANO](https://mano.is.tue.mpg.de/). This is a local research experiment. Source, dataset, model and MANO terms apply separately. Commercial rights have not been established. The repository includes the local calibration artifacts and measured results.

### Narrow field of view follow-up

After observing a two-hand failure on InterHand2.6M, I ran an alternative that uses only the supplemental detector and metric translation fit on the same three clips. This is exploratory. The high position error and jitter ruled it out as a replacement. The frozen pilot is unchanged.

```bash
CUDA_VISIBLE_DEVICES="" __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1 python narrow.py data/external/InterHand2.6M runs/narrow
```

</details>
